"""Recovery of ambiguous probe hits (monrad.pose.recovery, --recover-ambiguous).

See DESIGN.md §8.9.
"""

import csv
import dataclasses
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from monrad.alignment import AlignmentCorrection
from monrad.diagnostics import SKIPPED, Funnel, gated_fit_steps
from monrad.monitor.batches import BatchUnderfilledError, monitor_batches
from monrad.monitor.io import build_cluster_stream, load_detector
from monrad.monitor.multiprobe import monitor_probes
from monrad.monitor.timeseries import _parse_args, monitor_probe
from monrad.pose import (
    PoseFitter,
    fit_probe_pose,
    gate_and_fit,
    recover_ambiguous,
)
from monrad.reconstruction import reconstruct_axis_candidates
from monrad.synthetic.generate import Z_TEL, generate

IDENT = AlignmentCorrection.identity()
POSE = dict(t_x=300.0, t_y=300.0, theta=0.3, z_p=300.0)
RATE = 0.86  # the real dataset's ambiguous share


def _track_index(co):
    """generate()'s track index: one event per 100 ms, the first at 50 ms."""
    t0 = int(datetime(2023, 4, 18, 19, 21, tzinfo=timezone.utc).timestamp())
    return (co.t_ns - t0 * 10**9) // 10**8


def _decode(truth):
    tel, prb = load_detector(truth["tel_dir"]), load_detector(truth["probe_dir"])
    ambiguous = []
    fitter = PoseFitter(
        tel_z=Z_TEL,
        alignment=IDENT,
        tel_id=0,
        prb_id=1,
        tel_pos_paths=tel.pos_paths,
        prb_pos_paths=prb.pos_paths,
        on_ambiguous=ambiguous.append,
    )
    decoded = [fitter.decode_cluster(c) for c in build_cluster_stream(tel, [prb])]
    return [co for co in decoded if co is not None], ambiguous


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return generate(
        tmp_path_factory.mktemp("amb"),
        n_tracks=1000,
        seed=3,
        probe_ambiguous_rate=RATE,
        **POSE,
    )


@pytest.fixture(scope="module")
def decoded(data):
    return _decode(data)


@pytest.fixture(scope="module")
def seed_pose(decoded):
    return fit_probe_pose(decoded[0], Z_TEL, IDENT)


def _recover(decoded, seed, **kw):
    kw = {"probe_size_mm": 400.0, **kw}
    return recover_ambiguous(*decoded, seed, Z_TEL, IDENT, **kw)


# ── generator and decode ─────────────────────────────────────────────────────


def test_generator_ghosts_leave_everything_else_unchanged(data, tmp_path):
    clean = generate(tmp_path, n_tracks=1000, seed=3, **POSE)
    assert clean["probe_ambiguous"] == set()
    assert clean["probe_hits"] == data["probe_hits"]
    for d in ("tel_dir", "probe_dir"):
        for f in clean[d].iterdir():
            same = f.read_bytes() == (data[d] / f.name).read_bytes()
            is_probe_hits = d == "probe_dir" and f.name.endswith("00.bin")
            assert same != is_probe_hits, f.name


def test_ambiguous_events_are_reported_with_the_true_hit(data, decoded):
    resolved, ambiguous = decoded
    # The rest of the events fail the track cut.
    assert len(ambiguous) > 0.8 * len(data["probe_ambiguous"])
    assert not {_track_index(co) for co in resolved} & data["probe_ambiguous"]
    for amb in ambiguous:
        i = _track_index(amb.track)
        assert i in data["probe_ambiguous"]
        assert np.isnan(amb.track.u) and not amb.track.recovered
        for cands, ch in zip((amb.cands_u, amb.cands_v), data["probe_hits"][i]):
            assert min(abs(x - (ch + 0.5) * 10) for x, _ in cands) <= 5.0
        assert max(len(amb.cands_u), len(amb.cands_v)) > 1


def test_axis_candidates_honour_width_cap(data):
    prb = load_detector(data["probe_dir"])
    tel = load_detector(data["tel_dir"])
    cluster = next(iter(build_cluster_stream(tel, [prb])))
    ref = next(r for d, _ev, r in cluster if d == 1)
    assert all(reconstruct_axis_candidates(ref, prb.pos_paths, max_cluster_width=1))
    assert reconstruct_axis_candidates(ref, prb.pos_paths, max_cluster_width=0) == (
        [],
        [],
    )


# ── recovery ─────────────────────────────────────────────────────────────────


def test_recovery_finds_true_hits_and_improves_the_pose(data, decoded, seed_pose):
    rec = _recover(decoded, seed_pose)
    assert rec.accepted and rec.converged
    assert rec.match_rate > 0.95 and rec.chance_rate < 0.15
    assert rec.pose.n_inliers > 4 * seed_pose.n_inliers
    err = np.array([rec.pose.t_x, rec.pose.t_y, rec.pose.theta, rec.pose.z_p])
    err -= data["pose"]
    assert np.all(np.abs(err) < 4 * np.sqrt(np.diag(rec.pose.cov)))
    assert np.all(np.diag(rec.pose.cov) < np.diag(seed_pose.cov))
    for co in rec.recovered:
        cu, cv = data["probe_hits"][_track_index(co)]
        assert co.recovered
        assert abs(co.u - (cu + 0.5) * 10) <= 5 and abs(co.v - (cv + 0.5) * 10) <= 5


def test_pulls_have_unit_width(tmp_path):
    pulls = []
    for seed in range(20):
        truth = generate(
            tmp_path / str(seed),
            n_tracks=300,
            seed=seed,
            probe_ambiguous_rate=0.75,
            **POSE,
        )
        dec = _decode(truth)
        rec = _recover(dec, fit_probe_pose(dec[0], Z_TEL, IDENT))
        assert rec.accepted, rec.reason
        p = rec.pose
        diff = np.array([p.t_x, p.t_y, p.theta, p.z_p]) - truth["pose"]
        pulls.append(diff / np.sqrt(np.diag(p.cov)))
    # 80 correlated values; 150 larger samples gave 1.00-1.15 per parameter.
    assert 0.7 < np.sqrt(np.mean(np.square(pulls))) < 1.4


def test_shuffled_candidates_are_not_recovered(decoded, seed_pose):
    resolved, amb = decoded
    swapped = [a._replace(track=b.track) for a, b in zip(amb, amb[7:] + amb[:7])]
    rec = _recover((resolved, swapped), seed_pose)
    assert not rec.accepted and rec.pose is seed_pose and rec.recovered == []
    assert "chance" in rec.reason


def test_wrong_seed_is_not_confirmed(decoded, seed_pose):
    bad = dataclasses.replace(seed_pose, t_x=seed_pose.t_x + 90)
    rec = _recover(decoded, bad)
    assert not rec.accepted and rec.pose is bad


def test_weak_seed_and_empty_pool_recover_nothing(decoded, seed_pose):
    rec = _recover(decoded, seed_pose, min_seed_inliers=seed_pose.n_inliers + 1)
    assert not rec.accepted and "seed" in rec.reason
    rec = _recover((decoded[0], []), seed_pose)
    assert not rec.accepted and rec.pose is seed_pose


def test_candidates_outside_the_footprint_are_never_chosen(decoded, seed_pose):
    rec = _recover(decoded, seed_pose, probe_size_mm=200.0)
    assert all(co.u <= 200 and co.v <= 200 for co in rec.recovered)


def test_tight_distance_warns(decoded, seed_pose, caplog):
    with caplog.at_level(logging.WARNING):
        _recover(decoded, seed_pose)
        assert not caplog.records
        assert _recover(decoded, seed_pose, max_dist_mm=6.0).accepted
    assert "underestimated" in caplog.text


def test_gate_and_fit_counts_seeds_only(decoded):
    resolved, amb = decoded
    kw = dict(probe_size_mm=400.0, ambiguous=amb)
    g = gate_and_fit(resolved[:10], Z_TEL, IDENT, min_fit=11, **kw)
    assert g.pose is None and g.recovery is None  # recovery cannot fill it
    g = gate_and_fit(resolved, Z_TEL, IDENT, **kw)
    assert g.recovery.accepted and g.seed_pose.n_inliers <= len(resolved)
    funnel = Funnel(len(resolved), steps=gated_fit_steps(g))
    assert funnel.survivors()[-1] == g.pose.n_inliers
    g = gate_and_fit(resolved, Z_TEL, IDENT, probe_size_mm=400.0, ambiguous=[])
    assert gated_fit_steps(g)[0].status == SKIPPED


# ── drivers ──────────────────────────────────────────────────────────────────


def _rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def test_count_based_monitor(data, tmp_path):
    kw = dict(z_tel=Z_TEL, min_fit=15, make_plots=False)
    dirs = (data["tel_dir"], data["probe_dir"])
    off = monitor_probe(*dirs, out_dir=tmp_path / "off", **kw)
    on = monitor_probe(
        *dirs, out_dir=tmp_path / "on", recover_dist_mm=20.0, diagnostics=True, **kw
    )
    # Resolved hits alone decide the windows.
    assert [(r.utc_start, r.utc_end) for r in on] == [
        (r.utc_start, r.utc_end) for r in off
    ]
    assert all(r.n_recovered == 0 for r in off)
    assert all(r.n_recovered > r.n_inliers / 2 for r in on)
    assert "n_recovered" not in _rows(tmp_path / "off/pose_timeseries.csv")[0]
    rows = _rows(tmp_path / "on/pose_timeseries.csv")
    assert [int(r["n_recovered"]) for r in rows] == [r.n_recovered for r in on]


def test_multiprobe_matches_single_probe(data):
    kw = dict(z_tel=Z_TEL, min_fit=15, recover_dist_mm=20.0)
    single = monitor_probe(data["tel_dir"], data["probe_dir"], **kw)
    (multi,) = monitor_probes(data["tel_dir"], [data["probe_dir"]], **kw)
    assert single and multi == single


def test_batches_use_recovery_but_not_to_fill_a_batch(data, tmp_path):
    dirs = (data["tel_dir"], data["probe_dir"])
    kw = dict(z_tel=Z_TEL, batch_hours=50 / 3600, make_plots=False)
    on = monitor_batches(
        *dirs, min_fit=10, recover_dist_mm=20.0, out_dir=tmp_path, **kw
    )
    off = monitor_batches(*dirs, min_fit=10, **kw)
    assert [(r.n_merged, r.status, r.n_coinc) for r in on] == [
        (r.n_merged, r.status, r.n_coinc) for r in off
    ]
    assert sum(r.n_recovered for r in on) > 100
    assert "n_recovered" in _rows(tmp_path / "pose_batches.csv")[0]
    with pytest.raises(BatchUnderfilledError):
        monitor_batches(*dirs, min_fit=60, recover_dist_mm=20.0, **kw)


def test_run_pipeline_reports_recovery(data, tmp_path):
    script = Path(__file__).parents[1] / "scripts/run_pipeline.py"
    cmd = [sys.executable, str(script), "--telescope", str(data["tel_dir"])]
    cmd += ["--probe", str(data["probe_dir"]), "--out", str(tmp_path)]
    cmd += ["--recover-ambiguous", "--diagnostics"]
    subprocess.run(cmd, check=True, capture_output=True)
    text = (tmp_path / "summary.txt").read_text()
    assert "Ambiguous probe-hit recovery" in text and "recovered " in text
    assert (tmp_path / "diagnostics/fig1_funnel.png").exists()


def test_cli_flags():
    base = ["--telescope", "t", "--probe", "p", "--z-tel", "0", "400", "800"]
    args, _ = _parse_args(base)
    assert args.recover_ambiguous is False and args.recover_max_dist_mm == 20.0
    with pytest.raises(SystemExit):
        _parse_args(base + ["--recover-ambiguous", "--recover-max-dist-mm", "0"])
