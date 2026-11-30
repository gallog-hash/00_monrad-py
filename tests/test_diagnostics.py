"""Tests for the shared gate-and-fit function and the diagnostic figures.

docs/handoffs/2026-11-27-diagnostic-plots-spec.md: steps 1-3 and the
later figures (2, 3, 5, 7).  All synthetic:
hand-built coincidences for the library pieces, ``monrad.synthetic.generate``
for the end-to-end monitor check.
"""

import math
from collections import Counter

import numpy as np
import pytest

from monrad.alignment import AlignmentCorrection
from monrad.diagnostics import (
    BYPASSED,
    FIG_CANDIDATES,
    FIG_CHI2_THETA,
    FIG_CHI2_ZP,
    FIG_FUNNEL,
    FIG_MAHALANOBIS,
    FIG_PROBE_PLANE,
    FIG_RESIDUALS,
    FIG_RIGIDITY,
    FIG_TRACK_CHI2,
    SKIPPED,
    DecodeTally,
    Funnel,
    RigidityScores,
    decode_steps,
    default_zp_grid,
    gated_fit_steps,
    hit_track_residuals,
    profile_chi2_zp,
    project_to_probe,
    write_diagnostics,
)
from monrad.diagnostics.figures import chi2_bin_edges
from monrad.monitor.diagnostics import window_dir_name
from monrad.monitor.timeseries import monitor_probe
from monrad.pose import (
    Coincidence,
    DecodeReport,
    PoseFitter,
    filter_off_probe,
    filter_rigidity,
    fit_probe_pose,
    gate_and_fit,
    rigidity_scores,
)
from monrad.synthetic.generate import Z_TEL, generate

_TX, _TY, _TH, _ZP = 50.0, -30.0, math.radians(17.0), -1600.0
_Z = np.array([0.0, -630.0, -1350.0])
_COV = (4.0, -0.003, 6e-6)
_ALIGN = AlignmentCorrection.identity()


def _coincs(n: int = 200, n_wild_every: int = 15, seed: int = 1) -> list[Coincidence]:
    """Tracks through a known pose; every ``n_wild_every``-th one is displaced."""
    rng = np.random.default_rng(seed)
    c, s = math.cos(_TH), math.sin(_TH)
    out = []
    for i in range(n):
        u, v = rng.uniform(0, 400, 2)
        x, y = _TX + u * c - v * s, _TY + u * s + v * c
        bx, by = rng.normal(0, 0.3, 2)
        ax, ay = x - bx * _ZP, y - by * _ZP
        if n_wild_every and i % n_wild_every == 0:
            ax += rng.normal(0, 300)
        out.append(
            Coincidence(
                ax + rng.normal(0, 2),
                bx,
                ay + rng.normal(0, 2),
                by,
                _COV,
                _COV,
                u,
                v,
                3.0,
                3.0,
                t_ns=i,
            )
        )
    return out


def _inline_reference(coincs, rig, off, probe_size_mm=400.0):
    """The gating block exactly as it was inline in run_pipeline.py's main()."""
    z_ref = ref_pose = None
    if rig is not None and len(coincs) >= 3:
        z_ref = fit_probe_pose(coincs, _Z, _ALIGN).z_p
        kept, _ = filter_rigidity(coincs, z_ref, rig)
        if len(kept) >= 3:
            coincs = kept
    if off is not None and len(coincs) >= 3:
        ref_pose = fit_probe_pose(coincs, _Z, _ALIGN)
        kept, _ = filter_off_probe(coincs, ref_pose, probe_size_mm, off)
        if len(kept) >= 3:
            coincs = kept
    pose = (
        fit_probe_pose(coincs, _Z, _ALIGN)
        if len(coincs) >= PoseFitter.MIN_FIT
        else None
    )
    return coincs, pose, z_ref


# ── gate_and_fit ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "rig, off",
    [(None, None), (100.0, None), (None, 50.0), (100.0, 50.0), (1e-3, 1e-3)],
)
def test_gate_and_fit_matches_inline_pipeline_block(rig, off):
    coincs = _coincs()
    ref_kept, ref_pose, ref_z = _inline_reference(coincs, rig, off)
    g = gate_and_fit(
        coincs,
        _Z,
        _ALIGN,
        probe_size_mm=400.0,
        max_rigidity_resid_mm=rig,
        max_off_probe_mm=off,
        min_fit=PoseFitter.MIN_FIT,
    )
    assert g.kept == ref_kept
    assert g.z_ref == ref_z
    assert (g.pose is None) == (ref_pose is None)
    if ref_pose is not None:
        for f in ("t_x", "t_y", "theta", "z_p", "n_inliers"):
            assert getattr(g.pose, f) == getattr(ref_pose, f)


def test_gate_and_fit_flags_bypass():
    g = gate_and_fit(
        _coincs(), _Z, _ALIGN, probe_size_mm=400.0, max_rigidity_resid_mm=1e-3
    )
    assert g.rigidity.bypassed
    assert g.rigidity.n_dropped_effective == 0
    assert g.rigidity.effective_dropped == []
    assert len(g.rigidity.dropped) > len(g.accepted) - 3
    assert g.kept == g.accepted


def test_gate_and_fit_no_bypass_leaves_set_unfittable():
    g = gate_and_fit(
        _coincs(),
        _Z,
        _ALIGN,
        probe_size_mm=400.0,
        max_rigidity_resid_mm=1e-3,
        allow_bypass=False,
    )
    assert not g.rigidity.bypassed
    assert len(g.kept) < 3
    assert g.pose is None


def test_gate_and_fit_skips_gates_below_three():
    g = gate_and_fit(
        _coincs(2, 0),
        _Z,
        _ALIGN,
        probe_size_mm=400.0,
        max_rigidity_resid_mm=100.0,
        max_off_probe_mm=50.0,
    )
    assert g.rigidity.skipped and g.off_probe.skipped
    assert g.pose is None


# ── PoseResult: Mahalanobis distances and bypass flag ───────────────────────


def test_pose_records_mahalanobis_of_every_fed_coincidence():
    coincs = _coincs()
    pose = fit_probe_pose(coincs, _Z, _ALIGN)
    assert pose.mahalanobis.shape == (len(coincs),)
    assert not pose.outlier_cut_bypassed
    mask = pose.mahalanobis > 4.0
    assert int(mask.sum()) == len(pose.outliers) > 0
    assert [co for co, m in zip(coincs, mask) if m] == pose.outliers


def test_pose_flags_outlier_cut_bypass():
    # Three mutually inconsistent coincidences: fewer than 3 can pass the cut.
    coincs = _coincs(3, 1, seed=3)
    pose = fit_probe_pose(coincs, _Z, _ALIGN)
    if (pose.mahalanobis <= 4.0).sum() < 3:
        assert pose.outlier_cut_bypassed
        assert pose.outliers == []
        assert pose.n_inliers == 3
    else:  # the optimizer absorbed the displacement; nothing to bypass
        assert not pose.outlier_cut_bypassed


# ── χ²(z_p) profile (Fig 9) ──────────────────────────────────────────────────


def test_fit_weight_profile_minimum_is_fitted_zp():
    pose = fit_probe_pose(_coincs(), _Z, _ALIGN)
    grid = default_zp_grid(pose, n=41)
    chi2 = profile_chi2_zp(pose.inliers, pose, grid, weights="fit")
    assert grid[int(np.argmin(chi2))] == pytest.approx(pose.z_p)
    # The profile is a valley: both ends lie above the centre.
    assert chi2[0] > chi2[20] and chi2[-1] > chi2[20]


def test_profile_rejects_unknown_weighting():
    pose = fit_probe_pose(_coincs(), _Z, _ALIGN)
    with pytest.raises(ValueError):
        profile_chi2_zp(pose.inliers, pose, [pose.z_p], weights="telescope")


# ── Funnel model and probe-plane projection ─────────────────────────────────


def test_funnel_reconciles_and_shows_status():
    counts = Counter(
        ambiguous_cluster=5, chi2_track_cut=7, accepted=200, some_new_gate=2
    )
    g = gate_and_fit(
        _coincs(),
        _Z,
        _ALIGN,
        probe_size_mm=400.0,
        max_rigidity_resid_mm=1e-3,  # bypassed
        max_off_probe_mm=50.0,
    )
    f = Funnel(n_start=sum(counts.values()), steps=decode_steps(counts))
    assert f.survivors()[-1] == 200  # gate_other catch-all keeps it reconciled
    assert f.steps[-1].label == "other decode gate"
    f.steps += gated_fit_steps(g)
    statuses = {st.label: st.status for st in f.steps}
    assert statuses["rigidity gate"] == BYPASSED
    assert f.survivors()[-1] == g.pose.n_inliers


def test_funnel_skipped_gate():
    g = gate_and_fit(
        _coincs(2, 0), _Z, _ALIGN, probe_size_mm=400.0, max_off_probe_mm=50.0
    )
    (step,) = gated_fit_steps(g)
    assert step.status == SKIPPED


def test_project_to_probe_inverts_the_pose():
    coincs = _coincs(n_wild_every=0)
    pose = fit_probe_pose(coincs, _Z, _ALIGN)
    uv = project_to_probe(pose.inliers, pose)
    hits = np.array([[co.u, co.v] for co in pose.inliers])
    assert np.abs(uv - hits).max() < 15.0  # within a few σ of the measured hit


# ── Figures ─────────────────────────────────────────────────────────────────


def _tally() -> DecodeTally:
    t = DecodeTally()
    rng = np.random.default_rng(5)
    for _ in range(5):
        t.add(DecodeReport(False, "ambiguous_cluster", None, None, None))
    for i in range(200):
        chi2 = float(rng.exponential(1.0))
        t.add(DecodeReport(True, "accepted", (1, 1 + i % 3, 1), chi2, "golden"))
    for _ in range(10):
        t.add(DecodeReport(False, "chi2_track_cut", (2, 7, 1), 50.0, None))
    return t


def test_write_diagnostics_files(tmp_path):
    pytest.importorskip("matplotlib")
    g = gate_and_fit(
        _coincs(), _Z, _ALIGN, probe_size_mm=400.0, max_rigidity_resid_mm=100.0
    )
    tally = _tally()
    f = Funnel(n_start=tally.n_clusters, steps=decode_steps(tally.reasons))
    f.steps += gated_fit_steps(g)
    rig = RigidityScores.from_gated(g)
    written = write_diagnostics(
        tmp_path / "full",
        f,
        g.pose,
        probe_size_mm=400.0,
        rigidity_rejects=g.rigidity.effective_dropped,
        tally=tally,
        chi2_cut=4.0,
        rigidity=rig,
    )
    assert sorted(p.name for p in written) == sorted(
        [
            FIG_FUNNEL,
            FIG_CANDIDATES,
            FIG_TRACK_CHI2,
            FIG_MAHALANOBIS,
            FIG_RIGIDITY,
            FIG_PROBE_PLANE,
            FIG_RESIDUALS,
            FIG_CHI2_THETA,
            FIG_CHI2_ZP,
        ]
    )
    assert all(p.stat().st_size > 0 for p in written)
    only = write_diagnostics(tmp_path / "nofit", f, None, probe_size_mm=400.0)
    assert [p.name for p in only] == [FIG_FUNNEL]
    # Without a pose, the figures that need none are still drawn.
    nopose = write_diagnostics(
        tmp_path / "nopose", f, None, probe_size_mm=400.0, tally=tally, rigidity=rig
    )
    assert sorted(p.name for p in nopose) == sorted(
        [FIG_FUNNEL, FIG_CANDIDATES, FIG_TRACK_CHI2, FIG_RIGIDITY]
    )


# ── Decode tally, rigidity scores, residuals ────────────────────────────────


def test_decode_tally_counts_and_merges():
    t = _tally()
    assert t.n_clusters == 215
    assert t.n_with_candidates == 210  # ambiguous clusters carry no counts
    assert t.cand[1][5] == 10  # 7 candidates go to the "5+" bucket
    assert len(t.chi2_pass) == 200 and t.chi2_fail == [50.0] * 10
    both = DecodeTally()
    both.update(t)
    both.update(t)
    assert both.n_clusters == 430 and both.cand[0][2] == 20
    assert len(both.chi2_fail) == 20


def test_rigidity_scores_reproduce_the_gate():
    coincs = _coincs()
    z_ref = fit_probe_pose(coincs, _Z, _ALIGN).z_p
    scores = rigidity_scores(coincs, z_ref)
    kept, dropped = filter_rigidity(coincs, z_ref, 100.0)
    assert [co for co, sc in zip(coincs, scores) if sc > 100.0] == dropped
    g = gate_and_fit(
        coincs, _Z, _ALIGN, probe_size_mm=400.0, max_rigidity_resid_mm=100.0
    )
    assert g.rigidity.threshold == 100.0
    assert np.array_equal(g.rigidity.scores, scores)
    assert g.rigidity.dropped == dropped


def test_hit_track_residuals_match_the_fit():
    pose = fit_probe_pose(_coincs(), _Z, _ALIGN)
    dx, dy = hit_track_residuals(pose.inliers, pose)
    np.testing.assert_allclose(dx, pose.residuals_x)
    np.testing.assert_allclose(dy, pose.residuals_y)
    # Outliers are far from their tracks; the distance is frame-independent.
    ox, oy = hit_track_residuals(pose.outliers, pose)
    assert np.median(np.hypot(ox, oy)) > 5 * np.median(np.hypot(dx, dy))
    uv = project_to_probe(pose.outliers, pose)
    hits = np.array([[co.u, co.v] for co in pose.outliers])
    np.testing.assert_allclose(np.hypot(*(uv - hits).T), np.hypot(ox, oy))


def test_chi2_bin_edges_are_fixed_and_hold_the_cut():
    e = chi2_bin_edges(4.0)
    assert np.array_equal(e, chi2_bin_edges(4.0))  # independent of the data
    assert np.isclose(e, 4.0).sum() == 1  # the cut is a bin edge
    assert e[0] == pytest.approx(4e-4) and e[-1] == pytest.approx(4e4)
    np.testing.assert_allclose(np.diff(np.log10(e)), 0.1)


# ── monrad-monitor --diagnostics (count-based mode) ─────────────────────────


@pytest.fixture(scope="module")
def synth_dirs(tmp_path_factory):
    src = tmp_path_factory.mktemp("diag_synth")
    return generate(src, n_tracks=1500, seed=7)


def test_monitor_diagnostics_do_not_change_results(synth_dirs, tmp_path):
    pytest.importorskip("matplotlib")
    kw = dict(
        z_tel=np.array(Z_TEL, dtype=float),
        n_probe_ch=30,
        min_fit=20,
        max_rigidity_resid_mm=100.0,
        max_off_probe_mm=50.0,
        make_plots=False,
    )
    plain = monitor_probe(
        synth_dirs["tel_dir"], synth_dirs["probe_dir"], out_dir=tmp_path / "a", **kw
    )
    diag = monitor_probe(
        synth_dirs["tel_dir"],
        synth_dirs["probe_dir"],
        out_dir=tmp_path / "b",
        diagnostics=True,
        **kw,
    )
    assert plain and plain == diag
    assert (tmp_path / "a" / "pose_timeseries.csv").read_bytes() == (
        tmp_path / "b" / "pose_timeseries.csv"
    ).read_bytes()
    root = tmp_path / "b" / "diagnostics"
    for r in diag:
        d = root / window_dir_name(r.utc_start)
        for name in (
            FIG_FUNNEL,
            FIG_CANDIDATES,
            FIG_TRACK_CHI2,
            FIG_CHI2_ZP,
            FIG_RESIDUALS,
        ):
            assert (d / name).exists(), (d, name)
    # The rigidity gate ran on at least one committed window.
    assert any(
        (root / window_dir_name(r.utc_start) / FIG_RIGIDITY).exists() for r in diag
    )
    assert not (tmp_path / "a" / "diagnostics").exists()


def test_monitor_diagnostics_needs_out_dir(synth_dirs):
    with pytest.raises(ValueError, match="out_dir"):
        monitor_probe(
            synth_dirs["tel_dir"],
            synth_dirs["probe_dir"],
            z_tel=np.array(Z_TEL, dtype=float),
            diagnostics=True,
        )
