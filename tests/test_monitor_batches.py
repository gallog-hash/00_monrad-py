"""Tests for ``monrad-monitor --batch-hours`` (monrad.monitor.batches).

docs/handoffs/2026-11-27-batched-pose-analysis-spec.md.  The merge / gap /
stop rules and the alignment fallback are tested on their own with fakes
(``generate()`` writes one short file pair, so it cannot produce gaps or
several alignment windows); a synthetic end-to-end run checks the wiring.
"""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from monrad.alignment import AlignmentCorrection
from monrad.monitor import batches
from monrad.monitor.batches import (
    CSV_COLUMNS,
    NS_PER_HOUR,
    STATUS_NO_FIT,
    STATUS_OK,
    BatchResolver,
    BatchUnderfilledError,
    Piece,
    PieceRouter,
    TelescopeGrid,
    _Stop,
    fit_window_alignments,
    monitor_batches,
)
from monrad.monitor.io import DetectorFiles
from monrad.monitor.timeseries import _parse_args, main
from monrad.synthetic.generate import Z_TEL, generate

# ── BatchResolver: merge / gap / stop rules ─────────────────────────────────


def _piece(seg: int, cell: int, n: int) -> Piece:
    p = Piece((seg, cell), cell * 10, cell * 10 + 9)
    p.coincs = [object()] * n  # the fake fit only counts them
    return p


def _resolve(pieces, min_n=5):
    """Run the resolver with a fit that is ok iff the batch has >= min_n items."""
    out = []

    def fit(batch):
        batch.ok = len(batch.coincs) >= min_n

    def emit(batch, status):
        out.append(([p.key for p in batch.pieces], status))

    r = BatchResolver(fit, emit)
    for p in pieces:
        r.push(p)
    r.finish()
    return out


def test_all_filled_batches_stand_alone():
    out = _resolve([_piece(0, k, 6) for k in range(3)])
    assert out == [([(0, k)], STATUS_OK) for k in range(3)]


def test_underfilled_batch_merges_into_next():
    out = _resolve([_piece(0, 0, 2), _piece(0, 1, 6), _piece(0, 2, 6)])
    assert out == [([(0, 0), (0, 1)], STATUS_OK), ([(0, 2)], STATUS_OK)]


def test_underfilled_last_batch_merges_into_previous():
    out = _resolve([_piece(0, 0, 6), _piece(0, 1, 6), _piece(0, 2, 1)])
    assert out == [([(0, 0)], STATUS_OK), ([(0, 1), (0, 2)], STATUS_OK)]


def test_short_last_batch_with_enough_inliers_stands_alone():
    out = _resolve([_piece(0, 0, 6), _piece(0, 1, 5)])
    assert out == [([(0, 0)], STATUS_OK), ([(0, 1)], STATUS_OK)]


def test_underfilled_before_gap_merges_into_previous_not_across():
    out = _resolve([_piece(0, 0, 6), _piece(0, 1, 2), _piece(1, 5, 6)])
    assert out == [([(0, 0), (0, 1)], STATUS_OK), ([(1, 5)], STATUS_OK)]


def test_isolated_underfilled_batch_is_no_fit_and_run_continues():
    out = _resolve([_piece(0, 0, 6), _piece(1, 3, 2), _piece(2, 7, 6)])
    assert out == [
        ([(0, 0)], STATUS_OK),
        ([(1, 3)], STATUS_NO_FIT),
        ([(2, 7)], STATUS_OK),
    ]


def test_merged_batch_still_underfilled_stops_after_saving_completed():
    emitted = []

    def fit(batch):
        batch.ok = len(batch.coincs) >= 5

    r = BatchResolver(fit, lambda b, s: emitted.append([p.key for p in b.pieces]))
    with pytest.raises(_Stop) as info:
        for p in [_piece(0, 0, 6), _piece(0, 1, 1), _piece(0, 2, 1), _piece(0, 3, 9)]:
            r.push(p)
    assert emitted == [[(0, 0)]]  # the completed batch was emitted first
    assert [p.key for p in info.value.batch.pieces] == [(0, 1), (0, 2)]


def test_underfilled_last_merge_still_underfilled_stops():
    # min_n=5: (0,0) alone is ok, but its fake fit fails once merged with
    # anything (models gates/outlier cut removing coincidences).
    def fit(batch):
        batch.ok = len(batch.pieces) == 1 and len(batch.coincs) >= 5

    emitted = []
    r = BatchResolver(fit, lambda b, s: emitted.append(([p.key for p in b.pieces], s)))
    r.push(_piece(0, 0, 6))
    r.push(_piece(0, 1, 1))
    with pytest.raises(_Stop) as info:
        r.finish()
    # The held batch fitted on its own, so it is saved before the stop (spec:
    # completed batches are written, including the one held for look-ahead).
    assert emitted == [([(0, 0)], STATUS_OK)]
    assert [p.key for p in info.value.batch.pieces] == [(0, 0), (0, 1)]


# Probe outage: cells with telescope data but no coincidence.


def test_empty_cells_are_a_probe_gap_reported_once_and_run_continues():
    # Two empty cells in a row used to merge into an empty batch and stop.
    out = _resolve([_piece(0, 0, 6), _piece(0, 1, 0), _piece(0, 2, 0), _piece(0, 3, 6)])
    assert out == [
        ([(0, 0)], STATUS_OK),
        ([(0, 1), (0, 2)], STATUS_NO_FIT),
        ([(0, 3)], STATUS_OK),
    ]


def test_underfilled_before_empty_cell_merges_into_previous_not_across():
    out = _resolve([_piece(0, 0, 6), _piece(0, 1, 2), _piece(0, 2, 0), _piece(0, 3, 2)])
    assert out == [
        ([(0, 0), (0, 1)], STATUS_OK),
        ([(0, 2)], STATUS_NO_FIT),
        ([(0, 3)], STATUS_NO_FIT),  # alone after the probe gap
    ]


def test_empty_runs_split_at_telescope_gap_and_empty_cells_are_never_fitted():
    fitted = []

    def fit(batch):
        fitted.append([p.key for p in batch.pieces])
        batch.ok = len(batch.coincs) >= 5

    out = []
    r = BatchResolver(fit, lambda b, s: out.append(([p.key for p in b.pieces], s)))
    for p in [_piece(0, 0, 0), _piece(1, 4, 0), _piece(1, 5, 0)]:
        r.push(p)
    r.finish()
    assert out == [([(0, 0)], STATUS_NO_FIT), ([(1, 4), (1, 5)], STATUS_NO_FIT)]
    assert fitted == []


# ── TelescopeGrid: anchor and gaps ───────────────────────────────────────────


def test_grid_anchors_at_first_event_and_splits_at_gaps():
    g = TelescopeGrid(batch_ns=100)
    for t in (1000, 1050, 1120, 1150, 1400, 1430):  # 1150 -> 1400 is a gap
        g.observe(t)
    assert g.t0 == 1000
    keys = list(g.pieces)
    assert keys == [(0, 0), (0, 1), (1, 4)]
    assert g.pieces[(0, 1)].t_first == 1120 and g.pieces[(0, 1)].t_last == 1150
    assert g.key(1050) == (0, 0) and g.key(1430) == (1, 4)
    assert [p.key for p in g.pop_before((1, 4))] == [(0, 0), (0, 1)]


def test_grid_pieces_on_either_side_of_a_gap_are_in_different_segments():
    # A gap is >= one batch long, so a cell never holds events on both sides
    # of it; the cells either side land in consecutive segments.
    g = TelescopeGrid(batch_ns=100)
    for t in (0, 50, 120, 190, 350):  # 190 -> 350 is a gap
        g.observe(t)
    assert list(g.pieces) == [(0, 0), (0, 1), (1, 3)]
    g = TelescopeGrid(batch_ns=100)
    for t in (0, 99, 197):  # steps under 100 ns: never a gap
        g.observe(t)
    assert list(g.pieces) == [(0, 0), (0, 1)]


# ── PieceRouter: stragglers behind a closed piece ────────────────────────────


class _Co:
    def __init__(self, t_ns: int) -> None:
        self.t_ns = t_ns


def test_straggler_goes_to_open_piece_and_never_recreates_closed_one():
    g = TelescopeGrid(batch_ns=100)
    for t in (0, 50, 99, 100, 150):
        g.observe(t)
    pushed = []
    router = PieceRouter(g, pushed.append)
    router.add(_Co(40))
    router.add(_Co(120))  # opens cell 1, closes cell 0
    assert [p.key for p in pushed] == [(0, 0)]

    # A cluster (decode report) and its coincidence a few ns behind cell 1.
    owner = router.owner(98)
    assert owner is router.current and owner.key == (0, 1)
    router.add(_Co(98))
    assert (0, 0) not in g.pieces  # no phantom piece left behind
    assert [co.t_ns for co in owner.coincs] == [120, 98]

    router.close()
    assert [p.key for p in pushed] == [(0, 0), (0, 1)]
    assert [len(p.coincs) for p in pushed] == [1, 2]


# ── Grid anchor: first telescope event ───────────────────────────────────────


def _anchor_det(n_files: int) -> DetectorFiles:
    return _det([f"20220329_0{9 + k}0000" for k in range(n_files)])


def test_first_event_skips_leading_files_without_events(monkeypatch):
    det = _anchor_det(3)

    def fake_stream(gps, pos, utc0, f0):
        assert list(gps) == det.gps_paths  # streams all files, not only the 1st
        yield (type("Ev", (), {"t_ns": 1234})(), None)

    monkeypatch.setattr(batches, "reconstruct_stream", fake_stream)
    assert batches._first_event_ns(det) == 1234


def test_first_event_on_empty_stream_is_runtime_error(monkeypatch):
    monkeypatch.setattr(batches, "reconstruct_stream", lambda *a: iter(()))
    with pytest.raises(RuntimeError, match="telescope stream is empty"):
        batches._first_event_ns(_anchor_det(2))


# ── Per-window alignment and its fallback ────────────────────────────────────


def _det(names):
    return DetectorFiles(
        utc0=datetime(2022, 3, 29),
        f0=1,
        gps_paths=[Path(f"{n}_GPS.bin") for n in names],
        pos_paths=[Path(f"{n}.bin") for n in names],
    )


_NAMES = [
    "20220329_093800",
    "20220329_094300",
    "20220330_100000",  # window 1 (24 h interval, anchored at 09:38)
    "20220331_120000",  # window 2
]


def _fake_fit(bad: set[str]):
    corr = {}

    def fit(gps, pos, utc0, f0, z, **kw):
        first = gps[0].name[:15]
        c = AlignmentCorrection.identity()
        corr[first] = c
        return c, (0 if first in bad else 100), {}

    return fit, corr


def test_window_alignment_anchored_at_acquisition_start():
    fit, _ = _fake_fit(set())
    w = fit_window_alignments(
        _det(_NAMES), np.zeros(3), interval_hours=24, t0_ns=5, fit_fn=fit
    )
    assert [x.label for x in w] == [
        "20220329_093800",
        "20220330_093800",
        "20220331_093800",
    ]
    assert [x.start_ns for x in w] == [5, 5 + 24 * NS_PER_HOUR, 5 + 48 * NS_PER_HOUR]
    assert all(x.fallback_from == "" for x in w)


def test_failed_window_borrows_previous_first_borrows_next():
    fit, _ = _fake_fit({"20220329_093800", "20220331_120000"})
    w = fit_window_alignments(
        _det(_NAMES), np.zeros(3), interval_hours=24, t0_ns=0, fit_fn=fit
    )
    assert [x.fallback_from for x in w] == ["20220330_093800", "", "20220330_093800"]
    assert all(x.correction is not None for x in w)


def test_every_window_failed_is_an_error():
    fit, _ = _fake_fit(set(n for n in _NAMES))
    with pytest.raises(RuntimeError, match="every alignment window failed"):
        fit_window_alignments(
            _det(_NAMES), np.zeros(3), interval_hours=24, t0_ns=0, fit_fn=fit
        )


# ── End to end on synthetic data ─────────────────────────────────────────────


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("batch_synth"), n_tracks=1500, seed=7)


_KW = dict(z_tel=np.array(Z_TEL, dtype=float), n_probe_ch=30, make_plots=True)
_BATCH_H = 36.0 / 3600.0  # 36 s: the synthetic run lasts a few minutes


def test_batches_end_to_end(synth, tmp_path):
    results = monitor_batches(
        synth["tel_dir"],
        synth["probe_dir"],
        batch_hours=_BATCH_H,
        out_dir=tmp_path,
        min_fit=15,
        max_rigidity_resid_mm=100.0,
        **_KW,
    )
    assert len(results) >= 2
    assert all(r.status == STATUS_OK for r in results)
    assert all(r.n_inliers >= 15 for r in results)
    for a, b in zip(results, results[1:]):
        assert a.utc_end < b.utc_start  # no overlap
    for r in results:
        assert abs(r.z_p - 300.0) < 5 * r.sig_z_p
    assert sum(r.n_merged for r in results) >= len(results)
    with open(tmp_path / "pose_batches.csv") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == len(results) + 1
    assert (tmp_path / "pose_batches.png").exists()
    assert not (tmp_path / "pose_timeseries.csv").exists()


def test_batches_diagnostics_do_not_change_results(synth, tmp_path):
    pytest.importorskip("matplotlib")
    kw = dict(batch_hours=3 * _BATCH_H, min_fit=15, **_KW)
    a = monitor_batches(synth["tel_dir"], synth["probe_dir"], out_dir=tmp_path, **kw)
    b = monitor_batches(
        synth["tel_dir"],
        synth["probe_dir"],
        out_dir=tmp_path / "d",
        diagnostics=True,
        **kw,
    )
    assert a == b
    assert len(list((tmp_path / "d" / "diagnostics").iterdir())) == len(b)


def test_underfilled_stop_writes_completed_batches_and_raises(synth, tmp_path):
    # min_fit far above any batch: the first forward merge is still short.
    with pytest.raises(BatchUnderfilledError, match="Enlarge the batch") as info:
        monitor_batches(
            synth["tel_dir"],
            synth["probe_dir"],
            batch_hours=_BATCH_H,
            out_dir=tmp_path,
            min_fit=10_000,
            **_KW,
        )
    assert info.value.results == []
    assert (tmp_path / "pose_batches.csv").read_text().splitlines() == [
        ",".join(CSV_COLUMNS)
    ]


def test_cli_exits_2_on_underfilled_stop(synth, tmp_path):
    argv = [
        "--telescope",
        str(synth["tel_dir"]),
        "--probe",
        str(synth["probe_dir"]),
        "--z-tel",
        *[str(z) for z in Z_TEL],
        "--batch-hours",
        str(_BATCH_H),
        "--min-fit",
        "10000",
        "--no-plots",
        "--out",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


# ── CLI validation ───────────────────────────────────────────────────────────

_BASE = ["--telescope", "t", "--probe", "p", "--z-tel", "0", "400", "800"]


def test_window_s_is_removed():
    with pytest.raises(SystemExit):
        _parse_args(_BASE + ["--window-s", "150"])


@pytest.mark.parametrize("flag", ["--max-pose-jump-mm", "--max-pose-jump-deg"])
def test_pose_jump_rejected_in_batch_mode(flag):
    with pytest.raises(SystemExit):
        _parse_args(_BASE + ["--batch-hours", "1", flag, "10"])


def test_align_interval_needs_batch_mode():
    with pytest.raises(SystemExit):
        _parse_args(_BASE + ["--align-interval-hours", "6"])


def test_batch_hours_must_be_positive():
    with pytest.raises(SystemExit):
        _parse_args(_BASE + ["--batch-hours", "0"])


def test_batch_mode_args_parse():
    args, explicit = _parse_args(
        _BASE + ["--batch-hours", "0.5", "--align-interval-hours", "6"]
    )
    assert args.batch_hours == 0.5 and args.align_interval_hours == 6.0
    assert "batch_hours" in explicit
