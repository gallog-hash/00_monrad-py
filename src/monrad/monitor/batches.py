"""Fixed-duration batches for ``monrad-monitor --batch-hours`` (opt-in mode).

One probe pose is fitted per fixed time batch.  The rules
(docs/handoffs/2026-11-27-batched-pose-analysis-spec.md):

* **Grid.**  Batches of ``batch_hours`` start at the first *telescope* event
  and do not overlap.
* **Gaps.**  At least one batch duration with no telescope event is an
  acquisition gap.  A grid cell is split at a gap, cells with no telescope
  data are not batches, and nothing merges across a gap.  The pieces between
  gaps are *segments*.  A cell with telescope data but no probe coincidence
  (probe outage) is a gap too: reported ``no_fit``, never merged.
* **Independence.**  Each batch is gated and fitted on its own data
  (:func:`~monrad.pose.gate_and_fit`, gates bootstrapped from the batch,
  **no bypass**, no pose-jump gate).
* **Under-filled.**  Fewer than ``min_fit`` inliers after the Mahalanobis cut,
  or a bypassed cut, or fewer than 3 gate survivors.  An under-filled batch
  merges into the **next** batch of its segment; one at the end of a segment
  (last batch, or just before a gap) merges into the **previous** one.  A
  merged batch is re-gated and refitted from its raw coincidences.
* **Stop.**  A merged batch that is still under-filled stops the run: completed
  batches are written, then :class:`BatchUnderfilledError` is raised (the CLI
  exits with status 2 and advises a longer batch).
* **No fit.**  An under-filled batch alone in its segment is reported with
  status ``no_fit`` and the run continues.

Alignment: one correction per ``align_interval_hours`` window (default 24 h),
windows anchored at the acquisition start (not midnight), each fitted from
the window's first :data:`~monrad.monitor.io.DAILY_ALIGNMENT_N_FILES` file
pairs.  A failed window borrows the previous window's correction (the first
borrows from the next), with a warning, recorded in ``align_fallback``.  If
every window fails the run stops before any pose fit.  ``--alignment``
replaces this with a user-supplied file or directory.

RAM scales with the batch duration: the open batch, a held-back completed
batch (it may still absorb an under-filled last batch) and any under-filled
batch waiting to merge forward.
"""

import bisect
import csv
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..alignment import AlignmentCorrection, load_alignment
from ..diagnostics import (
    REJECTED,
    DecodeTally,
    Funnel,
    FunnelStep,
    RigidityScores,
    decode_steps,
    gated_fit_steps,
    require_matplotlib,
)
from ..pose import (
    _CHI2_TRACK,
    DEFAULT_RECOVER_DIST_MM,
    AmbiguousCoincidence,
    Coincidence,
    DecodeReport,
    GatedFit,
    PoseFitter,
    gate_and_fit,
)
from ..timing import reconstruct_stream
from .diagnostics import WindowDiagnostics
from .io import (
    DAILY_ALIGNMENT_N_FILES,
    DEFAULT_N_PROBE_CH,
    AlignmentSchedule,
    DetectorFiles,
    _parse_file_ts,
    centre_cov_2x2,
    fit_daily_alignment,
    load_alignment_schedule,
    load_detector,
    static_alignment_label,
    stream_coincidences,
    validate_probe_footprint,
)

logger = logging.getLogger(__name__)

NS_PER_HOUR = 3_600_000_000_000
DEFAULT_ALIGN_INTERVAL_HOURS = 24.0

STATUS_OK = "ok"
STATUS_NO_FIT = "no_fit"

ADVICE = (
    "A merged batch is still under-filled (fewer than min_fit inliers after "
    "the outlier cut). Enlarge the batch time window (--batch-hours) or lower "
    "--min-fit."
)


def _utc(t_ns: int) -> datetime:
    return datetime.fromtimestamp(t_ns / 1e9, tz=timezone.utc)


# ── Results ──────────────────────────────────────────────────────────────────


@dataclass
class BatchResult:
    """One CSV row.  Pose fields are NaN for a ``no_fit`` batch.

    utc_start / utc_end span the batch's telescope events (its true coverage,
    which a gap or the run's ends can make shorter than the grid cell).
    n_merged counts grid cells (pieces) merged into the batch.  n_coinc is the
    decoded coincidences of the batch, before the gates.  sig_t_x / sig_t_y
    are referenced to the probe centre, like the count-based monitor's.
    """

    batch: int
    utc_start: datetime
    utc_end: datetime
    n_merged: int
    status: str
    n_coinc: int
    n_inliers: int
    t_x: float = math.nan
    t_y: float = math.nan
    theta: float = math.nan
    z_p: float = math.nan
    sig_t_x: float = math.nan
    sig_t_y: float = math.nan
    sig_theta: float = math.nan
    sig_z_p: float = math.nan
    align_label: str = ""
    align_fallback: str = ""
    n_recovered: int = 0  # inliers that were ambiguous probe hits


class BatchUnderfilledError(RuntimeError):
    """A merged batch was still under-filled; the run stopped.

    ``results`` holds the batches completed (and already written) before the
    stop.
    """

    def __init__(self, message: str, results: list[BatchResult]) -> None:
        super().__init__(message)
        self.results = results


# ── Grid pieces and batches ──────────────────────────────────────────────────


@dataclass
class Piece:
    """One grid cell's share of one segment: the unit batches are built from."""

    key: tuple[int, int]  # (segment, cell); orders like time
    t_first: int
    t_last: int
    coincs: list[Coincidence] = field(default_factory=list)
    ambiguous: list[AmbiguousCoincidence] = field(default_factory=list)
    tally: DecodeTally = field(default_factory=DecodeTally)  # its DecodeReports


@dataclass
class Batch:
    pieces: list[Piece]
    fit: GatedFit | None = None
    ok: bool = False

    @property
    def coincs(self) -> list[Coincidence]:
        return [co for p in self.pieces for co in p.coincs]

    @property
    def ambiguous(self) -> list[AmbiguousCoincidence]:
        return [amb for p in self.pieces for amb in p.ambiguous]

    @property
    def tally(self) -> DecodeTally:
        total = DecodeTally()
        for p in self.pieces:
            total.update(p.tally)
        return total

    @property
    def t_first(self) -> int:
        return self.pieces[0].t_first

    @property
    def t_last(self) -> int:
        return self.pieces[-1].t_last


class _Stop(Exception):
    def __init__(self, batch: Batch) -> None:
        super().__init__()
        self.batch = batch


class BatchResolver:
    """Merge / gap / stop rules over a time-ordered stream of pieces.

    ``fit(batch)`` must set ``batch.fit`` and ``batch.ok``; ``emit(batch,
    status)`` receives every final batch, in time order.  Holds back the
    latest completed batch until its segment's next batch resolves, because an
    under-filled last batch merges into it.  Raises :class:`_Stop` with the
    offending merged batch, after emitting the held-back batch.

    A piece with no coincidences (probe silent while the telescope runs) is a
    probe gap: it ends the segment like a telescope gap, so nothing merges
    across it, and consecutive empty pieces are reported as one ``no_fit``
    batch without a fit.  Otherwise an outage of two or more cells would merge
    into an empty batch and stop the run.
    """

    def __init__(
        self,
        fit: Callable[[Batch], None],
        emit: Callable[[Batch, str], None],
    ) -> None:
        self._fit = fit
        self._emit = emit
        self._seg: int | None = None
        self._held: Batch | None = None
        self._pending: Batch | None = None  # under-filled, merges forward
        self._empty: Batch | None = None  # run of pieces with no coincidences

    def _flush_held(self) -> None:
        if self._held is not None:
            self._emit(self._held, STATUS_OK)
            self._held = None

    def _flush_empty(self) -> None:
        if self._empty is not None:
            self._emit(self._empty, STATUS_NO_FIT)
            self._empty = None

    def _stop(self, batch: Batch) -> None:
        self._flush_held()
        raise _Stop(batch)

    def push(self, piece: Piece) -> None:
        if self._seg is not None and piece.key[0] != self._seg:
            self._end_segment()
        self._seg = piece.key[0]
        if not piece.coincs:
            self._close_batches()  # nothing merges across a probe gap
            if self._empty is None:
                self._empty = Batch([piece])
            else:
                self._empty.pieces.append(piece)
            return
        self._flush_empty()
        merged = self._pending is not None
        cand = Batch((self._pending.pieces if self._pending else []) + [piece])
        self._pending = None
        self._fit(cand)
        if cand.ok:
            self._flush_held()
            self._held = cand
        elif merged:
            self._stop(cand)
        else:
            self._pending = cand

    def _end_segment(self) -> None:
        self._close_batches()
        self._flush_empty()

    def _close_batches(self) -> None:
        """Resolve the held and pending batches as at the end of a segment."""
        if self._pending is not None:
            pending, self._pending = self._pending, None
            if self._held is not None:
                merged = Batch(self._held.pieces + pending.pieces)
                self._fit(merged)
                if not merged.ok:
                    # The held batch was fitted on its own: write it before
                    # stopping (spec: completed batches are saved).
                    self._stop(merged)
                self._held = merged
            else:
                self._emit(pending, STATUS_NO_FIT)
        self._flush_held()

    def finish(self) -> None:
        if self._seg is not None:
            self._end_segment()
        self._seg = None


class TelescopeGrid:
    """Batch grid and gap tracker fed with every telescope event time.

    Observes the *whole* telescope stream (not only coincident events): the
    grid anchors at its first event, and a gap is a jump of at least one batch
    duration between consecutive events.
    """

    def __init__(self, batch_ns: int) -> None:
        self.batch_ns = batch_ns
        self.t0: int | None = None
        self._last: int | None = None
        self._seg_starts: list[int] = []
        self.pieces: dict[tuple[int, int], Piece] = {}  # insertion = time order

    def observe(self, t_ns: int) -> None:
        if self.t0 is None:
            self.t0 = t_ns
            self._seg_starts.append(t_ns)
        elif self._last is not None and t_ns - self._last >= self.batch_ns:
            self._seg_starts.append(t_ns)
        self._last = t_ns
        key = self.key(t_ns)
        p = self.pieces.get(key)
        if p is None:
            self.pieces[key] = Piece(key, t_ns, t_ns)
        else:
            p.t_last = max(p.t_last, t_ns)
            p.t_first = min(p.t_first, t_ns)

    def key(self, t_ns: int) -> tuple[int, int]:
        assert self.t0 is not None
        seg = max(bisect.bisect_right(self._seg_starts, t_ns) - 1, 0)
        return seg, (t_ns - self.t0) // self.batch_ns

    def piece_for(self, t_ns: int) -> Piece:
        """The piece holding ``t_ns`` (created if, unusually, not yet observed)."""
        key = self.key(t_ns)
        p = self.pieces.get(key)
        if p is None:
            p = self.pieces[key] = Piece(key, t_ns, t_ns)
        return p

    def pop_before(self, key: tuple[int, int]) -> list[Piece]:
        """Remove and return every piece strictly before ``key``, in order."""
        out = []
        for k in list(self.pieces):
            if k < key:
                out.append(self.pieces.pop(k))
        return out

    def pop_all(self) -> list[Piece]:
        out = list(self.pieces.values())
        self.pieces.clear()
        return out


class PieceRouter:
    """Route coincidences and decode reports to grid pieces, closing old ones.

    The *open* piece is the latest one a coincidence went to; opening a later
    piece pushes every earlier one to ``push``.  A time that falls in an
    already-closed piece (a straggler a few ns behind, from cluster order vs
    telescope time at a cell boundary) goes to the open piece rather than
    re-creating the closed one -- for coincidences and decode reports alike,
    so a batch's funnel tally matches its coincidences.
    """

    def __init__(self, grid: TelescopeGrid, push: Callable[[Piece], None]) -> None:
        self.grid = grid
        self._push = push
        self.current: Piece | None = None

    def owner(self, t_ns: int) -> Piece:
        """The piece ``t_ns`` belongs to; never re-creates a closed piece."""
        cur = self.current
        if cur is not None and self.grid.key(t_ns) < cur.key:
            return cur
        return self.grid.piece_for(t_ns)

    def add(self, co: Coincidence) -> None:
        piece = self.owner(co.t_ns)
        if piece is not self.current:
            for done in self.grid.pop_before(piece.key):
                self._push(done)
            self.current = piece
        piece.coincs.append(co)

    def add_ambiguous(self, amb: AmbiguousCoincidence) -> None:
        """File an ambiguous event with its piece, without opening one."""
        self.owner(amb.track.t_ns).ambiguous.append(amb)

    def close(self) -> None:
        for done in self.grid.pop_all():
            self._push(done)
        self.current = None


# ── Per-window alignment ─────────────────────────────────────────────────────


@dataclass
class WindowAlignment:
    label: str
    start_ns: int
    correction: AlignmentCorrection | None  # None = failed
    n_events: int
    fallback_from: str = ""  # label borrowed from, when failed


def _first_event_ns(det: DetectorFiles) -> int:
    """UTC ns of the detector's first stage-1 event.

    Streams the files lazily and stops at the first event, so a leading file
    with no usable event (empty, truncated, no PPS chain) is skipped.  Raises
    ``RuntimeError`` (which the CLI reports cleanly) if there is none at all.
    """
    for ev, _ref in reconstruct_stream(det.gps_paths, det.pos_paths, det.utc0, det.f0):
        return ev.t_ns
    raise RuntimeError("telescope stream is empty: no event to anchor the batch grid")


def fit_window_alignments(
    tel: DetectorFiles,
    z_tel: np.ndarray,
    *,
    interval_hours: float,
    t0_ns: int,
    tot_thresh: int = 1,
    tot_weights: bool = False,
    n_files: int = DAILY_ALIGNMENT_N_FILES,
    fit_fn: Callable | None = None,
) -> list[WindowAlignment]:
    """Fit one alignment per ``interval_hours`` window from its first files.

    Windows are anchored at the acquisition start: the first file's name time
    for assigning files, the first telescope event ``t0_ns`` (UTC) for the
    window start times.  File names are DAQ-clock (often local) but only their
    offsets from the first file are used, so the DAQ-to-UTC offset cancels.

    A window fails when fewer than 3 usable events reach the fit (the
    accumulator then silently returns an identity correction) or the fit
    raises.  Failed windows borrow the previous window's correction; leading
    failures borrow from the first good window.  Raises ``RuntimeError`` if
    every window fails.  Windows over a mechanical limit are logged.
    """
    from .align import _threshold_breaches  # align imports io; avoid a cycle

    fit_fn = fit_daily_alignment if fit_fn is None else fit_fn
    pairs = sorted(zip(tel.gps_paths, tel.pos_paths), key=lambda p: p[0].name)
    if not pairs:
        raise RuntimeError("no telescope files to fit an alignment from")
    interval = timedelta(hours=interval_hours)
    interval_ns = int(round(interval_hours * NS_PER_HOUR))
    origin = _parse_file_ts(pairs[0][0].name)
    grouped: dict[int, list[tuple[Path, Path]]] = {}
    for gps, pos in pairs:
        k = (_parse_file_ts(gps.name) - origin) // interval
        grouped.setdefault(k, []).append((gps, pos))

    windows: list[WindowAlignment] = []
    for k in sorted(grouped):
        files = grouped[k][:n_files]
        label = (origin + k * interval).strftime("%Y%m%d_%H%M%S")
        corr: AlignmentCorrection | None = None
        n_events = 0
        try:
            corr, n_events, _q = fit_fn(
                [g for g, _ in files],
                [p for _, p in files],
                tel.utc0,
                tel.f0,
                z_tel,
                tot_thresh=tot_thresh,
                tot_weights=tot_weights,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            logger.warning("Alignment window %s: fit failed (%s).", label, exc)
            corr = None
        if corr is not None and n_events < 3:
            logger.warning(
                "Alignment window %s: only %d usable telescope event(s) in its "
                "first %d file(s); the fit is not usable.",
                label,
                n_events,
                len(files),
            )
            corr = None
        if corr is not None:
            for msg in _threshold_breaches(corr):
                logger.warning(
                    "Alignment window %s exceeds a mechanical limit: %s", label, msg
                )
        windows.append(WindowAlignment(label, t0_ns + k * interval_ns, corr, n_events))

    good = [w for w in windows if w.correction is not None]
    if not good:
        raise RuntimeError(
            f"every alignment window failed ({len(windows)} window(s)); no pose "
            "fit attempted. Check the telescope data, or pass --alignment."
        )
    prev: WindowAlignment | None = None
    for w in windows:
        if w.correction is not None:
            prev = w
            continue
        donor = prev if prev is not None else good[0]
        w.correction = donor.correction
        w.fallback_from = donor.label
        logger.warning(
            "Alignment window %s failed; using the %s window's correction (%s).",
            w.label,
            "previous" if prev is not None else "next",
            donor.label,
        )
    return windows


def _schedule(windows: list[WindowAlignment]) -> AlignmentSchedule:
    return AlignmentSchedule(
        starts_ns=np.array([w.start_ns for w in windows], dtype=np.int64),
        corrections=[w.correction for w in windows],  # type: ignore[misc]
        labels=[w.label for w in windows],
    )


# ── Driver ───────────────────────────────────────────────────────────────────


def _distinct(values) -> list[str]:
    out: list[str] = []
    for v in values:
        if v and v not in out:
            out.append(v)
    return out


def _batch_funnel(batch: Batch, status: str, min_fit: int) -> Funnel:
    reasons = batch.tally.reasons
    funnel = Funnel(
        n_start=sum(reasons.values()),
        steps=decode_steps(reasons),
        title=(
            f"Selection funnel — batch {_utc(batch.t_first):%Y-%m-%d %H:%M:%S} – "
            f"{_utc(batch.t_last):%Y-%m-%d %H:%M:%S} UTC"
            + (f" ({len(batch.pieces)} merged)" if len(batch.pieces) > 1 else "")
        ),
        note={STATUS_OK: "fitted", STATUS_NO_FIT: "no fit: under-filled"}.get(
            status, status
        ),
    )
    if batch.fit is not None:
        funnel.steps += gated_fit_steps(batch.fit)
    if status != STATUS_OK:
        left = funnel.survivors()[-1] if funnel.steps else funnel.n_start
        funnel.steps.append(
            FunnelStep(
                f"under-filled (< {min_fit} inliers)",
                left,
                REJECTED,
                note="batch not fitted",
            )
        )
    return funnel


def monitor_batches(
    tel_dir: Path,
    prb_dir: Path,
    *,
    batch_hours: float,
    z_tel: np.ndarray,
    n_probe_ch: int = DEFAULT_N_PROBE_CH,
    out_dir: Path | None = None,
    min_fit: int = PoseFitter.MIN_FIT,
    min_anchor_planes: int = 1,
    max_rigidity_resid_mm: float | None = None,
    max_off_probe_mm: float | None = None,
    tot_thresh: int = 1,
    tot_weights: bool = False,
    fibers_per_ribbon: int = 10,
    alignment_path: Path | None = None,
    align_interval_hours: float = DEFAULT_ALIGN_INTERVAL_HOURS,
    make_plots: bool = True,
    chi2_track: float | None = None,
    max_cluster_width: int | None = None,
    diagnostics: bool = False,
    recover_dist_mm: float | None = None,
) -> list[BatchResult]:
    """Fit one probe pose per fixed ``batch_hours`` batch (see module docstring).

    Writes ``pose_batches.csv`` and (``make_plots``) ``pose_batches.png`` to
    ``out_dir`` when given -- also when the run stops on an under-filled
    merged batch, in which case :class:`BatchUnderfilledError` is raised after
    writing.  ``diagnostics`` writes per-batch figures under
    ``<out_dir>/diagnostics/<UTC start>/`` (funnel only for ``no_fit``).
    ``recover_dist_mm`` recovers ambiguous probe hits within that distance
    (:func:`~monrad.pose.recover_ambiguous`); whether a batch is under-filled
    is still decided on its resolved hits alone.
    """
    if not batch_hours > 0:
        raise ValueError(f"batch_hours must be > 0, got {batch_hours}")
    if not align_interval_hours > 0:
        raise ValueError(
            f"align_interval_hours must be > 0, got {align_interval_hours}"
        )
    if diagnostics:
        if out_dir is None:
            raise ValueError("diagnostics=True needs out_dir")
        require_matplotlib()
    z_tel = np.asarray(z_tel, dtype=float)
    validate_probe_footprint(n_probe_ch, fibers_per_ribbon)
    probe_size_mm = n_probe_ch * 10.0
    batch_ns = int(round(batch_hours * NS_PER_HOUR))

    tel = load_detector(Path(tel_dir))
    prb = load_detector(Path(prb_dir))

    # ── Alignment ────────────────────────────────────────────────────────
    schedule: AlignmentSchedule | None = None
    fallback_of: dict[str, str] = {}
    static_label = ""
    if alignment_path is not None and Path(alignment_path).is_dir():
        schedule = load_alignment_schedule(Path(alignment_path), expect_z_tel=z_tel)
        alignment = schedule.corrections[0]
    elif alignment_path is not None:
        alignment = load_alignment(Path(alignment_path), expect_z_tel=z_tel)
        static_label = static_alignment_label(Path(alignment_path))
    else:
        windows = fit_window_alignments(
            tel,
            z_tel,
            interval_hours=align_interval_hours,
            t0_ns=_first_event_ns(tel),
            tot_thresh=tot_thresh,
            tot_weights=tot_weights,
        )
        for w in windows:
            logger.info(
                "Alignment window %s: %d event(s)%s",
                w.label,
                w.n_events,
                f", borrowed from {w.fallback_from}" if w.fallback_from else "",
            )
        fallback_of = {w.label: w.fallback_from for w in windows if w.fallback_from}
        schedule = _schedule(windows)
        alignment = schedule.corrections[0]
    # z_corr only seeds fit_probe_pose (the θ scan replaces it); the
    # per-coincidence correction is switched in stream_coincidences.
    z_corr = alignment.corrected_z_tel(z_tel)

    # ── Streaming state ──────────────────────────────────────────────────
    grid = TelescopeGrid(batch_ns)
    diag = (
        WindowDiagnostics(
            Path(out_dir),
            probe_size_mm,
            chi2_cut=_CHI2_TRACK if chi2_track is None else chi2_track,
        )
        if diagnostics and out_dir is not None
        else None
    )
    results: list[BatchResult] = []
    last_piece: list[Piece | None] = [None]  # owner of time-less decode reports
    router: PieceRouter | None = None  # set once the resolver exists

    def on_cluster(t_ns: int | None) -> None:
        if t_ns is not None and router is not None:
            last_piece[0] = router.owner(t_ns)

    def on_decode(report: DecodeReport) -> None:
        if last_piece[0] is not None:
            last_piece[0].tally.add(report)

    def fit(batch: Batch) -> None:
        g = gate_and_fit(
            batch.coincs,
            z_corr,
            alignment,
            probe_size_mm=probe_size_mm,
            max_rigidity_resid_mm=max_rigidity_resid_mm,
            max_off_probe_mm=max_off_probe_mm,
            allow_bypass=False,
            ambiguous=None if recover_dist_mm is None else batch.ambiguous,
            recover_dist_mm=recover_dist_mm or DEFAULT_RECOVER_DIST_MM,
            min_seed_inliers=min_fit,
        )
        batch.fit = g
        seed = g.seed_pose  # resolved hits only: min_fit ignores recovered ones
        batch.ok = (
            seed is not None
            and not seed.outlier_cut_bypassed
            and seed.n_inliers >= min_fit
        )

    def emit(batch: Batch, status: str) -> None:
        coincs = batch.coincs
        labels = _distinct(co.alignment_label for co in coincs)
        r = BatchResult(
            batch=len(results),
            utc_start=_utc(batch.t_first),
            utc_end=_utc(batch.t_last),
            n_merged=len(batch.pieces),
            status=status,
            n_coinc=len(coincs),
            n_inliers=0,
            align_label=",".join(labels),
            align_fallback=",".join(
                _distinct(fallback_of.get(lb, "") for lb in labels)
            ),
        )
        pose = (
            batch.fit.pose if (batch.fit is not None and status == STATUS_OK) else None
        )
        if pose is not None:
            cov_c = centre_cov_2x2(pose.cov, pose.theta, n_probe_ch)
            r.n_inliers = pose.n_inliers
            r.n_recovered = sum(co.recovered for co in pose.inliers)
            assert batch.fit is not None
            if batch.fit.recovery is not None:
                logger.info(
                    "Batch %s – %s: %s",
                    r.utc_start.isoformat(),
                    r.utc_end.isoformat(),
                    batch.fit.recovery.describe(),
                )
            r.t_x, r.t_y, r.theta, r.z_p = pose.t_x, pose.t_y, pose.theta, pose.z_p
            r.sig_t_x = math.sqrt(abs(cov_c[0, 0]))
            r.sig_t_y = math.sqrt(abs(cov_c[1, 1]))
            r.sig_theta = math.sqrt(abs(pose.cov[2, 2]))
            r.sig_z_p = math.sqrt(abs(pose.cov[3, 3]))
        elif not coincs:
            logger.warning(
                "Batch %s – %s: no fit (no probe coincidence in %d grid cell(s) "
                "while the telescope was recording; treated as a gap).",
                r.utc_start.isoformat(),
                r.utc_end.isoformat(),
                r.n_merged,
            )
        else:
            logger.warning(
                "Batch %s – %s: no fit (under-filled, %d coincidence(s), no "
                "neighbour in its segment to merge with).",
                r.utc_start.isoformat(),
                r.utc_end.isoformat(),
                r.n_coinc,
            )
        results.append(r)
        if diag is not None:
            _write_batch_diagnostics(diag, batch, status, min_fit)

    resolver = BatchResolver(fit, emit)
    router = PieceRouter(grid, resolver.push)

    stream = stream_coincidences(
        tel,
        prb,
        z_tel=z_tel,
        alignment=alignment,
        schedule=schedule,
        alignment_label=static_label,
        tot_thresh=tot_thresh,
        tot_weights=tot_weights,
        min_anchor_planes=min_anchor_planes,
        fibers_per_ribbon=fibers_per_ribbon,
        chi2_track=chi2_track,
        max_cluster_width=max_cluster_width,
        on_decode=on_decode,
        on_tel_event=grid.observe,
        on_cluster=on_cluster,
        on_ambiguous=None if recover_dist_mm is None else router.add_ambiguous,
    )
    try:
        try:
            for co in stream:
                router.add(co)
            router.close()
            resolver.finish()
        except _Stop as stop:
            if diag is not None:
                _write_batch_diagnostics(diag, stop.batch, "stopped", min_fit)
            b = stop.batch
            msg = (
                f"Stopped at merged batch {_utc(b.t_first).isoformat()} – "
                f"{_utc(b.t_last).isoformat()} ({len(b.pieces)} piece(s), "
                f"{len(b.coincs)} coincidence(s)): {ADVICE}"
            )
            raise BatchUnderfilledError(msg, results) from None
    finally:
        if out_dir is not None:
            _write_outputs(
                results,
                Path(out_dir),
                make_plots,
                with_recovered=recover_dist_mm is not None,
            )
            if diag is not None:
                print(
                    f"Wrote diagnostics for {diag.n_written} batch(es) to {diag.root}"
                )

    return results


def _write_batch_diagnostics(
    diag: WindowDiagnostics, batch: Batch, status: str, min_fit: int
) -> None:
    g = batch.fit
    diag.write(
        _utc(batch.t_first),
        _batch_funnel(batch, status, min_fit),
        g.pose if (g is not None and status == STATUS_OK) else None,
        rigidity_rejects=None if g is None else g.rigidity.dropped,
        off_probe_rejects=None if g is None else g.off_probe.dropped,
        tally=batch.tally,
        rigidity=None if g is None else RigidityScores.from_gated(g),
    )


# ── Output ───────────────────────────────────────────────────────────────────

CSV_COLUMNS = [
    "batch",
    "utc_start",
    "utc_end",
    "n_merged",
    "status",
    "n_coinc",
    "n_inliers",
    "t_x",
    "t_y",
    "theta",
    "z_p",
    "sig_t_x",
    "sig_t_y",
    "sig_theta",
    "sig_z_p",
    "align_label",
    "align_fallback",
]


def _fmt(v) -> str:
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    return str(v)


def write_batches_csv(
    results: list[BatchResult], path: Path, *, with_recovered: bool = False
) -> None:
    columns = CSV_COLUMNS + (["n_recovered"] if with_recovered else [])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in results:
            w.writerow([_fmt(getattr(r, c)) for c in columns])


def _write_outputs(
    results: list[BatchResult],
    out_dir: Path,
    make_plots: bool,
    *,
    with_recovered: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_batches_csv(
        results, out_dir / "pose_batches.csv", with_recovered=with_recovered
    )
    if make_plots and any(r.status == STATUS_OK for r in results):
        plot_batches(results, out_dir / "pose_batches.png")
    print(f"Wrote {len(results)} batch(es) to {out_dir}")


def plot_batches(results: list[BatchResult], path: Path) -> None:
    """Pose against time: one point per fitted batch at its midpoint.

    The horizontal bar spans the batch's coverage, the vertical one ±1σ.
    Points are never joined, so gaps and ``no_fit`` batches (marked along the
    bottom of each panel) are not bridged.  The time axis carries the date.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    ok = [r for r in results if r.status == STATUS_OK]
    bad = [r for r in results if r.status != STATUS_OK]
    mid = [r.utc_start + (r.utc_end - r.utc_start) / 2 for r in ok]
    half = [(r.utc_end - r.utc_start) / 2 for r in ok]
    panels = [
        ("t_x  [mm]", [r.t_x for r in ok], [r.sig_t_x for r in ok]),
        ("t_y  [mm]", [r.t_y for r in ok], [r.sig_t_y for r in ok]),
        ("z_p  [mm]", [r.z_p for r in ok], [r.sig_z_p for r in ok]),
        (
            "θ  [deg]",
            [math.degrees(r.theta) for r in ok],
            [math.degrees(r.sig_theta) for r in ok],
        ),
    ]
    fig, axs = plt.subplots(len(panels), 1, figsize=(10, 9), sharex=True)
    for i, (ax, (lbl, vs, ss)) in enumerate(zip(axs, panels)):
        if i % 2:  # banded panels, like the rows of a table
            ax.set_facecolor("#f2f2f2")
        # Horizontal bar: the batch's coverage, no caps.  Vertical bar: ±1σ,
        # capped.  Two calls, since capsize applies to both bars of one call.
        ax.errorbar(
            mid,
            vs,
            xerr=half,
            fmt="none",
            ecolor="#257de0",
            elinewidth=1,
            capsize=0,
        )
        ax.errorbar(
            mid,
            vs,
            yerr=ss,
            fmt="o",
            ms=4,
            color="#257de0",
            ecolor="#257de0",
            elinewidth=1,
            capsize=4,
            capthick=1,
        )
        for r in bad:
            ax.axvspan(r.utc_start, r.utc_end, color="#f47230", alpha=0.25, lw=0)
        ax.set_ylabel(lbl)
        ax.grid(True, color="#d9d9d9", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    loc = mdates.AutoDateLocator()
    axs[-1].xaxis.set_major_locator(loc)
    axs[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axs[-1].set_xlabel("UTC")
    title = "Probe pose per fixed-duration batch (centre-referenced ±1σ)"
    if bad:
        title += f" — {len(bad)} no-fit batch(es) shaded"
    axs[0].set_title(title, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
