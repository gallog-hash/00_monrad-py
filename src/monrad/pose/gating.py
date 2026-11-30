"""
Stage 5 (part) — pre-fit geometric gates followed by the pose fit, as one call.

:func:`gate_and_fit` is the gating + fit block that used to live inline in
``scripts/run_pipeline.py``'s ``main()``.  It runs, on one set of decoded
coincidences:

1. the optional rigidity gate (:func:`~monrad.pose.filter_rigidity`), with
   ``z_ref`` bootstrapped from an ungated fit on the set itself;
2. the optional off-probe footprint gate
   (:func:`~monrad.pose.filter_off_probe`), with its reference pose
   bootstrapped from a fit on the (rigidity-gated) set;
3. :func:`~monrad.pose.fit_probe_pose` (which applies the Mahalanobis
   outlier cut internally).

Both gates bootstrap from the data they gate -- there is no previous pose to
anchor them to.  That makes this the right entry point for any fit of a
self-contained set: the whole run (``run_pipeline.py``) or one independent
batch (``monrad-monitor --batch-hours``).  The count-based monitor modes keep
their own previous-pose-anchored gates (``monitor/timeseries.py``).

It returns everything the callers need for reporting and diagnostics: the
kept set, each gate's dropped set, skip / bypass flags, and the bootstrap
references.  Nothing is printed here.
"""

from dataclasses import dataclass, field

import numpy as np

from ..alignment import AlignmentCorrection
from .optimize import (
    _MIN_COINCS,
    filter_off_probe,
    fit_probe_pose,
    rigidity_scores,
    split_by_score,
)
from .types import Coincidence, PoseResult


@dataclass
class GateOutcome:
    """What one optional pre-fit gate did to a coincidence set.

    enabled   the gate's threshold was given (``None`` disables the gate).
    skipped   enabled, but fewer than 3 coincidences reached it, so it did
              not run (no bootstrap fit is possible).
    bypassed  it ran, but fewer than 3 would have survived, and the caller
              allowed a bypass: the unfiltered set was passed on instead.
              ``dropped`` then lists what the gate *would* have dropped.
    dropped   coincidences the gate rejected (empty if disabled / skipped).
    n_in      coincidences that reached the gate.
    threshold the gate's threshold (``None`` when disabled).
    scores    rigidity gate only: the per-coincidence score the threshold was
              applied to, in the order the coincidences reached the gate
              (``None`` unless the gate ran).
    """

    enabled: bool = False
    skipped: bool = False
    bypassed: bool = False
    dropped: list[Coincidence] = field(default_factory=list)
    n_in: int = 0
    threshold: float | None = None
    scores: np.ndarray | None = None

    @property
    def n_dropped_effective(self) -> int:
        """Coincidences actually removed from the set (0 when bypassed)."""
        return 0 if self.bypassed else len(self.dropped)

    @property
    def effective_dropped(self) -> list[Coincidence]:
        """Coincidences actually removed from the set (empty when bypassed)."""
        return [] if self.bypassed else self.dropped


@dataclass
class GatedFit:
    """Result of :func:`gate_and_fit`.

    accepted       the input set (decoded coincidences, before the gates).
    kept           the set passed to the fit (after the gates).
    pose           the fit, or ``None`` when ``len(kept) < min_fit``.
    rigidity       outcome of the rigidity gate.
    z_ref          the rigidity gate's bootstrap ``z_p`` (``None`` unless it ran).
    off_probe      outcome of the off-probe footprint gate.
    ref_pose       the off-probe gate's bootstrap pose (``None`` unless it ran).
    """

    accepted: list[Coincidence]
    kept: list[Coincidence]
    pose: PoseResult | None
    rigidity: GateOutcome
    off_probe: GateOutcome
    z_ref: float | None = None
    ref_pose: PoseResult | None = None


def gate_and_fit(
    coincs: list[Coincidence],
    z_corr: np.ndarray,
    alignment: AlignmentCorrection,
    *,
    probe_size_mm: float,
    max_rigidity_resid_mm: float | None = None,
    max_off_probe_mm: float | None = None,
    min_fit: int = _MIN_COINCS,
    allow_bypass: bool = True,
) -> GatedFit:
    """Run the optional pre-fit gates on *coincs*, then fit the probe pose.

    Parameters
    ----------
    coincs:
        Decoded coincidences (the ``accepted`` output of stage 3).
    z_corr:
        Alignment-corrected telescope plane z (``alignment.corrected_z_tel``).
    alignment:
        Passed through to :func:`~monrad.pose.fit_probe_pose`.
    probe_size_mm:
        Probe side length, for the off-probe footprint ``[0, L]^2``.
    max_rigidity_resid_mm, max_off_probe_mm:
        Gate thresholds; ``None`` disables that gate.
    min_fit:
        Minimum size of the kept set for the fit to run; below it ``pose`` is
        ``None``.  Never effectively below 3 (the optimizer's own floor).
    allow_bypass:
        When a gate would leave fewer than 3 survivors: ``True`` keeps the
        unfiltered set and flags the gate as bypassed (``run_pipeline.py``'s
        behaviour); ``False`` applies the gate anyway, so the kept set is too
        small to fit and ``pose`` is ``None`` (batch mode: such a batch is
        under-filled).
    """
    working = list(coincs)
    min_fit = max(min_fit, _MIN_COINCS)

    # ── Rigidity gate, z_ref bootstrapped from an unfiltered fit ──────────
    rigidity = GateOutcome(
        enabled=max_rigidity_resid_mm is not None, threshold=max_rigidity_resid_mm
    )
    z_ref: float | None = None
    if max_rigidity_resid_mm is not None:
        rigidity.n_in = len(working)
        if len(working) < _MIN_COINCS:
            rigidity.skipped = True
        else:
            z_ref = fit_probe_pose(working, z_corr, alignment).z_p
            # filter_rigidity, with the scores kept for the diagnostics.
            rigidity.scores = rigidity_scores(working, z_ref)
            kept, dropped = split_by_score(
                working, rigidity.scores, max_rigidity_resid_mm
            )
            rigidity.dropped = dropped
            if len(kept) >= _MIN_COINCS or not allow_bypass:
                working = kept
            else:
                rigidity.bypassed = True

    # ── Off-probe gate, reference pose bootstrapped from the gated set ────
    off_probe = GateOutcome(
        enabled=max_off_probe_mm is not None, threshold=max_off_probe_mm
    )
    ref_pose: PoseResult | None = None
    if max_off_probe_mm is not None:
        off_probe.n_in = len(working)
        if len(working) < _MIN_COINCS:
            off_probe.skipped = True
        else:
            ref_pose = fit_probe_pose(working, z_corr, alignment)
            kept, dropped = filter_off_probe(
                working, ref_pose, probe_size_mm, max_off_probe_mm
            )
            off_probe.dropped = dropped
            if len(kept) >= _MIN_COINCS or not allow_bypass:
                working = kept
            else:
                off_probe.bypassed = True

    pose = (
        fit_probe_pose(working, z_corr, alignment) if len(working) >= min_fit else None
    )
    return GatedFit(
        accepted=list(coincs),
        kept=working,
        pose=pose,
        rigidity=rigidity,
        off_probe=off_probe,
        z_ref=z_ref,
        ref_pose=ref_pose,
    )
