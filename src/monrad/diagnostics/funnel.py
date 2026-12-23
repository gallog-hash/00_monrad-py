"""
Selection-funnel data model (Fig 1), independent of matplotlib.

A :class:`Funnel` is a start count and an ordered list of :class:`FunnelStep`s,
each removing some coincidences.  The stages are not one uniform chain: the
optional pre-fit gates can be *skipped* (fewer than 3 coincidences reached
them) or *bypassed* (they would have left fewer than 3, so the unfiltered set
was kept), and the Mahalanobis cut can be bypassed too.  A step records that
status so the figure can show it, instead of silently drawing a zero.
"""

from collections import Counter
from dataclasses import dataclass, field

from ..pose import GATE_ORDER, GateOutcome, GatedFit, PoseResult, RecoveryResult

# Human-readable names of the stage-3 decode gates (DecodeReport.reason).
DECODE_LABELS = {
    "ambiguous_cluster": "ambiguous cluster",
    "zero_candidate_plane": "plane with no candidate",
    "no_anchor_plane": "no anchor plane",
    "chi2_track_cut": "track χ² cut",
    "probe_quality": "probe hit quality",
    "gate_other": "other decode gate",
}

# Step statuses.
APPLIED = "applied"
BYPASSED = "bypassed"  # ran, would have removed n_would, kept everything instead
SKIPPED = "skipped"  # did not run: fewer than 3 coincidences reached it
REJECTED = "rejected"  # the whole remaining set was discarded (window dropped)


@dataclass
class FunnelStep:
    label: str
    n_removed: int = 0  # negative for a step that adds (recovered hits)
    status: str = APPLIED
    n_would: int = 0  # for BYPASSED: what the step would have removed
    note: str = ""  # replaces the default status annotation when given


@dataclass
class Funnel:
    n_start: int
    start_label: str = "coincidence clusters"
    steps: list[FunnelStep] = field(default_factory=list)
    title: str = "Selection funnel"
    note: str = ""  # e.g. why a window was dropped / no pose was fitted

    def survivors(self) -> list[int]:
        """Survivor count after each step (same length as ``steps``)."""
        out = []
        n = self.n_start
        for st in self.steps:
            n -= st.n_removed
            out.append(n)
        return out


def decode_steps(gate_counts: Counter) -> list[FunnelStep]:
    """Stage-3 decode gates, in ``GATE_ORDER``, plus a ``gate_other`` catch-all.

    ``gate_counts`` maps ``DecodeReport.reason`` to a count.  Any reason that
    is neither a known gate nor ``"accepted"`` goes to ``gate_other`` (shown
    only when non-zero), so the survivor arithmetic always reconciles.
    """
    steps = [
        FunnelStep(DECODE_LABELS[r], int(gate_counts.get(r, 0))) for r in GATE_ORDER
    ]
    other = sum(
        n for r, n in gate_counts.items() if r not in GATE_ORDER and r != "accepted"
    )
    if other:
        steps.append(FunnelStep(DECODE_LABELS["gate_other"], int(other)))
    return steps


def gate_step(label: str, outcome: GateOutcome) -> FunnelStep | None:
    """One optional pre-fit gate as a funnel step (``None`` when disabled)."""
    if not outcome.enabled:
        return None
    if outcome.skipped:
        return FunnelStep(label, 0, SKIPPED)
    if outcome.bypassed:
        return FunnelStep(label, 0, BYPASSED, n_would=len(outcome.dropped))
    return FunnelStep(label, len(outcome.dropped))


def mahalanobis_step(pose: PoseResult) -> FunnelStep:
    """The fit's Mahalanobis outlier cut as a funnel step."""
    label = "Mahalanobis cut (d > 4)"
    if pose.outlier_cut_bypassed:
        n_would = int((pose.mahalanobis > 4.0).sum()) if pose.mahalanobis.size else 0
        return FunnelStep(label, 0, BYPASSED, n_would=n_would)
    return FunnelStep(label, len(pose.outliers))


def recovery_step(recovery: RecoveryResult) -> FunnelStep:
    """Ambiguous probe hits added back, after "probe hit quality" removed them."""
    label = "ambiguous hits recovered"
    if not recovery.accepted:
        return FunnelStep(label, 0, SKIPPED, note=f"none: {recovery.reason}")
    return FunnelStep(label, -len(recovery.recovered))


def gated_fit_steps(gated: GatedFit) -> list[FunnelStep]:
    """Funnel steps after decoding for a :func:`~monrad.pose.gate_and_fit` result."""
    steps = []
    for label, outcome in (
        ("rigidity gate", gated.rigidity),
        ("off-probe gate", gated.off_probe),
    ):
        st = gate_step(label, outcome)
        if st is not None:
            steps.append(st)
    if gated.recovery is not None:
        steps.append(recovery_step(gated.recovery))
    if gated.pose is not None:
        steps.append(mahalanobis_step(gated.pose))
    return steps
