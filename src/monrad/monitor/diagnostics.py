"""Per-window diagnostic figures for ``monrad-monitor --diagnostics``.

:class:`WindowDiagnostics` tallies the stage-3 :class:`~monrad.pose.DecodeReport`
of every cluster and writes one folder of figures per window, named by the
window's UTC start (``<out>/diagnostics/20220329T093800Z/``).

Ownership of decode reports: a report is counted into a *pending*
:class:`~monrad.diagnostics.DecodeTally` the moment its cluster is decoded,
and the tally is handed to whichever window closes next
(:meth:`WindowDiagnostics.take_tally`).  Every decoded cluster
is therefore counted exactly once, including the rejected clusters that fall
between two windows' coincidences: they belong to the window that closes
after them.  Clusters decoded after the last window closed belong to the
trailing (dropped) window, if any.

Figures are drawn while the window's :class:`~monrad.pose.PoseResult` still
exists and are never retained, so the scalar-only RAM bound of
:class:`~monrad.monitor.timeseries.WindowResult` holds.
"""

from datetime import datetime
from pathlib import Path

from ..diagnostics import (
    REJECTED,
    SKIPPED,
    DecodeTally,
    Funnel,
    FunnelStep,
    RigidityScores,
    write_diagnostics,
)
from ..pose import Coincidence, DecodeReport, PoseResult


def window_dir_name(utc_start: datetime) -> str:
    """Folder name for a window: its UTC start as ``YYYYMMDDTHHMMSSZ``."""
    return utc_start.strftime("%Y%m%dT%H%M%SZ")


class WindowDiagnostics:
    """Decode-report tally plus the per-window figure writer."""

    def __init__(
        self,
        out_dir: Path,
        probe_size_mm: float,
        *,
        chi2_cut: float | None = None,
    ) -> None:
        self.root = Path(out_dir) / "diagnostics"
        self.probe_size_mm = probe_size_mm
        self.chi2_cut = chi2_cut  # Fig 3's cut line
        self.pending = DecodeTally()
        self._used: set[str] = set()
        self.n_written = 0

    def on_decode(self, report: DecodeReport) -> None:
        self.pending.add(report)

    def take_tally(self) -> DecodeTally:
        """Return the pending tally and start a new one."""
        tally, self.pending = self.pending, DecodeTally()
        return tally

    def _dir_for(self, utc_start: datetime) -> Path:
        name = window_dir_name(utc_start)
        if name in self._used:  # two windows starting within the same second
            k = 2
            while f"{name}_{k}" in self._used:
                k += 1
            name = f"{name}_{k}"
        self._used.add(name)
        return self.root / name

    def write(
        self,
        utc_start: datetime,
        funnel: Funnel,
        pose: PoseResult | None,
        *,
        rigidity_rejects: list[Coincidence] | None = None,
        off_probe_rejects: list[Coincidence] | None = None,
        tally: DecodeTally | None = None,
        rigidity: RigidityScores | None = None,
    ) -> Path:
        """Write one window's figures (only the pose-free ones when ``pose`` is None)."""
        d = self._dir_for(utc_start)
        write_diagnostics(
            d,
            funnel,
            pose,
            probe_size_mm=self.probe_size_mm,
            rigidity_rejects=rigidity_rejects,
            off_probe_rejects=off_probe_rejects,
            tally=tally,
            chi2_cut=self.chi2_cut,
            rigidity=rigidity,
        )
        self.n_written += 1
        return d


def append_rejection(funnel: Funnel, label: str, note: str) -> None:
    """End *funnel* with a step discarding every remaining coincidence."""
    left = funnel.survivors()[-1] if funnel.steps else funnel.n_start
    funnel.steps.append(FunnelStep(label, left, REJECTED, note=note))


def skipped_step(label: str, note: str) -> FunnelStep:
    return FunnelStep(label, 0, SKIPPED, note=note)
