"""Stage 5 — probe pose fit.

Decodes telescope-probe coincidences and fits the probe pose (t_x, t_y, θ, z_p)
with covariance via the four-step optimizer (DESIGN.md §8).
"""

from .types import (
    AmbiguousCoincidence as AmbiguousCoincidence,
    Coincidence as Coincidence,
    DecodeReport as DecodeReport,
    GATE_ORDER as GATE_ORDER,
    PoseResult as PoseResult,
    TelescopeTrackResult as TelescopeTrackResult,
)
from .optimize import (
    fit_probe_pose as fit_probe_pose,
    filter_rigidity as filter_rigidity,
    rigidity_scores as rigidity_scores,
    split_by_score as split_by_score,
    filter_off_probe as filter_off_probe,
    _linear_solve_fixed_theta as _linear_solve_fixed_theta,
    _sigma_tel_at_z as _sigma_tel_at_z,
    _tel_line_fit as _tel_line_fit,
    _MIN_COINCS as _MIN_COINCS,
)
from .recovery import (
    DEFAULT_RECOVER_DIST_MM as DEFAULT_RECOVER_DIST_MM,
    RecoveryResult as RecoveryResult,
    recover_ambiguous as recover_ambiguous,
)
from .gating import (
    GatedFit as GatedFit,
    GateOutcome as GateOutcome,
    gate_and_fit as gate_and_fit,
)
from .fitter import (
    PoseFitter as PoseFitter,
    _CHI2_TRACK as _CHI2_TRACK,
)
