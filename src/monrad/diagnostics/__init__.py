"""Diagnostic figures for track filtering and pose reconstruction.

The funnel model (:mod:`.funnel`), the decode tally (:mod:`.tally`), the
χ²(z_p) profile (:mod:`.profile`) and the residuals (:mod:`.residuals`) need
only numpy/scipy; the figure functions (:mod:`.figures`) import
matplotlib lazily (optional extra ``monrad[plot]``).
"""

from .funnel import (
    APPLIED as APPLIED,
    BYPASSED as BYPASSED,
    REJECTED as REJECTED,
    SKIPPED as SKIPPED,
    Funnel as Funnel,
    FunnelStep as FunnelStep,
    decode_steps as decode_steps,
    gate_step as gate_step,
    gated_fit_steps as gated_fit_steps,
    mahalanobis_step as mahalanobis_step,
    recovery_step as recovery_step,
)
from .profile import (
    default_zp_grid as default_zp_grid,
    profile_chi2_zp as profile_chi2_zp,
)
from .residuals import hit_track_residuals as hit_track_residuals
from .tally import DecodeTally as DecodeTally
from .figures import (
    FIG_CANDIDATES as FIG_CANDIDATES,
    FIG_CHI2_THETA as FIG_CHI2_THETA,
    FIG_CHI2_ZP as FIG_CHI2_ZP,
    FIG_FUNNEL as FIG_FUNNEL,
    FIG_MAHALANOBIS as FIG_MAHALANOBIS,
    FIG_PROBE_PLANE as FIG_PROBE_PLANE,
    FIG_RESIDUALS as FIG_RESIDUALS,
    FIG_RIGIDITY as FIG_RIGIDITY,
    FIG_TRACK_CHI2 as FIG_TRACK_CHI2,
    RigidityScores as RigidityScores,
    project_to_probe as project_to_probe,
    require_matplotlib as require_matplotlib,
    write_diagnostics as write_diagnostics,
)
