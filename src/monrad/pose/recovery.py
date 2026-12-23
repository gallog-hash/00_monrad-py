"""
Stage 5 (part) — recovery of ambiguous probe hits (opt-in, two-pass fit).

A probe hit whose bit pattern allows several positions is normally dropped
(``probe_quality``).  :func:`recover_ambiguous` uses it after all (DESIGN.md
§8.9): the pose fitted from the resolved hits predicts where each ambiguous
event's track crosses the probe, the nearest candidate within ``max_dist_mm``
is taken as the hit, and the pose is refitted on both sets until the choices
stop changing.

The seed pose must earn this: the fraction of ambiguous events with a matching
candidate has to exceed clearly the fraction found when tracks are paired with
*other* events' candidates.  Otherwise nothing is recovered and the seed pose
is returned unchanged.
"""

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from ..alignment import AlignmentCorrection
from .optimize import _MIN_COINCS, _sigma_tel_at_z, fit_probe_pose
from .types import AmbiguousCoincidence, Coincidence, PoseResult

logger = logging.getLogger(__name__)

DEFAULT_RECOVER_DIST_MM = 20.0
_MAX_ITER = 10
_CHANCE_NSIGMA = 3.0  # matches must exceed the chance expectation by this much
_MIN_DIST_NSIGMA = 3.0  # warn when the distance is tighter than this
# Distinct candidates on one axis are at least 2 strips (20 mm) apart: closer
# ones merge into a cluster.  Beyond half of that, a 1 sigma track error is
# enough to make a wrong candidate the nearest one.
_MAX_SIGMA_MM = 10.0
_MAX_SHIFTS = 50  # event pairings averaged for the chance rate


@dataclass
class RecoveryResult:
    """Outcome of :func:`recover_ambiguous`.

    pose         final pose: refitted when ``accepted``, else ``seed_pose``.
    seed_pose    the fit on the resolved hits only.
    accepted     recovered hits were used.
    reason       why not, when ``accepted`` is False.
    recovered    the recovered coincidences fed to the final fit.
    n_ambiguous  ambiguous events offered.
    match_rate   fraction of them with a candidate within the distance.
    chance_rate  the same fraction with candidates swapped between events.
    n_iter       refits made.
    converged    the choices stopped changing within the iteration cap.
    """

    pose: PoseResult
    seed_pose: PoseResult
    accepted: bool = False
    reason: str = ""
    recovered: list[Coincidence] = field(default_factory=list)
    n_ambiguous: int = 0
    match_rate: float = math.nan
    chance_rate: float = math.nan
    n_iter: int = 0
    converged: bool = False

    def describe(self) -> str:
        """One line for logs and summaries."""
        rates = (
            ""
            if math.isnan(self.match_rate)
            else f" (match rate {self.match_rate:.0%}, chance {self.chance_rate:.0%})"
        )
        if not self.accepted:
            return (
                f"no ambiguous hit recovered out of {self.n_ambiguous}: "
                f"{self.reason}{rates}"
            )
        return (
            f"recovered {len(self.recovered)}/{self.n_ambiguous} ambiguous "
            f"hit(s){rates}"
        )


class _Pool:
    """Ambiguous events as padded arrays (NaN = no candidate).

    A plane's candidates are the product of its per-axis candidates, so the
    nearest one is the nearest on each axis separately.
    """

    def __init__(
        self, events: list[AmbiguousCoincidence], probe_size_mm: float
    ) -> None:
        self.events = events
        self.a = np.array(
            [(e.track.a_x, e.track.b_x, e.track.a_y, e.track.b_y) for e in events]
        )
        self.u, self.su = self._pad([e.cands_u for e in events], probe_size_mm)
        self.v, self.sv = self._pad([e.cands_v for e in events], probe_size_mm)

    @staticmethod
    def _pad(axes, size: float) -> tuple[np.ndarray, np.ndarray]:
        kept = [[c for c in cands if 0.0 <= c[0] <= size] for cands in axes]
        width = max((len(k) for k in kept), default=0) or 1
        pos = np.full((len(kept), width), np.nan)
        sig = np.full((len(kept), width), np.nan)
        for i, cands in enumerate(kept):
            for j, (x, s) in enumerate(cands):
                pos[i, j], sig[i, j] = x, s
        return pos, sig

    def predict(self, pose: PoseResult) -> tuple[np.ndarray, np.ndarray]:
        """Track crossing points in the probe frame."""
        dx = self.a[:, 0] + self.a[:, 1] * pose.z_p - pose.t_x
        dy = self.a[:, 2] + self.a[:, 3] * pose.z_p - pose.t_y
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        return c * dx + s * dy, -s * dx + c * dy

    @staticmethod
    def _nearest(cands: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.abs(cands - x[:, None])
        d[np.isnan(d)] = np.inf
        j = np.argmin(d, axis=1)
        return j, d[np.arange(len(j)), j]

    def match(
        self, pose: PoseResult, max_dist: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest candidate per axis, and whether it is within ``max_dist``."""
        pu, pv = self.predict(pose)
        ju, du = self._nearest(self.u, pu)
        jv, dv = self._nearest(self.v, pv)
        return ju, jv, np.hypot(du, dv) <= max_dist

    def chance_rate(self, pose: PoseResult, max_dist: float) -> float:
        """Match rate of tracks paired with other events' candidates."""
        n = len(self.events)
        if n < 2:
            return math.nan
        pu, pv = self.predict(pose)
        shifts = np.unique(np.linspace(1, n - 1, min(n - 1, _MAX_SHIFTS)).astype(int))
        rates = []
        for k in shifts:
            _, du = self._nearest(np.roll(self.u, k, axis=0), pu)
            _, dv = self._nearest(np.roll(self.v, k, axis=0), pv)
            rates.append(np.mean(np.hypot(du, dv) <= max_dist))
        return float(np.mean(rates))

    def select(self, ju, jv, ok) -> list[Coincidence]:
        return [
            self.events[i].track._replace(
                u=float(self.u[i, ju[i]]),
                v=float(self.v[i, jv[i]]),
                sigma_prb_x=float(self.su[i, ju[i]]),
                sigma_prb_y=float(self.sv[i, jv[i]]),
                recovered=True,
            )
            for i in np.flatnonzero(ok)
        ]


def _median_sigma(coincs: list[Coincidence], z_p: float) -> float:
    """Median expected track-to-hit distance per axis (mm)."""
    var = [
        _sigma_tel_at_z(cov, z_p) + s * s
        for co in coincs
        for cov, s in (
            (co.cov_ab_x, co.sigma_prb_x),
            (co.cov_ab_y, co.sigma_prb_y),
        )
    ]
    return math.sqrt(max(float(np.median(var)), 0.0))


def recover_ambiguous(
    resolved: list[Coincidence],
    ambiguous: list[AmbiguousCoincidence],
    seed_pose: PoseResult,
    tel_z: np.ndarray,
    alignment: AlignmentCorrection,
    *,
    probe_size_mm: float,
    max_dist_mm: float = DEFAULT_RECOVER_DIST_MM,
    min_seed_inliers: int = _MIN_COINCS,
) -> RecoveryResult:
    """Two-pass pose fit: add ambiguous probe hits to a resolved-hit fit.

    Parameters
    ----------
    resolved:
        The coincidences ``seed_pose`` was fitted on (after any pre-fit gate).
    ambiguous:
        Events with an accepted track and several probe candidates.
    seed_pose:
        ``fit_probe_pose(resolved, ...)``.
    probe_size_mm:
        Candidates outside the footprint ``[0, L]^2`` are never chosen.
    max_dist_mm:
        Largest distance, in the probe plane, between a track's crossing point
        and the candidate taken as its hit.
    min_seed_inliers:
        Recover nothing if the seed kept fewer inliers than this.

    The pre-fit gates need no second pass over recovered hits: a match is
    within ``max_dist_mm`` of its track and inside the footprint already.
    """
    out = RecoveryResult(seed_pose, seed_pose, n_ambiguous=len(ambiguous))
    if len(ambiguous) < 2:
        out.reason = "fewer than 2 ambiguous events"
        return out
    if seed_pose.outlier_cut_bypassed or seed_pose.n_inliers < min_seed_inliers:
        out.reason = f"seed fit has only {seed_pose.n_inliers} inlier(s)"
        return out

    pool = _Pool(ambiguous, probe_size_mm)
    n = len(ambiguous)

    def above_chance(pose: PoseResult, ok: np.ndarray) -> bool:
        out.match_rate = float(np.mean(ok))
        out.chance_rate = p = pool.chance_rate(pose, max_dist_mm)
        return int(ok.sum()) > n * p + _CHANCE_NSIGMA * math.sqrt(n * p * (1 - p))

    pose = seed_pose
    ju, jv, ok = pool.match(pose, max_dist_mm)
    if not above_chance(pose, ok):
        out.reason = "matches not above the chance rate"
        return out

    recovered: list[Coincidence] = []
    while out.n_iter < _MAX_ITER:
        recovered = pool.select(ju, jv, ok)
        # Time order, so the parity halves of the fit stay interleaved.
        both = sorted(resolved + recovered, key=lambda co: co.t_ns)
        pose = fit_probe_pose(both, tel_z, alignment)
        out.n_iter += 1
        ju2, jv2, ok2 = pool.match(pose, max_dist_mm)
        same = np.array_equal(ok, ok2) and np.array_equal(
            np.stack([ju, jv])[:, ok], np.stack([ju2, jv2])[:, ok]
        )
        ju, jv, ok = ju2, jv2, ok2
        if same:
            out.converged = True
            break
    if pose.outlier_cut_bypassed or not above_chance(pose, ok):
        out.reason = "refit lost its matches"
        return out
    if not out.converged:
        logger.warning(
            "Ambiguous-hit recovery: choices still changing after %d refits.", _MAX_ITER
        )
    sigma = _median_sigma(recovered, pose.z_p)
    if max_dist_mm < _MIN_DIST_NSIGMA * sigma:
        logger.warning(
            "Ambiguous-hit recovery: the %g mm matching distance is below %g sigma "
            "(sigma = %.1f mm per axis at z_p = %.0f mm). The pose errors are "
            "underestimated; use a larger distance.",
            max_dist_mm,
            _MIN_DIST_NSIGMA,
            sigma,
            pose.z_p,
        )
    if sigma >= _MAX_SIGMA_MM:
        logger.warning(
            "Ambiguous-hit recovery: the track error at the probe (sigma = %.1f mm "
            "per axis at z_p = %.0f mm) is not small against the 20 mm spacing of "
            "candidates. Many choices may be wrong at any matching distance, and "
            "the pose errors are underestimated (about 1.5x at sigma = 23 mm).",
            sigma,
            pose.z_p,
        )
    out.pose = pose
    out.recovered = recovered
    out.accepted = True
    return out
