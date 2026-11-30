"""
χ² profile over the probe height z_p (Fig 9), independent of matplotlib.

At each z_p on a grid, ``(t_x, t_y, θ)`` are refitted with z_p held fixed and
the minimum χ² is recorded.  Two weightings are offered:

``"fit"``
    The pose fit's own z-dependent weights, ``σ² = σ_prb² + σ_tel²(z_p)``
    (:func:`~monrad.pose.optimize._weighted_residuals`).  On the fit's final
    inliers this profile is the fit's own objective, so its minimum sits at
    the fitted z_p by construction.
``"probe"``
    Probe-only weights ``σ² = σ_prb²``, as in the θ scan.  Independent of the
    telescope extrapolation variance, which itself grows with |z_p|; its
    minimum need not coincide with the fitted z_p.
"""

import math

import numpy as np
from scipy.optimize import least_squares

from ..pose import Coincidence, PoseResult

WEIGHTINGS = ("fit", "probe")


def _arrays(coincs: list[Coincidence]) -> dict[str, np.ndarray]:
    return {
        "a_x": np.array([c.a_x for c in coincs]),
        "b_x": np.array([c.b_x for c in coincs]),
        "a_y": np.array([c.a_y for c in coincs]),
        "b_y": np.array([c.b_y for c in coincs]),
        "u": np.array([c.u for c in coincs]),
        "v": np.array([c.v for c in coincs]),
        "sx2": np.array([c.sigma_prb_x**2 for c in coincs]),
        "sy2": np.array([c.sigma_prb_y**2 for c in coincs]),
        "cx": np.array([c.cov_ab_x for c in coincs]),  # (n, 3): var_a, cov_ab, var_b
        "cy": np.array([c.cov_ab_y for c in coincs]),
    }


def _residuals(
    p3: np.ndarray, z_p: float, A: dict[str, np.ndarray], weights: str
) -> np.ndarray:
    tx, ty, th = p3
    c, s = math.cos(th), math.sin(th)
    rx = (tx + A["u"] * c - A["v"] * s) - (A["a_x"] + A["b_x"] * z_p)
    ry = (ty + A["u"] * s + A["v"] * c) - (A["a_y"] + A["b_y"] * z_p)
    var_x = A["sx2"]
    var_y = A["sy2"]
    if weights == "fit":
        cx, cy = A["cx"], A["cy"]
        var_x = var_x + cx[:, 0] + 2.0 * z_p * cx[:, 1] + z_p * z_p * cx[:, 2]
        var_y = var_y + cy[:, 0] + 2.0 * z_p * cy[:, 1] + z_p * z_p * cy[:, 2]
    rx = rx / np.sqrt(np.maximum(var_x, 1e-12))
    ry = ry / np.sqrt(np.maximum(var_y, 1e-12))
    return np.concatenate([rx, ry])


def default_zp_grid(pose: PoseResult, n: int = 81) -> np.ndarray:
    """Grid centred on the fitted z_p (an odd ``n`` puts it exactly on a node).

    Half-width is 5σ(z_p), floored at 20 mm so a very tight fit still shows
    the curve's shape, and set to 200 mm if σ(z_p) is not finite.
    """
    sig = math.sqrt(abs(pose.cov[3, 3])) if np.isfinite(pose.cov[3, 3]) else math.nan
    half = 200.0 if not math.isfinite(sig) else max(5.0 * sig, 20.0)
    return pose.z_p + np.linspace(-half, half, n)


def profile_chi2_zp(
    coincs: list[Coincidence],
    pose: PoseResult,
    z_grid: np.ndarray,
    weights: str = "fit",
) -> np.ndarray:
    """Minimum χ² over ``(t_x, t_y, θ)`` at each ``z_grid`` value.

    Fits are warm-started from the fitted pose at the grid point closest to
    ``pose.z_p`` and then march outward, each point seeded by its neighbour,
    so the profile follows one continuous valley.  Returns an array shaped
    like ``z_grid``.
    """
    if weights not in WEIGHTINGS:
        raise ValueError(f"weights must be one of {WEIGHTINGS}, got {weights!r}")
    if len(coincs) < 3:
        raise ValueError(f"need >= 3 coincidences, got {len(coincs)}")
    A = _arrays(coincs)
    z_grid = np.asarray(z_grid, dtype=float)
    chi2 = np.full(z_grid.shape, np.nan)
    i0 = int(np.argmin(np.abs(z_grid - pose.z_p)))
    start = np.array([pose.t_x, pose.t_y, pose.theta])

    def _solve(i: int, x0: np.ndarray) -> np.ndarray:
        opt = least_squares(_residuals, x0, args=(float(z_grid[i]), A, weights))
        chi2[i] = float(np.dot(opt.fun, opt.fun))
        return opt.x

    x_c = _solve(i0, start)
    x = x_c
    for i in range(i0 + 1, len(z_grid)):
        x = _solve(i, x)
    x = x_c
    for i in range(i0 - 1, -1, -1):
        x = _solve(i, x)
    return chi2
