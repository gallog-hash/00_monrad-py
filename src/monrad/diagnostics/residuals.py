"""
Residuals against the final pose (Fig 7).

Needs only numpy; the figures live in :mod:`.figures`.
"""

import math

import numpy as np

from ..pose import Coincidence, PoseResult


def hit_track_residuals(
    coincs: list[Coincidence], pose: PoseResult
) -> tuple[np.ndarray, np.ndarray]:
    """``(Δx, Δy)`` in mm: probe hit minus track, both at ``pose.z_p``.

    Same definition and sign as ``PoseResult.residuals_x/y``, so on
    ``pose.inliers`` it reproduces them; here it can be evaluated on any set,
    such as the Mahalanobis outliers.
    """
    if not coincs:
        return np.empty(0), np.empty(0)
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    a_x = np.array([co.a_x for co in coincs])
    b_x = np.array([co.b_x for co in coincs])
    a_y = np.array([co.a_y for co in coincs])
    b_y = np.array([co.b_y for co in coincs])
    u = np.array([co.u for co in coincs])
    v = np.array([co.v for co in coincs])
    dx = (pose.t_x + u * c - v * s) - (a_x + b_x * pose.z_p)
    dy = (pose.t_y + u * s + v * c) - (a_y + b_y * pose.z_p)
    return dx, dy
