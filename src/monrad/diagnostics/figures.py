"""
Diagnostic figures for track filtering and pose reconstruction.

Figure set (docs/handoffs/2026-11-27-diagnostic-plots-spec.md):

===============================  ==========================================
``fig1_funnel.png``              tracks surviving each selection step
``fig2_candidates.png``          position candidates per telescope plane
``fig3_track_chi2.png``          telescope track χ², with the cut
``fig4_mahalanobis.png``         distance from the fit, with the d > 4 cut
``fig5_rigidity.png``            rigidity score, with the gate threshold
``fig6_probe_plane.png``         tracks projected onto the probe plane
``fig7_residuals.png``           Δx, Δy before and after the outlier cut
``fig8_chi2_theta.png``          χ² against rotation angle (coarse scan)
``fig9_chi2_zp.png``             χ² profile against probe height
===============================  ==========================================

Matplotlib is an optional dependency (``monrad[plot]``); it is imported
lazily, and :func:`require_matplotlib` lets a CLI fail up front with a clear
message.  Every function takes coincidences and a pose, so both
``scripts/run_pipeline.py`` and ``monrad-monitor`` call the same code.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..pose import Coincidence, GatedFit, PoseResult
from ..pose.optimize import _MAHAL_CUT
from .funnel import BYPASSED, REJECTED, SKIPPED, Funnel
from .profile import default_zp_grid, profile_chi2_zp
from .residuals import hit_track_residuals
from .tally import CAND_TOP, DecodeTally

FIG_FUNNEL = "fig1_funnel.png"
FIG_CANDIDATES = "fig2_candidates.png"
FIG_TRACK_CHI2 = "fig3_track_chi2.png"
FIG_MAHALANOBIS = "fig4_mahalanobis.png"
FIG_RIGIDITY = "fig5_rigidity.png"
FIG_PROBE_PLANE = "fig6_probe_plane.png"
FIG_RESIDUALS = "fig7_residuals.png"
FIG_CHI2_THETA = "fig8_chi2_theta.png"
FIG_CHI2_ZP = "fig9_chi2_zp.png"

# Categorical slots 1-4 of the dataviz reference palette (validated in this
# fixed order; never cycled), text and grid inks.
_C1, _C2, _C3, _C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
_INK = "#191919"
_INK2 = "#666666"
_GRID = "#d9d9d9"
_DPI = 120
# Fig 6 view: the probe outline plus this fraction of its side on every edge.
_PLANE_MARGIN = 0.5


def require_matplotlib() -> None:
    """Raise ``RuntimeError`` with an install hint if matplotlib is missing."""
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "--diagnostics needs matplotlib; install it with "
            "'pip install monrad[plot]' (or 'uv sync', which installs the dev group)."
        ) from exc


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(ax) -> None:
    ax.grid(True, color=_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_INK2)
    ax.tick_params(colors=_INK2)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    _plt().close(fig)


# ── Fig 1: selection funnel ───────────────────────────────────────────────


def plot_funnel(funnel: Funnel, path: Path) -> None:
    """Horizontal bars of the survivors after each step, removals annotated.

    Bypassed and skipped steps are drawn hatched with their status spelled
    out, so a zero removal is never mistaken for a step that ran and found
    nothing to cut.
    """
    plt = _plt()
    labels = [funnel.start_label] + [st.label for st in funnel.steps]
    counts = [funnel.n_start] + funnel.survivors()
    n = len(labels)
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * n + 1.6))
    y = np.arange(n)[::-1]
    xmax = max(max(counts), 1)
    for i, (yy, cnt) in enumerate(zip(y, counts)):
        st = funnel.steps[i - 1] if i > 0 else None
        special = st is not None and st.status in (BYPASSED, SKIPPED, REJECTED)
        ax.barh(
            yy,
            cnt,
            height=0.7,
            color="white" if special else _C1,
            edgecolor=_C1,
            hatch="//" if special else None,
            lw=1.0,
        )
        if st is None:
            note = f"{cnt}"
        elif st.note:
            note = f"{cnt}   {st.note}"
        elif st.status == BYPASSED:
            note = f"{cnt}   bypassed (would remove {st.n_would}, < 3 left)"
        elif st.status == SKIPPED:
            note = f"{cnt}   skipped (< 3 reached it)"
        elif st.status == REJECTED:
            note = f"{cnt}   window rejected (−{st.n_removed})"
        elif st.n_removed < 0:
            note = f"{cnt}   (+{-st.n_removed})"
        else:
            note = f"{cnt}   (−{st.n_removed})"
        ax.text(
            cnt + 0.01 * xmax, yy, note, va="center", ha="left", color=_INK, fontsize=8
        )
    ax.set_yticks(y, labels, color=_INK)
    ax.set_xlim(0, xmax * 1.6)
    ax.set_xlabel("coincidences surviving", color=_INK)
    _style(ax)
    ax.grid(False, axis="y")
    title = funnel.title
    if funnel.note:
        title += f"\n{funnel.note}"
    ax.set_title(title, color=_INK, fontsize=10, loc="left")
    _save(fig, path)


# ── Fig 4: Mahalanobis distance ───────────────────────────────────────────


def _cut_hist(ax, values: np.ndarray, cut: float, top: float, unit: str = "") -> None:
    """Kept (≤ cut) and rejected (> cut) histograms on [0, top], log y.

    Values above *top* are clipped into the last bin and counted in the
    rejected label.
    """
    n_over = int((values > top).sum())
    bins = np.linspace(0.0, top, 49)
    kept = values <= cut
    ax.hist(
        np.minimum(values[kept], top),
        bins=bins,
        color=_C1,
        label=f"kept (≤ {cut:g}{unit}): {int(kept.sum())}",
    )
    ax.hist(
        np.minimum(values[~kept], top),
        bins=bins,
        color=_C2,
        label=f"rejected (> {cut:g}{unit}): {int((~kept).sum())}"
        + (f", {n_over} beyond {top:g}{unit} in last bin" if n_over else ""),
    )
    ax.axvline(cut, color=_INK, ls="--", lw=1.2)
    ax.set_yscale("log")


def plot_mahalanobis(pose: PoseResult, path: Path) -> None:
    """Histogram of the distances the outlier cut was applied to."""
    plt = _plt()
    d = pose.mahalanobis
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _cut_hist(ax, d, _MAHAL_CUT, max(3.0 * _MAHAL_CUT, 1.0))
    ax.set_xlabel("Mahalanobis distance d against the first LM solution", color=_INK)
    ax.set_ylabel("coincidences", color=_INK)
    title = f"Outlier cut — {d.size} coincidences fed to the fit"
    if pose.outlier_cut_bypassed:
        title += "\nCUT BYPASSED: fewer than 3 would pass, all kept as inliers"
    ax.set_title(title, color=_INK, fontsize=10, loc="left")
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    _save(fig, path)


# ── Fig 6: tracks on the probe plane ──────────────────────────────────────


def project_to_probe(coincs: list[Coincidence], pose: PoseResult) -> np.ndarray:
    """Track impact points at ``pose.z_p`` in the probe (u, v) frame, ``(n, 2)``.

    The inverse of the pose's rigid transform, as in
    :func:`~monrad.pose.filter_off_probe`.
    """
    if not coincs:
        return np.empty((0, 2))
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    a_x = np.array([co.a_x for co in coincs])
    b_x = np.array([co.b_x for co in coincs])
    a_y = np.array([co.a_y for co in coincs])
    b_y = np.array([co.b_y for co in coincs])
    dx = a_x + b_x * pose.z_p - pose.t_x
    dy = a_y + b_y * pose.z_p - pose.t_y
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy])


def plot_probe_plane(
    pose: PoseResult,
    path: Path,
    *,
    probe_size_mm: float,
    rigidity_rejects: list[Coincidence] | None = None,
    off_probe_rejects: list[Coincidence] | None = None,
) -> None:
    """Kept and rejected tracks projected onto the fitted probe plane.

    Every set is projected with the *final* pose.  Measured probe hits (u, v)
    of the inliers are drawn underneath as small grey dots, with the probe
    outline ``[0, probe_size_mm]^2`` (from ``--n-probe-ch``).

    The view is fixed to the outline plus a margin (:data:`_PLANE_MARGIN`
    times its side), so a few far-off rejects cannot shrink the probe to a
    dot; each legend entry counts the tracks of its set that fall outside the
    view.
    """
    plt = _plt()
    L = probe_size_mm
    m = _PLANE_MARGIN * L
    lo, hi = -m, L + m

    def _outside(p: np.ndarray) -> int:
        return int(((p < lo) | (p > hi)).any(axis=1).sum())

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    hits = np.array([[co.u, co.v] for co in pose.inliers]).reshape(-1, 2)
    ax.scatter(
        hits[:, 0], hits[:, 1], s=6, c=_INK2, alpha=0.35, lw=0, label="probe hits"
    )
    sets = [
        (pose.inliers, _C1, "o", "inlier tracks"),
        (pose.outliers, _C2, "x", "Mahalanobis outliers"),
        (rigidity_rejects or [], _C3, "s", "rigidity-gate rejects"),
        (off_probe_rejects or [], _C4, "^", "off-probe-gate rejects"),
    ]
    n_out_total = 0
    for coincs, color, marker, name in sets:
        if not coincs:
            continue
        p = project_to_probe(coincs, pose)
        n_out = _outside(p)
        n_out_total += n_out
        label = f"{name} ({len(coincs)}"
        label += f"; {n_out} off view)" if n_out else ")"
        ax.scatter(
            p[:, 0],
            p[:, 1],
            s=14,
            c=color,
            marker=marker,
            lw=1.0 if marker == "x" else 0,
            alpha=0.8,
            label=label,
        )
    ax.plot([0, L, L, 0, 0], [0, 0, L, L, 0], color=_INK, lw=1.2, label="probe outline")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("u  [mm]  (probe frame)", color=_INK)
    ax.set_ylabel("v  [mm]  (probe frame)", color=_INK)
    title = (
        f"Tracks at z_p = {pose.z_p:.1f} mm in the probe frame\n"
        f"outline from n_probe_ch ({L:g} mm side)"
    )
    if n_out_total:
        title += f"; {n_out_total} track(s) outside the view"
    ax.set_title(title, color=_INK, fontsize=10, loc="left")
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, path)


# ── Fig 8: χ² against θ ───────────────────────────────────────────────────


def plot_chi2_theta(pose: PoseResult, path: Path) -> None:
    """The fit's stored coarse χ²(θ) scan, fitted θ marked."""
    plt = _plt()
    curve = pose.chi2_curve
    n_fed = pose.mahalanobis.size or (pose.n_inliers + len(pose.outliers))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogy(np.degrees(curve[:, 0]), curve[:, 1], "-", color=_C1, lw=2)
    th = math.degrees(pose.theta)
    th_w = (th + 180.0) % 360.0 - 180.0
    ax.axvline(th_w, color=_INK, ls="--", lw=1.2, label=f"fitted θ = {th_w:.2f}°")
    ax.set_xlabel("θ  [deg]", color=_INK)
    ax.set_ylabel("min χ² over (t_x, t_y, z_p)", color=_INK)
    ax.set_title(
        "χ²(θ): coarse 1° scan, probe-only weights,\n"
        f"all {n_fed} coincidences fed to the fit (before the outlier cut)",
        color=_INK,
        fontsize=10,
        loc="left",
    )
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    _save(fig, path)


# ── Fig 9: χ² against z_p ─────────────────────────────────────────────────


def plot_chi2_zp(
    pose: PoseResult, path: Path, z_grid: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Profile χ²(z_p) on the final inliers, one panel per weighting.

    Top: the fit's own weights, whose minimum is the fitted z_p by
    construction.  Bottom: probe-only weights, whose minimum need not be.
    Each panel has its own Δχ² axis (their scales differ by orders of
    magnitude on real data) and marks its own grid minimum; both show the
    fitted z_p and its ±1σ band.  Returns ``{"z": grid, "fit": chi2,
    "probe": chi2}`` (raw χ², for testing).
    """
    plt = _plt()
    z = default_zp_grid(pose) if z_grid is None else np.asarray(z_grid, dtype=float)
    out = {"z": z}
    for w in ("fit", "probe"):
        out[w] = profile_chi2_zp(pose.inliers, pose, z, weights=w)
    sig = math.sqrt(abs(pose.cov[3, 3]))
    fig, axs = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)
    panels = [
        (axs[0], "fit", "-", _C1, "fit weights σ_prb² + σ_tel²(z_p)"),
        (axs[1], "probe", "--", _C2, "probe-only weights σ_prb²"),
    ]
    for ax, key, ls, color, name in panels:
        chi2 = out[key]
        d = chi2 - np.nanmin(chi2)
        z_min = float(z[int(np.nanargmin(chi2))])
        if math.isfinite(sig):
            ax.axvspan(pose.z_p - sig, pose.z_p + sig, color=_GRID, alpha=0.6, lw=0)
        ax.plot(z, d, ls, color=color, lw=2, label=f"{name}; minimum {z_min:.1f} mm")
        ax.axvline(
            pose.z_p,
            color=_INK,
            ls=":",
            lw=1.2,
            label=f"fitted z_p = {pose.z_p:.1f} ± {sig:.1f} mm (band ±1σ)",
        )
        ax.set_ylabel("Δχ²", color=_INK)
        _style(ax)
        ax.legend(fontsize=8, frameon=False, loc="upper center")
    axs[-1].set_xlabel("z_p  [mm]", color=_INK)
    axs[0].set_title(
        f"χ² profile over probe height (min over t_x, t_y, θ) — "
        f"{pose.n_inliers} final inliers",
        color=_INK,
        fontsize=10,
        loc="left",
    )
    _save(fig, path)
    return out


# ── Fig 2: position candidates per telescope plane ────────────────────────


def plot_candidates(tally: DecodeTally, path: Path) -> None:
    """Clusters by number of position candidates, one bar series per plane."""
    plt = _plt()
    cats = list(range(CAND_TOP + 1))
    labels = [str(c) for c in cats[:-1]] + [f"{CAND_TOP}+"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    w = 0.26
    for k, color in enumerate((_C1, _C2, _C3)):
        h = [tally.cand[k].get(c, 0) for c in cats]
        ax.bar(
            np.arange(len(cats)) + (k - 1) * (w + 0.02),
            h,
            width=w,
            color=color,
            label=f"telescope plane {k + 1}",
        )
    ax.set_xticks(np.arange(len(cats)), labels)
    ax.set_yscale("log")
    ax.set_xlabel("position candidates on the plane", color=_INK)
    ax.set_ylabel("coincidence clusters", color=_INK)
    n_amb = tally.reasons.get("ambiguous_cluster", 0)
    title = (
        "Position candidates per telescope plane (in --z-tel order) — "
        f"{tally.n_with_candidates} clusters counted"
    )
    if n_amb:
        title += (
            f"\n{n_amb} ambiguous cluster{'s were' if n_amb != 1 else ' was'} "
            "rejected before counting"
        )
    ax.set_title(title, color=_INK, fontsize=10, loc="left")
    _style(ax)
    ax.grid(False, axis="x")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _save(fig, path)


# ── Fig 3: telescope track χ² ─────────────────────────────────────────────


# Fig 3 bins: fixed log edges, _CHI2_BINS_PER_DECADE per decade, anchored so
# that the cut is an edge, over _CHI2_DECADES decades either side of it.  The
# edges depend only on the cut, so every run and every batch is binned alike.
_CHI2_BINS_PER_DECADE = 10
_CHI2_DECADES = 4
_CHI2_DOF = 2  # 3-plane straight-line fit: 3 points, 2 parameters, per axis


def chi2_bin_edges(chi2_cut: float | None) -> np.ndarray:
    """Fig 3's fixed log-spaced bin edges, the cut on an edge."""
    ref = 4.0 if chi2_cut is None else float(chi2_cut)
    k = np.arange(
        -_CHI2_DECADES * _CHI2_BINS_PER_DECADE,
        _CHI2_DECADES * _CHI2_BINS_PER_DECADE + 1,
    )
    return ref * 10.0 ** (k / _CHI2_BINS_PER_DECADE)


def plot_track_chi2(tally: DecodeTally, path: Path, chi2_cut: float | None) -> None:
    """Best line-fit χ² per cluster, log x, the ``chi2_track`` cut marked.

    The bins are fixed (:func:`chi2_bin_edges`), so the figure of every
    window or batch can be compared directly.  The dashed curve is a χ²
    distribution with 2 degrees of freedom, scaled to the passed count: what
    the passed clusters would look like if every σ were right and every hit
    came from the same straight track.
    """
    plt = _plt()
    edges = chi2_bin_edges(chi2_cut)
    lo, hi = float(edges[0]), float(edges[-1])
    ok = np.asarray(tally.chi2_pass, dtype=float)
    bad = np.asarray(tally.chi2_fail, dtype=float)
    n_under = int((ok < lo).sum() + (bad < lo).sum())
    n_over = int((ok > hi).sum() + (bad > hi).sum())
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(np.clip(ok, lo, hi), bins=edges, color=_C1, label=f"passed: {ok.size}")
    ax.hist(
        np.clip(bad, lo, hi),
        bins=edges,
        color=_C2,
        label=f"rejected (best of a noisy search): {bad.size}",
    )
    if chi2_cut is not None and ok.size:
        # Expected counts per bin for a χ²(2 dof) population (CDF 1 − e^(−x/2)),
        # normalised so that its part below the cut holds the passed count.
        cdf = 1.0 - np.exp(-edges / 2.0)
        scale = ok.size / (1.0 - math.exp(-chi2_cut / 2.0))
        expected = scale * np.diff(cdf)
        ax.stairs(
            expected,
            edges,
            color=_INK,
            ls="--",
            lw=1.2,
            label=f"χ² with {_CHI2_DOF} dof, scaled to the passed count\n"
            f"({100 * (1 - math.exp(-chi2_cut / 2)):.0f}% of it below the cut)",
        )
    if chi2_cut is not None:
        ax.axvline(chi2_cut, color=_INK, lw=1.2, label=f"cut χ² = {chi2_cut:g}")
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("track line-fit χ² (best candidate triple)", color=_INK)
    ax.set_ylabel("coincidence clusters", color=_INK)
    title = f"Telescope track χ² — {ok.size + bad.size} clusters reached the χ² search"
    if n_under or n_over:
        parts = []
        if n_under:
            parts.append(f"{n_under} below {lo:.2g} in the first bin")
        if n_over:
            parts.append(f"{n_over} above {hi:.2g} in the last bin")
        title += "\n" + "; ".join(parts)
    ax.set_title(title, color=_INK, fontsize=10, loc="left")
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    _save(fig, path)


# ── Fig 5: rigidity score ─────────────────────────────────────────────────


@dataclass
class RigidityScores:
    """What Fig 5 needs from one run of the rigidity gate."""

    scores: np.ndarray
    threshold: float
    z_ref: float | None = None
    bypassed: bool = False

    @classmethod
    def from_gated(cls, gated: GatedFit) -> "RigidityScores | None":
        """From a :func:`~monrad.pose.gate_and_fit` result (None if it did not run)."""
        g = gated.rigidity
        if g.scores is None or g.threshold is None:
            return None
        return cls(g.scores, g.threshold, gated.z_ref, g.bypassed)


def plot_rigidity(rig: RigidityScores, path: Path) -> None:
    """Histogram of the rigidity scores, the gate threshold marked."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _cut_hist(ax, rig.scores, rig.threshold, 3.0 * rig.threshold, " mm")
    ax.set_xlabel(
        "rigidity score: median over pairs of |D_track − D_probe|  [mm]", color=_INK
    )
    ax.set_ylabel("coincidences", color=_INK)
    title = f"Rigidity gate — {rig.scores.size} coincidences reached it"
    if rig.z_ref is not None:
        title += f", tracks at z_ref = {rig.z_ref:.1f} mm"
    if rig.bypassed:
        title += "\nGATE BYPASSED: fewer than 3 would pass, all kept"
    ax.set_title(title, color=_INK, fontsize=10, loc="left")
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    _save(fig, path)


# ── Fig 7: residuals before and after the outlier cut ─────────────────────


def plot_residuals(pose: PoseResult, path: Path) -> None:
    """Δx and Δy against the final pose, inliers stacked under the outliers.

    The whole stack is the set before the Mahalanobis cut, the blue part the
    set after it.  The view is three times the largest inlier residual;
    outliers beyond it go into the edge bins.
    """
    plt = _plt()
    in_x, in_y = hit_track_residuals(pose.inliers, pose)
    out_x, out_y = hit_track_residuals(pose.outliers, pose)
    big = max(float(np.abs(np.concatenate([in_x, in_y])).max(initial=0.0)), 1.0)
    lim = 3.0 * big
    bins = np.linspace(-lim, lim, 61)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, name, ri, ro in ((axs[0], "Δx", in_x, out_x), (axs[1], "Δy", in_y, out_y)):
        n_edge = int((np.abs(ro) > lim).sum())
        rms = float(np.sqrt(np.mean(ri**2))) if ri.size else float("nan")
        ax.hist(
            [np.clip(ri, -lim, lim), np.clip(ro, -lim, lim)],
            bins=bins,
            stacked=True,
            color=[_C1, _C2],
            label=[
                f"inliers, after the cut: {ri.size} (rms {rms:.1f} mm)",
                f"outliers, removed: {ro.size}"
                + (f" ({n_edge} beyond ±{lim:.0f} mm in edge bins)" if n_edge else ""),
            ],
        )
        ax.set_yscale("log")
        ax.set_xlabel(f"{name} = hit − track at z_p  [mm]", color=_INK)
        _style(ax)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    axs[0].set_ylabel("coincidences", color=_INK)
    axs[0].set_title(
        "Residuals against the final pose — whole stack: before the outlier cut; "
        "blue: after it",
        color=_INK,
        fontsize=10,
        loc="left",
    )
    _save(fig, path)


# ── All figures ───────────────────────────────────────────────────────────


def write_diagnostics(
    out_dir: Path,
    funnel: Funnel,
    pose: PoseResult | None,
    *,
    probe_size_mm: float,
    rigidity_rejects: list[Coincidence] | None = None,
    off_probe_rejects: list[Coincidence] | None = None,
    tally: DecodeTally | None = None,
    chi2_cut: float | None = None,
    rigidity: RigidityScores | None = None,
) -> list[Path]:
    """Write the figures into *out_dir*; return the paths written.

    Figures that need no pose are drawn whenever their data is given: the
    funnel always, Figs 2 and 3 from *tally*, Fig 5 from *rigidity* (the
    gate ran).  The others need *pose*.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / FIG_FUNNEL]
    plot_funnel(funnel, written[0])

    if tally is not None and tally.n_clusters:
        plot_candidates(tally, out_dir / FIG_CANDIDATES)
        plot_track_chi2(tally, out_dir / FIG_TRACK_CHI2, chi2_cut)
        written += [out_dir / FIG_CANDIDATES, out_dir / FIG_TRACK_CHI2]
    if rigidity is not None and rigidity.scores.size:
        plot_rigidity(rigidity, out_dir / FIG_RIGIDITY)
        written.append(out_dir / FIG_RIGIDITY)
    if pose is None:
        return written
    plot_mahalanobis(pose, out_dir / FIG_MAHALANOBIS)
    plot_probe_plane(
        pose,
        out_dir / FIG_PROBE_PLANE,
        probe_size_mm=probe_size_mm,
        rigidity_rejects=rigidity_rejects,
        off_probe_rejects=off_probe_rejects,
    )
    plot_residuals(pose, out_dir / FIG_RESIDUALS)
    plot_chi2_theta(pose, out_dir / FIG_CHI2_THETA)
    plot_chi2_zp(pose, out_dir / FIG_CHI2_ZP)
    written += [
        out_dir / f
        for f in (
            FIG_MAHALANOBIS,
            FIG_PROBE_PLANE,
            FIG_RESIDUALS,
            FIG_CHI2_THETA,
            FIG_CHI2_ZP,
        )
    ]
    return written
