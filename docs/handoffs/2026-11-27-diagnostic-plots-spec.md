# Handoff — diagnostic plots for track filtering and pose reconstruction

**Date:** 2026-11-27, **revised 2026-11-28**
**Branch:** `main` at `a906234`
**Status:** all figures implemented on `feat/diagnostic-plots`: the first
set (1, 4, 6, 8, 9) and, on 2026-11-30, the later set (2, 3, 5, 7).
Figs 10 and 11 were implemented, then dropped by the user the same day:
Fig 11 as redundant with Fig 7's Δx, Δy; Fig 10 as of doubtful use (its
nested prefix fits are correlated, its σ trend follows from the full fit's
σ, and `pose_batches.png` already shows the batch-to-batch scatter).
**Sibling task:** `docs/handoffs/2026-11-27-batched-pose-analysis-spec.md`
(fixed-duration batches in `monrad-monitor`). **This task is implemented
first.**

## Revision 2026-11-28

- Diagnostic plots go into **both** `scripts/run_pipeline.py` and
  `monrad-monitor`.
- Batching moved from `run_pipeline.py` to `monrad-monitor`, so per-window
  figures are now needed there.
- Hourly batching will replace `monrad-monitor --window-s`.

## Goal

Illustrate how the method filters tracks and reconstructs the probe pose.

A direct comparison with Figure 3 of Bodini et al. 2007 (Meas. Sci. Technol.
14, 18, 3537) was discussed and **dropped**: our probe is outside the telescope
(extrapolation, not interpolation), the reference pose including height would
come from our own data, and rotation is free. The telescope middle-plane
version of those histograms is **not** wanted.

## Scope

**First set (implement now): 1, 4, 6, 8, 9.** The others are recorded for
later; the user considers all of them potentially useful.

### Track filtering

| # | Set | Figure | Shows | Data in current code |
|---|---|---|---|---|
| 1 | **first** | Selection funnel | Tracks surviving each cut | `DecodeReport.reason` / `GATE_ORDER`, tallied in `run_pipeline.py`; rigidity, off-probe and outlier drops counted separately |
| 2 | later (done) | Candidates per telescope plane | How often hits are ambiguous | `DecodeReport.cand_counts`; `run_pipeline.py` only keeps 0 / 1 / 2+ buckets |
| 3 | later (done) | Track χ² with the cut marked | Which line fits are accepted | `DecodeReport.chi2` per event; only mean and std are kept |
| 4 | **first** | Distance from the fit, cut at 4 | Final outlier rejection | `maha` is local to `fit_probe_pose`; not saved |
| 5 | later (done) | Rigidity score with threshold | Optional consistency cut (off by default) | `score` is local to `filter_rigidity`; not returned |

### Pose reconstruction

| # | Set | Figure | Shows | Data in current code |
|---|---|---|---|---|
| 6 | **first** | Tracks projected onto the probe plane | Kept and rejected tracks against probe hits and outline | From `PoseResult.inliers` / `.outliers` and the pose |
| 7 | later (done) | Δx, Δy residuals before and after the final cut | Fit quality and background tails | `residuals_x/y` cover inliers only; compute the rest |
| 8 | **first** | χ² against rotation angle | How clearly θ is determined | `PoseResult.chi2_curve` |
| 9 | **first** | χ² against height | How well the unknown `z_p` is constrained | Needs a new scan |
| 10 | dropped | Pose and uncertainty against number of tracks | Convergence; informs batch duration | Needs repeated fits |
| 11 | dropped | Hit-to-track distance in mm, inliers and outliers overlaid | Why the Mahalanobis cut rejects tracks that land on the probe (Fig 6): their probe hit is far from the track | `hypot` of `project_to_probe(...)` minus the measured `(u, v)`, for `PoseResult.inliers` / `.outliers` |

The existing 3D plot (`run_pipeline.py --plot`) complements these.

Fig 11 was added after the militello_20220329 run (`--batch-hours 6`). There,
about 80% of the Mahalanobis outliers land inside the probe outline. In every
batch, outliers have a median hit-to-track distance of about 100 mm, against
about 33 mm for inliers. The two distributions overlap between about 60 and
110 mm, because the cut normalises by each track's σ and uses the fit before
the inlier refit. The histogram should make that overlap visible.

## Agreed approach

- Opt-in flag (working name `--diagnostics`) in both programs, saving image
  files under the `--out` folder.
- `run_pipeline.py`: figures for the whole run.
- `monrad-monitor`: figures per window, since it has no whole-run fit.
- Selection and fit results must not change.
- A separate task and review from batching.

## Chosen implementation order

**Diagnostic plots first, then batching** (agreed with the user 2026-11-27).

1. Move the gating and fit block of `run_pipeline.py` `main()` into a library
   function returning the pose, kept set, each gate's dropped set, bypass and
   skip flags, and bootstrap references (`main()` keeps only drop counts today).
   `summary.txt` must be unchanged. Batch mode will use the same function. Leave
   the current monitor modes' previous-pose gates alone.
2. Record the Mahalanobis distances and an outlier-cut bypass flag in
   `PoseResult`.
3. Add figure code in the library, and `--diagnostics` in `run_pipeline.py`
   (whole run) and `monrad-monitor` (per window).
4. Implement batch mode in `monrad-monitor` on the function from step 1,
   connect its batches to the per-window diagnostics, and remove `--window-s`.
5. Reconcile `feat/coincidence-dt-tracking` last.

The order was partly justified by `monrad-monitor --window-s` covering
pose-versus-time needs meanwhile. Reconsider it if fixed-duration results are
needed urgently.

## Implementation notes

Read from `src/monrad/pose/`, `monitor/` and `scripts/run_pipeline.py`; verify
before relying on them.

### Figures

- **Fig 1:** the stages are not one uniform chain. In `run_pipeline.py`,
  rigidity and off-probe gates are optional and each is *bypassed* if fewer than
  3 would survive; the outlier cut is also bypassed if fewer than 3 inliers
  remain. The figure must show a bypass as such. There is also a `gate_other`
  catch-all. An empty `PoseResult.outliers` means either no rejects **or** a
  bypass, so an explicit flag is needed (step 2).
- **Fig 4:** distances are computed against the *first* LM solution; the pose is
  then refit on inliers. Recomputing from the final pose would not reproduce the
  cut, so keep the values from inside the fit (e.g. a new `PoseResult` field).
- **Fig 6:** `u`, `v` are the measured probe-frame hits; map tracks at `z_p` into
  that frame with the inverse transform used in `filter_off_probe`. The probe
  outline depends on `--n-probe-ch` (default 30, often wrong for real probes).
  `inliers` / `outliers` **omit** the rigidity and off-probe rejects; take those
  from the step 1 function (`run_pipeline.py`) or the window's gate results
  (monitor).
- **Fig 8:** `chi2_curve` is the coarse 1° scan only (the fine scan is not
  stored). It uses probe-only weights on **all** coincidences passed to the fit,
  before the outlier cut, with `(t_x, t_y, z_p)` solved at each angle. Label it
  accordingly. `_plot_chi2_theta` in `monitor/resolution.py` is a starting
  point, but it takes a synthetic-study `GeomResult` and draws the true angle,
  so it needs generalising.
- **Fig 9:** profile over `z_p`, refitting `(t_x, t_y, θ)` at each height. The
  full weights depend on `z_p` through the telescope extrapolation variance, so
  a χ² with those weights can drift with height for that reason alone. Choose
  and document the weighting and the track set, and check that the minimum
  agrees with the fitted `z_p`. Only a profile with the fit's own z-dependent
  weights on the final inliers should match by construction; frozen or
  probe-only weights need not (inferred).
- When stage 5 is skipped (too few coincidences), only the funnel can be drawn.

### In `monrad-monitor`

- `WindowResult` deliberately holds only scalars to bound RAM (`1cfb2d4`, and a
  test asserts it). Draw each window's figures when it is committed, while the
  `PoseResult` still exists; do not retain it.
- Fig 1 needs `DecodeReport`s. `PoseFitter` has an `on_decode` callback, but
  `stream_coincidences` does not pass one, and reports carry no time. The caller
  must tag each report with its cluster and assign it to a window; rejected
  clusters falling between windows need a defined owner.
- The current modes' funnel differs from the pipeline's: gates drop
  coincidences without a bypass, the raw batch is re-gated as it grows (count
  each coincidence once), and a window can be dropped at the raw cap or by the
  pose-jump gate.
- `_WindowAccumulator` is shared with `monrad-multiprobe`: any hook added there
  must be inactive for it.
- Batch mode (step 4) holds a batch back until the next is resolved. Draw
  figures only for the final, possibly merged, batch.

### Library and dependencies

- Matplotlib is a **dev-group dependency only**; handle its absence clearly.
  `--plot` already uses plotly.
- Put plotting and any new computation in the library so it is testable
  (scripts are not importable by the test suite). Figure functions take
  coincidences and a pose, so both programs can call them.

## Resolved decisions (2026-11-30)

All open points were settled with the user on 2026-11-30.

1. **Flag and layout:** `--diagnostics`, PNG files under `<out>/diagnostics/`.
   `run_pipeline.py` writes `fig1_funnel.png`, `fig4_mahalanobis.png`,
   `fig6_probe_plane.png`, `fig8_chi2_theta.png`, `fig9_chi2_zp.png` there;
   `monrad-monitor` writes the same names in one subfolder per window, named
   by the window's UTC start (e.g. `diagnostics/20220329T093800Z/`).
2. **Packaging:** make `scipy` a runtime dependency (it is already imported by
   `pose/optimize.py`). Add an optional extra
   `[project.optional-dependencies] plot = ["matplotlib>=3.7"]`; keep it in the
   `dev` group too. `--diagnostics` without matplotlib fails up front with a
   clear "install monrad[plot]" message.
3. **Fig 9 weighting:** overlay **both** curves: the fit's own z-dependent
   weights and probe-only weights, each profiling `(t_x, t_y, θ)` over `z_p`
   on the final inliers. Mark the fitted `z_p` and ±1σ; the fit-weight curve's
   minimum must match the fitted `z_p` (test this).
4. **Monitor modes:** `--diagnostics` works in count-based and batch mode.
5. **Number of windows:** figures for **every** committed window; no limit or
   selection flag.
6. **Dropped / "no fit" windows:** funnel figure only. Since the later set,
   also the other figures that need no pose (2, 3, and 5 when the rigidity
   gate ran).
7. **`--no-plots`:** stays **independent** of `--diagnostics`. It keeps its
   original meaning (skip the summary matplotlib figure, e.g.
   `pose_timeseries.png`); `--diagnostics --no-plots` is valid and writes the
   CSV plus the per-window figures. Do not reject the combination.
8. **`monrad-multiprobe`:** out of scope.

## Related findings

- `feat/coincidence-dt-tracking` (one commit, `7c5a096`) edits `run_pipeline.py`,
  `monitor/timeseries.py`, `pose/fitter.py`, `pose/types.py`, `pose/__init__.py`,
  `DESIGN.md`, and adds `pose/dt.py`, a test and a handoff. It merged without
  textual conflicts into `a906234`; expect overlap in `monitor/timeseries.py`
  and with the `PoseResult` / `pose/types.py` changes above.
- **Packaging (independent of both tasks):** `pose/optimize.py` imports SciPy,
  which is listed only in the `dev` group; `numpy` is the sole declared runtime
  dependency. Not yet decided whether to fix it.

## Verification

Synthetic data from `monrad.synthetic.generate()`; check that fit results are
identical with and without the flag, in both programs. Run `uv run pytest`,
`uv run ruff check .`, `uv run ruff format --check .`. Update `README.md`.

## Real dataset

`../militello_20220329` (relative to the repo root; about 2.0 GB), inspected
2026-11-27 by listing only, **nothing run**:

- `Base/` (telescope) and `Probe_0/` (probe), each a **flat** directory with
  one `*_header.txt` and its `*_GPS.bin` / `*.bin` pairs side by side, the
  layout `load_detector` / `find_file_pairs` expect. Pass them directly as
  `--telescope ../militello_20220329/Base --probe ../militello_20220329/Probe_0`.
  (Checked 2026-11-30 on this machine; on other machines the user arranges the
  files in this flat layout themselves. No loader support for other layouts
  is needed.)
- 620 matched GPS/position pairs per detector; file names span
  2022-03-29 09:38 to 2022-03-31 13:14 with no name gap over 10 minutes (about
  51.5 h, so two full 24 h alignment windows plus a short third).
- **Settings (confirmed by the user 2026-11-30):** `--z-tel 0 -1350 -630
  --n-probe-ch 40 --fibers-per-ribbon 10`, the same setup as Militello
  2022-03-31 and testMili 2022-09-05. Adding `--max-rigidity-resid-mm 100
  --max-off-probe-mm 50` was previously found to increase the number of
  surviving coincidences; use them for real-data runs.

## Suggested skills

- `dataviz` before writing any plotting code.
- `astral:ruff` for linting and formatting.
- `code-review` on the diff before opening a PR.
