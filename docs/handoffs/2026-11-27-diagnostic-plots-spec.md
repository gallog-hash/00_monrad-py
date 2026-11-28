# Handoff — diagnostic plots for track filtering and pose reconstruction

**Date:** 2026-11-27, **revised 2026-11-28**
**Branch:** `main` at `a906234`
**Status:** scope agreed. **No code written, no tests run.**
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
| 2 | later | Candidates per telescope plane | How often hits are ambiguous | `DecodeReport.cand_counts`; `run_pipeline.py` only keeps 0 / 1 / 2+ buckets |
| 3 | later | Track χ² with the cut marked | Which line fits are accepted | `DecodeReport.chi2` per event; only mean and std are kept |
| 4 | **first** | Distance from the fit, cut at 4 | Final outlier rejection | `maha` is local to `fit_probe_pose`; not saved |
| 5 | later | Rigidity score with threshold | Optional consistency cut (off by default) | `score` is local to `filter_rigidity`; not returned |

### Pose reconstruction

| # | Set | Figure | Shows | Data in current code |
|---|---|---|---|---|
| 6 | **first** | Tracks projected onto the probe plane | Kept and rejected tracks against probe hits and outline | From `PoseResult.inliers` / `.outliers` and the pose |
| 7 | later | Δx, Δy residuals before and after the final cut | Fit quality and background tails | `residuals_x/y` cover inliers only; compute the rest |
| 8 | **first** | χ² against rotation angle | How clearly θ is determined | `PoseResult.chi2_curve` |
| 9 | **first** | χ² against height | How well the unknown `z_p` is constrained | Needs a new scan |
| 10 | later | Pose and uncertainty against number of tracks | Convergence; informs batch duration | Needs repeated fits |

The existing 3D plot (`run_pipeline.py --plot`) complements these.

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

## Open points

The "assumed" items were not discussed; confirm them before implementing.

1. Flag name, output file names and format, and the per-window folder layout.
2. Whether to add optional matplotlib as a packaging extra.
3. Fig 9 weighting choice (see above).
4. `monrad-monitor --diagnostics`: assumed to work in count-based and later
   batch mode. `--window-s` needs no dedicated support, as it will be removed.
5. Five figures per window can mean many files in count-based mode. Whether to
   limit or select windows.
6. Dropped or "no fit" windows: assumed to get the funnel only.
7. `--diagnostics` with `--no-plots`: assumed to be rejected as contradictory.
8. `monrad-multiprobe`: assumed out of scope (not requested).

The first set does not test the 30-coincidence batch minimum; figure 10 or the
resolution study in `monitor/resolution.py` would.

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

- `Base/` (telescope) and `Probe_0/` (probe), each with `GPS/`, `TRK/`
  (position `*.bin`) and `Header/` (one `*_header.txt`) subdirectories.
- 620 matched GPS/position pairs per detector; file names span
  2022-03-29 09:38 to 2022-03-31 13:14 with no name gap over 10 minutes (about
  51.5 h, so two full 24 h alignment windows plus a short third).
- **The loader cannot read this layout:** `load_detector` / `find_file_pairs`
  expect headers and file pairs together in one directory. For a first run,
  build a flat directory of symlinks outside the dataset; do not move or modify
  the data. Native support for the layout was not requested.
- **Unknown, ask the user:** `--z-tel`, `--n-probe-ch` and
  `--fibers-per-ribbon` for this setup.

## Suggested skills

- `dataviz` before writing any plotting code.
- `astral:ruff` for linting and formatting.
- `code-review` on the diff before opening a PR.
