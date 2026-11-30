# Handoff — fixed-duration batches in `monrad-monitor` (spec agreed, not implemented)

**Date:** 2026-11-27, **revised 2026-11-28**
**Branch:** `main` at `a906234`
**Status:** requirements agreed; open points resolved 2026-11-30. **No code written, no tests run.** Implement
**after** the diagnostic plots (see "Chosen implementation order").
**Sibling task:** `docs/handoffs/2026-11-27-diagnostic-plots-spec.md`

## Revision 2026-11-28

The feature moved from `scripts/run_pipeline.py` to `monrad-monitor`: fitting
the pose over fixed time batches is the original purpose of the monitor.

- Fixed-duration batches are added to `monrad-monitor` as an opt-in mode.
  Without the flag, the monitor stays count-based, as it is now by default.
- Hourly batching **replaces `--window-s`**, which is removed.
- All batch requirements apply to this mode.
- The whole-run fit that accompanied the batches is **dropped**.
- `run_pipeline.py` gets **no** batch mode. It stays the whole-run tool.

## Goal

Fit one probe pose per fixed-duration time batch in `monrad-monitor`.

## History

- `621056c` (2026-06-25), the first monitor: one pose per fixed time window
  (`t_ns // window_ns`), under-filled windows dropped.
- `a91c233`: window duration derived from a target height resolution.
- `e6f8863` (2026-07-02): replaced by `--min-fit`, count-based by default, with
  `--window-s` as a minimum duration. These are the current modes; `--window-s`
  is to be removed.

## Agreed requirements

| Topic | Decision |
|---|---|
| Where | `monrad-monitor`; batching logic in a small, testable library module |
| Activation | Opt-in flag (working name `--batch-hours`). Without it, the count-based default is unchanged |
| `--window-s` | Removed from `monrad-monitor`, replaced by hourly batching. Remove it in the same change that adds batch mode |
| Batch definition | Fixed time duration, given in hours |
| Grid | Starts at the first telescope event; batches do not overlap |
| Under-filled batch | Fewer than 30 coincidences (`PoseFitter.MIN_FIT`) left **after the Mahalanobis outlier cut**, i.e. after all gates and the fit |
| Merging | Into the **next** batch; an under-filled last batch merges into the previous one |
| Merged batch still under-filled | **Stop execution** and advise the user to enlarge the batch time window. No further merging. Save the completed batches **before** stopping |
| Gaps | No merging across an acquisition gap, defined as at least one batch duration with no telescope data. No neighbour on the same side → report "no fit" and **continue** |
| Independence | Each batch fitted on its own data. Rigidity and off-probe gates bootstrap from the batch itself. No pose-jump gate |
| Alignment | In batch mode, one fit per interval (default 24 h, configurable) from the first 3 file pairs of each window. Windows start at the **acquisition start**, not midnight. Apply to each coincidence the correction for its time; report windows exceeding mechanical limits. A failed window uses the **neighbouring** window's correction, with a clear warning |
| Output | Per-batch CSV (true start, end, merged count; "no fit" rows listed) and a pose-vs-time plot. **No whole-run fit** |
| Multi-probe | Deferred. `monrad-multiprobe` stays unchanged and **keeps `--window-s` for now** (confirmed 2026-11-28). Design so each probe can later have its own batch duration |
| `feat/coincidence-dt-tracking` | **Do not merge first.** Leave it aside |

## What differs from the current monitor

Read from `monitor/timeseries.py` and `monitor/io.py`; nothing run.

| Requirement | Current modes |
|---|---|
| Fixed duration | `--window-s` stretches until enough coincidences accumulate |
| Grid at first telescope event | Each window starts at its first coincidence |
| Count after outlier cut | `min_fit` counts gate survivors, before the fit's cut |
| Merge, then stop | Raw batch grows, dropped at `RAW_CAP_MULTIPLIER * min_fit` (5×); the run continues |
| No merging across gaps | No gap detection; a window can span a gap |
| Independent batches | Optional gates use the previous accepted pose (off by default) |
| Per-window alignment | One fit from the first day's first 3 file pairs; time-varying only with a `monrad-align` directory (midnight-anchored) |
| Failed alignment window | No fallback; can silently be identity |

`--window-s` also drops the trailing window if it has not spanned the full
duration, however many coincidences it holds (`_WindowAccumulator.push` /
`finalize`; read from the code, not reproduced). Removing the flag ends this in
`monrad-monitor`; `monrad-multiprobe` keeps the flag and this behaviour.

## Implementation notes

Read from the code; verify before relying on them.

### Removing `--window-s`

- In `monitor/timeseries.py`: the CLI flag, the `window_s` parameter of
  `monitor_probe`, the run-configuration log line, and the module, function and
  `--min-fit` help texts describing hybrid mode.
- `add_window_s_arg` (`monitor/cli_args.py`) and the `window_ns` support in
  `_WindowAccumulator` are also used by `monrad-multiprobe` and must stay.
- `README.md` describes the hybrid mode. `memory/monitor-window-rate.md` gives
  advice in terms of `--window-s`.

### Structure

- `_WindowAccumulator` is shared with `monrad-multiprobe`. Put batch mode in a
  separate class or module so that neither the current modes nor multiprobe
  change.
- Merging needs look-ahead: the last batch may merge into the previous one, so
  keep the previous batch's **raw** coincidences until the next batch is
  resolved. RAM then scales with batch duration.
- Results are written only after the stream ends (`monitor_probe`). The stop
  rule needs CSV and plot to be written on that path too, including the batch
  held back for look-ahead.
- Timing and GEN pairing are continuous across files: keep one stream per
  detector and bin decoded coincidences by `t_ns`; do not slice file lists.

### Grid and gaps

- The grid anchor and gap detection need **telescope** event times, not
  coincidence times. `stream_coincidences` builds the telescope stream
  internally and yields only decoded coincidences, and the monitor has no
  separate tally pass. Observing the telescope iterator as it is consumed would
  avoid a second pass; note that `coincidence_stream` reads one event ahead per
  detector.

### Fit and under-filled test

- Use the shared gating and fit function from the diagnostics task (step 1
  below).
- The under-filled test needs gates, fit and outlier cut **before** the merge
  decision; a merged batch is re-gated and refitted from its raw coincidences.
  Fewer than 3 gate survivors cannot be fitted: treat as under-filled.
- A bypassed outlier cut (fewer than 3 inliers) keeps all coincidences and
  reports them as inliers. Use the bypass flag and treat the batch as
  under-filled; do not trust `n_inliers` there.
- The current monitor gates cannot be reused as they are: `_run_gates` anchors
  on `prev_pose`, and the off-probe gate is skipped without one.
- `fit_probe_pose` does not use its `alignment` argument, and the starting value
  taken from `tel_z` is replaced by the angle scan. The correction acts when
  tracks are decoded, so a batch spanning several alignment windows is fine.

### Alignment

- Reusable pieces in `monitor/io.py`: `fit_daily_alignment`,
  `AlignmentSchedule` (`at` / `label_at`), `_cluster_tel_time`,
  `DAILY_ALIGNMENT_N_FILES = 3`. `stream_coincidences` already switches
  `PoseFitter.update_alignment` per cluster when given a schedule. Mechanical
  limit reporting: `_threshold_breaches` in `monitor/align.py`.
- `group_by_interval` is **midnight-anchored** and keyed on file-name times; the
  agreed windows need an acquisition-start anchor. File names are DAQ-clock
  (often local) while events are GPS-UTC; see `_daq_utc_offset` in
  `monitor/align.py`.
- `fit_daily_alignment` on a later window reconstructs against the
  acquisition-start `utc0`, so those event times are not absolute (harmless for
  the fit, not usable as window times). Check how stage 1's block pairing
  behaves on a slice starting mid-acquisition: resync only looks forward, so a
  few boundary events may be dropped (inferred).
- A window with fewer than 3 usable events yields an identity alignment, and an
  empty buffer returns the initial identity, both with
  `needs_correction=False`: a **silent** failure that must be detected for the
  neighbour fallback. A window with few files is not by itself a failure.

### Output

- `WindowResult` has no merged count or "no fit" state, and its pose fields are
  required numbers.
- `_plot_timeseries` labels the time axis `%H:%M:%S` only, ambiguous over
  several days, and joins neighbouring points, which would bridge gaps and "no
  fit" batches.

### Tests

- `tests/test_monitor_multiprobe.py` should pass unchanged.
- `tests/test_monitor_timeseries.py` passes `window_s` to `monitor_probe` in
  many tests, including the alignment-schedule ones, and so does one test in
  `tests/test_align.py`. Remove the hybrid-mode tests and move the others to
  count-based or batch mode. In batch mode, short synthetic runs can trigger the
  under-filled stop.
- `generate()` writes one file pair per detector; multi-file, long-duration and
  gap tests need new fixtures (reported by the planning agent).

## Resolved decisions (2026-11-30)

All open points were settled with the user on 2026-11-30.

1. **Names:** `--batch-hours H` (float, fractional hours allowed) and
   `--align-interval-hours H` (default 24). Output `pose_batches.csv` and
   `pose_batches.png`, separate from count-based `pose_timeseries.*`. CSV
   columns: `batch, utc_start, utc_end, n_merged, status` (`ok` | `no_fit`)`,
   n_coinc, n_inliers, t_x, t_y, theta, z_p, sig_t_x, sig_t_y, sig_theta,
   sig_z_p, align_label, align_fallback`.
2. **`--max-pose-jump-mm` / `-deg`:** rejected in batch mode.
3. **`--max-rigidity-resid-mm` / `--max-off-probe-mm`:** allowed, bootstrapped
   within the batch. A gate leaving fewer than 3 survivors makes the batch
   under-filled (merge / stop); **no bypass**, unlike `run_pipeline.py`.
4. **`--min-fit`:** sets the under-filled threshold, counted after the outlier
   cut (default 30).
5. **`--alignment`:** a user-supplied file or directory replaces the automatic
   per-window alignment fit.
6. **Short last batch with ≥ `min_fit` inliers:** stands alone.
7. **Under-filled batch just before a gap:** merges into the previous batch on
   the same side, like a last batch.
8. **Failed alignment window:** borrows the **previous** window's correction;
   only the first window borrows from the next. Warn, and record the borrowed
   label in `align_fallback`.
9. **Every alignment window failed:** error, stop before any pose fit.
10. **"Merged batch still under-filled" stop:** save completed batches, then
    exit with status **2** and the enlarge-the-batch advice.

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

## Notes for later

- `feat/coincidence-dt-tracking` (one commit, `7c5a096`) edits `run_pipeline.py`,
  `monitor/timeseries.py`, `pose/fitter.py`, `pose/types.py`, `pose/__init__.py`,
  `DESIGN.md`, and adds `pose/dt.py`, a test and a handoff. It merged without
  textual conflicts into `a906234`; expect overlap in `monitor/timeseries.py`
  and `pose/types.py`.
- **Packaging (independent of both tasks):** `pose/optimize.py` imports SciPy,
  which is listed only in the `dev` group; `numpy` is the sole declared runtime
  dependency. Not yet decided whether to fix it.
- Tests use synthetic data from `monrad.synthetic.generate()`. `DESIGN.md` §11 is
  the starting point. Run `uv run pytest`, `uv run ruff check .` and
  `uv run ruff format --check .`.
- Update `README.md` and `DESIGN.md` with the new mode.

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

- `astral:ruff` for linting and formatting.
- `code-review` on the diff before opening a PR.
