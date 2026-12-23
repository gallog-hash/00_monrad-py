# monrad

Muon coincidence and probe alignment pipeline for BuS_Tracker detector systems.

Given raw files from a muon telescope and one or more probes, the pipeline:
1. reconstructs absolute UTC timestamps from GPS-disciplined clock counters,
2. identifies time-coincident events across detectors (200 ns window),
3. decodes strip positions from the folded fiber × ribbon encoding,
4. calibrates the telescope's internal geometry, and
5. fits each probe's pose (translation, rotation, depth) relative to the telescope.

The full algorithm is described in `DESIGN.md`.

## Installation

```bash
uv sync
```

Installs the package (editable) together with the `dev` dependency group
(pytest, scipy, matplotlib, plotly, ruff). Requires Python ≥ 3.10 and
NumPy ≥ 1.24.

New to the project? `docs/onboarding.md` walks through the whole setup —
installing uv, the pinned Python version, Ruff, pre-commit, and the
contribution workflow.

## Data layout

An acquisition produces one directory per detector, each containing:

| File | Description |
|---|---|
| `yyyyMMdd_hhmmss_headerNNN.txt` | INI-style config: clock frequency, GPS UBX-TIM-TM2 anchor. One run may write **several** of these (see below) |
| `yyyyMMdd_hhmmss_GPS.bin` | Timing stream — 64-bit records (52-bit clock, 11-bit GEN, 1-bit FLAG) |
| `yyyyMMdd_hhmmss.bin` | Position stream — rows of 64-bit words (20-bit X, 20-bit Y, 11-bit GEN), grouped in blocks of 16 |

Files are written in 5-minute chunks; the pipeline stitches them into one logical stream per detector.

### Header files come in groups

An acquisition run writes one *or more* header files sharing its
`yyyyMMdd_hhmmss` stem, numbered `_headerNNN.txt` in write order (the numbering
is not contiguous — `000` + `030` occurs). The DAQ cuts its capture buffer
wherever the GPS receiver delivered, so the `[GPS]` UBX frame may be complete in
`_header000.txt`, **split across** two files that each repeat their own `[GPS]`
/ `GPS_String_00 = "…"` prefix, or absent from `_header000.txt` and alone in a
higher-numbered sibling.

Use the run-aware entry points and this is handled for you — they reassemble the
frame regardless of where the cut fell or how many files it spans:

- `load_header_params(path)` — pass **any one file** of a run.
- `parse_header_run(path)` / `find_header_files(path)` + `parse_header_group(paths)`.

`parse_header(path)` remains single-file and pure, so it will hand back a
partial frame (or no `[GPS]` at all) when the run is split. See `DESIGN.md` §2.1.

## Quick usage

### Inspect raw files

```python
from monrad.decoders.header import parse_header_run, decode_ubx_tm2

# parse_header_run() merges every *_headerNNN.txt of the run and reassembles a
# GPS frame the DAQ may have split across them.  Pass any one file of the run.
modules = parse_header_run("20260910_094906_header000.txt")
# GPS string keys are named GPS_String_00, GPS_String_01, …
gps_bytes = next(v for k, v in modules["GPS"].items()
                 if k.startswith("GPS_String"))
gps_frame = decode_ubx_tm2(gps_bytes)
print(gps_frame["timeR"])   # TIMEPULSE rising edge, receiver time base (GPS)
print(gps_frame["utcR"])    # the same edge in UTC (leap seconds removed)
print(gps_frame["accEst"])  # timing accuracy estimate in ns
```

```bash
# Also run-aware: prints which files were merged when a run spans several.
monrad-decode-header data/.../20260910_094906_header000.txt

monrad-decode-gps data/.../20230418_192121_GPS.bin
monrad-decode-gps data/.../20230418_192121_GPS.bin --csv out.csv

monrad-decode-bin data/.../20230418_192121.bin --or 5   # first 5 event groups
monrad-decode-bin data/.../20230418_192121.bin --csv out.csv
```

### Run the full pipeline (CLI smoke test)

```bash
python scripts/run_pipeline.py \
    --telescope data/telescope \
    --probe     data/probe \
    --out       pipeline_out
```

Prints event counts, alignment corrections, coincidence count, hit quality
breakdown, and fitted pose parameters.  Saves a plain-text summary to
`pipeline_out/summary.txt`.

### Run the full pipeline (Python API)

```python
import numpy as np
from pathlib import Path
from monrad.timing import reconstruct_stream, load_header_params, find_file_pairs
from monrad.coincidence import coincidence_stream
from monrad.reconstruction import decode_position
from monrad.alignment import AlignmentAccumulator
from monrad.pose import PoseFitter

tel_dir = Path("data/telescope")
prb_dir = Path("data/probe")

# A run's header may span several *_headerNNN.txt files; load_header_params
# merges the group itself, so pass any one of them.  sorted() rather than
# next(glob(...)) so the earliest run wins deterministically when a directory
# holds more than one — utc0 must anchor the first PPS of the stream.
tel_utc0, tel_f0 = load_header_params(sorted(tel_dir.glob("*_header*.txt"))[0])
prb_utc0, prb_f0 = load_header_params(sorted(prb_dir.glob("*_header*.txt"))[0])
tel_gps, tel_pos = find_file_pairs(tel_dir)
prb_gps, prb_pos = find_file_pairs(prb_dir)

# Pass 1: telescope alignment (stage 4).
accum = AlignmentAccumulator(z_tel=np.array([0., 400., 800.]))
for _ev, ref in reconstruct_stream(tel_gps, tel_pos, tel_utc0, tel_f0):
    accum.add(decode_position(ref, tel_pos, n_cols=3))
alignment = accum.flush()

# Pass 2: coincidence search + probe pose fit (stages 2 + 5).
# Open two independent telescope streams — do NOT tee a single one.
tel_stream = reconstruct_stream(tel_gps, tel_pos, tel_utc0, tel_f0)
prb_stream = reconstruct_stream(prb_gps, prb_pos, prb_utc0, prb_f0)

fitter = PoseFitter(
    tel_z=np.array([0., 400., 800.]),
    alignment=alignment,
    tel_id=0,
    prb_id=1,
    tel_pos_paths=tel_pos,
    prb_pos_paths=prb_pos,
)
for cluster in coincidence_stream([tel_stream, prb_stream], detector_ids=[0, 1]):
    fitter.add(cluster)

result = fitter.flush()
if result is not None:
    print(f"t_x={result.t_x:.1f} mm  t_y={result.t_y:.1f} mm  "
          f"theta={np.degrees(result.theta):.1f} deg  z_p={result.z_p:.1f} mm")
```

### Monitor probe resolution and position

Two console scripts build on the pipeline to characterize and track the probe
(`monrad.monitor`):

```bash
# Probe-resolution study (fully synthetic): σ(N) sweeps over depth/offset,
# N_required tables, and diagnostic plots written under the output directory.
monrad-resolution --out reports/resolution

# Monitoring of a real acquisition: stream coincidences, fit one probe pose per
# batch, and report per-batch centre uncertainty (writes pose_timeseries.csv +
# .png).  By default batches are count-based: one fit per --min-fit
# coincidences.
monrad-monitor \
    --telescope data/telescope \
    --probe     data/probe \
    --z-tel     0 400 800 \
    --min-fit   30 \
    --out       pipeline_out/monitor

# Fixed-duration batches instead: one pose per hour (see below).
monrad-monitor @macros/monitor.args --batch-hours 1 --out pipeline_out/batches

# Multi-probe monitoring: N probes sharing one telescope acquisition, fit
# independently (--probe is repeatable).  Per-probe overrides like
# --n-probe-ch and --fibers-per-ribbon take either one value (broadcast to
# every probe) or one value per --probe, in the same order.
monrad-multiprobe \
    --telescope data/telescope \
    --probe     data/probe1 \
    --probe     data/probe2 \
    --z-tel     0 400 800 \
    --n-probe-ch 30 40 \
    --min-fit   30 \
    --out       pipeline_out/multiprobe
```

`monrad-monitor --window-s` (hybrid windows) has been removed; use
`--batch-hours` for time-based batches. `monrad-multiprobe` keeps `--window-s`
for now.

#### Fixed-duration batches (`monrad-monitor --batch-hours H`)

An opt-in mode that fits one pose per batch of `H` hours (fractions allowed),
on a grid starting at the first telescope event. Batches do not overlap and
are **independent**: each is gated and fitted on its own data, the
`--max-rigidity-resid-mm` / `--max-off-probe-mm` gates bootstrap from the
batch itself (with **no bypass**: a gate leaving fewer than 3 survivors makes
the batch under-filled), and `--max-pose-jump-mm/-deg` are rejected.

- **Under-filled:** fewer than `--min-fit` inliers *after* the fit's
  Mahalanobis outlier cut (or a bypassed cut). It merges into the **next**
  batch; at the end of the run, or just before an acquisition gap, into the
  **previous** one. A short last batch that is not under-filled stands alone.
- **Gaps:** at least one batch duration without telescope data. Nothing merges
  across a gap; an under-filled batch alone between gaps is reported as
  `no_fit` and the run continues.
- **Stop:** a merged batch still under-filled stops the run. Completed batches
  are written first, then the run exits with status **2** and advises a longer
  `--batch-hours`.
- **Alignment:** one telescope alignment per `--align-interval-hours` window
  (default 24), anchored at the acquisition start (not midnight), fitted from
  each window's first 3 file pairs; windows over a mechanical limit are
  logged. A failed window (too few usable events) uses the previous window's
  correction (the first window uses the next one's), with a warning and the
  borrowed label in `align_fallback`. If every window fails, the run stops
  before any pose fit. `--alignment FILE|DIR` replaces the automatic fits.
- **Output:** `pose_batches.csv` (`batch, utc_start, utc_end, n_merged,
  status, n_coinc, n_inliers, t_x, t_y, theta, z_p, sig_t_x, sig_t_y,
  sig_theta, sig_z_p, align_label, align_fallback`; `utc_start/end` span the
  batch's telescope events, `n_coinc` counts decoded coincidences before the
  gates, `sig_t_x/y` are centre-referenced, `theta` is in radians, `no_fit`
  rows leave the pose empty) and `pose_batches.png` (pose against time, no
  lines bridging gaps, `no_fit` batches shaded). No whole-run fit.

RAM scales with the batch duration (the open batch plus one held back for a
possible backward merge).

#### Recovering ambiguous probe hits (`--recover-ambiguous`)

A probe hit that allows several positions is normally dropped, which can be
most of the coincidences. `--recover-ambiguous` (`run_pipeline.py`,
`monrad-monitor` in both modes, `monrad-multiprobe`) adds a second pass: the
pose fitted from the resolved hits predicts where each ambiguous event's track
crosses the probe, the nearest candidate within `--recover-max-dist-mm`
(default 20) is taken, and the pose is refitted on both sets (DESIGN.md §8.9).

- `--min-fit` still counts **resolved hits only**: precision improves, but
  windows and batches do not get shorter.
- If the matches do not clearly exceed the chance rate, nothing is recovered
  and the resolved-only pose is kept; the log line gives both rates.
- Keep the distance above 3σ of the track error at the probe. A tighter one
  makes the reported errors too small, and is warned about.
- With a far probe (track error of 20 mm or more, e.g. 5 m) many choices are
  wrong at any distance: the pose still improves, but the reported errors are
  up to about 1.5 times too small. A warning is logged from a track error of
  10 mm.
- The CSV files gain an `n_recovered` column (recovered hits among the
  inliers), and the funnel figure an "ambiguous hits recovered" step.

#### Diagnostic figures (`--diagnostics`)

`monrad-monitor --diagnostics` (both modes) and `scripts/run_pipeline.py
--diagnostics` write PNG figures that show how tracks are filtered and the
pose is reconstructed. Fit results are identical with and without the flag.
Needs matplotlib: `pip install monrad[plot]` (installed by `uv sync`).

| File | Shows |
|---|---|
| `fig1_funnel.png` | Coincidences surviving each selection step; skipped / bypassed steps are hatched and labelled |
| `fig2_candidates.png` | Clusters by number of position candidates on each telescope plane (ambiguous clusters, rejected before counting, are noted) |
| `fig3_track_chi2.png` | Best telescope line-fit χ² per cluster (Σ over 3 planes of (r/σ)² in x and y, σ = 10 mm × cluster width / √12), passed and rejected, with the `--chi2-track` cut and a χ² curve for 2 degrees of freedom scaled to the passed count. Fixed log bins with the cut on an edge, so all windows and batches are binned alike |
| `fig4_mahalanobis.png` | Mahalanobis distance of every coincidence fed to the fit (against the first LM solution), cut at 4 |
| `fig5_rigidity.png` | Rigidity score of every coincidence that reached the rigidity gate, with `--max-rigidity-resid-mm` (only when the gate ran) |
| `fig6_probe_plane.png` | Inlier, outlier and gate-rejected tracks projected onto the probe plane, with the probe outline from `--n-probe-ch`; the view is the outline plus half its side, and tracks beyond it are counted in the legend |
| `fig7_residuals.png` | Δx, Δy (probe hit − track at `z_p`, final pose), inliers stacked under the outliers: the whole stack is before the outlier cut, blue after it |
| `fig8_chi2_theta.png` | The fit's coarse 1° χ²(θ) scan (probe-only weights, all coincidences before the outlier cut) |
| `fig9_chi2_zp.png` | χ² profile over `z_p` on the final inliers, refitting `(t_x, t_y, θ)`: the fit's own weights (top) and probe-only weights (bottom), each panel on its own scale with its minimum marked |

`run_pipeline.py` writes them to `<out>/diagnostics/` for the whole run;
`monrad-monitor` writes one folder per window or batch, named by its UTC start
(`<out>/diagnostics/20220329T093800Z/`). A window or batch without a fit
(dropped, `no_fit`, or stage 5 skipped) gets only the figures that need no
pose: the funnel, Figs 2 and 3, and Fig 5 if the rigidity gate ran.
`--no-plots` is independent: it only skips the summary figure.

Both scripts' flag lists have grown long enough that a run is easier to keep
in a macro file than to retype: any `@path/to/file.args` argument is expanded
as one flag per line (`#` comments and blank lines ignored), and flags typed
directly on the command line after the `@file` still apply on top of it. See
`macros/monitor.args` / `macros/multiprobe.args` for barebone templates.

### Alignment calibration + hardware-drift monitor

The telescope stack is rigidly mounted, so its internal alignment
(DESIGN.md §7) is a stable calibration on a fixed refit cadence — not
something worth refitting on every monitoring run. By default `monrad-align`
processes the **entire dataset** in `--telescope`, computing one correction
per `--interval-hours` window (default 24h, i.e. once per calendar day) from
that window's first few telescope files, saving each as a reusable artifact,
and appending every fit to a running drift log:

```bash
# Process every 24h window (one per calendar day) across the whole
# --telescope directory, from each day's first --n-files pairs (default 3).
# Writes one alignment_<date>.json per window, updates alignment_history.csv,
# and regenerates alignment_history.png once at the end of the run.
monrad-align \
    --telescope data/telescope \
    --z-tel     0 400 800 \
    --out       pipeline_out/alignment

# Refit every 6 hours instead (four windows/day) and use 5 files per window.
monrad-align --telescope data/telescope --z-tel 0 400 800 \
    --interval-hours 6 --n-files 5 --out pipeline_out/alignment

# Restrict to one day (or, under a sub-day --interval-hours, pass a full
# YYYYMMDD_HHMMSS to restrict to one window).
monrad-align --telescope data/telescope --z-tel 0 400 800 \
    --date 20230418 --out pipeline_out/alignment
```

Windows are anchored to 00:00 of the earliest day present; a sub-day window's
label (and its `alignment_<label>.json` file) carries the full
`YYYYMMDD_HHMMSS` start timestamp, while a whole-day (default) window keeps
the plain `YYYYMMDD` label. The label is a **file-name** time (the DAQ's clock,
often local); each JSON also records the window's true **UTC** coverage
(`utc_start`/`utc_end`, plus exact `utc_start_ns`/`utc_end_ns`) derived from
the acquisition's GPS timestamp with leap seconds removed, so a consumer can
key on real UTC rather than the possibly-offset label — this is what
time-varying monitoring below uses. Such JSONs carry `"time_scale": "UTC"`;
ones written before the leap-second fix lack it, their `utc_*` fields are GPS
time (18 s ahead), and `--alignment DIR` shifts them back with a warning.
Re-run `monrad-align` to refresh them.

The fit doubles as a **hardware monitor**: `fit_telescope_alignment` flags
`needs_correction` when any plane's offset / rotation / z-offset / tilt exceeds
a mechanical limit. Each window's per-plane parameters are appended to
`alignment_history.csv` (one row per window label, idempotent — re-running a
window replaces its row) and plotted against date in `alignment_history.png`
with the limits drawn in, so drift is visible over time. A breach is logged
loudly, but the tool still exits 0 — it reports, it does not gate.

Feed the saved correction to the monitoring drivers with `--alignment`, which
loads it and **skips the in-run alignment fit** (dropping a full telescope
pass). The saved `--z-tel` must match the run's — the `delta_z`/`tilt` fit is
z-order-dependent, and this is enforced on load:

```bash
monrad-monitor @macros/monitor.args \
    --alignment pipeline_out/alignment/alignment_20230418.json
```

`--alignment` also accepts a **directory** of `alignment_<label>.json` files
(exactly what a `--interval-hours` run of `monrad-align` writes) for
**time-varying alignment**: the driver builds a schedule from each window's
UTC coverage and switches the active correction as the coincidence stream
crosses window boundaries, so a multi-window run applies each window's own
correction to its own time span instead of one static correction for the whole
run. Every file's `--z-tel` is validated up front. A single file (or a
one-file directory) behaves exactly as before — one correction for the run.
Both `monrad-monitor` and `monrad-multiprobe` support this.

```bash
monrad-monitor @macros/monitor.args \
    --alignment pipeline_out/alignment          # a directory → time-varying
```

```bash
monrad-monitor @macros/monitor.args --out pipeline_out/monitor

# CLI flags after the @file override single-value flags (e.g. --out here),
# but --probe is append-only in monrad-multiprobe: a CLI --probe on top of a
# macro file adds a probe rather than replacing the file's list.
monrad-multiprobe @macros/multiprobe.args --out pipeline_out/multiprobe
```

## Package structure

Each stage is a domain package whose public API is re-exported from its
`__init__.py`:

```
src/monrad/
    decoders/         # low-level format readers
        header.py     # header.txt parser (single file + whole run) and
                      # UBX-TIM-TM2 decoder/reassembler
        gps.py        # *_GPS.bin reader (clock ticks, GEN, FLAG)
        position.py   # *.bin reader, OR-fold, hit reconstruction
    timing/           # stage 1: time reconstruction → reconstruct_stream()
    coincidence/      # stage 2: coincidence search  → coincidence_stream()
    reconstruction/   # stage 3: position decoding   → decode_position()
    alignment/        # stage 4: telescope alignment → AlignmentAccumulator
                      #   io.py: save_alignment/load_alignment (JSON)
    pose/             # stage 5: probe pose fit       → PoseFitter
    monitor/          # monitoring drivers (resolution, timeseries,
                      #   multiprobe, align — alignment calibration/drift monitor)
    synthetic/        # synthetic-data generator (for testing)
```

## Development

Run tests:

```bash
pytest
```

Per-stage tests live in `tests/test_stage{1..5}.py`. The full streaming
pipeline (stages 1–5 end-to-end with a memory bound) is in
`tests/test_pipeline_stream.py`. Synthetic input is generated by
`monrad.synthetic.generate()`.

The authoritative bit-level reference for each format is the corresponding
decoder module; if `DESIGN.md` and the code disagree, the code wins.
