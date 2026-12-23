# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Editable install + dev tooling (run once, or after adding dependencies)
# All dev deps (pytest, pytest-xdist, scipy, matplotlib, plotly, ruff) live in the `dev`
# dependency-group, which uv installs by default. numpy and scipy are the
# runtime dependencies; matplotlib is the optional `plot` extra (figures).
# Use `uv sync --frozen` to match CI exactly.
uv sync

# Run all tests
uv run pytest
# ...or in parallel (as CI does); loadscope keeps module fixtures on one worker
uv run pytest -n 4 --dist loadscope

# Run a single test file or test function
pytest tests/test_foo.py
pytest tests/test_foo.py::test_bar

# Inspect a header. Run-aware: one acquisition run may write several
# *_headerNNN.txt files sharing a yyyyMMdd_hhmmss stem, and the [GPS] UBX
# frame may be complete in _header000, split across two of them, or alone in
# a higher-numbered sibling. Pass ANY one file of the run — the siblings are
# merged and the frame reassembled. Same for load_header_params().
monrad-decode-header data/.../20260910_094906_header000.txt

# Inspect a GPS timing file
monrad-decode-gps data/.../20230418_192121_GPS.bin
monrad-decode-gps data/.../20230418_192121_GPS.bin --csv out.csv

# Inspect a position file (--or shows the OR-folded hit reconstruction)
monrad-decode-bin data/.../20230418_192121.bin --or 5
monrad-decode-bin data/.../20230418_192121.bin --csv out.csv

# Run the full pipeline (stages 1–5) against real data
python scripts/run_pipeline.py --telescope <tel_dir> --probe <prb_dir>
python scripts/run_pipeline.py --telescope <tel_dir> --probe <prb_dir> \
    --z-tel 0 400 800 --tot-thresh 2 --tot-weights

# Monitor a probe's pose over time (single- or multi-probe); see README.md
# for the full flag list and gate semantics. Both accept a macro file
# (macros/*.args) via `@path/to/file.args` in place of retyping flags.
monrad-monitor @macros/monitor.args --out pipeline_out/monitor
monrad-multiprobe @macros/multiprobe.args --out pipeline_out/multiprobe

# Fixed-duration batches (opt-in; replaced monrad-monitor's --window-s, which
# monrad-multiprobe still has): one independent fit per --batch-hours batch,
# under-filled batches merged into a neighbour, exit 2 if a merge is still
# under-filled. Per-window diagnostic figures with --diagnostics (also in
# run_pipeline.py). See README.md.
monrad-monitor @macros/monitor.args --batch-hours 1 --out pipeline_out/batches
monrad-monitor @macros/monitor.args --diagnostics --out pipeline_out/monitor

# Telescope alignment calibration + hardware-drift monitor. By default fits
# ONE AlignmentCorrection per --interval-hours window (default 24, i.e. once
# per day) across the ENTIRE --telescope directory, each from that window's
# first --n-files (default 3) files, writes alignment_<label>.json per
# window, and appends to alignment_history.csv/.png (drift log). --date
# restricts to one day (or, under a sub-day --interval-hours, one window via
# YYYYMMDD_HHMMSS). Each JSON also records the window's true UTC coverage
# (utc_start_ns/utc_end_ns, from a constant DAQ-filename->UTC offset, since
# the label is a file-name/DAQ-local time). Feed a JSON back to
# monitor/multiprobe with --alignment to skip the in-run fit (saved --z-tel
# must match the run's; enforced on load). Or feed the whole --out DIRECTORY to
# --alignment for time-varying alignment: the driver switches the active
# correction per window as the stream crosses UTC boundaries (single file / one-
# file dir == static, unchanged).
monrad-align --telescope <tel_dir> --z-tel 0 400 800 --out pipeline_out/alignment
monrad-align --telescope <tel_dir> --z-tel 0 400 800 --interval-hours 6 --out pipeline_out/alignment
monrad-monitor @macros/monitor.args --alignment pipeline_out/alignment/alignment_<date>.json
monrad-monitor @macros/monitor.args --alignment pipeline_out/alignment  # DIR = time-varying
```

## Linting and formatting

This project uses Ruff for both linting and formatting. Always invoke
through `uv run`. When working with Ruff, invoke `/astral:ruff` to follow
Astral's recommended usage.

- Lint: `uv run ruff check .`
- Lint and auto-fix: `uv run ruff check --fix .`
- Format: `uv run ruff format .`
- There is **no Ruff configuration**: no `[tool.ruff]` section in
  `pyproject.toml`, no `ruff.toml`/`.ruff.toml`. Ruff runs on its defaults,
  and the tree is currently clean under them. Don't introduce a config
  section as a side effect of some other change.
- CI runs `ruff check .` and `ruff format --check .`; both must pass before a
  PR can merge. `.pre-commit-config.yaml` runs the same two hooks, but
  `pre-commit` is not in the `dev` group — it installs separately
  (`uv tool install pre-commit && pre-commit install`).

## Architecture

`DESIGN.md` is the authoritative algorithm reference. When code and `DESIGN.md` disagree, the code wins. Read §11 of `DESIGN.md` first — the synthetic end-to-end test described there is the intended starting point for new pipeline code.

### Source layout

```
src/monrad/                 # each stage is a domain package; its public API is
                            # re-exported from the package __init__.py
    decoders/        # low-level format readers
        header.py    # parse_header() (one file) + parse_header_run() — pass
                     # ANY one file of a run — over find_header_files()/
                     # parse_header_group() (a whole acquisition run, whose
                     # GPS frame may be split across *_headerNNN.txt siblings)
                     # + decode_ubx_tm2()
        gps.py       # GPSDecoder — reads *_GPS.bin
        position.py  # BinDecoder  — reads *.bin, reconstructs hits
    timing/          # stage 1: reconstruct_stream(), load_header_params(), find_file_pairs()
        reconstruct.py
    coincidence/     # stage 2: coincidence_stream()
        search.py
    reconstruction/  # stage 3: Hit, decode_position(), reconstruct_plane_candidates()
        hit.py        #   Hit, decode_position() + OR/centroid helpers
        candidates.py #   PlaneCandidate, reconstruct_plane_candidates()
    alignment/       # stage 4: AlignmentAccumulator, AlignmentCorrection, fit_telescope_alignment()
        accumulator.py
        io.py         #   save_alignment/load_alignment — AlignmentCorrection JSON (de)serialization
    pose/            # stage 5: PoseFitter, PoseResult, Coincidence, fit_probe_pose(), gate_and_fit()
        types.py      #   Coincidence, PoseResult, DecodeReport, GATE_ORDER
        optimize.py   #   fit_probe_pose() four-step optimizer + residual helpers
        fitter.py     #   PoseFitter streaming accumulator + _decode_cluster
        gating.py     #   gate_and_fit(): pre-fit geometric gates + pose fit in one call
        recovery.py   #   recover_ambiguous(): --recover-ambiguous second pass (DESIGN.md §8.9)
    synthetic/       # generate() — synthetic test-data generator
        generate.py
    diagnostics/     # --diagnostics figures 1-9 (funnel, decode tally, gate cuts, residuals,
                     #   probe plane, χ²(θ), χ²(z_p))
    monitor/         # probe-position monitoring drivers (resolution, timeseries, multiprobe)
                     #   batches.py: --batch-hours fixed-duration batches
                     #   align.py: monrad-align alignment calibration + drift monitor
                     #   diagnostics.py: WindowDiagnostics, per-window --diagnostics figures
```

### The five pipeline stages

| Stage | Input | Output |
|---|---|---|
| 1 — time reconstruction | `*_GPS.bin` + header per detector | `Iterator[(TimedEvent, PosRef)]` |
| 2 — coincidence search | n+1 `reconstruct_stream()` iterators | `Iterator[list[(det_id, TimedEvent, PosRef)]]` |
| 3 — position decoding | `PosRef` + `*.bin` paths | `list[Hit]` (one per plane) |
| 4 — telescope alignment | all telescope events | per-plane offsets/rotations (parallel to stages 2–3) |
| 5 — probe pose fit | coincidence events + `AlignmentCorrection` | `PoseResult`: `(t_x, t_y, θ, z_p)` + covariance |

Stages 1–3 share the same logic for telescope and probes; only the event selection differs. Stage 3 is a procedure called by both stage 4 (all telescope events) and stage 5 (coincidence survivors only).

### Streaming design

All stage boundaries are iterator boundaries — no stage accumulates a full
list before the next stage starts. Peak RAM is bounded (~1 s of events per
detector in stage 1; the 200 ns window in stage 2).

**Two-stream pattern for stages 4 + 5.** Stage 4 consumes *all* telescope
events; stage 5 consumes only coincident ones. Pass two independent
`reconstruct_stream()` calls — one to `AlignmentAccumulator`, one to
`coincidence_stream()`. Do **not** `itertools.tee` a single stream; the
telescope files are small and iterating them twice is cheaper than the
buffer `tee` would need.

### Tests

Per-stage tests: `tests/test_stage{1..5}.py`. Full streaming pipeline
(stages 1–5 end-to-end with a 512 MB memory bound):
`tests/test_pipeline_stream.py`. All tests use synthetic data from
`monrad.synthetic.generate()`; no real detector files are required.

### Key invariants to preserve

- **Integer nanoseconds throughout stage 1.** Use `f_local = (C_{k+1} − C_k) / Δsec` (measured PPS interval, not the nominal `f₀`) to absorb oscillator drift. Never use floats for `t_ns`.
- **`*.bin` rows come in blocks of 16** (one 80 ns acquisition window). By default each block is bitwise-OR'd across all 16 rows before hit reconstruction (`tot_thresh=1`). `decode_position(tot_thresh=N)` keeps only bits that fired in ≥ N rows — an intentional noise filter, not a bug. Row count must be a multiple of 16.
- **Events are paired with `*.bin` blocks by GEN, over the whole detector stream — not per file.** The DAQ rotates `*_GPS.bin` and `*.bin` independently, a few events apart (`*.bin` k+1 often starts with GPS file k's last block), so per-file counts need not match and index-within-file pairing is wrong. Concatenated, the event-GEN and block-GEN sequences coincide; `_BlockCursor` in `timing/reconstruct.py` walks the block stream independently and checks every pairing by GEN (resyncs ≤64 blocks ahead; drops an event with no block).
- **5-minute file boundaries are transparent.** `evt_seq`, the PPS chain, and 16-row blocks all continue across file boundaries. A block that straddles two `*.bin` files comes out as a `split_rows` PosRef.
- **GEN is 11-bit and wraps every 2048 events.** Always use the unwrapped `evt_seq` (monotonically assigned as events are encountered) for cross-file bookkeeping.

### Detector geometry

- Telescope: 3 planes, 99 channels per axis, 100 cm × 100 cm active area.
- Probe: 1 plane. Channel count is **not** known a priori and the active area is derived from it, not fixed: `probe_size_mm = n_probe_ch × 10`. `n_probe_ch` defaults to 40 (→ 400 mm), settable per probe via `--n-probe-ch`. The 400 mm × 400 mm probe is the main real hardware test device, so it is the default everywhere: `DEFAULT_N_PROBE_CH` in `monitor/io.py` (shared by `run_pipeline.py`, `monrad-monitor`, `monrad-multiprobe`) and `N_PROBE_DEFAULT` in `synthetic/generate.py` (used by `generate()` and the `resolution.py` study). It is still a default, not the hardware — other acquisitions include 30-channel (300 mm) probes, so check the decoded hit spread.
- Channel → coordinate: `coord_mm = (ch + 0.5) × 10 mm`, channel 0 at one physical edge.
- Fiber × ribbon encoding: `ch = N × ribbon_bit + fiber_bit` (both are LSB-indexed bit positions in the respective 10-bit half of the 20-bit X or Y field). `N` (fibers wired per ribbon channel) defaults to 10 but is configurable per probe via `n_fibers_per_ribbon`/`--fibers-per-ribbon`; the telescope is fixed at `N = 10`.
