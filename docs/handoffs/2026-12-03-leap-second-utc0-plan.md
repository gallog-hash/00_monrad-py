# Plan: make `utc0` real UTC (GPS→UTC leap-second correction)

Status: DONE on branch `fix/leap-second-utc0` (2026-12-03), with option
4(a) (`time_scale` field). Real-data check: 25 header runs across `data/`,
01_data_2026, testMili, Militello and darkroom all move `utc0` by exactly
−18 s; none is rejected. Stage 1 is linear in `utc0`, so every `t_ns` moves
by the same 18 s and pose fits are unchanged; the per-run monitor
before/after comparison below was not run.
Base: branch off `fix/header-tm2-validation` (commit `1698118`), or off `main`
once that branch is merged — this plan assumes its changes (TM2 validation,
sub-ms in `timeR`, `gps_time` rename, ns labels) are present.

## Problem

`decode_ubx_tm2` builds `timeR`/`timeF` as `GPS_EPOCH + week + TOW + sub-ms`.
The BuS_Tracker receivers report TIM-TM2 on the **GNSS time base**
(flags `0xCD`: bits 3-4 = 1), so that is **GPS time**, 18 s ahead of UTC
since 2017-01-01. `load_header_params` (`timing/reconstruct.py:~403`) feeds
`timeR` straight into `utc0`, so every `TimedEvent.t_ns`, every monitor
time-series timestamp, and every alignment `utc_start_ns`/`utc_end_ns` is
GPS time labelled as UTC.

Not affected: anything relative between detectors (coincidence Δt, window
membership, PPS chain) — all detectors carry the same 18 s.

Real example (darkroom_20261203/muon-probe-16): frame decodes to
13:38:42.186063 GPS = **13:38:24.186063 UTC**.

## Design

Keep `timeR`/`timeF` as the raw frame time (unchanged, so existing tests and
`print_header_info` stay meaningful). Add UTC fields alongside.

### 1. `src/monrad/decoders/header.py`

- Add a leap-second table and helper:
  ```python
  # (UTC instant the offset took effect, GPS-UTC seconds). IERS Bulletin C.
  _GPS_UTC_OFFSETS = [
      (datetime(1981, 7, 1), 1), (datetime(1982, 7, 1), 2),
      (datetime(1983, 7, 1), 3), (datetime(1985, 7, 1), 4),
      (datetime(1988, 1, 1), 5), (datetime(1990, 1, 1), 6),
      (datetime(1991, 1, 1), 7), (datetime(1992, 7, 1), 8),
      (datetime(1993, 7, 1), 9), (datetime(1994, 7, 1), 10),
      (datetime(1996, 1, 1), 11), (datetime(1997, 7, 1), 12),
      (datetime(1999, 1, 1), 13), (datetime(2006, 1, 1), 14),
      (datetime(2009, 1, 1), 15), (datetime(2012, 7, 1), 16),
      (datetime(2015, 7, 1), 17), (datetime(2017, 1, 1), 18),
  ]
  def gps_utc_offset(gps_time: datetime) -> timedelta: ...
  def gps_to_utc(gps_time: datetime) -> datetime: ...
  ```
  Lookup: the largest offset `n` whose effective date `d` satisfies
  `gps_time - n s >= d` (compare in UTC, not GPS). Before 1981-07-01 → 0.
  Comment that a new IERS leap second needs a new row (none announced as of
  2026-12; leap seconds are due to be abolished by 2035).
- In `decode_ubx_tm2`, decode `time_base = (flags >> 3) & 0x3` and return it
  as `"timeBase"` (`"receiver"|"GNSS"|"UTC"`).
  - `1` (GNSS) → `utcR = gps_to_utc(timeR)`, same for `utcF`. Assume the GNSS
    is GPS (u-blox default; document the assumption — a GLONASS/BeiDou time
    grid would need a different offset, not seen on our hardware).
  - `2` (UTC) → `utcR = timeR` (already UTC).
  - `0` (receiver) or `3` (reserved) → raise `ValueError` (no defined
    relation to UTC). Same "never decode an untrusted timestamp" stance as
    the existing checks.
- `print_header_info`: print both lines, e.g.
  `rising GPS : ...` / `rising UTC : ...`, plus the time base. Relabel the
  current "time (frame time base)" lines accordingly.
- Module/function docstrings: state `timeR` = frame time base, `utcR` = UTC.

### 2. `src/monrad/timing/reconstruct.py` — `load_header_params`

- Use `tm2["utcR"]` instead of `tm2["timeR"]` for `utc0_raw`.
- The whole-second snap stays as is (it still checks `towSubMsR`). The leap
  offset is a whole number of seconds, so snapping before or after the
  correction gives the same result — note this in the comment.
- Docstring at `:~365` already says "UTC time of the TIMEPULSE rising edge";
  it becomes true.

### 3. `src/monrad/synthetic/generate.py` — `_make_ubx_tm2(utc, ...)`

It receives a UTC instant but currently writes it as GPS week/TOW. Convert
first: `gps = utc + gps_utc_offset_for_utc(utc)` (add a small inverse helper,
or compute via the table by UTC date) and encode `gps`. Then synthetic
round-trips stay exact: `tests/test_stage1.py:152` (`utc0 == _START_UTC`)
must keep passing **unchanged** — it is the regression guard for the
generator/decoder pair. If it fails, one side is wrong.

### 4. `monrad-align` / alignment JSONs — no code change, but note it

`_daq_utc_offset` (`monitor/align.py:255`) = file-name time − `utc0`, and
`utc_start_ns = label − offset`. When `utc0` moves −18 s the offset moves
+18 s and `utc_start_ns` moves −18 s, consistently with event `t_ns`. So a
run that both writes and reads alignments under the new code is
self-consistent.

**Mixing** pre-fix JSONs (GPS-keyed) with post-fix monitor runs (UTC `t_ns`)
puts every schedule boundary 18 s late: the previous window's correction is
used for 18 s after each switch. Negligible for 24 h / 6 h windows, but
silent. Options (pick one in the execute session; recommend (a)):
  a. Add `"time_scale": "UTC"` to `save_alignment` payloads. In
     `load_alignment_schedule`, a file without it is pre-fix: subtract 18 s
     from its `utc_start_ns`/`utc_end_ns` (and log once). Schema stays
     `monrad-alignment/1`, backward-compatible.
  b. Do nothing and say "regenerate alignment JSONs" in README/changelog.

Also update `README.md:299` and `alignment/io.py` docstrings that say
"GPS-UTC" — the times become UTC.

### 5. Docs

- `README.md:73`: `gps_frame["timeR"]` comment → frame time base; add
  `gps_frame["utcR"]` as the UTC one.
- `DESIGN.md`: wherever stage 1 says `utc0` comes from the header TM2,
  mention the leap-second correction (grep `TM2`, `utc0`).
- `CLAUDE.md` command block mentions "constant DAQ-filename->GPS-UTC
  offset" for monrad-align → "DAQ-filename→UTC offset".

## Tests (`tests/test_decoders_header.py` unless noted)

1. Real frame → UTC: probe-16 payload (`_tm2_payload()` default, flags
   `0xCD`) → `utcR == datetime(2026, 12, 3, 13, 38, 24, 186063)`;
   `timeR` unchanged at 13:38:42.186063.
2. Time base UTC (flags with bits 3-4 = 2, e.g. `0xD5`): `utcR == timeR`.
3. Time base receiver (`0xC5`) and reserved (`0xDD`) → `ValueError`.
4. `gps_utc_offset` boundaries: 2017-01-01 00:00:16.5 GPS (= 2016-12-31
   23:59:59.5 UTC) gives 17; 00:00:18 GPS (= 2017-01-01 00:00:00 UTC)
   gives 18; a 2021 date gives 18; 1980-01-06 gives 0. Don't test
   00:00:17.x GPS: that is the inserted leap second (UTC 23:59:60), which a
   `datetime` cannot represent — document that it maps to 00:00:00.x UTC.
5. `load_header_params` end-to-end: the existing `TestGpsLayouts` /
   `TestUtc0SubMicrosecondEdge` expectations change by −18 s. Move the
   pinned `FRAME_UTC0` / `SPLIT_FRAME_UTC0` constants back 18 s, and the
   two hard-coded datetimes in `TestUtc0SubMicrosecondEdge` to
   `13:38:25` / `13:38:24`.
6. Synthetic round trip: `tests/test_stage1.py:152` unchanged (see §3).
7. If option 4(a): `tests/test_alignment_schedule.py` — a JSON without
   `time_scale` is shifted −18 s; one with `"UTC"` is not.

Then full `uv run pytest` (~22 min), `uv run ruff check .`,
`uv run ruff format --check .`.

## Real-data verification

1. `monrad-decode-header` on the three darkroom_20261203 headers: UTC lines
   must read telescope-17 13:38:08.835349, probe-16 13:38:24.186063,
   probe-15 13:38:38.476613.
2. On a dataset with existing outputs (e.g. `data/0_testLab_20210723`):
   run `monrad-monitor` before/after; pose results must be identical and
   every timestamp exactly 18 s earlier. Any other difference = bug.

## Out of scope

- DST change mid-acquisition breaking the constant `_daq_utc_offset`
  (separate known limitation).
- Making datetimes timezone-aware across the codebase.
