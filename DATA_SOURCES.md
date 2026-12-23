# Data sources and provenance

## Real ENTSO-E dataset (data/real/monthly/, backtest year 2025)

Pulled 2026-12-23 from the ENTSO-E Transparency Platform REST API
(https://web-api.tp.entsoe.eu) in monthly chunks, quarter-hourly as
published, cached as 48 CSV files (4 series x 12 months). Reproduce with
`scripts/fetch_entsoe_data.py` and your own free API token in the
`ENTSO_E_TOKEN` environment variable. ENTSO-E data is published for reuse
with attribution to ENTSO-E; check the current Transparency Platform terms
before redistributing.

| Series | documentType | Domain | Notes |
|---|---|---|---|
| Day-ahead prices | A44 | DE-LU bidding zone 10Y1001A1001A82H | EUR/MWh. Documents carry hourly and quarter-hourly series; at shared timestamps the quarter-hourly price is kept. Period boundaries follow Berlin delivery days. |
| Actual solar generation | A75, processType A16, psrType B16 | DE-LU 10Y1001A1001A82H | National MW. |
| Day-ahead solar forecast | A69, processType A01, psrType B16 | DE-LU 10Y1001A1001A82H | National MW, step curve with night-time zeros omitted; forward-filled onto the quarter-hour grid. |
| Imbalance prices | A85 | Germany control area 10Y1001A1001A83F | EUR/MWh, single imbalance price. |

Coverage for 2025-01-01 to 2026-01-01 UTC (35,040 quarter-hours), as
reported in `results/real_backtest_coverage.json`: day-ahead 34,844 points
(196 step-curve omissions forward-filled), solar actual 34,979 points
(61 isolated missing quarter-hours linearly interpolated, longest gap
2 quarter-hours), solar forecast 19,741 published step points
forward-filled, imbalance 35,020 points (20 omissions forward-filled).
No long gaps exist in any series; the loader refuses to interpolate a
solar-actual gap longer than 8 quarter-hours.

PV scaling: national solar MW is scaled to a hypothetical 10 MW plant by
10 / 53,176.22 MW (the maximum national actual solar output in 2025), the
same factor for forecast and actual, so relative forecast error is
preserved. This is a scaled national profile, not a measured plant: it
smooths local cloud variability and understates plant-level forecast error.

The backtest aggregates quarter-hours to hourly means (8,760 hours).

## Files

### data/raw/day_ahead_prices.csv
- Content: day-ahead prices, Germany/Luxembourg bidding zone and neighbours, EUR/MWh.
- Resolution and period: 15 minutes, 1056 rows, 2026-08-18 00:00 to 2026-08-28 23:45 (11 days).
- Format: semicolon separator, UTF-8 with BOM, dates like "Aug 18, 2026 12:00 AM".
- Integrity: md5 af28dd88716d7972e88c7f3fb8b31051 (checked by tests/test_data_files.py).
- Original file name as downloaded: Day-ahead_prices_202608180000_202608290000_Quarterhour.csv
  (renamed in this repository).
- Source: SMARD. Exact page URL: TODO (fill in).
- Download date: TODO (fill in).
- Terms of use / licence: TODO (not checked).

### data/pv_profile_10mw_2026-08-06_15min.csv
- Content: one day (2026-08-06), 96 quarter-hours.
- Columns: timestamp, pv_national_mw, p_pv_mw, interval_hours.
- p_pv_mw = pv_national_mw * 10 / max(pv_national_mw); the maximum of pv_national_mw is
  41305.71 (unit as in the source file, not verified). This is a peak-normalised national
  profile scaled to a hypothetical 10 MW plant, not a measured plant output.
- Raw source file and derivation script: not in this repository. TODO (add them).
- Source and terms of use: TODO.

## Known limitations of the legacy files
- The legacy SMARD price period (18-28 Aug 2026) and PV day (6 Aug 2026) do not
  overlap. They are kept for provenance only; the real backtest uses the
  ENTSO-E dataset above.

## Synthetic data used by the benchmark and scenario generator

- `scenarios.generate_imbalance_scenarios` creates seeded synthetic
  imbalance prices (AR(1) spread around the day-ahead price plus spikes).
  These are **not** reBAP data. The real backtest instead bootstraps
  scenarios from historical ENTSO-E imbalance spreads.
- `scripts/run_benchmark.py` generates 16 synthetic weekly PV/price profiles
  from a fixed seed and writes `results/benchmark_summary.csv`. Every number
  in that file is a simulation result on synthetic data, not an empirical
  market backtest, and must be quoted with that caveat.
- `notebooks/legacy_colab_benchmark.ipynb` is the original Google Colab
  notebook (Drive paths, synthetic prices). It is kept for provenance only
  and is not reproducible as-is; use `scripts/run_benchmark.py` instead.
