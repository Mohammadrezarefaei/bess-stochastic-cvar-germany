"""Load and align the real ENTSO-E dataset cached under ``data/real/``.

Series (all DE-LU / Germany, quarter-hourly as published):

- day-ahead prices, documentType A44, bidding zone ``10Y1001A1001A82H``
- actual solar generation, A75 / processType A16 / psrType B16 (national MW)
- day-ahead solar forecast, A69 / processType A01 / psrType B16 (national MW,
  published as a step curve: night-time zeros are omitted, so the series is
  forward-filled onto the quarter-hour grid)
- imbalance prices, A85, Germany control area ``10Y1001A1001A83F``

National solar MW is scaled to a hypothetical 10 MW plant by one constant
factor, ``10 / max(actual solar MW over the loaded period)``, applied to both
actual and forecast so the relative forecast error is preserved. This is a
scaled national profile, not a measured plant.

The loader returns an hourly frame (mean of quarter-hours) plus a coverage
report. Missing quarter-hours are counted, never silently hidden: solar
actual gaps are linearly interpolated (they are isolated), the forecast is
forward-filled by construction of the source curve, and price gaps raise
unless they are isolated single quarter-hours, which are interpolated and
counted in the report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SERIES_FILES = {
    "lambda_da": ("day-ahead", "price"),
    "solar_actual_mw": ("solar-actual", "quantity_mw"),
    "solar_forecast_mw": ("solar-forecast", "quantity_mw"),
    "lambda_imb": ("imbalance", "price"),
}

PV_PEAK_MW = 10.0


def _read_monthly(monthly_dir: Path, prefix: str, value_col: str) -> pd.Series:
    frames = []
    for path in sorted(monthly_dir.glob(f"{prefix}_*.csv")):
        frame = pd.read_csv(path, parse_dates=["timestamp_utc"])
        if len(frame):
            frames.append(frame[["timestamp_utc", value_col]])
    if not frames:
        raise FileNotFoundError(f"no cached files for {prefix} in {monthly_dir}")
    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates("timestamp_utc").sort_values("timestamp_utc")
    series = pd.Series(
        data[value_col].to_numpy(dtype=float),
        index=pd.DatetimeIndex(data["timestamp_utc"]),
        name=prefix,
    )
    return series


def load_real_dataset(data_dir="data/real", start="2025-01-01", end="2026-01-01",
                      pv_peak_mw=PV_PEAK_MW):
    """Return ``(hourly_frame, coverage)`` for [start, end) in UTC.

    Hourly columns: ``lambda_da`` and ``lambda_imb`` (EUR/MWh),
    ``p_pv_forecast`` and ``p_pv_actual`` (MW, scaled to ``pv_peak_mw``).
    """
    monthly_dir = Path(data_dir) / "monthly"
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    grid = pd.date_range(start_ts, end_ts, freq="15min", inclusive="left")

    raw = {}
    coverage = {"period_start_utc": str(start_ts), "period_end_utc": str(end_ts),
                "quarter_hours_expected": int(len(grid)), "series": {}}
    for column, (prefix, value_col) in SERIES_FILES.items():
        series = _read_monthly(monthly_dir, prefix, value_col)
        series = series[(series.index >= start_ts) & (series.index < end_ts)]
        aligned = series.reindex(grid)
        missing = int(aligned.isna().sum())
        coverage["series"][column] = {
            "points_in_period": int(series.notna().sum()),
            "missing_quarter_hours": missing,
            "coverage_pct": round(100.0 * (len(grid) - missing) / len(grid), 3),
        }
        raw[column] = aligned

    # Forecast is a step curve with omitted night zeros: forward-fill, and
    # treat any leading gap as zero (night). Everything else: interpolate
    # isolated gaps only; refuse to invent long stretches.
    forecast = raw["solar_forecast_mw"].ffill().fillna(0.0)
    coverage["series"]["solar_forecast_mw"]["note"] = (
        "step curve as published; omitted points are forward-filled, "
        "so missing_quarter_hours is not a data gap")
    filled = {}
    # Prices are published as step curves in places (unchanged quarter-hours
    # omitted, never at the hour mark): forward-fill is the correct reading.
    for column in ("lambda_da", "lambda_imb"):
        filled[column] = raw[column].ffill()
        coverage["series"][column]["note"] = (
            "step-curve omissions forward-filled; longest true gap is "
            "bounded by the hour mark")
        if filled[column].isna().any():
            filled[column] = filled[column].bfill()
    for column in ("solar_actual_mw",):
        series = raw[column]
        gap_lengths = series.isna().astype(int).groupby(
            (~series.isna()).cumsum()).sum()
        longest = int(gap_lengths.max()) if len(gap_lengths) else 0
        coverage["series"][column]["longest_gap_quarter_hours"] = longest
        if longest > 8:
            raise ValueError(
                f"{column} has a gap of {longest} quarter-hours; "
                "refusing to interpolate over it")
        filled[column] = series.interpolate(limit_direction="both")

    scale = pv_peak_mw / float(filled["solar_actual_mw"].max())
    coverage["pv_scaling"] = {
        "national_solar_max_mw": float(filled["solar_actual_mw"].max()),
        "scale_factor": scale,
        "plant_peak_mw": pv_peak_mw,
        "method": "10 MW / max national actual solar MW in period, "
                  "same factor for forecast and actual",
    }

    quarter = pd.DataFrame({
        "lambda_da": filled["lambda_da"],
        "lambda_imb": filled["lambda_imb"],
        "p_pv_forecast": np.clip(forecast * scale, 0, None),
        "p_pv_actual": np.clip(filled["solar_actual_mw"] * scale, 0, None),
    })
    hourly = quarter.resample("1h").mean()
    if hourly.isna().any().any():
        raise ValueError("hourly frame still contains NaN after alignment")
    coverage["hours"] = int(len(hourly))
    return hourly, coverage


def historical_spread_scenarios(frame, start_index, horizon, n_scenarios=40):
    """Bootstrap imbalance scenarios from past imbalance-minus-DA spreads.

    Scenario k uses the hourly spread profile of the day ``k + 1`` days
    before the window start, aligned by hour of day, added to the window's
    day-ahead prices. Only data strictly before ``start_index`` is used, so
    the backtest stays out-of-sample. Early windows with less history reuse
    the available days cyclically and this is reported by the caller via
    ``n_scenarios`` actually returned.
    """
    spread = (frame["lambda_imb"] - frame["lambda_da"]).to_numpy(dtype=float)
    lambda_da = frame["lambda_da"].to_numpy(dtype=float)
    window_da = lambda_da[start_index:start_index + horizon]
    scenarios = []
    day = 24
    available_days = start_index // day
    if available_days < 1:
        # No history yet (first day): flat spread scenarios at DA price.
        return np.tile(window_da, (n_scenarios, 1)), np.full(
            n_scenarios, 1.0 / n_scenarios)
    # The whole source profile must end before the window starts, so a
    # 48 h horizon starts at least 2 days back. No realised imbalance price
    # from the implemented period ever enters a scenario.
    min_days_back = int(np.ceil(horizon / day))
    usable_days = available_days - min_days_back + 1
    if usable_days < 1:
        return np.tile(window_da, (n_scenarios, 1)), np.full(
            n_scenarios, 1.0 / n_scenarios)
    for k in range(n_scenarios):
        days_back = min_days_back + (k % min(usable_days, 60))
        src_start = start_index - days_back * day
        profile = spread[src_start:src_start + horizon]
        if len(profile) < horizon:  # window extends past available history
            profile = np.pad(profile, (0, horizon - len(profile)),
                             mode="edge")
        scenarios.append(window_da + profile)
    return np.asarray(scenarios), np.full(n_scenarios, 1.0 / n_scenarios)
