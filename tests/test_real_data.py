"""Real-data loader, scenario bootstrap and backtest accounting tests."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from real_data import historical_spread_scenarios, load_real_dataset  # noqa: E402
from scripts.run_real_backtest import pv_only, summarise  # noqa: E402


def _write_monthly(root, prefix, value_col, series):
    monthly = root / "monthly"
    monthly.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"timestamp_utc": series.index,
                          value_col: series.to_numpy()})
    frame.to_csv(monthly / f"{prefix}_2025-01.csv", index=False)


@pytest.fixture()
def tiny_dataset(tmp_path):
    grid = pd.date_range("2025-01-01", periods=8 * 96, freq="15min", tz="UTC")
    hours = (grid.hour + grid.minute / 60).to_numpy()
    solar = np.clip(20000 * np.exp(-((hours - 12) ** 2) / 8), 0, None)
    _write_monthly(tmp_path, "day-ahead", "price",
                   pd.Series(80 + 20 * np.sin(hours), index=grid))
    actual = pd.Series(solar, index=grid)
    actual.iloc[100] = np.nan  # one isolated missing quarter-hour
    _write_monthly(tmp_path, "solar-actual", "quantity_mw",
                   actual.dropna())
    # Forecast as ENTSO-E publishes it: step curve, night zeros omitted.
    forecast = pd.Series(solar * 0.95, index=grid)
    forecast = forecast[(forecast > 1) | (forecast.index.hour == 0)]
    _write_monthly(tmp_path, "solar-forecast", "quantity_mw", forecast)
    _write_monthly(tmp_path, "imbalance", "price",
                   pd.Series(90 + 30 * np.cos(hours), index=grid))
    return tmp_path


def test_loader_aligns_scales_and_reports_coverage(tiny_dataset):
    frame, coverage = load_real_dataset(
        tiny_dataset, start="2025-01-01", end="2025-01-09")
    assert len(frame) == 8 * 24
    assert not frame.isna().any().any()
    # Scaled to a 10 MW peak plant.
    # Quarter-hour peak scales to 10 MW; the hourly mean peak is below it.
    assert 9.5 < frame["p_pv_actual"].max() <= 10.0
    assert frame["p_pv_forecast"].max() < frame["p_pv_actual"].max()
    assert coverage["series"]["solar_actual_mw"][
        "missing_quarter_hours"] == 1
    assert coverage["pv_scaling"]["plant_peak_mw"] == 10.0


def test_loader_refuses_long_gaps(tiny_dataset):
    monthly = tiny_dataset / "monthly"
    frame = pd.read_csv(monthly / "solar-actual_2025-01.csv")
    frame.drop(frame.index[50:80]).to_csv(
        monthly / "solar-actual_2025-01.csv", index=False)
    with pytest.raises(ValueError, match="gap"):
        load_real_dataset(tiny_dataset, start="2025-01-01", end="2025-01-09")


def test_spread_scenarios_use_only_past_data():
    index = pd.date_range("2025-01-01", periods=30 * 24, freq="1h", tz="UTC")
    frame = pd.DataFrame({
        "lambda_da": np.full(len(index), 100.0),
        # Spread encodes the day number so leakage is detectable.
        "lambda_imb": 100.0 + (np.arange(len(index)) // 24),
    }, index=index)
    start = 20 * 24
    scenarios, probs = historical_spread_scenarios(frame, start, 48,
                                                   n_scenarios=10)
    assert scenarios.shape == (10, 48)
    assert probs.sum() == pytest.approx(1.0)
    # Every spread used must come from days ending before day 20.
    assert scenarios.max() - 100.0 <= 19
    assert scenarios.min() - 100.0 >= 0


def test_pv_only_accounting_identity():
    index = pd.date_range("2025-01-01", periods=48, freq="1h", tz="UTC")
    frame = pd.DataFrame({
        "lambda_da": np.full(48, 100.0),
        "lambda_imb": np.full(48, 150.0),
        "p_pv_forecast": np.full(48, 4.0),
        "p_pv_actual": np.full(48, 5.0),
    }, index=index)
    result = pv_only(frame)
    # 48 * (100*4 + 150*1) = 26,400
    assert result["pnl_per_step_eur"].sum() == pytest.approx(26400.0)
    row, daily = summarise("PV-only (no battery)", result, frame, 26400.0)
    assert row["incremental_vs_pv_only_eur"] == 0.0
    # Revenue 26,400 EUR over 240 exported MWh.
    assert row["capture_price_eur_per_mwh"] == pytest.approx(110.0)
    assert daily.sum() == pytest.approx(26400.0)


def test_relax_binaries_is_an_upper_bound():
    from hybrid_bess_optimization import HybridBESSModel
    rng = np.random.default_rng(3)
    T = 24
    da = 80 + 40 * np.sin(np.arange(T) / 24 * 2 * np.pi) + rng.normal(0, 3, T)
    pv = np.clip(8 * np.exp(-((np.arange(T) - 13) ** 2) / 16), 0, None)
    base = dict(dt=1.0, p_pv=pv, lambda_da=da,
                lambda_imb=da[np.newaxis, :], pi_s=np.array([1.0]),
                soc_init=0.5, beta=0.0, allow_grid_charging=True,
                p_grid_max=15.0, max_imbalance_mw=1.0)
    milp = HybridBESSModel(base).solve()
    relaxed = HybridBESSModel(dict(base, relax_binaries=True)).solve()
    assert relaxed["expected_pnl"] >= milp["expected_pnl"] - 1e-6


def test_mpc_scenario_provider_and_pnl_accounting():
    from mpc import RollingHorizonMPC
    T = 72
    da = 80 + 40 * np.sin(np.arange(T) / 24 * 2 * np.pi)
    pv = np.clip(8 * np.exp(-(((np.arange(T) % 24) - 13) ** 2) / 16), 0, None)
    calls = []

    def provider(start, window_da):
        calls.append(start)
        return (np.tile(window_da + 10.0, (3, 1)),
                np.full(3, 1.0 / 3))

    mpc = RollingHorizonMPC(
        {"dt": 1.0, "allow_grid_charging": True, "p_grid_max": 15.0,
         "max_imbalance_mw": 1.0},
        horizon_steps=48, step_steps=24, scenario_provider=provider)
    result = mpc.run(pv, da, soc_init=0.5, realised_p_pv=pv,
                     realised_lambda_imb=da + 10.0)
    assert calls == [0, 24, 48]
    assert sum(result["pnl_per_step_eur"]) == pytest.approx(
        result["operating_pnl_eur"], abs=1e-6)
