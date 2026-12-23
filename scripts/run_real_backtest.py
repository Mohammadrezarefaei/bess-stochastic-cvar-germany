#!/usr/bin/env python3
"""Real-data backtest on ENTSO-E German market data (default: 2025).

Plant: 10 MW PV (scaled national solar profile, see real_data.py) plus a
5 MW / 10 MWh battery, hourly resolution, grid charging permitted unless a
strategy says otherwise. Settlement is against realised PV and realised
imbalance prices; imbalance scenarios for the stochastic strategies are
bootstrapped from historical imbalance-minus-day-ahead spreads strictly
before each decision day, so nothing realised leaks into a decision.

Strategies: PV-only baseline, deterministic MPC, stochastic CVaR MPC at
terminal SoC values 0/50/100 EUR/MWh, stochastic CVaR MPC without grid
charging, and a perfect-foresight LP-relaxation upper bound (full period,
realised PV and prices known, binaries relaxed: a bound, not a schedule).

This is a backtest on historical prices with a scaled PV profile. It is not
revenue from a real plant: no intraday trading, no balancing-market bids,
no fees, taxes or availability losses are modelled.

Usage:  python scripts/run_real_backtest.py [--quick]
Writes: results/real_backtest_summary.csv, results/real_backtest_daily.csv,
        results/real_backtest_coverage.json, results/real_backtest_2025.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid_bess_optimization import HybridBESSModel, degradation_cost  # noqa: E402
from mpc import RollingHorizonMPC  # noqa: E402
from real_data import historical_spread_scenarios, load_real_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOC_INIT = 0.5
E_NOM = 10.0
PV_MW = 10.0
HORIZON = 48
STEP = 24
N_SCENARIOS = 40
INVENTORY_REFERENCE = 50.0  # EUR/MWh, for inventory-adjusted PnL

BASE_CONFIG = {
    "dt": 1.0, "e_nom": E_NOM, "p_ch_max": 5.0, "p_dis_max": 5.0,
    "p_grid_max": 15.0, "max_imbalance_mw": 1.0, "efc_max": 2.0,
    "allow_grid_charging": True,
}


def pv_only(frame):
    """Nominate forecast PV, settle forecast error at imbalance prices."""
    pnl_steps = (frame["lambda_da"] * frame["p_pv_forecast"]
                 + frame["lambda_imb"]
                 * (frame["p_pv_actual"] - frame["p_pv_forecast"])).to_numpy()
    return {
        "pnl_per_step_eur": pnl_steps,
        "p_da": frame["p_pv_forecast"].to_numpy(),
        "p_grid": frame["p_pv_actual"].to_numpy(),
        "p_ch": np.zeros(len(frame)), "p_dis": np.zeros(len(frame)),
        "soc_mwh": np.full(len(frame), SOC_INIT * E_NOM),
        "degradation_cost_eur": 0.0, "efc_used": 0.0,
        "soc_terminal_mwh": SOC_INIT * E_NOM,
        "mean_window_end_soc_mwh": SOC_INIT * E_NOM,
    }


def run_mpc(frame, terminal_value, stochastic, grid_charging=True):
    config = dict(BASE_CONFIG,
                  terminal_soc_value_eur_per_mwh=float(terminal_value),
                  allow_grid_charging=grid_charging,
                  beta=0.20 if stochastic else 0.0,
                  alpha_cvar=0.95)
    provider = None
    if stochastic:
        provider = lambda start, window_da: historical_spread_scenarios(  # noqa: E731
            frame, start, len(window_da), n_scenarios=N_SCENARIOS)
    # Annual warranty-style budget: at most 1 EFC per day implemented.
    efc_budget = len(frame) / 24.0
    mpc = RollingHorizonMPC(config, horizon_steps=HORIZON, step_steps=STEP,
                            n_scenarios=1, seed=42, scenario_provider=provider,
                            efc_budget_total=efc_budget)
    if not stochastic:
        # Deterministic MPC: one scenario at the historical mean imbalance
        # spread of the same bootstrap pool the stochastic strategy uses.
        def deterministic_provider(start, window_da):
            scenarios, _ = historical_spread_scenarios(
                frame, start, len(window_da), n_scenarios=N_SCENARIOS)
            return scenarios.mean(axis=0, keepdims=True), np.array([1.0])
        mpc.scenario_provider = deterministic_provider
    result = mpc.run(frame["p_pv_forecast"].to_numpy(),
                     frame["lambda_da"].to_numpy(), soc_init=SOC_INIT,
                     realised_p_pv=frame["p_pv_actual"].to_numpy(),
                     realised_lambda_imb=frame["lambda_imb"].to_numpy())
    for key in ("p_da", "p_ch", "p_dis", "soc_mwh", "p_grid",
                "pnl_per_step_eur"):
        result[key] = np.asarray(result[key], dtype=float)
    return result


def perfect_foresight_bound(frame):
    """Full-period LP relaxation with realised PV/prices: an upper bound."""
    lambda_da = frame["lambda_da"].to_numpy()
    config = dict(BASE_CONFIG,
                  p_pv=frame["p_pv_actual"].to_numpy(),
                  lambda_da=lambda_da,
                  # Realised imbalance prices known: the bound may also use
                  # the same 1 MW imbalance band with perfect knowledge, so
                  # it truly dominates every causal strategy. It is loose
                  # precisely because imbalance spikes are unforecastable.
                  lambda_imb=frame["lambda_imb"].to_numpy()[np.newaxis, :],
                  pi_s=np.array([1.0]), soc_init=SOC_INIT, beta=0.0,
                  efc_max=len(frame) / 24.0,
                  terminal_soc_target=SOC_INIT, relax_binaries=True)
    model = HybridBESSModel(config)
    result = model.solve()
    p_dis = np.asarray(result["p_dis"])
    pnl_steps = (lambda_da * np.asarray(result["p_da"])
                 + frame["lambda_imb"].to_numpy()
                 * (np.asarray(result["p_grid"]) - np.asarray(result["p_da"])))
    deg = degradation_cost(p_dis, 1.0, model.c_deg, model.e_deg_cap)
    if p_dis.sum() > 0:
        pnl_steps = pnl_steps - deg * p_dis / p_dis.sum()
    return {
        "pnl_per_step_eur": pnl_steps,
        "p_da": np.asarray(result["p_da"]),
        "p_grid": np.asarray(result["p_grid"]),
        "p_ch": np.asarray(result["p_ch"]), "p_dis": p_dis,
        "soc_mwh": np.asarray(result["soc"]),
        "degradation_cost_eur": float(deg),
        "efc_used": float(p_dis.sum() / E_NOM),
        "soc_terminal_mwh": float(result["soc_terminal_mwh"]),
        "mean_window_end_soc_mwh": float(np.mean(result["soc"])),
    }


def summarise(name, result, frame, baseline_pnl):
    pnl_steps = np.asarray(result["pnl_per_step_eur"], dtype=float)
    pnl = float(pnl_steps.sum())
    daily = pd.Series(pnl_steps, index=frame.index).resample("1D").sum()
    weekly = daily.resample("7D").sum()
    exported = float(np.clip(result["p_grid"], 0, None).sum())
    # Capture price: operating revenue before degradation per exported MWh.
    da_revenue = pnl + float(result["degradation_cost_eur"])
    nominated = exported
    inventory_adj = INVENTORY_REFERENCE * (
        float(result["soc_terminal_mwh"]) - SOC_INIT * E_NOM)
    return {
        "strategy": name,
        "operating_pnl_eur": round(pnl, 2),
        "incremental_vs_pv_only_eur": round(pnl - baseline_pnl, 2),
        "incremental_eur_per_mw_pv": round((pnl - baseline_pnl) / PV_MW, 2),
        "pnl_plus_inventory_at_50_eur": round(pnl + inventory_adj, 2),
        "capture_price_eur_per_mwh": round(da_revenue / nominated, 2)
        if nominated > 0 else None,
        "baseload_eur_per_mwh": round(float(frame["lambda_da"].mean()), 2),
        "exported_mwh": round(exported, 1),
        "efc_total": round(float(result["efc_used"]), 2),
        "degradation_cost_eur": round(float(result["degradation_cost_eur"]), 2),
        "mean_soc_mwh": round(float(np.mean(result["soc_mwh"])), 3),
        "terminal_soc_mwh": round(float(result["soc_terminal_mwh"]), 3),
        "worst_week_pnl_eur": round(float(weekly.min()), 2),
        "best_week_pnl_eur": round(float(weekly.max()), 2),
        "negative_price_hours": int((frame["lambda_da"] < 0).sum()),
    }, daily


def make_figure(daily_by_strategy, summary, frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    baseline_daily = daily_by_strategy["PV-only (no battery)"]
    for name, daily in daily_by_strategy.items():
        style = {"linewidth": 2.2} if "CVaR" in name and "50" in name \
            else {"linewidth": 1.4, "alpha": 0.85}
        if "upper bound" in name:
            style = {"linewidth": 1.4, "linestyle": "--", "color": "grey"}
        ax1.plot(daily.index, daily.cumsum() / 1000.0, label=name, **style)
    ax1.set_ylabel("Cumulative operating PnL (kEUR)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8, ncol=2)
    best = "Stochastic CVaR MPC, terminal 50 EUR/MWh"
    weekly_incremental = (daily_by_strategy[best] - baseline_daily) \
        .resample("7D").sum() / 1000.0
    colours = ["#2ca02c" if v >= 0 else "#d62728"
               for v in weekly_incremental]
    ax2.bar(weekly_incremental.index, weekly_incremental, width=6,
            color=colours, alpha=0.85)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Weekly incremental PnL\nvs PV-only (kEUR)")
    ax2.grid(alpha=0.3)
    period = f"{frame.index[0].date()} to {frame.index[-1].date()} (UTC, hourly)"
    fig.suptitle(
        "Co-located 10 MW PV + 5 MW/10 MWh BESS, Germany: real-data backtest\n"
        f"ENTSO-E day-ahead, solar and imbalance data, {period}. "
        "Backtest, not real plant revenue.",
        fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="first 35 days only, for smoke-testing")
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-01-01")
    args = parser.parse_args()

    frame, coverage = load_real_dataset(ROOT / "data/real",
                                        start=args.start, end=args.end)
    if args.quick:
        frame = frame.iloc[: 35 * 24]
    print(f"Loaded {len(frame)} hours, "
          f"{frame.index[0]} to {frame.index[-1]}")
    print(json.dumps(coverage, indent=2))

    strategies = [
        ("PV-only (no battery)", lambda: pv_only(frame)),
        ("Deterministic MPC, terminal 50 EUR/MWh",
         lambda: run_mpc(frame, 50, stochastic=False)),
        ("Stochastic CVaR MPC, terminal 0 EUR/MWh",
         lambda: run_mpc(frame, 0, stochastic=True)),
        ("Stochastic CVaR MPC, terminal 50 EUR/MWh",
         lambda: run_mpc(frame, 50, stochastic=True)),
        ("Stochastic CVaR MPC, terminal 100 EUR/MWh",
         lambda: run_mpc(frame, 100, stochastic=True)),
        ("Stochastic CVaR MPC, terminal 50, no grid charging",
         lambda: run_mpc(frame, 50, stochastic=True, grid_charging=False)),
        ("Perfect-foresight LP upper bound",
         lambda: perfect_foresight_bound(frame)),
    ]
    rows, daily_by_strategy, results = [], {}, {}
    baseline_pnl = None
    # Per-strategy cache keyed by a fingerprint of the input frame, so a
    # crashed or interrupted run resumes instead of recomputing for
    # ~15 minutes. Delete results/cache_*.npz to force a clean recompute.
    fingerprint = float(frame.to_numpy().sum()) + len(frame)
    for name, runner in strategies:
        started = time.time()
        slug = "".join(c if c.isalnum() else "_" for c in name.lower())
        cache_path = ROOT / "results" / f"cache_{slug}.npz"
        result = None
        if cache_path.exists() and not args.quick:
            cached = np.load(cache_path)
            if float(cached["fingerprint"]) == fingerprint:
                result = {k: cached[k] for k in cached.files
                          if k != "fingerprint"}
                for key in ("degradation_cost_eur", "efc_used",
                            "soc_terminal_mwh", "mean_window_end_soc_mwh"):
                    result[key] = float(result[key])
                print(f"{name}: loaded from cache")
        if result is None:
            result = runner()
            if not args.quick:
                np.savez(cache_path, fingerprint=fingerprint,
                         **{k: np.asarray(v, dtype=float) for k, v in
                            result.items()
                            if k in ("p_da", "p_ch", "p_dis", "soc_mwh",
                                     "p_grid", "pnl_per_step_eur",
                                     "degradation_cost_eur", "efc_used",
                                     "soc_terminal_mwh",
                                     "mean_window_end_soc_mwh")})
        results[name] = result
        if baseline_pnl is None:
            baseline_pnl = float(np.sum(result["pnl_per_step_eur"]))
        row, daily = summarise(name, result, frame, baseline_pnl)
        rows.append(row)
        daily_by_strategy[name] = daily
        print(f"{name}: PnL EUR {row['operating_pnl_eur']:,.0f} "
              f"(incremental {row['incremental_vs_pv_only_eur']:+,.0f}) "
              f"[{time.time() - started:.0f}s]")

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "real_backtest_summary.csv", index=False)
    daily_frame = pd.DataFrame(daily_by_strategy)
    daily_frame.index.name = "date_utc"
    daily_frame.to_csv(out_dir / "real_backtest_daily.csv")
    with open(out_dir / "real_backtest_coverage.json", "w") as handle:
        json.dump(coverage, handle, indent=2)
    make_figure(daily_by_strategy, summary, frame,
                out_dir / "real_backtest_2025.png")
    print(summary.to_string(index=False))
    print(f"Wrote results to {out_dir}")


if __name__ == "__main__":
    main()
