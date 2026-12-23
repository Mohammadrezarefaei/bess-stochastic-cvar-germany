#!/usr/bin/env python3
"""Deterministic synthetic benchmark: MPC terminal SoC value comparison.

16 synthetic weekly windows, hourly resolution, 10 MW PV / 10 MWh, 5 MW
battery. PV, day-ahead prices, realised PV and realised imbalance prices are
all generated here from a fixed seed. This is a *simulation study of the
optimiser's behaviour*, not an empirical market backtest: the repo contains
no aligned PV/price/reBAP dataset (see DATA_SOURCES.md).

Usage:  python scripts/run_benchmark.py
Writes: results/benchmark_summary.csv, results/benchmark_terminal_value.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mpc import RollingHorizonMPC  # noqa: E402

SEED = 20261223
N_WEEKS = 16
HOURS_PER_WEEK = 168
TERMINAL_VALUES = [0.0, 50.0, 100.0]  # EUR/MWh
INVENTORY_REFERENCE_EUR_PER_MWH = 50.0
SOC_INIT = 0.5
E_NOM = 10.0


def synthetic_week(week: int):
    """One synthetic week: forecast PV, DA price, realised PV, realised imb."""
    rng = np.random.default_rng(SEED + week)
    h = np.arange(HOURS_PER_WEEK) % 24
    day = np.arange(HOURS_PER_WEEK) // 24
    cloudiness = rng.uniform(0.55, 1.0, size=7)[day]
    pv_forecast = np.clip(
        8.5 * np.exp(-((h - 13) ** 2) / 16.0) * cloudiness, 0.0, None)
    price_level = rng.uniform(55.0, 95.0)
    lambda_da = (
        price_level
        + 45.0 * np.exp(-((h - 19) ** 2) / 8.0)
        + 20.0 * np.exp(-((h - 8) ** 2) / 6.0)
        - 30.0 * np.exp(-((h - 13) ** 2) / 10.0) * cloudiness
        + rng.normal(0.0, 5.0, HOURS_PER_WEEK)
    )
    pv_realised = np.clip(
        pv_forecast * rng.normal(1.0, 0.12, HOURS_PER_WEEK), 0.0, None)
    # Realised imbalance price: AR(1) spread plus spikes, independent draw.
    innovations = rng.normal(0.0, 25.0, HOURS_PER_WEEK)
    spread = np.zeros(HOURS_PER_WEEK)
    for t in range(1, HOURS_PER_WEEK):
        spread[t] = 0.6 * spread[t - 1] + 0.8 * innovations[t]
    spikes = (rng.random(HOURS_PER_WEEK) < 0.02) * rng.normal(
        0.0, 150.0, HOURS_PER_WEEK)
    lambda_imb_realised = lambda_da + spread + spikes
    return pv_forecast, lambda_da, pv_realised, lambda_imb_realised


def pv_only_baseline(pv_forecast, lambda_da, pv_realised, lambda_imb_realised):
    """Nominate forecast PV, settle the forecast error at imbalance prices."""
    return float(np.sum(lambda_da * pv_forecast)
                 + np.sum(lambda_imb_realised * (pv_realised - pv_forecast)))


def main():
    weeks = [synthetic_week(w) for w in range(N_WEEKS)]
    baseline = sum(pv_only_baseline(*week) for week in weeks)
    rows = []
    for terminal_value in TERMINAL_VALUES:
        totals = dict(operating_pnl=0.0, degradation=0.0, efc=0.0,
                      window_end_soc=[], final_soc=[])
        for week_index, (pv_f, da, pv_r, imb_r) in enumerate(weeks):
            mpc = RollingHorizonMPC(
                {"dt": 1.0, "e_nom": E_NOM, "efc_max": 1.0,
                 "terminal_soc_value_eur_per_mwh": terminal_value},
                horizon_steps=24, step_steps=6, n_scenarios=20,
                seed=SEED + 1000 * week_index,
            )
            res = mpc.run(pv_f, da, soc_init=SOC_INIT,
                          realised_p_pv=pv_r, realised_lambda_imb=imb_r)
            totals["operating_pnl"] += res["operating_pnl_eur"]
            totals["degradation"] += res["degradation_cost_eur"]
            totals["efc"] += res["efc_used"]
            totals["window_end_soc"].append(res["mean_window_end_soc_mwh"])
            totals["final_soc"].append(res["soc_terminal_mwh"])
        mean_final_soc = float(np.mean(totals["final_soc"]))
        inventory_adjustment = INVENTORY_REFERENCE_EUR_PER_MWH * (
            mean_final_soc - SOC_INIT * E_NOM) * N_WEEKS
        rows.append({
            "terminal_soc_value_eur_per_mwh": terminal_value,
            "n_weeks": N_WEEKS,
            "operating_pnl_eur_total": round(totals["operating_pnl"], 2),
            "operating_pnl_eur_per_week": round(totals["operating_pnl"] / N_WEEKS, 2),
            "incremental_vs_pv_only_eur_total": round(
                totals["operating_pnl"] - baseline, 2),
            "pnl_plus_inventory_at_50_eur_total": round(
                totals["operating_pnl"] + inventory_adjustment, 2),
            "mean_window_end_soc_mwh": round(float(np.mean(totals["window_end_soc"])), 3),
            "mean_final_soc_mwh": round(mean_final_soc, 3),
            "efc_total": round(totals["efc"], 3),
            "degradation_cost_eur_total": round(totals["degradation"], 2),
            "data_basis": "synthetic (seeded simulation, not a market backtest)",
        })
        print(rows[-1])

    summary = pd.DataFrame(rows)
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(exist_ok=True)
    summary.to_csv(out_dir / "benchmark_summary.csv", index=False)
    print(f"PV-only baseline (16 synthetic weeks): EUR {baseline:,.2f}")
    print(f"Wrote {out_dir / 'benchmark_summary.csv'}")
    make_figure(summary, out_dir / "benchmark_terminal_value.png")
    print(f"Wrote {out_dir / 'benchmark_terminal_value.png'}")


def make_figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    x = summary["terminal_soc_value_eur_per_mwh"]
    ax1.bar(x.astype(str), summary["incremental_vs_pv_only_eur_total"] / 1000.0,
            color="#4C78A8", alpha=0.85)
    ax1.set_xlabel("Terminal SoC value (EUR/MWh)")
    ax1.set_ylabel("Incremental PnL vs PV-only (kEUR)")
    ax2 = ax1.twinx()
    ax2.plot(x.astype(str), summary["mean_window_end_soc_mwh"],
             color="#E45756", marker="o", linewidth=2)
    ax2.set_ylabel("Mean window-end SoC (MWh)")
    ax1.set_title("MPC terminal-value comparison\n(16 synthetic weeks, seeded)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
