"""Streamlit dashboard for the real-data backtest results.

Run:  pip install -r requirements-dev.txt && streamlit run app.py

Reads only the saved results files; it never re-runs the optimiser, so what
it shows is exactly what ``scripts/run_real_backtest.py`` produced.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def load_results(root=ROOT):
    summary = pd.read_csv(Path(root) / "results/real_backtest_summary.csv")
    daily = pd.read_csv(Path(root) / "results/real_backtest_daily.csv",
                        parse_dates=["date_utc"], index_col="date_utc")
    return summary, daily


def main():
    import streamlit as st

    st.set_page_config(page_title="PV-BESS stochastic MPC backtest",
                       layout="wide")
    st.title("Co-located PV-BESS in Germany: stochastic CVaR MPC backtest")
    st.caption(
        "10 MW PV (scaled national solar profile) + 5 MW/10 MWh battery. "
        "ENTSO-E day-ahead, solar and imbalance data. Backtest on historical "
        "prices, not revenue from a real plant.")
    summary, daily = load_results()
    strategies = st.multiselect(
        "Strategies", list(daily.columns),
        default=[c for c in daily.columns if "CVaR" in c or "PV-only" in c])
    if strategies:
        st.subheader("Cumulative operating PnL (EUR)")
        st.line_chart(daily[strategies].cumsum())
        st.subheader("Weekly PnL (EUR)")
        st.bar_chart(daily[strategies].resample("7D").sum())
    st.subheader("Summary")
    st.dataframe(summary, use_container_width=True)
    figure = ROOT / "results/real_backtest_2025.png"
    if figure.exists():
        st.image(str(figure), caption="Real-data backtest figure")


if __name__ == "__main__":
    main()
