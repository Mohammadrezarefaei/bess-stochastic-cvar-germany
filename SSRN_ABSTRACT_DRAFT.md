# Revised SSRN abstract draft (file only, not submitted)

Title: Stochastic MILP Optimization for Co-Located PV-BESS Assets: Managing
Imbalance Tail Risks via CVaR and Piecewise Degradation in the German Power
Market

Abstract: We present a scenario-based mixed-integer linear program for the
day-ahead nomination and dispatch of a co-located photovoltaic and battery
energy storage plant in the German power market. The objective blends
expected profit with a CVaR term on imbalance settlement risk, includes
piecewise-linear throughput degradation cost and an equivalent-full-cycle
budget, and is embedded in a rolling-horizon model predictive control scheme
with a terminal state-of-charge value. We backtest the approach on real
ENTSO-E data for the full year 2025 (day-ahead prices, solar generation and
forecast, imbalance prices; hourly), for a 10 MW PV plant represented by the
national solar profile scaled to 10 MW peak and a 5 MW / 10 MWh battery.
Imbalance scenarios are bootstrapped from historical imbalance spreads
strictly before each decision day, and settlement uses realised PV and
imbalance prices. PV-only operation captures 44.26 EUR/MWh against an
89.57 EUR/MWh baseload average, illustrating solar cannibalisation. The
stochastic CVaR MPC raises operating profit from EUR 617,657 to
EUR 901,772 (+EUR 284,116 versus PV-only) and capture price to
63.56 EUR/MWh, with positive weekly incremental profit in every week.
Deterministic MPC earns slightly more in expectation, indicating that the
CVaR term prices tail protection rather than creating expected profit.
Terminal SoC value has a second-order effect on real data. Results are a
backtest with a scaled PV profile, without intraday trading, balancing
market participation, fees or grid charges, and are not revenue from a real
plant.

Keywords: battery energy storage, stochastic optimisation, CVaR, model
predictive control, imbalance risk, solar cannibalisation, German power
market
