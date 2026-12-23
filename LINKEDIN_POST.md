# LinkedIn post draft (not posted)

Attach: `results/real_backtest_2025.png`

---

Solar cannibalisation in one number: in Germany in 2025, baseload day-ahead
power averaged 89.57 EUR/MWh, but a PV plant selling its forecast captured
only 44.26 EUR/MWh. There were 480 negative-price hours.

I backtested what a co-located battery does to that capture price. Setup:
10 MW PV (national solar profile scaled to 10 MW peak) plus a 5 MW / 10 MWh
BESS, full year 2025, hourly, real ENTSO-E day-ahead, solar and imbalance
data. Settlement against realised PV and realised imbalance prices.
Imbalance scenarios for the stochastic model are bootstrapped from historical
imbalance spreads before each decision day, so nothing realised leaks into a
decision.

Results (operating PnL, degradation cost included):
PV-only: EUR 617,657
Stochastic CVaR MPC: EUR 901,772, so +EUR 284,116 versus PV-only
Capture price: 44.26 to 63.56 EUR/MWh
Weekly incremental PnL versus PV-only was positive in every week of 2025.

The honest part: deterministic MPC earned slightly more than the stochastic
CVaR variants. In this backtest the CVaR term bought tail protection at a
small expected-PnL cost. It did not create money. And terminal SoC value,
which mattered a lot in my synthetic benchmark, barely moved the result on
real data, because real price spreads dominate the inventory value.

Caveats, because they matter: scaled national PV profile, not a measured
plant. No intraday trading, no balancing-market bids, no fees or grid
charges. Grid charging permitted in the headline case; without it the
battery still added EUR 241,266.

Code, data provenance, coverage report and full results are open:
https://github.com/Mohammadrezarefaei/bess-stochastic-cvar-germany

#EnergyStorage #BESS #PowerMarkets #Optimisation #Germany
