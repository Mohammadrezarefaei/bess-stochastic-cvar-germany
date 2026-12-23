<div align="center">

# Stochastic MILP Optimization for Co-Located PV-BESS Assets
### Managing Imbalance Tail Risks via CVaR and Piecewise Degradation in the German Power Market

[![SSRN Working Paper](https://img.shields.io/badge/SSRN-Preprint%207345918-blue.svg)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345918)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--7867--0599-A6CE39.svg)](https://orcid.org/0009-0007-7867-0599)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![CI](https://github.com/Mohammadrezarefaei/bess-stochastic-cvar-germany/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohammadrezarefaei/bess-stochastic-cvar-germany/actions/workflows/ci.yml)

**Author:** Mohammadreza (Max) Refaei
*SRH Berlin University of Applied Sciences • Berlin, Germany*
[`LinkedIn`](https://www.linkedin.com/in/maxrefaei/) • [`GitHub`](https://github.com/Mohammadrezarefaei) • [`SSRN`](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345918)

</div>

## Headline result: real-data backtest, Germany 2025

Full-year backtest on real ENTSO-E data (day-ahead prices, solar generation and forecast, imbalance prices; hourly, 8,760 hours) for a co-located **10 MW PV + 5 MW / 10 MWh BESS** plant. PV is the national solar profile scaled to 10 MW peak, so this is a backtest with a scaled profile, **not revenue from a real plant**. Settlement is against realised PV and realised imbalance prices. Stochastic scenarios are bootstrapped from historical imbalance spreads strictly before each decision day, so no realised information leaks into a decision. Reproduce with `scripts/run_real_backtest.py`; data provenance in `DATA_SOURCES.md`, coverage in `results/real_backtest_coverage.json`.

| Strategy | Operating PnL (EUR) | Incremental vs PV-only (EUR) | Capture price (EUR/MWh) | EFC | Worst week (EUR) |
|---|---:|---:|---:|---:|---:|
| PV-only (no battery) | 617,657 | +0 | 44.26 | 0.0 | 652 |
| Deterministic MPC, terminal 50 EUR/MWh | 908,534 | +290,877 | 64.01 | 324.4 | 676 |
| Stochastic CVaR MPC, terminal 0 EUR/MWh | 900,395 | +282,738 | 63.48 | 322.3 | 743 |
| Stochastic CVaR MPC, terminal 50 EUR/MWh | 901,772 | +284,116 | 63.56 | 324.6 | 743 |
| Stochastic CVaR MPC, terminal 100 EUR/MWh | 902,845 | +285,188 | 63.47 | 332.3 | 241 |
| Stochastic CVaR MPC, terminal 50, no grid charging | 858,923 | +241,266 | 65.63 | 233.8 | 685 |
| Perfect-foresight LP upper bound | 1,299,745 | +682,089 | 88.71 | 365.0 | 1,024 |

Baseload day-ahead price averaged 89.57 EUR/MWh with 480 negative-price hours, while PV-only capture was just 44.26 EUR/MWh: solar cannibalisation in one number. The stochastic CVaR MPC (terminal value 50 EUR/MWh) lifted capture to 63.56 EUR/MWh and added EUR 284,116 over PV-only (28,412 EUR per MW of PV), at 325 equivalent full cycles and EUR 55,848 of modelled degradation cost. Weekly incremental PnL versus PV-only was positive in every week of 2025.

Two honest readings. First, deterministic MPC earned slightly more than the stochastic CVaR variants (EUR 908,534 versus EUR 901,772): in this backtest the CVaR term bought tail protection at a small expected-PnL cost, it did not create money. Second, terminal SoC value mattered less on real data than in the synthetic benchmark: 0, 50 and 100 EUR/MWh span only EUR 2,450 of operating PnL, because real price spreads usually dominate the inventory value. Disallowing grid charging still added EUR 241,266, so most of the value is PV shifting and imbalance management, not pure grid arbitrage. The perfect-foresight LP bound (EUR 1,299,745) is deliberately loose: it knows realised imbalance spikes in advance.

![Real-data backtest 2025](results/real_backtest_2025.png)

## What this is

A decision model for a co-located solar PV + battery plant in the German
power market: when to charge, when to discharge, how much to nominate
day-ahead, and how much imbalance tail risk to accept, without wearing the
battery out.

**Implemented now**

- **Scenario MILP** (`hybrid_bess_optimization.py`): single-stage,
  scenario-based mixed-integer linear program (Pyomo + HiGHS) choosing the
  day-ahead nomination and battery dispatch. Objective
  `(1 - beta) * E[profit] + beta * CVaR_alpha(profit)`, with
  piecewise-linear degradation cost, an equivalent-full-cycle cap, an
  imbalance-volume band, configurable initial SoC, terminal SoC value
  (EUR/MWh) and/or terminal SoC target, and optional grid charging.
  Config is validated; `solve()` checks optimality and returns expected
  and per-scenario PnL, CVaR, degradation cost, EFC used and solver status.
- **Scenario generation** (`scenarios.py`, `real_data.py`): seeded synthetic
  imbalance scenarios for unit tests and the synthetic benchmark, plus
  historical bootstrap scenarios from real ENTSO-E imbalance spreads for the
  real backtest.
- **Out-of-sample evaluation** (`evaluate_out_of_sample`): scores a fixed
  nomination/dispatch on unseen imbalance prices and realised PV, without
  re-optimising.
- **Rolling-horizon MPC** (`mpc.py`): re-optimises over a look-ahead
  horizon, implements the first steps, carries SoC forward, settles against
  realised series when supplied, and supports terminal-value levels and a
  cumulative EFC budget.
- **Real-data backtest** (`scripts/run_real_backtest.py`, `real_data.py`):
  full-year 2025 ENTSO-E backtest comparing PV-only, deterministic MPC,
  stochastic CVaR MPC at three terminal values, a no-grid-charging variant
  and a perfect-foresight LP upper bound (see headline result above).
- **Reproducible synthetic benchmark** (`scripts/run_benchmark.py`):
  deterministic, seeded comparison of terminal SoC value levels over 16
  synthetic weekly windows (see below).
- **Dashboard** (`app.py`, optional): Streamlit view of the saved backtest
  results; install `requirements-dev.txt` and run `streamlit run app.py`.
- **Tests + CI**: pytest suite covering validation, CVaR, degradation
  segments, terminal value/target, grid charging, scenario reproducibility,
  out-of-sample metrics, MPC SoC continuity and data integrity; GitHub
  Actions runs it on Python 3.11/3.12.

See `AUDIT.md` for the audit that drove this state of the repo.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q
.venv/bin/python scripts/run_benchmark.py   # synthetic benchmark
.venv/bin/python scripts/run_real_backtest.py  # real 2025 backtest (~15 min, cached per strategy)
```

The cached ENTSO-E dataset is in `data/real/monthly/`. To refetch it with
your own free ENTSO-E token: `ENTSO_E_TOKEN=... .venv/bin/python
scripts/fetch_entsoe_data.py --year 2025`. Never commit a token.

```python
import numpy as np
from hybrid_bess_optimization import HybridBESSModel, evaluate_out_of_sample
from scenarios import generate_imbalance_scenarios
from mpc import RollingHorizonMPC

T = 96  # one day, quarter-hourly
hours = np.arange(T) * 0.25
p_pv = np.clip(8.5 * np.exp(-((hours - 13) ** 2) / 16.0), 0, None)
lambda_da = 80 + 40 * np.exp(-((hours - 19) ** 2) / 8.0)
lambda_imb, pi_s = generate_imbalance_scenarios(lambda_da, n_scenarios=50, seed=42)

model = HybridBESSModel(dict(
    p_pv=p_pv, lambda_da=lambda_da, lambda_imb=lambda_imb, pi_s=pi_s,
    soc_init=0.5, terminal_soc_value_eur_per_mwh=50.0,
))
result = model.solve()
print(result["expected_pnl"], result["cvar"], result["soc_terminal_mwh"])

oos, _ = generate_imbalance_scenarios(lambda_da, n_scenarios=500, seed=7)
print(evaluate_out_of_sample(result, lambda_da, oos, p_pv=p_pv)["mean_pnl"])
```

## Benchmark (synthetic data)

`scripts/run_benchmark.py` runs rolling-horizon MPC (24 h horizon, 6 h step,
20 scenarios per window, hourly) over **16 synthetic weekly windows**
(10 MW PV / 10 MWh, 5 MW battery, seeded profiles) at three terminal SoC
value levels. Realised PV and realised imbalance prices are separate seeded
draws, so settlement is out-of-sample *within the simulation*. These are
simulation results, **not** an empirical market backtest and not revenue
from a real plant.

| Terminal value (EUR/MWh) | Operating PnL, 16 weeks (EUR) | Incremental vs PV-only (EUR) | Mean window-end SoC (MWh) | Mean final SoC (MWh) | EFC total |
|---:|---:|---:|---:|---:|---:|
| 0 | 387,282 | 39,316 | 1.00 | 1.00 | 88.6 |
| 50 | 387,307 | 39,341 | 1.72 | 1.00 | 88.6 |
| 100 | 379,333 | 31,367 | 7.93 | 6.93 | 81.6 |

PV-only baseline over the same synthetic weeks: EUR 347,966. Reading: with
no terminal value the MPC drains the battery to its 1.00 MWh floor at every
window end; a moderate 50 EUR/MWh keeps more energy in reserve
(1.72 MWh mean window-end SoC) at no operating-PnL cost in this simulation,
while 100 EUR/MWh over-hoards (7.93 MWh) and gives up about EUR 7,950 of
operating PnL. Full numbers, including degradation cost and an
inventory-adjusted PnL, are in `results/benchmark_summary.csv`; figure in
`results/benchmark_terminal_value.png`.

Regenerate with `.venv/bin/python scripts/run_benchmark.py`; the script is
deterministic and rewrites `results/benchmark_summary.csv` and
`results/benchmark_terminal_value.png`.

## Formulation sketch

Per scenario $\omega$: profit = day-ahead revenue
$\sum_t \lambda_t^{DA} P_t^{DA} \Delta t$ + imbalance settlement
$\sum_t \lambda_{t,\omega}^{imb} \Delta P_{t,\omega} \Delta t$
$-$ degradation cost $+$ terminal value $\times$ final SoC, where
$\Delta P_{t,\omega} = P_{t}^{grid} - P_t^{DA}$ and
$|\Delta P_{t,\omega}| \le$ `max_imbalance_mw`.
CVaR uses the standard auxiliary-variable form
$\text{CVaR}_\alpha = \zeta - \frac{1}{1-\alpha}\sum_\omega \pi_\omega z_\omega$,
$z_\omega \ge \zeta - \text{profit}_\omega$, $z_\omega \ge 0$.
Degradation cost is piecewise-linear in per-interval discharged energy with
non-decreasing segment prices, plus $\sum_t P_t^{dis}\Delta t / E_{rated}
\le$ `efc_max`.

## Status and limitations (honest list)

- **Single-stage per solve.** Battery decisions are here-and-now; scenarios
  enter only through the imbalance price. There is no scenario-dependent
  recourse inside one solve; the MPC wrapper provides recourse-like
  behaviour over time. A true two-stage formulation is future work.
- **Scaled PV profile.** The backtest PV is the national solar profile
  scaled to 10 MW peak. That smooths local cloud variability and understates
  plant-level forecast error, so imbalance exposure is optimistic.
- **No intraday or balancing-market trading.** Decisions are day-ahead
  nomination plus MPC re-optimisation; there is no intraday recourse, no
  FCR/aFRR bidding, and no fees, taxes, grid charges or availability losses.
  Grid charging is permitted in the headline strategies, which some
  co-located plants are not allowed to do; the no-grid-charging variant is
  reported alongside.
- **Imbalance band.** Deliberate imbalance position is capped at 1 MW
  (`max_imbalance_mw`), a placeholder that should be calibrated to the
  plant's balancing-group rules. Imbalance scenarios are bootstrapped from
  the previous 60 days of spreads; imbalance prices are in reality published
  with a delay, which the bootstrap does not model.
- **Synthetic benchmark stays synthetic.** The 16-week benchmark below uses
  generated profiles and must not be quoted as market results.
- **PV is a deterministic forecast** in the optimiser; forecast error enters
  only via the imbalance band (`max_imbalance_mw`, a placeholder to
  calibrate) and via realised-PV settlement in evaluation/MPC.
- **Degradation is throughput-based**, not a depth-of-discharge / rainflow /
  temperature model.
- **CVaR needs scenarios.** At $\alpha = 0.95$ with few equiprobable
  scenarios CVaR collapses to the worst scenario; the generator defaults
  to 50.
- **Working paper:** the SSRN preprint (7345918, not peer-reviewed) and
  `paper_ssrn_clean.pdf` predate the current code and describe a two-stage
  model with empirical backtesting. Treat them as superseded until revised.
- **Legacy notebook:** `notebooks/legacy_colab_benchmark.ipynb` is the
  original Colab notebook, kept for provenance; it is not reproducible
  as-is. Use `scripts/run_benchmark.py`.

## Roadmap

- **Phase 4, network-aware optimisation (not implemented):** distribution
  grid constraints, congestion value, stacking market revenue with local
  grid services, and who captures the flexibility value.
- Plant-level PV data and a calibrated imbalance band; quarter-hourly
  backtest instead of hourly.
- Two-stage stochastic dispatch with recourse; intraday re-nomination and
  balancing-market value stacking.
- Revised working paper matching the code.

## Citation

Refaei, Mohammadreza. *Stochastic MILP Optimization for Co-Located PV-BESS
Assets: Managing Imbalance Tail Risks via CVaR and Piecewise Degradation in
the German Power Market.* SSRN preprint 7345918 (2026), not peer-reviewed.
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345918

Contact: maxrefaei@proton.me • ORCID 0009-0007-7867-0599
