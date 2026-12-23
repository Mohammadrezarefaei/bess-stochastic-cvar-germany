# Audit notes (23 Dec 2026, branch `phase3-mpc-cvar`)

Audit of HEAD `5670434` before development. Findings are grouped; each item
notes whether this branch fixes it or leaves it as a documented limitation.

## Modelling gaps

1. **Single-stage, no recourse.** All battery decisions are here-and-now;
   scenarios enter only through the imbalance price. The SSRN text calls the
   model two-stage, which the code never was. *Partly addressed:* the core
   MILP stays single-stage per solve (documented as such), and a
   rolling-horizon MPC wrapper now re-optimises as time advances, which is
   the honest way this codebase gets recourse-like behaviour. A true
   two-stage stochastic program with scenario-dependent dispatch remains
   future work.
2. **Initial SoC hard-coded to `soc_min`.** No way to start charged, which
   also made any rolling horizon impossible. *Fixed:* `soc_init` (fraction).
3. **No terminal SoC value or target.** The optimiser drains the battery at
   the horizon end because stored energy is worthless in the objective.
   *Fixed:* `terminal_soc_value_eur_per_mwh` and `terminal_soc_target`.
4. **Degradation segments effectively flat.** Default segment caps
   (4/4/2 MWh per interval) dwarfed the maximum discharge per interval
   (5 MW x 0.25 h = 1.25 MWh), so only the cheapest segment was ever used.
   *Fixed:* defaults now split the maximum per-interval discharge energy
   across segments, and supplied caps are validated. Still a
   throughput-based cost, not a depth-of-discharge / rainflow model.
5. **`p_grid >= 0` and `p_da >= 0`.** No grid charging / import, silently.
   *Fixed as an option:* `allow_grid_charging=True` relaxes both bounds;
   default keeps the old export-only behaviour.
6. **PV deterministic, imbalance volume a placeholder.** `max_imbalance_mw`
   (default 1 MW) is not calibrated to PV forecast error, and without the
   bound the nomination becomes a free speculative position. *Documented,*
   not fixed: needs real forecast/realised PV pairs.
7. **CVaR with 5 equiprobable scenarios at alpha=0.95 equals the worst
   scenario.** *Addressed:* seeded scenario generator defaults to 50
   scenarios; README states the caveat.

## Robustness / API gaps

8. **Almost no input validation.** Shape mismatches, NaNs, probabilities not
   summing to 1, efficiencies > 1, `soc_min >= soc_max`, alpha = 1
   (division by zero), negative capacities etc. all passed silently or
   failed deep inside Pyomo. *Fixed:* explicit validation with clear errors,
   including unknown config keys.
9. **`solve()` returned almost nothing** and never checked solver status:
   no CVaR, no per-scenario PnL, no EFC/degradation totals, no optimality
   check, so an infeasible/failed solve could return garbage or crash
   obscurely. *Fixed.*
10. **No out-of-sample evaluation.** Nothing scored a fixed nomination on
    unseen imbalance prices. *Fixed:* `evaluate_out_of_sample`.
11. **Unused imports** (`pandas`, `matplotlib`) in the model module. *Fixed.*

## Honesty / repo gaps

12. **README LinkedIn URL was wrong** (`mohammadrezarefaei`; Reza's is
    `maxrefaei`). *Fixed.*
13. **No reproducible benchmark.** An earlier profit/CVaR table was removed
    because it could not be reproduced from the repo; the notebook uses
    synthetic prices and Google Colab/Drive paths, and its filename has
    spaces and parentheses. *Fixed:* deterministic
    `scripts/run_benchmark.py` writing `results/benchmark_summary.csv` on
    clearly-labelled synthetic profiles; notebook moved to
    `notebooks/legacy_colab_benchmark.ipynb` and labelled legacy.
14. **Data do not overlap** (1 PV day, 11 price days, different periods) and
    there is no reBAP series, so no empirical backtest is possible from the
    repo data. *Documented* in `DATA_SOURCES.md`; benchmark is synthetic
    and says so everywhere its numbers appear.
15. **No CI; requirements unpinned.** *Fixed:* GitHub Actions workflow and
    bounded requirements.
16. **SSRN PDF superseded.** It describes a two-stage model and empirical
    backtesting that the code does not implement. *Documented;* revising or
    withdrawing it is Reza's call, not done here.

## Not claimed anywhere after this branch

- No empirical revenue figure (the previously quoted EUR 432,086 and
  67 tests are not reproduced by this repo and are not quoted).
- No network-aware (Phase 4) optimisation: roadmap only.
- No real reBAP / forecast-error calibration.
