"""Rolling-horizon (model predictive control) wrapper around the MILP.

At each step the single-stage scenario MILP is solved over a look-ahead
horizon, only the first ``step_steps`` intervals are implemented, the SoC is
carried forward, and the horizon moves. A terminal SoC value stops the
optimiser from draining the battery at every horizon end. Realised profit
is settled against realised PV and realised imbalance prices when supplied;
otherwise forecast PV and the scenario-mean imbalance price are used, which
must be labelled as such (it is not a market backtest).
"""

from __future__ import annotations

import numpy as np

from hybrid_bess_optimization import HybridBESSModel, degradation_cost
from scenarios import generate_imbalance_scenarios


class RollingHorizonMPC:
    """Parameters
    ----------
    base_config:
        Model config without ``p_pv``/``lambda_da``/``lambda_imb``/``pi_s``/
        ``soc_init`` (those are set per window). ``dt`` defaults to 1.0 here
        only if present in ``base_config``; otherwise the model default
        (0.25) applies, so set ``dt`` explicitly for hourly series.
    horizon_steps, step_steps:
        Look-ahead length and implemented steps per re-optimisation.
    n_scenarios, seed, scenario_kwargs:
        Synthetic imbalance scenarios per window (see scenarios.py). The
        window seed is ``seed + window_index`` for reproducibility.
    efc_budget_total:
        Optional cap on cumulative implemented discharge (EFC) over the
        whole run. Each window's planned discharge is limited to the
        remaining budget. ``None`` means the per-window ``efc_max`` applies.
    scenario_provider:
        Optional callable ``(start_index, lambda_da_window) ->
        (lambda_imb, pi_s)`` supplying imbalance scenarios per window, for
        example bootstrapped from historical imbalance spreads. When given,
        it replaces the synthetic scenario generator. The provider must not
        use information from after ``start_index`` if the run is meant to be
        a genuine out-of-sample backtest; that discipline is the caller's.
    """

    def __init__(self, base_config=None, horizon_steps=24, step_steps=6,
                 n_scenarios=20, seed=42, scenario_kwargs=None,
                 efc_budget_total=None, scenario_provider=None):
        self.base_config = dict(base_config or {})
        for key in ("p_pv", "lambda_da", "lambda_imb", "pi_s", "soc_init"):
            if key in self.base_config:
                raise ValueError(f"base_config must not contain {key!r}; it is set per window")
        if horizon_steps < 1 or step_steps < 1 or step_steps > horizon_steps:
            raise ValueError("require 1 <= step_steps <= horizon_steps")
        self.horizon_steps = int(horizon_steps)
        self.step_steps = int(step_steps)
        self.n_scenarios = int(n_scenarios)
        self.seed = int(seed)
        self.scenario_kwargs = dict(scenario_kwargs or {})
        if efc_budget_total is not None and efc_budget_total < 0:
            raise ValueError("efc_budget_total must be non-negative")
        self.efc_budget_total = efc_budget_total
        self.scenario_provider = scenario_provider

    def run(self, p_pv, lambda_da, soc_init=0.5, realised_p_pv=None,
            realised_lambda_imb=None):
        """Run over a full series; returns implemented trajectory + totals.

        ``soc_init`` is a fraction. Realised series, when given, must match
        the forecast length. ``operating_pnl_eur`` excludes any terminal
        inventory value; ``soc_terminal_mwh`` reports what is left.
        """
        p_pv = np.asarray(p_pv, dtype=float)
        lambda_da = np.asarray(lambda_da, dtype=float)
        if p_pv.ndim != 1 or lambda_da.ndim != 1 or len(p_pv) != len(lambda_da):
            raise ValueError("p_pv and lambda_da must be 1-D and equally long")
        if len(p_pv) == 0 or not np.all(np.isfinite(p_pv)) or not np.all(np.isfinite(lambda_da)):
            raise ValueError("series must be non-empty and finite")
        realised_pv = p_pv if realised_p_pv is None else np.asarray(realised_p_pv, float)
        if len(realised_pv) != len(p_pv):
            raise ValueError("realised_p_pv must match the forecast length")
        realised_imb = None if realised_lambda_imb is None else np.asarray(
            realised_lambda_imb, float)
        if realised_imb is not None and len(realised_imb) != len(p_pv):
            raise ValueError("realised_lambda_imb must match the forecast length")

        dt = float(self.base_config.get("dt", 0.25))
        e_nom = float(self.base_config.get("e_nom", 10.0))
        soc_fraction = float(soc_init)
        n = len(p_pv)
        out = {k: np.zeros(n) for k in ("p_da", "p_ch", "p_dis", "soc_mwh", "p_grid", "pnl_per_step_eur")}
        operating_pnl = 0.0
        degradation_total = 0.0
        efc_used = 0.0
        window_ends_soc = []
        n_solves = 0

        start = 0
        window_index = 0
        while start < n:
            end = min(start + self.horizon_steps, n)
            if self.scenario_provider is not None:
                lambda_imb, pi_s = self.scenario_provider(
                    start, lambda_da[start:end])
                lambda_imb = np.asarray(lambda_imb, dtype=float)
                pi_s = np.asarray(pi_s, dtype=float)
            else:
                lambda_imb, pi_s = generate_imbalance_scenarios(
                    lambda_da[start:end], n_scenarios=self.n_scenarios,
                    seed=self.seed + window_index, **self.scenario_kwargs,
                )
            config = dict(self.base_config)
            config.update(
                p_pv=p_pv[start:end], lambda_da=lambda_da[start:end],
                lambda_imb=lambda_imb, pi_s=pi_s, soc_init=soc_fraction,
            )
            if self.efc_budget_total is not None:
                remaining = max(self.efc_budget_total - efc_used, 0.0)
                config["efc_max"] = min(config.get("efc_max", remaining), remaining) \
                    if "efc_max" in config else remaining
            model = HybridBESSModel(config)
            result = model.solve()
            n_solves += 1
            window_ends_soc.append(result["soc_terminal_mwh"])

            implement = min(self.step_steps, n - start, end - start)
            sl = slice(start, start + implement)
            p_da = np.array(result["p_da"][:implement])
            p_ch = np.clip(np.array(result["p_ch"][:implement]), 0.0, None)
            p_dis = np.clip(np.array(result["p_dis"][:implement]), 0.0, None)
            physical = realised_pv[sl] + p_dis - p_ch
            imb_price = (
                realised_imb[sl] if realised_imb is not None
                else lambda_imb.mean(axis=0)[:implement]
            )
            deg = degradation_cost(p_dis, dt, model.c_deg, model.e_deg_cap)
            pnl_steps = (
                lambda_da[sl] * p_da
                + imb_price * (physical - p_da)
            ) * dt
            # Attribute the window degradation cost across implemented steps
            # in proportion to discharge energy (exact in total).
            dis_energy = p_dis * dt
            if dis_energy.sum() > 0:
                pnl_steps = pnl_steps - deg * dis_energy / dis_energy.sum()
            elif deg:
                pnl_steps = pnl_steps - deg / len(pnl_steps)
            out["pnl_per_step_eur"][sl] = pnl_steps
            operating_pnl += float(pnl_steps.sum())
            degradation_total += deg
            efc_used += float(p_dis.sum() * dt / e_nom)
            out["p_da"][sl] = p_da
            out["p_ch"][sl] = p_ch
            out["p_dis"][sl] = p_dis
            out["soc_mwh"][sl] = result["soc"][:implement]
            out["p_grid"][sl] = physical
            soc_fraction = float(result["soc"][implement - 1] / e_nom)
            # Guard against solver-tolerance drift outside the SoC band.
            soc_fraction = min(max(soc_fraction, model.soc_min), model.soc_max)
            start += implement
            window_index += 1

        return {
            **{k: v.tolist() for k, v in out.items()},
            "operating_pnl_eur": float(operating_pnl),
            "degradation_cost_eur": float(degradation_total),
            "efc_used": float(efc_used),
            "soc_init_mwh": float(soc_init * e_nom),
            "soc_terminal_mwh": float(out["soc_mwh"][-1]),
            "mean_window_end_soc_mwh": float(np.mean(window_ends_soc)),
            "n_solves": n_solves,
            "settlement_basis": (
                "realised series supplied by caller"
                if realised_lambda_imb is not None
                else "scenario-mean imbalance price (synthetic, not a backtest)"
            ),
        }
