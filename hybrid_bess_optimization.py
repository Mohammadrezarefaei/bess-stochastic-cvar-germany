"""Single-stage scenario MILP for co-located PV-BESS day-ahead dispatch.

The model chooses a day-ahead nomination and a battery dispatch (charge,
discharge, SoC) that are here-and-now decisions. Uncertainty enters only
through imbalance-price scenarios; there are no scenario-dependent recourse
decisions inside one solve. Recourse-like behaviour over time is provided by
the rolling-horizon wrapper in :mod:`mpc`, which re-optimises as the horizon
moves and carries the SoC forward.

Objective: maximise ``(1 - beta) * E[profit] + beta * CVaR_alpha(profit)``
where per-scenario profit is day-ahead revenue plus imbalance settlement,
minus piecewise-linear degradation cost, plus the value of energy left in
the battery at the horizon end (``terminal_soc_value_eur_per_mwh``).
"""

from __future__ import annotations

import numpy as np
import pyomo.environ as pyo

_KNOWN_KEYS = {
    "dt", "p_pv", "lambda_da", "lambda_imb", "pi_s",
    "p_grid_max", "max_imbalance_mw", "e_nom", "p_ch_max", "p_dis_max",
    "eta_ch", "eta_dis", "soc_min", "soc_max", "soc_init", "efc_max",
    "alpha_cvar", "beta", "c_deg", "e_deg_cap",
    "terminal_soc_value_eur_per_mwh", "terminal_soc_target",
    "allow_grid_charging", "relax_binaries",
}
_REQUIRED_KEYS = {"p_pv", "lambda_da", "lambda_imb", "pi_s"}


def _as_finite_array(name, value, ndim):
    arr = np.asarray(value, dtype=float)
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _scalar(name, value):
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def compute_cvar(profits, probabilities, alpha=0.95):
    """Lower-tail CVaR of profit at confidence ``alpha`` (empirical).

    Probability-weighted mean of the worst ``1 - alpha`` tail, splitting the
    boundary scenario so the tail mass is exact.
    """
    profits = _as_finite_array("profits", profits, 1)
    probs = _as_finite_array("probabilities", probabilities, 1)
    if profits.shape != probs.shape:
        raise ValueError("profits and probabilities must have the same shape")
    if (probs < 0).any() or not np.isclose(probs.sum(), 1.0, atol=1e-6):
        raise ValueError("probabilities must be non-negative and sum to 1")
    alpha = _scalar("alpha", alpha)
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must satisfy 0 <= alpha < 1")
    order = np.argsort(profits)
    tail_mass = 1.0 - alpha
    remaining, weighted = tail_mass, 0.0
    for idx in order:
        take = min(probs[idx], remaining)
        weighted += take * profits[idx]
        remaining -= take
        if remaining <= 1e-12:
            break
    return float(weighted / tail_mass)


def degradation_cost(discharge_mw, dt, c_deg, e_deg_cap):
    """Piecewise-linear degradation cost of a discharge profile (EUR).

    Segments are filled cheapest-first within each interval, matching the
    MILP, where ``c_deg`` is non-decreasing.
    """
    discharge = _as_finite_array("discharge_mw", discharge_mw, 1)
    if (discharge < -1e-6).any():
        raise ValueError("discharge_mw must be non-negative")
    discharge = np.clip(discharge, 0.0, None)  # solver tolerance dust
    total = 0.0
    for power in discharge:
        energy = max(power, 0.0) * dt
        for cost, cap in zip(c_deg, e_deg_cap):
            take = min(energy, cap)
            total += take * cost
            energy -= take
        if energy > 1e-6:
            raise ValueError(
                "discharge energy per interval exceeds total degradation "
                "segment capacity (sum of e_deg_cap)"
            )
    return float(total)


class HybridBESSModel:
    """Scenario MILP for PV-BESS day-ahead nomination and dispatch.

    Required config keys: ``p_pv`` (MW, length T), ``lambda_da`` (EUR/MWh,
    length T), ``lambda_imb`` (EUR/MWh, shape (S, T)), ``pi_s`` (length S,
    sums to 1).

    Optional keys (defaults preserve the original behaviour unless noted):
    ``dt`` hours per interval (0.25); ``e_nom`` MWh (10); ``p_ch_max`` /
    ``p_dis_max`` MW (5); ``p_grid_max`` MW (10); ``eta_ch`` / ``eta_dis``
    (0.94); ``soc_min`` / ``soc_max`` fractions (0.10 / 0.90); ``soc_init``
    fraction (default ``soc_min``); ``efc_max`` equivalent full cycles over
    the horizon (2.0); ``max_imbalance_mw`` (1.0); ``alpha_cvar`` (0.95);
    ``beta`` CVaR weight in [0, 1] (0.20); ``c_deg`` EUR/MWh per segment
    ([15, 30, 60]); ``e_deg_cap`` MWh per interval per segment (default now
    splits the maximum per-interval discharge energy 50/30/20 across
    segments so every segment is reachable);
    ``terminal_soc_value_eur_per_mwh`` (0.0); ``terminal_soc_target``
    fraction or None; ``allow_grid_charging`` (False).
    """

    def __init__(self, config: dict):
        if not isinstance(config, dict):
            raise TypeError("config must be a dict")
        unknown = set(config) - _KNOWN_KEYS
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        missing = _REQUIRED_KEYS - set(config)
        if missing:
            raise ValueError(f"missing required config keys: {sorted(missing)}")

        self.dt = _scalar("dt", config.get("dt", 0.25))
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        self.p_pv = _as_finite_array("p_pv", config["p_pv"], 1)
        self.lambda_da = _as_finite_array("lambda_da", config["lambda_da"], 1)
        self.lambda_imb = _as_finite_array("lambda_imb", config["lambda_imb"], 2)
        self.pi_s = _as_finite_array("pi_s", config["pi_s"], 1)
        if (self.p_pv < 0).any():
            raise ValueError("p_pv must be non-negative")
        self.T = len(self.lambda_da)
        self.S = len(self.pi_s)
        if len(self.p_pv) != self.T:
            raise ValueError("p_pv and lambda_da must have the same length")
        if self.lambda_imb.shape != (self.S, self.T):
            raise ValueError(
                f"lambda_imb must have shape (len(pi_s), len(lambda_da)) = "
                f"({self.S}, {self.T}), got {self.lambda_imb.shape}"
            )
        if (self.pi_s < 0).any() or not np.isclose(self.pi_s.sum(), 1.0, atol=1e-6):
            raise ValueError("pi_s must be non-negative and sum to 1")

        self.p_grid_max = _scalar("p_grid_max", config.get("p_grid_max", 10.0))
        try:
            self.max_imb = _scalar("max_imbalance_mw", config.get("max_imbalance_mw", 1.0))
        except ValueError:
            raise ValueError("max_imbalance_mw must be finite and non-negative") from None
        if self.max_imb < 0:
            raise ValueError("max_imbalance_mw must be finite and non-negative")
        self.e_nom = _scalar("e_nom", config.get("e_nom", 10.0))
        self.p_ch_max = _scalar("p_ch_max", config.get("p_ch_max", 5.0))
        self.p_dis_max = _scalar("p_dis_max", config.get("p_dis_max", 5.0))
        for name in ("p_grid_max", "e_nom", "p_ch_max", "p_dis_max"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        self.eta_ch = _scalar("eta_ch", config.get("eta_ch", 0.94))
        self.eta_dis = _scalar("eta_dis", config.get("eta_dis", 0.94))
        for name in ("eta_ch", "eta_dis"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must satisfy 0 < {name} <= 1")
        self.soc_min = _scalar("soc_min", config.get("soc_min", 0.10))
        self.soc_max = _scalar("soc_max", config.get("soc_max", 0.90))
        if not 0.0 <= self.soc_min < self.soc_max <= 1.0:
            raise ValueError("soc bounds must satisfy 0 <= soc_min < soc_max <= 1")
        self.soc_init = _scalar("soc_init", config.get("soc_init", self.soc_min))
        if not self.soc_min <= self.soc_init <= self.soc_max:
            raise ValueError("soc_init must lie within [soc_min, soc_max]")
        self.efc_max = _scalar("efc_max", config.get("efc_max", 2.0))
        if self.efc_max < 0:
            raise ValueError("efc_max must be non-negative")
        self.alpha_cvar = _scalar("alpha_cvar", config.get("alpha_cvar", 0.95))
        if not 0.0 <= self.alpha_cvar < 1.0:
            raise ValueError("alpha_cvar must satisfy 0 <= alpha_cvar < 1")
        self.beta = _scalar("beta", config.get("beta", 0.20))
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must satisfy 0 <= beta <= 1")
        self.terminal_soc_value = _scalar(
            "terminal_soc_value_eur_per_mwh",
            config.get("terminal_soc_value_eur_per_mwh", 0.0),
        )
        if self.terminal_soc_value < 0:
            raise ValueError("terminal_soc_value_eur_per_mwh must be non-negative")
        target = config.get("terminal_soc_target", None)
        self.terminal_soc_target = None if target is None else _scalar(
            "terminal_soc_target", target
        )
        if self.terminal_soc_target is not None and not (
            self.soc_min <= self.terminal_soc_target <= self.soc_max
        ):
            raise ValueError("terminal_soc_target must lie within [soc_min, soc_max]")
        self.allow_grid_charging = bool(config.get("allow_grid_charging", False))
        # LP relaxation of the charge/discharge binaries. Only for upper
        # bounds (e.g. perfect foresight); dispatch may charge and discharge
        # simultaneously, so never present it as an implementable schedule.
        self.relax_binaries = bool(config.get("relax_binaries", False))

        self.c_deg = _as_finite_array("c_deg", config.get("c_deg", [15.0, 30.0, 60.0]), 1)
        if (self.c_deg < 0).any():
            raise ValueError("c_deg must be non-negative")
        if (np.diff(self.c_deg) < 0).any():
            raise ValueError("c_deg must be non-decreasing across segments")
        self.K = len(self.c_deg)
        max_dis_energy = self.p_dis_max * self.dt
        if "e_deg_cap" in config:
            self.e_deg_cap = _as_finite_array("e_deg_cap", config["e_deg_cap"], 1)
            if len(self.e_deg_cap) != self.K:
                raise ValueError("e_deg_cap must have the same length as c_deg")
        elif self.K == 3:
            self.e_deg_cap = max_dis_energy * np.array([0.5, 0.3, 0.2])
        else:
            self.e_deg_cap = np.full(self.K, max_dis_energy / self.K)
        if (self.e_deg_cap <= 0).any():
            raise ValueError("e_deg_cap entries must be positive")
        if self.e_deg_cap.sum() < max_dis_energy - 1e-9:
            raise ValueError(
                "sum of e_deg_cap must cover the maximum discharge energy "
                "per interval (p_dis_max * dt), otherwise discharge is "
                "silently capped below p_dis_max"
            )

    def build_model(self) -> pyo.ConcreteModel:
        m = pyo.ConcreteModel(name="Hybrid_BESS_Optimization")
        m.T = pyo.Set(initialize=range(self.T))
        m.S = pyo.Set(initialize=range(self.S))
        m.K = pyo.Set(initialize=range(self.K))

        grid_lo = -self.p_grid_max if self.allow_grid_charging else 0.0
        m.p_da = pyo.Var(m.T, bounds=(grid_lo, self.p_grid_max))
        m.p_ch = pyo.Var(m.T, bounds=(0, self.p_ch_max))
        m.p_dis = pyo.Var(m.T, bounds=(0, self.p_dis_max))
        binary_domain = pyo.NonNegativeReals if self.relax_binaries else pyo.Binary
        m.u_ch = pyo.Var(m.T, within=binary_domain, bounds=(0, 1))
        m.u_dis = pyo.Var(m.T, within=binary_domain, bounds=(0, 1))
        m.soc = pyo.Var(m.T, bounds=(self.soc_min * self.e_nom, self.soc_max * self.e_nom))
        m.e_seg = pyo.Var(m.T, m.K, bounds=(0, None))
        m.p_grid = pyo.Var(m.T, m.S, bounds=(grid_lo, self.p_grid_max))
        m.p_imb = pyo.Var(m.T, m.S, bounds=(-self.max_imb, self.max_imb))
        m.profit_s = pyo.Var(m.S)
        m.zeta = pyo.Var()
        m.z = pyo.Var(m.S, bounds=(0, None))

        m.bin_excl = pyo.Constraint(m.T, rule=lambda model, t: model.u_ch[t] + model.u_dis[t] <= 1)
        m.ch_limit = pyo.Constraint(m.T, rule=lambda model, t: model.p_ch[t] <= self.p_ch_max * model.u_ch[t])
        m.dis_limit = pyo.Constraint(m.T, rule=lambda model, t: model.p_dis[t] <= self.p_dis_max * model.u_dis[t])

        def soc_rule(model, t):
            soc_prev = self.soc_init * self.e_nom if t == 0 else model.soc[t - 1]
            return model.soc[t] == soc_prev + (
                self.eta_ch * model.p_ch[t] - model.p_dis[t] / self.eta_dis
            ) * self.dt

        m.soc_dyn = pyo.Constraint(m.T, rule=soc_rule)
        if self.terminal_soc_target is not None:
            m.terminal_soc = pyo.Constraint(
                expr=m.soc[self.T - 1] == self.terminal_soc_target * self.e_nom
            )
        m.deg_split = pyo.Constraint(
            m.T,
            rule=lambda model, t: sum(model.e_seg[t, k] for k in model.K)
            == model.p_dis[t] * self.dt,
        )
        m.deg_cap = pyo.Constraint(
            m.T, m.K, rule=lambda model, t, k: model.e_seg[t, k] <= self.e_deg_cap[k]
        )
        m.efc_limit = pyo.Constraint(
            expr=sum(m.p_dis[t] * self.dt for t in m.T) / self.e_nom <= self.efc_max
        )
        m.grid_balance = pyo.Constraint(
            m.T, m.S,
            rule=lambda model, t, s: model.p_grid[t, s]
            == self.p_pv[t] + model.p_dis[t] - model.p_ch[t],
        )
        m.imb_calc = pyo.Constraint(
            m.T, m.S,
            rule=lambda model, t, s: model.p_imb[t, s]
            == model.p_grid[t, s] - model.p_da[t],
        )

        def profit_rule(model, s):
            da_rev = sum(self.lambda_da[t] * model.p_da[t] * self.dt for t in model.T)
            imb_settle = sum(
                self.lambda_imb[s, t] * model.p_imb[t, s] * self.dt for t in model.T
            )
            deg_cost = sum(
                self.c_deg[k] * model.e_seg[t, k] for t in model.T for k in model.K
            )
            terminal = self.terminal_soc_value * model.soc[self.T - 1]
            return model.profit_s[s] == da_rev + imb_settle - deg_cost + terminal

        m.profit_def = pyo.Constraint(m.S, rule=profit_rule)
        m.cvar_loss = pyo.Constraint(
            m.S, rule=lambda model, s: model.z[s] >= model.zeta - model.profit_s[s]
        )
        exp_profit = sum(self.pi_s[s] * m.profit_s[s] for s in m.S)
        cvar = m.zeta - (1.0 / (1.0 - self.alpha_cvar)) * sum(
            self.pi_s[s] * m.z[s] for s in m.S
        )
        m.obj = pyo.Objective(
            expr=(1 - self.beta) * exp_profit + self.beta * cvar, sense=pyo.maximize
        )
        return m

    def solve(self, solver_name: str = "appsi_highs") -> dict:
        """Solve and return dispatch plus risk/economic summary.

        ``expected_pnl`` and ``pnl_per_scenario`` include the terminal SoC
        value; ``expected_operating_pnl`` excludes it.
        """
        model = self.build_model()
        solver = pyo.SolverFactory(solver_name)
        if not solver.available(exception_flag=False):
            raise RuntimeError(f"solver {solver_name!r} is not available")
        results = solver.solve(model)
        termination = str(results.solver.termination_condition)
        if termination != "optimal":
            raise RuntimeError(
                f"solver did not reach optimality: status="
                f"{results.solver.status}, termination={termination}"
            )
        p_dis = np.array([pyo.value(model.p_dis[t]) for t in model.T])
        soc = np.array([pyo.value(model.soc[t]) for t in model.T])
        pnl = np.array([pyo.value(model.profit_s[s]) for s in model.S])
        deg_cost = float(sum(
            self.c_deg[k] * pyo.value(model.e_seg[t, k])
            for t in model.T for k in model.K
        ))
        terminal_value = float(self.terminal_soc_value * soc[-1])
        return {
            "p_da": [float(pyo.value(model.p_da[t])) for t in model.T],
            "p_ch": [float(pyo.value(model.p_ch[t])) for t in model.T],
            "p_dis": p_dis.tolist(),
            "p_grid": [float(pyo.value(model.p_grid[t, 0])) for t in model.T],
            "soc": soc.tolist(),
            "soc_init_mwh": float(self.soc_init * self.e_nom),
            "soc_terminal_mwh": float(soc[-1]),
            "expected_pnl": float(np.dot(self.pi_s, pnl)),
            "expected_operating_pnl": float(np.dot(self.pi_s, pnl) - terminal_value),
            "terminal_value_eur": terminal_value,
            "pnl_per_scenario": pnl.tolist(),
            "cvar": compute_cvar(pnl, self.pi_s, self.alpha_cvar),
            "alpha_cvar": self.alpha_cvar,
            "degradation_cost_eur": deg_cost,
            "efc_used": float(p_dis.sum() * self.dt / self.e_nom),
            "objective": float(pyo.value(model.obj)),
            "solver_status": str(results.solver.status),
            "termination_condition": termination,
        }


def evaluate_out_of_sample(policy, lambda_da, lambda_imb_oos, p_pv=None,
                           dt=0.25, c_deg=(15.0, 30.0, 60.0), e_deg_cap=None,
                           p_dis_max=5.0, alpha_cvar=0.95,
                           terminal_soc_value_eur_per_mwh=0.0,
                           max_imbalance_mw=None):
    """Score a fixed nomination/dispatch on unseen imbalance prices.

    ``policy`` is a solve() result (or dict with ``p_da``, ``p_ch``, ``p_dis``
    and optionally ``soc``). The dispatch is *not* re-optimised. ``p_pv`` is
    the realised PV profile; if omitted, the physical position comes from
    ``policy['p_grid']`` when present, else PV is assumed zero.
    """
    lambda_da = _as_finite_array("lambda_da", lambda_da, 1)
    lambda_imb_oos = _as_finite_array("lambda_imb_oos", lambda_imb_oos, 2)
    p_da = _as_finite_array("policy p_da", policy["p_da"], 1)
    p_ch = _as_finite_array("policy p_ch", policy["p_ch"], 1)
    p_dis = _as_finite_array("policy p_dis", policy["p_dis"], 1)
    T = len(lambda_da)
    if not (len(p_da) == len(p_ch) == len(p_dis) == T):
        raise ValueError("policy arrays and lambda_da must share length T")
    if lambda_imb_oos.shape[1] != T:
        raise ValueError("lambda_imb_oos must have shape (n_scenarios, T)")
    if p_pv is not None:
        pv = _as_finite_array("p_pv", p_pv, 1)
        if len(pv) != T:
            raise ValueError("p_pv must have length T")
        physical = pv + p_dis - p_ch
    elif "p_grid" in policy:
        physical = _as_finite_array("policy p_grid", policy["p_grid"], 1)
    else:
        physical = p_dis - p_ch
    if e_deg_cap is None:
        if len(c_deg) == 3:
            e_deg_cap = p_dis_max * dt * np.array([0.5, 0.3, 0.2])
        else:
            e_deg_cap = np.full(len(c_deg), p_dis_max * dt / len(c_deg))
    deg_cost = degradation_cost(p_dis, dt, np.asarray(c_deg, float),
                                np.asarray(e_deg_cap, float))
    soc_terminal = float(policy["soc"][-1]) if policy.get("soc") else 0.0
    terminal_value = terminal_soc_value_eur_per_mwh * soc_terminal
    imbalance = physical - p_da
    da_revenue = float(np.sum(lambda_da * p_da) * dt)
    pnl = da_revenue + (lambda_imb_oos @ imbalance) * dt - deg_cost + terminal_value
    probs = np.full(len(pnl), 1.0 / len(pnl))
    result = {
        "n_scenarios": int(len(pnl)),
        "mean_pnl": float(pnl.mean()),
        "std_pnl": float(pnl.std()),
        "worst_pnl": float(pnl.min()),
        "best_pnl": float(pnl.max()),
        "cvar": compute_cvar(pnl, probs, alpha_cvar),
        "alpha_cvar": alpha_cvar,
        "pnl_per_scenario": pnl.tolist(),
        "degradation_cost_eur": deg_cost,
        "terminal_value_eur": float(terminal_value),
        "max_abs_imbalance_mw": float(np.abs(imbalance).max()),
    }
    if max_imbalance_mw is not None:
        result["imbalance_band_violations"] = int(
            np.sum(np.abs(imbalance) > max_imbalance_mw + 1e-9)
        )
    return result
