import numpy as np
import pytest

from hybrid_bess_optimization import (
    HybridBESSModel, compute_cvar, degradation_cost, evaluate_out_of_sample,
)
from scenarios import generate_imbalance_scenarios


def test_cvar_of_constant_profit_is_that_profit():
    assert compute_cvar([10.0, 10.0, 10.0], [1 / 3] * 3, 0.95) == pytest.approx(10.0)


def test_cvar_with_few_scenarios_equals_worst_at_alpha_095():
    profits = [0.0, 50.0, 100.0, 100.0, 100.0]
    assert compute_cvar(profits, [0.2] * 5, 0.95) == pytest.approx(0.0)


def test_cvar_splits_boundary_scenario():
    # Worst 10% tail: all of the 0 (mass 0.05) plus half of the 100.
    profits = [0.0, 100.0]
    assert compute_cvar(profits, [0.05, 0.95], 0.90) == pytest.approx(50.0)


def test_cvar_rejects_bad_inputs():
    with pytest.raises(ValueError):
        compute_cvar([1.0], [0.5], 0.95)
    with pytest.raises(ValueError):
        compute_cvar([1.0], [1.0], 1.0)


def test_degradation_cost_uses_segments_cheapest_first():
    # 5 MW for 0.25 h = 1.25 MWh; caps 0.625/0.375/0.25 at 15/30/60.
    cost = degradation_cost([5.0], dt=0.25, c_deg=[15, 30, 60],
                            e_deg_cap=[0.625, 0.375, 0.25])
    assert cost == pytest.approx(0.625 * 15 + 0.375 * 30 + 0.25 * 60)


def test_scenario_generation_is_reproducible_and_seeded():
    da = np.linspace(40.0, 100.0, 24)
    a, pi_a = generate_imbalance_scenarios(da, n_scenarios=50, seed=3)
    b, pi_b = generate_imbalance_scenarios(da, n_scenarios=50, seed=3)
    c, _ = generate_imbalance_scenarios(da, n_scenarios=50, seed=4)
    assert a.shape == (50, 24)
    assert np.array_equal(a, b) and np.array_equal(pi_a, pi_b)
    assert not np.array_equal(a, c)
    assert pi_a.sum() == pytest.approx(1.0)


def test_scenario_generation_rejects_bad_inputs():
    with pytest.raises(ValueError):
        generate_imbalance_scenarios([50.0], n_scenarios=0)
    with pytest.raises(ValueError):
        generate_imbalance_scenarios([50.0], ar1=1.0)


def _solved_policy():
    T, S = 16, 10
    da = np.where(np.arange(T) < T // 2, 30.0, 120.0)
    pv = np.where(np.arange(T) < T // 2, 5.0, 0.0)
    imb, pi = generate_imbalance_scenarios(da, n_scenarios=S, seed=11)
    cfg = dict(p_pv=pv, lambda_da=da, lambda_imb=imb, pi_s=pi, soc_init=0.5)
    return cfg, HybridBESSModel(cfg).solve()


def test_out_of_sample_evaluation_metrics():
    cfg, policy = _solved_policy()
    oos, _ = generate_imbalance_scenarios(cfg["lambda_da"], n_scenarios=200, seed=99)
    ev = evaluate_out_of_sample(policy, cfg["lambda_da"], oos, p_pv=cfg["p_pv"],
                                max_imbalance_mw=1.0)
    assert ev["n_scenarios"] == 200
    assert ev["worst_pnl"] <= ev["cvar"] <= ev["mean_pnl"] <= ev["best_pnl"]
    assert ev["imbalance_band_violations"] == 0
    assert ev["max_abs_imbalance_mw"] <= 1.0 + 1e-6


def test_out_of_sample_worse_pv_realisation_hurts_when_short():
    cfg, policy = _solved_policy()
    oos = np.tile(cfg["lambda_da"], (5, 1))
    as_forecast = evaluate_out_of_sample(policy, cfg["lambda_da"], oos, p_pv=cfg["p_pv"])
    pv_shortfall = evaluate_out_of_sample(
        policy, cfg["lambda_da"], oos, p_pv=np.maximum(cfg["p_pv"] - 1.0, 0.0))
    assert pv_shortfall["mean_pnl"] < as_forecast["mean_pnl"]
    assert pv_shortfall["max_abs_imbalance_mw"] > as_forecast["max_abs_imbalance_mw"]


def test_out_of_sample_rejects_shape_mismatch():
    cfg, policy = _solved_policy()
    with pytest.raises(ValueError):
        evaluate_out_of_sample(policy, cfg["lambda_da"], np.zeros((3, 5)))
