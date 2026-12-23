import numpy as np
import pytest

from hybrid_bess_optimization import HybridBESSModel


def _cfg(T=8, S=3, **overrides):
    cfg = dict(
        p_pv=np.full(T, 2.0),
        lambda_da=np.linspace(30.0, 120.0, T),
        lambda_imb=np.tile(np.linspace(30.0, 120.0, T), (S, 1)),
        pi_s=np.full(S, 1.0 / S),
    )
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize("overrides,match", [
    ({"unknown_key": 1}, "unknown config keys"),
    ({"dt": 0.0}, "dt must be positive"),
    ({"dt": np.inf}, "dt must be finite"),
    ({"p_pv": np.full(7, 2.0)}, "same length"),
    ({"p_pv": np.full(8, -1.0)}, "p_pv must be non-negative"),
    ({"lambda_da": np.array([np.nan] * 8)}, "only finite"),
    ({"lambda_imb": np.zeros((3, 7))}, "lambda_imb must have shape"),
    ({"pi_s": np.array([0.5, 0.5, 0.5])}, "sum to 1"),
    ({"pi_s": np.array([1.2, -0.2, 0.0])}, "non-negative and sum to 1"),
    ({"e_nom": 0.0}, "e_nom must be positive"),
    ({"p_ch_max": -1.0}, "p_ch_max must be positive"),
    ({"eta_ch": 1.2}, "eta_ch"),
    ({"eta_dis": 0.0}, "eta_dis"),
    ({"soc_min": 0.9, "soc_max": 0.1}, "soc bounds"),
    ({"soc_init": 0.05}, "soc_init"),
    ({"soc_init": 0.95}, "soc_init"),
    ({"efc_max": -1.0}, "efc_max"),
    ({"alpha_cvar": 1.0}, "alpha_cvar"),
    ({"beta": 1.5}, "beta"),
    ({"terminal_soc_value_eur_per_mwh": -5.0}, "terminal_soc_value"),
    ({"terminal_soc_target": 0.99}, "terminal_soc_target"),
    ({"c_deg": [30.0, 15.0, 60.0]}, "non-decreasing"),
    ({"c_deg": [-1.0, 15.0, 60.0]}, "c_deg must be non-negative"),
    ({"e_deg_cap": [1.0, 1.0]}, "same length as c_deg"),
    ({"e_deg_cap": [0.1, 0.1, 0.1]}, "sum of e_deg_cap"),
])
def test_invalid_config_is_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        HybridBESSModel(_cfg(**overrides))


def test_missing_required_key_is_rejected():
    cfg = _cfg()
    del cfg["lambda_imb"]
    with pytest.raises(ValueError, match="missing required"):
        HybridBESSModel(cfg)


def test_soc_init_is_respected():
    res = HybridBESSModel(_cfg(soc_init=0.5, p_pv=np.zeros(8),
                                lambda_da=np.full(8, 10.0),
                                lambda_imb=np.full((3, 8), 10.0))).solve()
    assert res["soc_init_mwh"] == pytest.approx(5.0)
    # Flat low prices: no reason to move much energy; SoC stays near start
    # unless discharging at 10 EUR/MWh beats degradation (it does not).
    assert res["soc_terminal_mwh"] == pytest.approx(5.0, abs=1e-4)


def test_terminal_soc_target_is_met():
    res = HybridBESSModel(_cfg(soc_init=0.5, terminal_soc_target=0.3)).solve()
    assert res["soc_terminal_mwh"] == pytest.approx(3.0, abs=1e-5)


def test_terminal_value_retains_more_energy():
    base = dict(soc_init=0.9, p_pv=np.zeros(16),
                lambda_da=np.full(16, 80.0),
                lambda_imb=np.full((3, 16), 80.0), efc_max=5.0)
    drained = HybridBESSModel(_cfg(T=16, **base)).solve()
    retained = HybridBESSModel(
        _cfg(T=16, terminal_soc_value_eur_per_mwh=200.0, **base)).solve()
    assert retained["soc_terminal_mwh"] > drained["soc_terminal_mwh"] + 1.0
    assert retained["terminal_value_eur"] == pytest.approx(
        200.0 * retained["soc_terminal_mwh"])
    assert retained["expected_pnl"] == pytest.approx(
        retained["expected_operating_pnl"] + retained["terminal_value_eur"])


def test_solve_result_is_rich_and_consistent():
    res = HybridBESSModel(_cfg()).solve()
    assert res["termination_condition"] == "optimal"
    assert len(res["pnl_per_scenario"]) == 3
    assert res["expected_pnl"] == pytest.approx(np.mean(res["pnl_per_scenario"]))
    assert res["cvar"] <= res["expected_pnl"] + 1e-6
    assert res["efc_used"] >= 0.0
    assert res["degradation_cost_eur"] >= 0.0
    assert len(res["p_grid"]) == 8


def test_grid_charging_allows_import():
    cfg = _cfg(soc_init=0.1, p_pv=np.zeros(8),
               lambda_da=np.array([5.0] * 4 + [200.0] * 4),
               lambda_imb=np.tile(np.array([5.0] * 4 + [200.0] * 4), (3, 1)),
               allow_grid_charging=True, efc_max=5.0)
    res = HybridBESSModel(cfg).solve()
    assert min(res["p_grid"]) < -0.1  # imports to charge at low prices
    assert max(res["p_ch"][:4]) > 0.1


def test_export_only_by_default():
    cfg = _cfg(soc_init=0.1, p_pv=np.zeros(8),
               lambda_da=np.array([5.0] * 4 + [200.0] * 4),
               lambda_imb=np.tile(np.array([5.0] * 4 + [200.0] * 4), (3, 1)),
               efc_max=5.0)
    res = HybridBESSModel(cfg).solve()
    assert min(res["p_grid"]) >= -1e-6
    assert min(res["p_da"]) >= -1e-6
