import numpy as np
import pytest

from mpc import RollingHorizonMPC


def _series(T=72, seed=5):
    rng = np.random.default_rng(seed)
    h = np.arange(T) % 24
    pv = np.clip(8.0 * np.exp(-((h - 13) ** 2) / 18.0), 0, None)
    pv = pv * (0.75 + 0.25 * rng.random(T))
    da = 70 + 45 * np.exp(-((h - 19) ** 2) / 8.0) \
        - 25 * np.exp(-((h - 13) ** 2) / 10.0) + rng.normal(0, 4, T)
    imb = da + rng.normal(0, 18, T)
    return pv, da, imb


def _mpc(terminal_value=0.0, **kwargs):
    return RollingHorizonMPC(
        {"dt": 1.0, "terminal_soc_value_eur_per_mwh": terminal_value,
         "efc_max": 1.0},
        horizon_steps=24, step_steps=12, n_scenarios=8, seed=7, **kwargs)


def test_mpc_runs_full_series_with_soc_continuity():
    pv, da, imb = _series()
    res = _mpc().run(pv, da, soc_init=0.5, realised_lambda_imb=imb)
    assert len(res["soc_mwh"]) == len(pv)
    assert res["n_solves"] == 6
    soc = np.array(res["soc_mwh"])
    assert (soc >= 1.0 - 1e-6).all() and (soc <= 9.0 + 1e-6).all()
    # Implemented SoC steps must match implemented charge/discharge.
    p_ch, p_dis = np.array(res["p_ch"]), np.array(res["p_dis"])
    expected_step = 0.94 * p_ch - p_dis / 0.94
    actual_step = np.diff(np.concatenate([[5.0], soc]))
    assert np.allclose(actual_step, expected_step, atol=1e-5)


def test_mpc_no_simultaneous_charge_discharge():
    pv, da, imb = _series()
    res = _mpc().run(pv, da, soc_init=0.5, realised_lambda_imb=imb)
    assert (np.array(res["p_ch"]) * np.array(res["p_dis"]) < 1e-6).all()


def test_mpc_terminal_value_keeps_more_energy_at_window_ends():
    pv, da, imb = _series(T=168)
    drained = _mpc(0.0).run(pv, da, soc_init=0.5, realised_lambda_imb=imb)
    retained = _mpc(120.0).run(pv, da, soc_init=0.5, realised_lambda_imb=imb)
    assert retained["mean_window_end_soc_mwh"] > \
        drained["mean_window_end_soc_mwh"] + 0.5


def test_mpc_is_deterministic():
    pv, da, imb = _series()
    a = _mpc(50.0).run(pv, da, soc_init=0.5, realised_lambda_imb=imb)
    b = _mpc(50.0).run(pv, da, soc_init=0.5, realised_lambda_imb=imb)
    assert a["operating_pnl_eur"] == pytest.approx(b["operating_pnl_eur"])
    assert a["soc_mwh"] == b["soc_mwh"]


def test_mpc_efc_budget_is_respected():
    pv, da, imb = _series(T=168)
    res = _mpc(0.0, efc_budget_total=1.5).run(
        pv, da, soc_init=0.5, realised_lambda_imb=imb)
    assert res["efc_used"] <= 1.5 + 1e-6


def test_mpc_rejects_bad_configuration():
    with pytest.raises(ValueError):
        RollingHorizonMPC({"p_pv": [1.0]})
    with pytest.raises(ValueError):
        RollingHorizonMPC({}, horizon_steps=4, step_steps=8)
    pv, da, _ = _series(T=24)
    with pytest.raises(ValueError):
        _mpc().run(pv, da[:-1])
