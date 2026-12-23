"""Synthetic imbalance-price scenario generation.

These scenarios are *synthetic*: an AR(1) spread around the day-ahead price
plus occasional spikes. They exist so the stochastic model and its CVaR term
can be exercised reproducibly until a real reBAP series aligned with PV and
day-ahead prices is available (see DATA_SOURCES.md). Do not present results
based on them as empirical market results.
"""

from __future__ import annotations

import numpy as np


def generate_imbalance_scenarios(lambda_da, n_scenarios=50, seed=42,
                                 sigma_eur_per_mwh=25.0, ar1=0.6,
                                 spike_probability=0.02,
                                 spike_scale_eur_per_mwh=150.0):
    """Return ``(lambda_imb, pi_s)``: seeded synthetic imbalance scenarios.

    ``lambda_imb`` has shape ``(n_scenarios, len(lambda_da))``; ``pi_s`` is
    equiprobable. Same seed and inputs give identical output.
    """
    lambda_da = np.asarray(lambda_da, dtype=float)
    if lambda_da.ndim != 1 or lambda_da.size == 0:
        raise ValueError("lambda_da must be a non-empty 1-D array")
    if not np.all(np.isfinite(lambda_da)):
        raise ValueError("lambda_da must contain only finite values")
    if int(n_scenarios) != n_scenarios or n_scenarios < 1:
        raise ValueError("n_scenarios must be a positive integer")
    if sigma_eur_per_mwh < 0 or spike_scale_eur_per_mwh < 0:
        raise ValueError("sigma and spike scale must be non-negative")
    if not -1.0 < ar1 < 1.0:
        raise ValueError("ar1 must satisfy -1 < ar1 < 1")
    if not 0.0 <= spike_probability <= 1.0:
        raise ValueError("spike_probability must lie in [0, 1]")

    rng = np.random.default_rng(seed)
    T = len(lambda_da)
    innovations = rng.normal(0.0, sigma_eur_per_mwh, size=(n_scenarios, T))
    spread = np.zeros((n_scenarios, T))
    scale = np.sqrt(max(1.0 - ar1 ** 2, 0.0))
    spread[:, 0] = innovations[:, 0]
    for t in range(1, T):
        spread[:, t] = ar1 * spread[:, t - 1] + scale * innovations[:, t]
    spikes = (
        (rng.random((n_scenarios, T)) < spike_probability)
        * rng.normal(0.0, spike_scale_eur_per_mwh, size=(n_scenarios, T))
    )
    lambda_imb = lambda_da[np.newaxis, :] + spread + spikes
    pi_s = np.full(n_scenarios, 1.0 / n_scenarios)
    return lambda_imb, pi_s
