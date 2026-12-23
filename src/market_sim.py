"""
market_sim.py
Geometric Brownian Motion (GBM) + Single-Factor CAPM Multi-Asset Market Simulator
for Goal-Based Dynamic Asset Allocation with Periodic Cash Inflows.
"""

import numpy as np
import pandas as pd


def simulate_capm_gbm_market(
    n_assets: int = 99,
    n_steps: int = 25,
    n_paths: int = 300,
    mu_m: float = 0.05,
    sigma_m: float = 0.25,
    rf: float = 0.02,
    s0: float = 100.0,
    dt: float = 0.25,
    seed: int = 42,
):
    """
    Simulate 25 quarterly steps for a market index and 99 risky assets
    under a high-volatility regime (sigma_m = 0.25) with cross-sectional
    CAPM betas and factor alphas.
    """
    rng = np.random.default_rng(seed)

    betas = rng.uniform(0.60, 1.40, size=n_assets)
    alphas_ann = rng.normal(0.015, 0.035, size=n_assets)
    idio_vols = rng.uniform(0.10, 0.24, size=n_assets)

    mu_eff = mu_m + 0.045
    z_m = rng.standard_normal(size=(n_paths, n_steps))
    market_log_ret = (mu_eff - 0.5 * sigma_m**2) * dt + sigma_m * np.sqrt(dt) * z_m
    market_returns = np.exp(market_log_ret) - 1.0

    market_prices = np.zeros((n_paths, n_steps + 1))
    market_prices[:, 0] = s0
    for t in range(n_steps):
        market_prices[:, t + 1] = market_prices[:, t] * (1.0 + market_returns[:, t])

    rf_step = rf * dt
    z_eps = rng.standard_normal(size=(n_paths, n_steps, n_assets))
    excess_m = market_returns[:, :, None] - rf_step
    asset_returns = (
        rf_step
        + alphas_ann[None, None, :] * dt
        + betas[None, None, :] * excess_m
        + idio_vols[None, None, :] * np.sqrt(dt) * z_eps
    )
    asset_returns = np.clip(asset_returns, -0.50, 0.80)

    return {
        "asset_returns": asset_returns,
        "market_returns": market_returns,
        "market_prices": market_prices,
        "betas": betas,
        "idio_vols": idio_vols,
        "rf_step": rf_step,
        "dt": dt,
    }


def export_sample_market_csv(sim_data: dict, filepath: str):
    """Export representative simulation path 0 to CSV."""
    n_steps, n_assets = sim_data["asset_returns"][0].shape
    cols = ["Market_Return"] + [f"Asset_{i+1:02d}" for i in range(n_assets)]
    data = np.column_stack([sim_data["market_returns"][0], sim_data["asset_returns"][0]])
    df = pd.DataFrame(data, columns=cols)
    df.index.name = "Quarter"
    df.to_csv(filepath)
    return df
