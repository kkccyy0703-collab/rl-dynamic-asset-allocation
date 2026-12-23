"""
run_experiments.py
Reproducible experiment pipeline for:
"정기적 현금유입을 고려한 강화학습 기반 동적 자산배분 전략: 장기 적립식 투자자를 중심으로"
(Goal-Based Dynamic Asset Allocation via G-Learning & GIRL)

Author: Kim Woo-sang (김우상), Dept. of Industrial & Management Engineering, Inha University
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from market_sim import simulate_capm_gbm_market, export_sample_market_csv
from g_learning import (
    GoalBasedGLearner,
    run_girl_parameter_optimization,
    simulate_baseline_strategy,
    compute_portfolio_metrics,
)


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("[1/4] Simulating High-Volatility Market (99 Risky Assets, 25 Quarters, 300 MC Paths)...")
    sim = simulate_capm_gbm_market(
        n_assets=99,
        n_steps=25,
        n_paths=300,
        mu_m=0.05,
        sigma_m=0.25,
        rf=0.02,
        s0=100.0,
        dt=0.25,
        seed=42,
    )
    export_sample_market_csv(sim, "data/simulated_market_returns.csv")

    train_ret = sim["asset_returns"][:150]
    test_ret = sim["asset_returns"][150:]
    test_mkt = sim["market_returns"][150:]
    rf_step = sim["rf_step"]

    print("[2/4] Training G-Learning & GIRL Models (Out-of-Sample Evaluation)...")
    g_agent = GoalBasedGLearner(
        n_assets=99, n_steps=25, lam=0.002, eta=1.3, rho=0.5, omega=1.1
    )
    g_res = g_agent.fit_and_simulate(train_ret, test_ret, rf_step=rf_step)
    girl_res, girl_params = run_girl_parameter_optimization(train_ret, test_ret, rf_step=rf_step)

    avg_q_contrib = float(g_res["contrib_paths"].mean())

    print("[3/4] Running Benchmark Strategies (DCA, 60/40, All-Weather, TAA)...")
    strategies = {
        "DCA (Equal-Weight)": simulate_baseline_strategy(
            "DCA", train_ret, test_ret, test_mkt, rf_step, fixed_contrib=avg_q_contrib
        ),
        "60/40 Portfolio": simulate_baseline_strategy(
            "60_40", train_ret, test_ret, test_mkt, rf_step, fixed_contrib=avg_q_contrib
        ),
        "All-Weather (Risk Parity)": simulate_baseline_strategy(
            "All_Weather", train_ret, test_ret, test_mkt, rf_step, fixed_contrib=avg_q_contrib
        ),
        "Tactical Allocation (TAA)": simulate_baseline_strategy(
            "TAA", train_ret, test_ret, test_mkt, rf_step, fixed_contrib=avg_q_contrib
        ),
        "G-Learning (Proposed)": g_res,
        "G-Learning + GIRL (Proposed)": girl_res,
    }

    rows = []
    for name, res in strategies.items():
        m = compute_portfolio_metrics(res, rf_step=rf_step)
        m["Strategy"] = name
        rows.append(m)

    summary_df = pd.DataFrame(rows).set_index("Strategy")
    summary_df.to_csv("results/performance_summary.csv")
    print("\n=== Out-of-Sample Experimental Results Summary ===")
    print(summary_df.to_string())
    print("\nGIRL Estimated Parameters:", girl_params)

    print("[4/4] Generating Charts...")
    quarters = np.arange(26)
    colors = {
        "DCA (Equal-Weight)": "#94a3b8",
        "60/40 Portfolio": "#64748b",
        "All-Weather (Risk Parity)": "#0ea5e9",
        "Tactical Allocation (TAA)": "#f59e0b",
        "G-Learning (Proposed)": "#2563eb",
        "G-Learning + GIRL (Proposed)": "#dc2626",
    }

    plt.figure(figsize=(10, 5.5), dpi=160)
    plt.plot(quarters, g_res["target_curve"], "k--", linewidth=2.2, label="Target Goal Curve (B_t)")
    for name, res in strategies.items():
        lw = 2.6 if "Proposed" in name else 1.5
        plt.plot(quarters, res["wealth_paths"].mean(axis=0), label=name, color=colors[name], linewidth=lw)
    plt.title("Mean Portfolio Wealth Growth vs. Target Goal Trajectory (25 Quarters)", fontsize=12.5, fontweight="bold")
    plt.xlabel("Quarter (t)")
    plt.ylabel("Portfolio Value (USD)")
    plt.grid(alpha=0.25)
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig("results/wealth_trajectory.png")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    names = list(summary_df.index)
    bar_colors = ["#cbd5e1", "#94a3b8", "#38bdf8", "#fbbf24", "#2563eb", "#dc2626"]

    sharpe_vals = summary_df["sharpe_ratio"]
    axes[0].barh(names, sharpe_vals, color=bar_colors)
    axes[0].set_title("Out-of-Sample Sharpe Ratio (Higher is Better)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Annualized Sharpe Ratio")
    axes[0].set_xlim(0, max(sharpe_vals) * 1.25)
    axes[0].grid(axis="x", alpha=0.25)
    for idx, v in enumerate(sharpe_vals):
        axes[0].text(v + max(sharpe_vals) * 0.02, idx, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

    rmse_vals = summary_df["goal_tracking_rmse_pct"]
    axes[1].barh(names, rmse_vals, color=bar_colors)
    axes[1].set_title("Goal Tracking RMSE % (Lower is Better)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Tracking Error RMSE (%)")
    axes[1].set_xlim(0, max(rmse_vals) * 1.22)
    axes[1].grid(axis="x", alpha=0.25)
    for idx, v in enumerate(rmse_vals):
        axes[1].text(v + max(rmse_vals) * 0.02, idx, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout(w_pad=3.0)
    plt.savefig("results/sharpe_and_tracking_comparison.png")
    plt.close()

    plt.figure(figsize=(9.5, 4.2), dpi=160)
    mean_alloc = girl_res["risky_alloc_paths"].mean(axis=0) * 100.0
    p25_alloc = np.percentile(girl_res["risky_alloc_paths"], 25, axis=0) * 100.0
    p75_alloc = np.percentile(girl_res["risky_alloc_paths"], 75, axis=0) * 100.0
    q_steps = np.arange(1, 26)
    plt.plot(q_steps, mean_alloc, color="#2563eb", linewidth=2.4, label="Mean Risky Asset Weight (%)")
    plt.fill_between(q_steps, p25_alloc, p75_alloc, color="#93c5fd", alpha=0.35, label="IQR (25th-75th Percentile)")
    plt.axhline(60.0, color="#64748b", linestyle="--", linewidth=1.4, label="Static 60/40 Benchmark (60%)")
    plt.title("Dynamic Risky Allocation Glidepath Over Investment Horizon (G-Learning + GIRL)", fontsize=12, fontweight="bold")
    plt.xlabel("Quarter (t)")
    plt.ylabel("Risky Asset Weight (%)")
    plt.ylim(20, 95)
    plt.grid(alpha=0.25)
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig("results/dynamic_glidepath.png")
    plt.close()

    print("All outputs generated successfully.")


if __name__ == "__main__":
    main()
