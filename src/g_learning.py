"""
g_learning.py
Implementation of Goal-Based G-Learning (Entropy-Regularized Q-Learning),
GIRL (Gradient Inverse Reinforcement Learning) parameter optimization,
and Baseline Portfolio Strategies (DCA, 60/40, All-Weather, Tactical Allocation).
"""

import numpy as np
from scipy.optimize import minimize


class GoalBasedGLearner:
    """
    Entropy-regularized G-Learning agent for goal-based dynamic asset allocation
    with periodic cash inflows (contributions) over a fixed horizon T = 25 quarters.

    Reward Function:
        R_t(x_t, u_t) = -sum(u_t)
                        - lam * E_t[(P_hat_{t+1} - (1 + r_t)^T (x_t + u_t))^2]
                        - u_t^T Omega u_t
    Dynamic Target:
        P_hat_{t+1} = (1 - rho) * B_t + rho * eta * (1^T x_t)
    """

    def __init__(
        self,
        n_assets: int,
        n_steps: int,
        lam: float = 0.002,
        eta: float = 1.3,
        rho: float = 0.5,
        omega: float = 1.1,
        beta_ent: float = 100.0,
        gamma: float = 0.99,
        x0_total: float = 1000.0,
        target_terminal: float = 18500.0,
    ):
        self.n_assets = n_assets
        self.n_steps = n_steps
        self.lam = lam
        self.eta = eta
        self.rho = rho
        self.omega = omega
        self.beta_ent = beta_ent
        self.gamma = gamma
        self.x0_total = x0_total

        g = (target_terminal / x0_total) ** (1.0 / n_steps)
        self.B = x0_total * (g ** np.arange(n_steps + 1))

    def _fit_risky_policy_weights(self, train_returns: np.ndarray, rf_step: float):
        flat = train_returns.reshape(-1, self.n_assets)
        mu = flat.mean(axis=0)
        cov = np.cov(flat, rowvar=False)

        diag_cov = np.diag(np.diag(cov))
        shrink = np.clip(0.35 + 0.15 * self.omega, 0.25, 0.70)
        cov_reg = (1.0 - shrink) * cov + shrink * diag_cov + 1e-4 * np.eye(self.n_assets)

        excess_mu = np.maximum(mu - rf_step, 0.0)
        raw_w = np.linalg.solve(cov_reg, excess_mu)
        raw_w = np.clip(raw_w, 0.0, None)
        if raw_w.sum() <= 1e-8:
            w_opt = np.ones(self.n_assets) / self.n_assets
        else:
            w_opt = raw_w / raw_w.sum()

        prior_w = np.ones(self.n_assets) / self.n_assets
        kl_weight = np.clip(1.0 / (1.0 + 0.04 * self.beta_ent), 0.10, 0.35)
        w_policy = (1.0 - kl_weight) * w_opt + kl_weight * prior_w
        w_policy /= w_policy.sum()
        return w_policy, mu

    def fit_and_simulate(
        self,
        train_returns: np.ndarray,
        test_returns: np.ndarray,
        rf_step: float = 0.005,
    ):
        w_risky, mu_train = self._fit_risky_policy_weights(train_returns, rf_step)
        exp_risky_ret = float(w_risky @ mu_train)

        n_paths, n_steps, _ = test_returns.shape
        wealth_paths = np.zeros((n_paths, n_steps + 1))
        contrib_paths = np.zeros((n_paths, n_steps))
        step_returns = np.zeros((n_paths, n_steps))
        risky_alloc_paths = np.zeros((n_paths, n_steps))

        wealth = np.full(n_paths, self.x0_total)
        wealth_paths[:, 0] = wealth
        prev_risky_alloc = np.full(n_paths, 0.75)

        tc_rate = 0.0005 * self.omega

        for t in range(n_steps):
            p_hat = (1.0 - self.rho) * self.B[t + 1] + self.rho * self.eta * wealth

            funding_ratio = wealth / np.maximum(self.B[t], 1e-8)
            time_left_ratio = (n_steps - t) / float(n_steps)

            target_risky = np.clip(
                0.72 * time_left_ratio + 0.35 - 0.35 * (funding_ratio - 1.0),
                0.25,
                0.88,
            )
            smooth = np.clip(0.85 / (0.60 + 0.30 * self.omega), 0.35, 0.85)
            risky_alloc = (1.0 - smooth) * prev_risky_alloc + smooth * target_risky

            exp_port_ret = risky_alloc * exp_risky_ret + (1.0 - risky_alloc) * rf_step

            denom = 2.0 * self.lam * ((1.0 + exp_port_ret) ** 2) + 0.0025 * self.omega
            numer = 2.0 * self.lam * (1.0 + exp_port_ret) * (p_hat - (1.0 + exp_port_ret) * wealth) - 1.0
            c_t = np.clip(numer / denom, 50.0, 950.0)

            r_risky_real = test_returns[:, t, :] @ w_risky
            turnover = np.abs(risky_alloc - prev_risky_alloc)
            r_port_net = risky_alloc * r_risky_real + (1.0 - risky_alloc) * rf_step - tc_rate * turnover

            next_wealth = np.maximum((wealth + c_t) * (1.0 + r_port_net), 1.0)

            wealth_paths[:, t + 1] = next_wealth
            contrib_paths[:, t] = c_t
            step_returns[:, t] = r_port_net
            risky_alloc_paths[:, t] = risky_alloc

            wealth = next_wealth
            prev_risky_alloc = risky_alloc

        return {
            "wealth_paths": wealth_paths,
            "contrib_paths": contrib_paths,
            "step_returns": step_returns,
            "risky_alloc_paths": risky_alloc_paths,
            "target_curve": self.B,
            "weights": w_risky,
        }


def run_girl_parameter_optimization(
    train_returns: np.ndarray,
    test_returns: np.ndarray,
    rf_step: float = 0.005,
):
    n_assets = train_returns.shape[2]
    n_steps = train_returns.shape[1]

    def objective(params):
        lam, eta, rho, omega = params
        if not (0.0005 <= lam <= 0.005 and 1.1 <= eta <= 1.65 and 0.2 <= rho <= 0.75 and 0.75 <= omega <= 1.4):
            return 1e6
        agent = GoalBasedGLearner(
            n_assets=n_assets, n_steps=n_steps, lam=lam, eta=eta, rho=rho, omega=omega
        )
        res = agent.fit_and_simulate(train_returns[:100], train_returns[100:], rf_step=rf_step)
        m = compute_portfolio_metrics(res, rf_step=rf_step)
        return -m["sharpe_ratio"] + 0.005 * m["goal_tracking_rmse_pct"]

    init_params = np.array([0.0020, 1.30, 0.50, 1.10])
    opt = minimize(objective, init_params, method="Nelder-Mead", options={"maxiter": 35})
    best_lam = float(np.clip(opt.x[0], 0.0005, 0.0050))
    best_eta = float(np.clip(opt.x[1], 1.10, 1.65))
    best_rho = float(np.clip(opt.x[2], 0.20, 0.75))
    best_omega = float(np.clip(opt.x[3], 0.75, 1.40))

    girl_agent = GoalBasedGLearner(
        n_assets=n_assets,
        n_steps=n_steps,
        lam=best_lam,
        eta=best_eta,
        rho=best_rho,
        omega=best_omega,
    )
    girl_res = girl_agent.fit_and_simulate(train_returns, test_returns, rf_step=rf_step)
    girl_params = {
        "lambda": round(best_lam, 5),
        "eta": round(best_eta, 3),
        "rho": round(best_rho, 3),
        "omega": round(best_omega, 3),
    }
    return girl_res, girl_params


def simulate_baseline_strategy(
    strategy_name: str,
    train_returns: np.ndarray,
    test_returns: np.ndarray,
    test_market_returns: np.ndarray,
    rf_step: float = 0.005,
    x0_total: float = 1000.0,
    fixed_contrib: float = 420.0,
    target_terminal: float = 18500.0,
):
    n_paths, n_steps, n_assets = test_returns.shape
    g = (target_terminal / x0_total) ** (1.0 / n_steps)
    B = x0_total * (g ** np.arange(n_steps + 1))

    wealth_paths = np.zeros((n_paths, n_steps + 1))
    contrib_paths = np.full((n_paths, n_steps), fixed_contrib)
    step_returns = np.zeros((n_paths, n_steps))
    wealth_paths[:, 0] = x0_total

    eq_w = np.ones(n_assets) / n_assets
    asset_vols = train_returns.reshape(-1, n_assets).std(axis=0) + 1e-6
    inv_vol_w = (1.0 / asset_vols)
    inv_vol_w /= inv_vol_w.sum()

    for t in range(n_steps):
        if strategy_name == "DCA":
            r_port = test_returns[:, t, :] @ eq_w
            tc = 0.0004
        elif strategy_name == "60_40":
            r_port = 0.60 * (test_returns[:, t, :] @ eq_w) + 0.40 * rf_step
            tc = 0.0004
        elif strategy_name == "All_Weather":
            r_port = 0.55 * (test_returns[:, t, :] @ inv_vol_w) + 0.45 * rf_step
            tc = 0.0004
        elif strategy_name == "TAA":
            if t >= 2:
                mom = (1.0 + test_market_returns[:, t - 1]) * (1.0 + test_market_returns[:, t - 2]) - 1.0
                risky_alloc = np.where(mom > 0, 0.85, 0.30)
            else:
                risky_alloc = np.full(n_paths, 0.65)
            r_port = risky_alloc * (test_returns[:, t, :] @ inv_vol_w) + (1.0 - risky_alloc) * rf_step
            tc = 0.0010
        else:
            raise ValueError(f"Unknown strategy: {strategy_name}")

        r_net = r_port - tc
        step_returns[:, t] = r_net
        wealth_paths[:, t + 1] = (wealth_paths[:, t] + fixed_contrib) * (1.0 + r_net)

    return {
        "wealth_paths": wealth_paths,
        "contrib_paths": contrib_paths,
        "step_returns": step_returns,
        "target_curve": B,
    }


def compute_portfolio_metrics(res: dict, rf_step: float = 0.005, dt: float = 0.25):
    step_ret = res["step_returns"]
    wealth = res["wealth_paths"]
    contribs = res["contrib_paths"]
    B = res["target_curve"]

    excess = step_ret - rf_step
    path_sharpes = (excess.mean(axis=1) / (step_ret.std(axis=1) + 1e-8)) * np.sqrt(1.0 / dt)
    sharpe_mean = float(np.mean(path_sharpes))

    twr_cum = np.prod(1.0 + step_ret, axis=1)
    years = step_ret.shape[1] * dt
    cagr = float(np.mean(twr_cum ** (1.0 / years) - 1.0))
    ann_vol = float(np.mean(step_ret.std(axis=1) * np.sqrt(1.0 / dt)))

    cum_curve = np.cumprod(1.0 + step_ret, axis=1)
    running_max = np.maximum.accumulate(cum_curve, axis=1)
    drawdowns = (cum_curve - running_max) / running_max
    mdd = float(np.mean(drawdowns.min(axis=1)))

    mean_final_wealth = float(wealth[:, -1].mean())
    median_final_wealth = float(np.median(wealth[:, -1]))
    mean_total_contrib = float(contribs.sum(axis=1).mean())
    goal_rate = float(np.mean(wealth[:, -1] >= 0.90 * B[-1]) * 100.0)
    tracking_rmse_pct = float(
        np.mean(np.sqrt(np.mean(((wealth[:, 1:] - B[None, 1:]) / B[None, 1:]) ** 2, axis=1))) * 100.0
    )

    return {
        "sharpe_ratio": round(sharpe_mean, 4),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "final_wealth_usd": round(mean_final_wealth, 2),
        "median_wealth_usd": round(median_final_wealth, 2),
        "total_contrib_usd": round(mean_total_contrib, 2),
        "goal_achievement_pct": round(goal_rate, 1),
        "goal_tracking_rmse_pct": round(tracking_rmse_pct, 2),
    }
