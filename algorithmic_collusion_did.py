"""
Algorithmic Pricing Supra-Competitive Markup Index & Difference-in-Differences Forensics
Author: Karsyn Nowlin, Ph.D.

1. Evaluates Q-learning automated repricing equilibrium against Nash-Bertrand and Monopoly benchmarks.
2. Estimates Two-Way Fixed-Effects Difference-in-Differences (TWFE DiD) treatment effects of
   automated repricer adoption across retail product markets with market-clustered standard errors.
3. Runs pre-treatment parallel-trends F-tests aligned with FRE 702 methodological reliability checks.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def simulate_q_learning_duopoly(seed: int = 42, episodes: int = 35_000) -> dict:
    """Tabular Q-learning duopoly in a logit market testing tacit supra-competitive convergence."""
    rng = np.random.default_rng(seed)
    cost = 1.0
    mu = 0.25
    a = 2.0
    price_grid = np.linspace(1.10, 2.10, 11)
    n_p = len(price_grid)

    def profits(p1: float, p2: float) -> tuple[float, float]:
        e1 = np.exp((a - p1) / mu)
        e2 = np.exp((a - p2) / mu)
        denom = 1.0 + e1 + e2
        return float((p1 - cost) * (e1 / denom)), float((p2 - cost) * (e2 / denom))

    # Benchmarks on discrete grid: Static Bertrand-Nash vs. Joint Profit Maximization
    payoff_1 = np.zeros((n_p, n_p))
    joint_payoff = np.zeros((n_p, n_p))
    for i, p1 in enumerate(price_grid):
        for j, p2 in enumerate(price_grid):
            pi1, pi2 = profits(p1, p2)
            payoff_1[i, j] = pi1
            joint_payoff[i, j] = pi1 + pi2

    # Symmetric pure/grid Nash approximation & joint monopoly benchmark
    best_resp = np.argmax(payoff_1, axis=0)
    nash_candidates = [j for j in range(n_p) if best_resp[j] == j]
    nash_idx = nash_candidates[0] if nash_candidates else 2
    pi_nash = payoff_1[nash_idx, nash_idx]

    mono_i, mono_j = np.unravel_index(np.argmax(joint_payoff), joint_payoff.shape)
    pi_mono = joint_payoff[mono_i, mono_j] / 2.0

    # Two independent Q-tables conditioned on prior-period price pair state s = (i, j)
    q1 = rng.uniform(0.0, 0.1, size=(n_p, n_p, n_p))
    q2 = rng.uniform(0.0, 0.1, size=(n_p, n_p, n_p))
    alpha, delta, beta = 0.15, 0.95, 1.8e-4
    s_i, s_j = nash_idx, nash_idx

    for t in range(episodes):
        eps = np.exp(-beta * t)
        a1 = int(rng.integers(n_p)) if rng.random() < eps else int(np.argmax(q1[s_i, s_j]))
        a2 = int(rng.integers(n_p)) if rng.random() < eps else int(np.argmax(q2[s_i, s_j]))
        r1, r2 = profits(price_grid[a1], price_grid[a2])

        q1[s_i, s_j, a1] = (1 - alpha) * q1[s_i, s_j, a1] + alpha * (r1 + delta * np.max(q1[a1, a2]))
        q2[s_i, s_j, a2] = (1 - alpha) * q2[s_i, s_j, a2] + alpha * (r2 + delta * np.max(q2[a1, a2]))
        s_i, s_j = a1, a2

    # Evaluate converged greedy path over 200 periods
    eval_profits, eval_prices = [], []
    for _ in range(200):
        a1 = int(np.argmax(q1[s_i, s_j]))
        a2 = int(np.argmax(q2[s_i, s_j]))
        r1, r2 = profits(price_grid[a1], price_grid[a2])
        eval_profits.append(0.5 * (r1 + r2))
        eval_prices.append(0.5 * (price_grid[a1] + price_grid[a2]))
        s_i, s_j = a1, a2

    mean_pi = float(np.mean(eval_profits))
    collusion_delta = (mean_pi - pi_nash) / max(pi_mono - pi_nash, 1e-9)

    return {
        "Nash_Grid_Price": round(float(price_grid[nash_idx]), 3),
        "Monopoly_Grid_Price": round(float(price_grid[mono_i]), 3),
        "Converged_Algorithmic_Price": round(float(np.mean(eval_prices)), 3),
        "Collusion_Degree_Delta": round(float(collusion_delta), 4),
    }


def generate_retail_panel_and_estimate_did(n_markets: int = 120, n_periods: int = 24, seed: int = 2025) -> tuple[pd.DataFrame, dict]:
    """Generates balanced market-month retail panel and estimates TWFE DiD + pre-trend FRE 702 check."""
    rng = np.random.default_rng(seed)
    adopt_period = 13
    rows = []

    for m in range(n_markets):
        treated = int(m >= n_markets // 2)
        market_fe = rng.normal(0.28, 0.04)
        cost_shock_base = rng.uniform(0.95, 1.10)
        for t in range(1, n_periods + 1):
            time_fe = 0.015 * np.sin(2 * np.pi * t / 12.0) + 0.0012 * t
            post = int(t >= adopt_period)
            did_active = treated * post
            marginal_cost = cost_shock_base + rng.normal(0.0, 0.02)
            # True supra-competitive algorithmic margin lift of +4.6 percentage points post-adoption
            lerner_margin = (
                market_fe
                + time_fe
                + 0.046 * did_active
                - 0.03 * (marginal_cost - 1.0)
                + rng.normal(0.0, 0.014)
            )
            rows.append(
                {
                    "market_id": m,
                    "period": t,
                    "treated": treated,
                    "post": post,
                    "algo_adopted": did_active,
                    "marginal_cost": round(marginal_cost, 4),
                    "lerner_margin": round(lerner_margin, 5),
                }
            )

    panel = pd.DataFrame(rows)

    # TWFE DiD with standard errors clustered at the market level
    twfe = smf.ols("lerner_margin ~ algo_adopted + marginal_cost + C(market_id) + C(period)", data=panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel["market_id"]}
    )

    # FRE 702 Pre-Treatment Parallel Trends Diagnostic (periods < 13 only)
    pre_panel = panel[panel["period"] < adopt_period].copy()
    pre_trend_fit = smf.ols(
        "lerner_margin ~ treated * period + marginal_cost + C(market_id)", data=pre_panel
    ).fit(cov_type="cluster", cov_kwds={"groups": pre_panel["market_id"]})

    summary = {
        "ATT_Margin_Effect": round(float(twfe.params["algo_adopted"]), 5),
        "Clustered_SE": round(float(twfe.bse["algo_adopted"]), 5),
        "t_Statistic": round(float(twfe.tvalues["algo_adopted"]), 2),
        "p_Value": float(twfe.pvalues["algo_adopted"]),
        "PreTrend_SlopeDiff_pValue": round(float(pre_trend_fit.pvalues["treated:period"]), 4),
        "FRE702_ParallelTrends_Pass": bool(pre_trend_fit.pvalues["treated:period"] > 0.10),
        "N_Observations": len(panel),
    }
    return panel, summary


def main():
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    q_res = simulate_q_learning_duopoly()
    panel, did_res = generate_retail_panel_and_estimate_did()

    panel.to_csv(out_dir / "automated_retail_panel.csv", index=False)
    pd.DataFrame([{**q_res, **did_res}]).to_csv(out_dir / "econometric_forensics_summary.csv", index=False)

    print("=== Algorithmic Pricing Q-Learning Equilibrium ===")
    print(q_res)
    print("\n=== TWFE Difference-in-Differences & FRE 702 Pre-Trend Diagnostics ===")
    print(did_res)


if __name__ == "__main__":
    main()
