"""Shared evaluation utilities: evaluate_agent() used by Stages 2-4."""

import numpy as np


def evaluate_agent(agent, env, n_episodes=1000, seed0=20_000, collect_history=False):
    """Run an agent for n_episodes and aggregate per-episode metrics.

    The agent must expose predict(obs, deterministic=True) -> (action, state)
    (stable-baselines3 convention).

    Returns a dict with mean/std of: total reward, total transaction costs,
    total delta_pnl, terminal hedging error (= total delta_pnl, the
    replication error of the hedged book excluding costs), rebalance count
    (steps with |action| > 0.01), plus the variance of net episode P&L
    (delta_pnl - costs) across episodes.
    """
    totals = {k: [] for k in ["reward", "cost", "delta_pnl", "rebalances", "net_pnl"]}
    histories = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        done = False
        ep_r = ep_c = ep_d = 0.0
        n_reb = 0
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            if abs(float(np.asarray(action).reshape(-1)[0])) > 0.01:
                n_reb += 1
            obs, r, done, trunc, info = env.step(action)
            ep_r += r
            ep_c += info["transaction_cost"]
            ep_d += info["delta_pnl"]
        totals["reward"].append(ep_r)
        totals["cost"].append(ep_c)
        totals["delta_pnl"].append(ep_d)
        totals["rebalances"].append(n_reb)
        totals["net_pnl"].append(ep_d - ep_c)
        if collect_history:
            histories.append(env.render())

    t = {k: np.asarray(v) for k, v in totals.items()}
    results = {
        "total_reward_mean": t["reward"].mean(),
        "total_reward_std": t["reward"].std(),
        "total_cost_mean": t["cost"].mean(),
        "total_cost_std": t["cost"].std(),
        "total_delta_pnl_mean": t["delta_pnl"].mean(),
        "total_delta_pnl_std": t["delta_pnl"].std(),
        "terminal_hedging_error_mean": t["delta_pnl"].mean(),
        "terminal_hedging_error_std": t["delta_pnl"].std(),
        "rebalance_count_mean": t["rebalances"].mean(),
        "rebalance_count_std": t["rebalances"].std(),
        "pnl_variance": t["net_pnl"].var(),
        "raw": t,
    }
    if collect_history:
        results["histories"] = histories
    return results


def print_results(name, res):
    print(f"\n{name}")
    print("-" * 58)
    rows = [
        ("Total reward", "total_reward"),
        ("Total transaction cost ($)", "total_cost"),
        ("Total delta_pnl ($)", "total_delta_pnl"),
        ("Terminal hedging error ($)", "terminal_hedging_error"),
        ("Rebalance count (|a|>0.01)", "rebalance_count"),
    ]
    for label, key in rows:
        print(f"  {label:<34} {res[key + '_mean']:>10.4f} ± {res[key + '_std']:.4f}")
    print(f"  {'P&L variance ($^2)':<34} {res['pnl_variance']:>10.4f}")
