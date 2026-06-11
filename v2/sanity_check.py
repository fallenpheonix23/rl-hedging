"""Stage 1 sanity checker for OptionHedgingEnv.

Runs 100 zero-action episodes, validates the reward stream, verifies the
Black-Scholes greeks against independent closed-form references and finite
differences, and saves diagnostic plots. Raises on any failure.
"""

import math

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import OptionHedgingEnv

FIG_DIR = "results/figures"
N_EPISODES = 100

results = []


def check(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    results.append((name, passed))


# --------------------------------------------------------------------- #
# 1. Black-Scholes greeks vs independent closed form (3 test cases)
# --------------------------------------------------------------------- #
def reference_bs(S, K, T, r, sigma):
    """Independent reference implementation using math.erf only."""
    Phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    phi = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    price = S * Phi(d1) - K * math.exp(-r * T) * Phi(d2)
    delta = Phi(d1)
    gamma = phi(d1) / (S * sigma * math.sqrt(T))
    vega = S * phi(d1) * math.sqrt(T)
    return price, delta, gamma, vega


TEST_CASES = [
    # (S, K, T, r, sigma) — case 1 is the canonical textbook example with
    # well-known values: price 10.4506, delta 0.6368, gamma 0.01876, vega 37.524
    (100.0, 100.0, 1.0, 0.05, 0.20),
    (100.0, 110.0, 0.5, 0.05, 0.25),
    (450.0, 420.0, 42 / 252, 0.05, 0.18),
]

CANONICAL = (10.450584, 0.636831, 0.018762, 37.524035)


def check_greeks():
    env = OptionHedgingEnv()
    for i, (S, K, T, r, sigma) in enumerate(TEST_CASES, 1):
        got = env._compute_bs_greeks(S, K, T, r, sigma)
        ref = reference_bs(S, K, T, r, sigma)
        ok = all(abs(g - rr) < 1e-8 for g, rr in zip(got, ref))
        check(
            f"Greeks test case {i} (S={S}, K={K}, T={T:.3f})",
            ok,
            f"price={got[0]:.6f} delta={got[1]:.6f} gamma={got[2]:.6f} vega={got[3]:.4f}",
        )

    # Canonical literature values for case 1
    got = env._compute_bs_greeks(*TEST_CASES[0])
    ok = all(abs(g - c) < 1e-4 for g, c in zip(got, CANONICAL))
    check("Greeks vs canonical literature values (case 1)", ok)

    # Finite-difference cross-check on case 3
    S, K, T, r, sigma = TEST_CASES[2]
    p = lambda s, v: env._compute_bs_greeks(s, K, T, r, v)[0]
    h = 1e-3
    fd_delta = (p(S + h, sigma) - p(S - h, sigma)) / (2 * h)
    fd_gamma = (p(S + h, sigma) - 2 * p(S, sigma) + p(S - h, sigma)) / h**2
    fd_vega = (p(S, sigma + 1e-5) - p(S, sigma - 1e-5)) / 2e-5
    _, delta, gamma, vega = env._compute_bs_greeks(S, K, T, r, sigma)
    ok = (
        abs(fd_delta - delta) < 1e-5
        and abs(fd_gamma - gamma) < 1e-4
        and abs(fd_vega - vega) < 1e-3
    )
    check(
        "Greeks vs finite differences (case 3)",
        ok,
        f"|d_err|={abs(fd_delta-delta):.2e} |g_err|={abs(fd_gamma-gamma):.2e} "
        f"|v_err|={abs(fd_vega-vega):.2e}",
    )


# --------------------------------------------------------------------- #
# 2. Zero-action episodes
# --------------------------------------------------------------------- #
def run_episodes(action_fn, n, seed0=0, cost_bps=5.0):
    env = OptionHedgingEnv(cost_bps=cost_bps)
    all_rewards, all_dpnl, all_costs, all_trades, ep_lens = [], [], [], [], []
    obs_finite = True
    for ep in range(n):
        obs, _ = env.reset(seed=seed0 + ep)
        done = False
        steps = 0
        prev_pos = 0.0
        while not done:
            obs, r, done, trunc, info = env.step(action_fn(obs))
            obs_finite &= bool(np.isfinite(obs).all())
            all_rewards.append(r)
            all_dpnl.append(info["delta_pnl"])
            all_costs.append(info["transaction_cost"])
            all_trades.append(info["hedge_pos"] - prev_pos)
            prev_pos = info["hedge_pos"]
            steps += 1
        ep_lens.append(steps)
    return (
        np.array(all_rewards),
        np.array(all_dpnl),
        np.array(all_costs),
        np.array(all_trades),
        np.array(ep_lens),
        obs_finite,
    )


def main(cost_bps=5.0):
    print("=" * 60)
    print(f"Stage 1 sanity checks: OptionHedgingEnv (cost_bps={cost_bps:g})")
    print("=" * 60)

    check_greeks()

    rewards, dpnl, costs, _, ep_lens, obs_finite = run_episodes(
        lambda obs: np.array([0.0]), N_EPISODES, cost_bps=cost_bps
    )

    check(
        f"Rewards finite over {N_EPISODES} zero-action episodes",
        bool(np.isfinite(rewards).all()),
        f"{len(rewards)} steps",
    )
    check("Observations finite at every step", obs_finite)
    check(
        "Reward distribution not constant",
        float(np.std(rewards)) > 1e-8,
        f"std={np.std(rewards):.4f}, mean={np.mean(rewards):.4f}",
    )
    check(
        "Episode lengths within [21, 63]",
        bool((ep_lens >= 21).all() and (ep_lens <= 63).all()),
        f"min={ep_lens.min()} max={ep_lens.max()} mean={ep_lens.mean():.1f}",
    )
    check(
        "Zero-action agent pays zero transaction costs",
        bool(np.allclose(costs, 0.0)),
        f"max cost={costs.max():.6f}",
    )

    # Cross-check: a random-action agent must pay cost exactly when a trade
    # executes. Steps where the position is pinned at the +/-3 clip execute a
    # zero trade and legitimately cost nothing. Terminal steps are excluded
    # from the equivalence test because they bundle the hedge-closing cost.
    rng = np.random.default_rng(123)
    _, _, rcosts, rtrades, rlens, _ = run_episodes(
        lambda obs: rng.uniform(-2, 2, size=1), 20, seed0=10_000,
        cost_bps=cost_bps,
    )
    terminal_idx = np.cumsum(rlens) - 1
    non_terminal = np.ones(len(rcosts), dtype=bool)
    non_terminal[terminal_idx] = False
    traded = np.abs(rtrades[non_terminal]) > 1e-12
    paid = rcosts[non_terminal] > 0
    check(
        "Random-action agent: cost > 0 iff a trade executes",
        bool((traded == paid).all() and paid.any()),
        f"mean step cost={rcosts.mean():.4f}, "
        f"{paid.mean():.0%} of steps traded (rest pinned at position clip)",
    )

    # v2 addition: costs must scale exactly linearly in cost_bps. Same env
    # seeds + same action stream at 5 bps and at cost_bps give identical
    # trades, so per-step costs must differ by exactly cost_bps / 5.
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    _, _, c_base, _, _, _ = run_episodes(
        lambda obs: rng_a.uniform(-2, 2, size=1), 10, seed0=11_000, cost_bps=5.0
    )
    _, _, c_scaled, _, _, _ = run_episodes(
        lambda obs: rng_b.uniform(-2, 2, size=1), 10, seed0=11_000,
        cost_bps=cost_bps,
    )
    ratio = cost_bps / 5.0
    check(
        f"Costs scale linearly: cost({cost_bps:g} bps) == {ratio:g} x cost(5 bps)",
        bool(np.allclose(c_scaled, ratio * c_base, rtol=1e-10, atol=1e-12)),
        f"max |diff|={np.max(np.abs(c_scaled - ratio * c_base)):.2e}",
    )

    # ----------------------------------------------------------------- #
    # Plots
    # ----------------------------------------------------------------- #
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(dpnl, bins=60, color="steelblue", edgecolor="k", lw=0.3)
    axes[0].set_title("delta_pnl per step (zero-action)")
    axes[0].set_xlabel("delta_pnl ($)")
    axes[1].hist(costs, bins=30, color="darkorange", edgecolor="k", lw=0.3)
    axes[1].set_title("Transaction cost per step (zero-action)\n(all zero by construction)")
    axes[1].set_xlabel("cost ($)")
    axes[2].hist(ep_lens, bins=np.arange(20.5, 64.5), color="seagreen", edgecolor="k", lw=0.3)
    axes[2].set_title("Episode length (min of 3 expiries)")
    axes[2].set_xlabel("trading days")
    fig.tight_layout()
    suffix = "" if cost_bps == 5.0 else f"_cost{cost_bps:g}bps"
    path = f"{FIG_DIR}/stage1_sanity{suffix}.png"
    fig.savefig(path, dpi=130)
    print(f"\nPlots saved to {path}")

    print("-" * 60)
    failed = [n for n, ok in results if not ok]
    if failed:
        raise RuntimeError(f"Sanity checks FAILED: {failed}")
    print(f"ALL {len(results)} CHECKS PASSED")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-bps", type=float, default=5.0)
    main(cost_bps=ap.parse_args().cost_bps)
