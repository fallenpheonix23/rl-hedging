"""Stage 0.2: re-evaluate the v1 best PPO checkpoint (read-only) vs BS delta.

Uses deterministic=True (policy mean) on 1000 fresh held-out seeds, disjoint
from v1's training seeds and from v1's evaluation seeds, to test whether the
small P&L-variance gap seen in v1 (7.80 vs 7.52 on seed set 20k) is a real
edge for the baseline or seed noise.
"""

import json

import numpy as np
from stable_baselines3 import PPO

from env import OptionHedgingEnv
from evaluate import evaluate_agent, print_results
from bs_baseline import BSDeltaHedger

V1_CKPT = "../v1/checkpoints/best_model"  # v1 artifact, read-only
SEED0 = 200_000   # fresh held-out block (v1 used 20k eval / 50k ckpt evals)
N_EPISODES = 1000


def main():
    ppo = PPO.load(V1_CKPT, device="cpu")
    env = OptionHedgingEnv()

    print(f"Re-evaluating v1 checkpoint on {N_EPISODES} fresh held-out seeds "
          f"(seed0={SEED0}, deterministic=True)...")
    ppo_res = evaluate_agent(ppo, env, n_episodes=N_EPISODES, seed0=SEED0)
    bs_res = evaluate_agent(BSDeltaHedger(), env, n_episodes=N_EPISODES, seed0=SEED0)

    print_results("PPO (v1 best checkpoint)", ppo_res)
    print_results("BS delta hedger", bs_res)

    pv_ppo, pv_bs = ppo_res["pnl_variance"], bs_res["pnl_variance"]
    gap_pct = (pv_ppo - pv_bs) / pv_bs * 100

    # Paired per-episode net-P&L comparison for a noise estimate of the gap:
    # bootstrap the variance difference over episodes.
    rng = np.random.default_rng(0)
    d_ppo = ppo_res["raw"]["net_pnl"]
    d_bs = bs_res["raw"]["net_pnl"]
    n = len(d_ppo)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        boot.append(d_ppo[idx].var() - d_bs[idx].var())
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print("\n" + "=" * 60)
    print(f"P&L variance: PPO {pv_ppo:.4f} vs BS {pv_bs:.4f} "
          f"-> gap {pv_ppo - pv_bs:+.4f} $^2 ({gap_pct:+.2f}%)")
    print(f"Paired bootstrap 95% CI for the variance gap: "
          f"[{lo:+.4f}, {hi:+.4f}] $^2")
    if hi < 0:
        verdict = "PPO is significantly BETTER than BS delta (unexpected at 5 bps)."
    elif lo > 0:
        verdict = ("PPO is statistically slightly WORSE than BS delta; "
                   "it matched but did not exactly reach the analytic optimum.")
    else:
        verdict = ("Gap is statistically indistinguishable from zero: "
                   "PPO matched the analytic optimum.")
    print(verdict)
    print("=" * 60)

    with open("results/stage0_reeval.json", "w") as f:
        json.dump({
            "seed0": SEED0,
            "ppo": {k: float(v) for k, v in ppo_res.items() if k != "raw"},
            "bs": {k: float(v) for k, v in bs_res.items() if k != "raw"},
            "gap_pct": gap_pct,
            "gap_ci95": [float(lo), float(hi)],
            "verdict": verdict,
        }, f, indent=2)
    print("Saved to results/stage0_reeval.json")


if __name__ == "__main__":
    main()
