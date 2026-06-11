"""Stage 2: Black-Scholes delta hedging baseline on OptionHedgingEnv."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import OptionHedgingEnv
from evaluate import evaluate_agent, print_results

FIG_DIR = "results/figures"

# Observation layout (see env._get_obs): index 16 = hedge_pos / max_position,
# index 17 = portfolio net delta / n_options.
IDX_HEDGE = 16
IDX_NET_DELTA = 17


class BSDeltaHedger:
    """Sets the hedge position to minus the portfolio net delta each step."""

    def __init__(self, max_position=3.0, n_options=3, max_trade=2.0):
        self.max_position = max_position
        self.n_options = n_options
        self.max_trade = max_trade

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        hedge_pos = obs[IDX_HEDGE] * self.max_position
        net_delta = obs[IDX_NET_DELTA] * self.n_options
        target = -net_delta
        action = np.clip(target - hedge_pos, -self.max_trade, self.max_trade)
        return np.array([action], dtype=np.float32), None


def main():
    env = OptionHedgingEnv()
    agent = BSDeltaHedger()
    print("Evaluating BS delta hedger over 1000 episodes...")
    res = evaluate_agent(agent, env, n_episodes=1000)
    print_results("BS delta hedger (1000 episodes)", res)

    # Verification: mean terminal hedging error should be ~0 under GBM.
    mean_err = res["terminal_hedging_error_mean"]
    std_err = res["terminal_hedging_error_std"]
    se = std_err / np.sqrt(len(res["raw"]["delta_pnl"]))
    threshold = 0.1 * std_err
    ok = abs(mean_err) < threshold
    print(
        f"\n[{'PASS' if ok else 'FAIL'}] |mean terminal hedging error| < 0.1 * std: "
        f"|{mean_err:.4f}| vs {threshold:.4f} (std err of mean = {se:.4f})"
    )

    raw = res["raw"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(raw["delta_pnl"], bins=60, color="steelblue", edgecolor="k", lw=0.3)
    axes[0].axvline(mean_err, color="red", ls="--", label=f"mean={mean_err:.2f}")
    axes[0].set_title("Terminal hedging error per episode")
    axes[0].set_xlabel("total delta_pnl ($)")
    axes[0].legend()
    axes[1].hist(raw["cost"], bins=50, color="darkorange", edgecolor="k", lw=0.3)
    axes[1].set_title("Total transaction cost per episode")
    axes[1].set_xlabel("cost ($)")
    axes[2].hist(raw["rebalances"], bins=np.arange(-0.5, raw["rebalances"].max() + 1.5),
                 color="seagreen", edgecolor="k", lw=0.3)
    axes[2].set_title("Rebalance count per episode (|action| > 0.01)")
    axes[2].set_xlabel("rebalances")
    fig.tight_layout()
    path = f"{FIG_DIR}/stage2_bs_baseline.png"
    fig.savefig(path, dpi=130)
    print(f"Plots saved to {path}")

    if not ok:
        raise RuntimeError(
            "Mean terminal hedging error is not close to zero — environment "
            "needs diagnosis before proceeding."
        )
    print("\nALL STAGE 2 CHECKS PASSED")


if __name__ == "__main__":
    main()
