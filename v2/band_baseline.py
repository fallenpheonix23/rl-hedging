"""Stage 1: banded delta hedging baseline and per-cost band-width tuning.

BandedDeltaHedger rebalances fully to the BS target delta only when the
current hedge drifts more than `band_width` from it; otherwise it holds.
band_width=0 reduces to the naive BSDeltaHedger.

tune_bands() grid-searches band_width per cost level, minimising
    objective = var(net episode P&L) + mean(total episode cost)
on a 200-episode calibration set (seeds disjoint from training and from the
final held-out evaluation). Results go to results/tuned_bands.json.
"""

import json

import numpy as np

from env import OptionHedgingEnv
from evaluate import evaluate_agent
from bs_baseline import IDX_HEDGE, IDX_NET_DELTA

COST_SWEEP = [5, 25, 50, 100, 200]
BAND_GRID = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00, 1.50]
CALIB_SEED0 = 300_000
CALIB_EPISODES = 200


class BandedDeltaHedger:
    """Rebalance to -net_delta only when |hedge - target| > band_width."""

    def __init__(self, band_width, max_position=3.0, n_options=3, max_trade=2.0):
        self.band_width = band_width
        self.max_position = max_position
        self.n_options = n_options
        self.max_trade = max_trade

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        hedge_pos = obs[IDX_HEDGE] * self.max_position
        target = -(obs[IDX_NET_DELTA] * self.n_options)
        if abs(hedge_pos - target) > self.band_width:
            action = np.clip(target - hedge_pos, -self.max_trade, self.max_trade)
        else:
            action = 0.0
        return np.array([action], dtype=np.float32), None


def objective(res):
    return res["pnl_variance"] + res["total_cost_mean"]


def tune_bands(verbose=True):
    tuned = {}
    for cost in COST_SWEEP:
        env = OptionHedgingEnv(cost_bps=cost)
        scores = {}
        for h in BAND_GRID:
            res = evaluate_agent(BandedDeltaHedger(h), env,
                                 n_episodes=CALIB_EPISODES, seed0=CALIB_SEED0)
            scores[h] = (objective(res), res["pnl_variance"], res["total_cost_mean"])
        best_h = min(scores, key=lambda h: scores[h][0])
        tuned[cost] = best_h
        if verbose:
            print(f"\ncost_bps={cost}: tuned band h={best_h}")
            print(f"  {'h':>5}  {'objective':>10}  {'pnl_var':>9}  {'mean_cost':>9}")
            for h, (o, v, c) in scores.items():
                mark = "  <- selected" if h == best_h else ""
                print(f"  {h:>5.2f}  {o:>10.3f}  {v:>9.3f}  {c:>9.3f}{mark}")
    return tuned


def main():
    tuned = tune_bands()
    with open("results/tuned_bands.json", "w") as f:
        json.dump({str(k): v for k, v in tuned.items()}, f, indent=2)
    print(f"\nTuned bands saved to results/tuned_bands.json: {tuned}")

    # Self-checks
    assert all(np.isfinite(v) for v in tuned.values()), "non-finite band"
    hs = [tuned[c] for c in COST_SWEEP]
    if not all(b >= a for a, b in zip(hs, hs[1:])):
        print("NOTE: tuned band width is not monotone in cost "
              "(possible calibration noise) — inspect the grids above.")
    print("Band tuning complete.")


if __name__ == "__main__":
    main()
