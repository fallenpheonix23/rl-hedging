"""Stage 2: PPO training sweep across transaction-cost levels.

For each cost_bps in [5, 25, 50, 100, 200]:
- train PPO (identical architecture/hyperparameters to v1) for 1M steps on
  8 SubprocVecEnv workers; if held-out eval reward has not plateaued,
  extend that level to 2M steps (noted in the output and results).
- save best checkpoint (by mean eval reward) to checkpoints/best_cost{c}bps
- evaluate PPO vs naive delta vs tuned-band delta on 1000 shared held-out
  seeds (seed block 400k, identical across all agents and cost levels),
  deterministic=True, and flag whether PPO beats the tuned band on P&L
  variance.

Seed blocks: training (env-internal), checkpoint evals 50k, band calibration
300k (Stage 1), final paired evaluation 400k.
"""

import json
import time

import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from env import OptionHedgingEnv
from evaluate import evaluate_agent
from bs_baseline import BSDeltaHedger
from band_baseline import BandedDeltaHedger

COST_SWEEP = [5, 25, 50, 100, 200]
BASE_TIMESTEPS = 1_000_000
MAX_TIMESTEPS = 2_000_000
EVAL_EVERY = 50_000
N_EVAL_CKPT = 100
N_EVAL_FINAL = 1000
CKPT_SEED0 = 50_000
FINAL_SEED0 = 400_000

LR_START, LR_END = 3e-4, 1e-5


def lr_schedule(progress_remaining):
    return LR_END + (LR_START - LR_END) * progress_remaining


class PeriodicEvalCallback(BaseCallback):
    def __init__(self, eval_env, ckpt_path):
        super().__init__()
        self.eval_env = eval_env
        self.ckpt_path = ckpt_path
        self.next_eval = EVAL_EVERY
        self.records = []
        self.best_reward = -np.inf

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += EVAL_EVERY
            res = evaluate_agent(self.model, self.eval_env,
                                 n_episodes=N_EVAL_CKPT, seed0=CKPT_SEED0)
            rec = {k: float(v) for k, v in res.items() if k != "raw"}
            rec["timesteps"] = int(self.num_timesteps)
            self.records.append(rec)
            star = ""
            if res["total_reward_mean"] > self.best_reward:
                self.best_reward = res["total_reward_mean"]
                self.model.save(self.ckpt_path)
                star = " *best"
            print(f"  [{self.num_timesteps:>9,}] reward {res['total_reward_mean']:9.3f} "
                  f"| pnl_var {res['pnl_variance']:9.3f} "
                  f"| cost {res['total_cost_mean']:7.3f}"
                  f"| reb {res['rebalance_count_mean']:5.1f}{star}", flush=True)
        return True


def plateaued(records):
    """Compare mean eval reward of the last 4 checkpoints vs the 4 before."""
    if len(records) < 8:
        return True
    last4 = np.mean([r["total_reward_mean"] for r in records[-4:]])
    prev4 = np.mean([r["total_reward_mean"] for r in records[-8:-4]])
    improvement = last4 - prev4
    still_improving = improvement > max(0.02 * abs(last4), 0.1)
    print(f"  plateau check: last4 {last4:.3f} vs prev4 {prev4:.3f} "
          f"(improvement {improvement:+.3f}) -> "
          f"{'still improving' if still_improving else 'plateaued'}")
    return not still_improving


def train_level(cost):
    print(f"\n{'=' * 70}\nTraining PPO at cost_bps={cost}\n{'=' * 70}", flush=True)
    train_env = SubprocVecEnv([lambda c=cost: OptionHedgingEnv(cost_bps=c)
                               for _ in range(8)])
    eval_env = OptionHedgingEnv(cost_bps=cost)
    ckpt = f"checkpoints/best_cost{cost}bps"

    model = PPO(
        "MlpPolicy", train_env,
        n_steps=2048, batch_size=256, n_epochs=10, gamma=0.99,
        gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
        max_grad_norm=0.5, learning_rate=lr_schedule,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                           activation_fn=nn.Tanh, ortho_init=True),
        verbose=0, seed=42, device="cpu",
    )
    cb = PeriodicEvalCallback(eval_env, ckpt)

    t0 = time.time()
    model.learn(total_timesteps=BASE_TIMESTEPS, callback=cb)
    extended = False
    if not plateaued(cb.records):
        extended = True
        print(f"  NOTE: cost_bps={cost} not plateaued at 1M steps -> "
              f"extending to {MAX_TIMESTEPS:,} steps "
              f"(lr schedule runs a second decay leg)", flush=True)
        model.learn(total_timesteps=MAX_TIMESTEPS - BASE_TIMESTEPS,
                    callback=cb, reset_num_timesteps=False)
    train_env.close()
    mins = (time.time() - t0) / 60
    print(f"  done in {mins:.1f} min; best ckpt reward {cb.best_reward:.3f}; "
          f"extended={extended}", flush=True)

    with open(f"results/training_eval_cost{cost}.json", "w") as f:
        json.dump({"records": cb.records, "extended": extended,
                   "minutes": mins}, f, indent=2)
    return extended


def eval_level(cost, tuned_h):
    env = OptionHedgingEnv(cost_bps=cost)
    agents = {
        "ppo": PPO.load(f"checkpoints/best_cost{cost}bps", device="cpu"),
        "naive_delta": BSDeltaHedger(),
        "tuned_band": BandedDeltaHedger(tuned_h),
    }
    out = {"tuned_h": tuned_h}
    for name, agent in agents.items():
        res = evaluate_agent(agent, env, n_episodes=N_EVAL_FINAL,
                             seed0=FINAL_SEED0)
        out[name] = {k: float(v) for k, v in res.items() if k != "raw"}
        out[name + "_raw"] = {k: v.tolist() for k, v in res["raw"].items()}

    print(f"\ncost_bps={cost} (tuned band h={tuned_h}) — 1000 shared held-out episodes")
    hdr = f"{'metric':<28}{'PPO':>14}{'naive delta':>14}{'tuned band':>14}"
    print(hdr + "\n" + "-" * len(hdr))
    for label, key in [
        ("total reward", "total_reward_mean"),
        ("total cost ($)", "total_cost_mean"),
        ("P&L variance ($^2)", "pnl_variance"),
        ("hedging error mean ($)", "terminal_hedging_error_mean"),
        ("hedging error std ($)", "terminal_hedging_error_std"),
        ("rebalance count", "rebalance_count_mean"),
    ]:
        print(f"{label:<28}" + "".join(
            f"{out[a][key]:>14.4f}" for a in ["ppo", "naive_delta", "tuned_band"]))

    beats = out["ppo"]["pnl_variance"] < out["tuned_band"]["pnl_variance"]
    out["ppo_beats_tuned_band_on_pnl_variance"] = bool(beats)
    print(f"PPO {'BEATS' if beats else 'DOES NOT BEAT'} the tuned-band baseline "
          f"on P&L variance at cost_bps={cost} "
          f"({out['ppo']['pnl_variance']:.3f} vs "
          f"{out['tuned_band']['pnl_variance']:.3f})", flush=True)
    return out


def main():
    with open("results/tuned_bands.json") as f:
        tuned = {int(k): float(v) for k, v in json.load(f).items()}

    all_eval = {}
    for cost in COST_SWEEP:
        train_level(cost)
        all_eval[cost] = eval_level(cost, tuned[cost])
        with open("results/sweep_eval.json", "w") as f:
            json.dump({str(k): v for k, v in all_eval.items()}, f)

    print("\n" + "=" * 70)
    print("SWEEP SUMMARY — does PPO beat the tuned band on P&L variance?")
    for cost in COST_SWEEP:
        e = all_eval[cost]
        print(f"  cost_bps={cost:>3}: PPO {e['ppo']['pnl_variance']:9.3f} vs "
              f"band {e['tuned_band']['pnl_variance']:9.3f} -> "
              f"{'YES' if e['ppo_beats_tuned_band_on_pnl_variance'] else 'NO'}")
    print("Sweep complete; results in results/sweep_eval.json")


if __name__ == "__main__":
    main()
