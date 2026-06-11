"""Stage 3: PPO training on OptionHedgingEnv with stable-baselines3.

- Policy: separate actor/critic MLPs [256, 256], tanh, orthogonal init.
- 1M timesteps, SubprocVecEnv x8, eval every 50k steps on a held-out env.
- Best checkpoint by mean episode reward -> checkpoints/best_model.
- Final: load best model, evaluate 1000 episodes on the same held-out seeds
  as the Stage 2 BS baseline, print side-by-side comparison.
"""

import json
import time

import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from env import OptionHedgingEnv
from evaluate import evaluate_agent, print_results
from bs_baseline import BSDeltaHedger

TOTAL_TIMESTEPS = 1_000_000
EVAL_EVERY = 50_000
N_EVAL_EPISODES_CKPT = 100   # per checkpoint, on held-out env
N_EVAL_EPISODES_FINAL = 1000
CKPT_SEED0 = 50_000          # held-out seeds for checkpoint evals
FINAL_SEED0 = 20_000         # same held-out seeds as the Stage 2 BS baseline

LR_START, LR_END = 3e-4, 1e-5


def lr_schedule(progress_remaining: float) -> float:
    return LR_END + (LR_START - LR_END) * progress_remaining


class PeriodicEvalCallback(BaseCallback):
    def __init__(self, eval_env, every, n_episodes, log_path, ckpt_path):
        super().__init__()
        self.eval_env = eval_env
        self.every = every
        self.n_episodes = n_episodes
        self.log_path = log_path
        self.ckpt_path = ckpt_path
        self.next_eval = every
        self.records = []
        self.best_reward = -np.inf

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            res = evaluate_agent(
                self.model, self.eval_env,
                n_episodes=self.n_episodes, seed0=CKPT_SEED0,
            )
            rec = {k: float(v) for k, v in res.items() if k != "raw"}
            rec["timesteps"] = int(self.num_timesteps)
            self.records.append(rec)
            with open(self.log_path, "w") as f:
                json.dump(self.records, f, indent=2)
            mean_r = res["total_reward_mean"]
            star = ""
            if mean_r > self.best_reward:
                self.best_reward = mean_r
                self.model.save(self.ckpt_path)
                star = "  <- new best, checkpoint saved"
            print(
                f"[eval @ {self.num_timesteps:>9,} steps] "
                f"reward {mean_r:8.3f} ± {res['total_reward_std']:.3f} | "
                f"pnl_var {res['pnl_variance']:8.3f} | "
                f"cost {res['total_cost_mean']:6.3f} | "
                f"hedge_err {res['terminal_hedging_error_mean']:7.3f}{star}",
                flush=True,
            )
        return True


def main():
    train_env = SubprocVecEnv([lambda: OptionHedgingEnv() for _ in range(8)])
    eval_env = OptionHedgingEnv()   # separate held-out instance

    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        learning_rate=lr_schedule,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=nn.Tanh,
            ortho_init=True,
        ),
        verbose=0,
        seed=42,
        device="cpu",
    )

    cb = PeriodicEvalCallback(
        eval_env,
        every=EVAL_EVERY,
        n_episodes=N_EVAL_EPISODES_CKPT,
        log_path="results/training_eval.json",
        ckpt_path="checkpoints/best_model",
    )

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=cb)
    train_env.close()
    print(f"\nTraining finished in {(time.time() - t0) / 60:.1f} min; "
          f"best checkpoint reward {cb.best_reward:.3f}")

    # ----------------------------------------------------------------- #
    # Final evaluation: best PPO vs BS delta baseline, same 1000 episodes
    # ----------------------------------------------------------------- #
    best = PPO.load("checkpoints/best_model", device="cpu")
    final_env = OptionHedgingEnv()

    print("\nEvaluating best PPO checkpoint over 1000 episodes...")
    ppo_res = evaluate_agent(best, final_env, n_episodes=N_EVAL_EPISODES_FINAL,
                             seed0=FINAL_SEED0)
    print("Evaluating BS delta hedger over the same 1000 episodes...")
    bs_res = evaluate_agent(BSDeltaHedger(), final_env,
                            n_episodes=N_EVAL_EPISODES_FINAL, seed0=FINAL_SEED0)

    print_results("PPO (best checkpoint)", ppo_res)
    print_results("BS delta hedger", bs_res)

    rows = [
        ("Total reward", "total_reward_mean", "total_reward_std"),
        ("Total transaction cost ($)", "total_cost_mean", "total_cost_std"),
        ("Total delta_pnl ($)", "total_delta_pnl_mean", "total_delta_pnl_std"),
        ("Terminal hedging error ($)", "terminal_hedging_error_mean",
         "terminal_hedging_error_std"),
        ("Rebalance count", "rebalance_count_mean", "rebalance_count_std"),
    ]
    print("\n" + "=" * 78)
    print(f"{'Metric':<30} {'PPO':>21} {'BS delta':>21}")
    print("-" * 78)
    for label, mk, sk in rows:
        print(f"{label:<30} {ppo_res[mk]:>11.4f} ± {ppo_res[sk]:<7.3f} "
              f"{bs_res[mk]:>11.4f} ± {bs_res[sk]:<7.3f}")
    print(f"{'P&L variance ($^2)':<30} {ppo_res['pnl_variance']:>11.4f}"
          f"{'':<10}{bs_res['pnl_variance']:>11.4f}")
    print("=" * 78)

    if ppo_res["pnl_variance"] >= bs_res["pnl_variance"]:
        print(
            "\nWARNING: PPO did not outperform BS baseline on P&L variance. "
            "Do not interpret this as a passing result."
        )
    else:
        print("\nPPO outperformed BS baseline on P&L variance.")

    out = {
        "ppo": {k: float(v) for k, v in ppo_res.items() if k != "raw"},
        "bs": {k: float(v) for k, v in bs_res.items() if k != "raw"},
        "ppo_raw": {k: v.tolist() for k, v in ppo_res["raw"].items()},
        "bs_raw": {k: v.tolist() for k, v in bs_res["raw"].items()},
    }
    with open("results/final_eval.json", "w") as f:
        json.dump(out, f)
    print("Final evaluation saved to results/final_eval.json")


if __name__ == "__main__":
    main()
