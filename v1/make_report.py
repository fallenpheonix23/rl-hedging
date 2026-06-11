"""Stage 4: final evaluation figures and PDF report (results/hedging_report.pdf).

Consumes:
- results/final_eval.json   (Stage 3: 1000-episode PPO vs BS, incl. raw arrays)
- results/training_eval.json (Stage 3: checkpoint evaluations)
- checkpoints/best_model    (best PPO)
- Stage 1/2 figure PNGs

Produces results/figures/*.png and a 9-page results/hedging_report.pdf.
"""

import json
import subprocess
import sys
from datetime import date

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import gaussian_kde
from stable_baselines3 import PPO

from env import OptionHedgingEnv
from bs_baseline import BSDeltaHedger

FIG_DIR = "results/figures"
PAGE = (8.5, 11)  # letter portrait
C_PPO, C_BS = "#d62728", "#1f77b4"

# --------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------- #
with open("results/final_eval.json") as f:
    FINAL = json.load(f)
with open("results/training_eval.json") as f:
    TRAIN = json.load(f)

PPO_RAW = {k: np.array(v) for k, v in FINAL["ppo_raw"].items()}
BS_RAW = {k: np.array(v) for k, v in FINAL["bs_raw"].items()}
PPO_M, BS_M = FINAL["ppo"], FINAL["bs"]

ppo_model = PPO.load("checkpoints/best_model", device="cpu")
bs_agent = BSDeltaHedger()


# --------------------------------------------------------------------- #
# Sample episodes: same seed -> same portfolio and same price path
# --------------------------------------------------------------------- #
def episode_moneyness(seed):
    env = OptionHedgingEnv()
    env.reset(seed=seed)
    return float(np.mean(env.S / env.strikes))


def pick_sample_seeds():
    """Find seeds for ITM / OTM / ATM / mildly-ITM / mildly-OTM portfolios."""
    buckets = {
        "ITM (S0 well above strikes)": lambda m: m >= 1.06,
        "OTM (S0 well below strikes)": lambda m: m <= 0.94,
        "ATM (S0 near strikes)": lambda m: abs(m - 1.0) <= 0.01,
        "mildly ITM": lambda m: 1.02 <= m <= 1.05,
        "mildly OTM": lambda m: 0.95 <= m <= 0.98,
    }
    chosen = {}
    seed = 90_000
    while len(chosen) < len(buckets) and seed < 91_000:
        m = episode_moneyness(seed)
        for name, cond in buckets.items():
            if name not in chosen and cond(m):
                chosen[name] = (seed, m)
                break
        seed += 1
    assert len(chosen) == len(buckets), f"only found {list(chosen)}"
    return chosen


def run_episode(agent, seed):
    env = OptionHedgingEnv()
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        obs, r, done, trunc, info = env.step(action)
    return env.render()


def episode_panels(axes, name, seed, m):
    h_ppo = run_episode(ppo_model, seed)
    h_bs = run_episode(bs_agent, seed)
    assert np.allclose(h_ppo["S"], h_bs["S"]), "paths must match across agents"
    t = np.arange(len(h_ppo["S"]))

    ax = axes[0]
    ax.plot(t, h_ppo["S"], color="k", lw=1.2)
    for K in h_ppo["strikes"]:
        ax.axhline(K, color="gray", ls=":", lw=0.8)
    ax.set_title(f"{name}\nseed {seed}, avg S0/K={m:.3f}", fontsize=8)
    ax.set_ylabel("S (strikes dotted)", fontsize=7)

    ax = axes[1]
    ax.plot(t, h_ppo["hedge_pos"], color=C_PPO, lw=1.2, label="PPO")
    ax.plot(t, h_bs["hedge_pos"], color=C_BS, lw=1.2, label="BS")
    ax.set_title("Hedge position", fontsize=8)
    ax.legend(fontsize=6)

    ax = axes[2]
    ax.plot(t, h_ppo["net_delta"], color="gray", lw=1.0, label="book net delta")
    ax.plot(t, np.array(h_ppo["net_delta"]) + np.array(h_ppo["hedge_pos"]),
            color=C_PPO, lw=1.2, label="residual PPO")
    ax.plot(t, np.array(h_bs["net_delta"]) + np.array(h_bs["hedge_pos"]),
            color=C_BS, lw=1.2, label="residual BS")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title("Net portfolio delta", fontsize=8)
    ax.legend(fontsize=6)

    ax = axes[3]
    ax.plot(t[1:], np.cumsum(h_ppo["transaction_cost"]), color=C_PPO, lw=1.2, label="PPO")
    ax.plot(t[1:], np.cumsum(h_bs["transaction_cost"]), color=C_BS, lw=1.2, label="BS")
    ax.set_title("Cumulative transaction cost ($)", fontsize=8)
    ax.legend(fontsize=6)
    for a in axes:
        a.tick_params(labelsize=6)
        a.set_xlabel("trading day", fontsize=7)


def fig_episode_page(items, page_no):
    fig, axes = plt.subplots(len(items), 4, figsize=PAGE)
    if len(items) == 1:
        axes = axes[None, :]
    for row, (name, (seed, m)) in zip(axes, items):
        episode_panels(row, name, seed, m)
    fig.suptitle(f"Sample episodes ({page_no}) — PPO vs BS delta on identical paths",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# --------------------------------------------------------------------- #
# Comparison figures
# --------------------------------------------------------------------- #
def overlaid_hist(ax, ppo, bs, title, xlabel, mark_stats=False, bins=50):
    rng = (min(ppo.min(), bs.min()), max(ppo.max(), bs.max()))
    ax.hist(bs, bins=bins, range=rng, alpha=0.45, color=C_BS, density=True, label="BS")
    ax.hist(ppo, bins=bins, range=rng, alpha=0.45, color=C_PPO, density=True, label="PPO")
    xs = np.linspace(*rng, 300)
    ax.plot(xs, gaussian_kde(bs)(xs), color=C_BS, lw=1.5)
    ax.plot(xs, gaussian_kde(ppo)(xs), color=C_PPO, lw=1.5)
    if mark_stats:
        for arr, c, nm in [(ppo, C_PPO, "PPO"), (bs, C_BS, "BS")]:
            ax.axvline(arr.mean(), color=c, ls="--", lw=1,
                       label=f"{nm} mean {arr.mean():.2f}")
            ax.axvline(np.percentile(arr, 95), color=c, ls=":", lw=1,
                       label=f"{nm} p95 {np.percentile(arr, 95):.2f}")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.legend(fontsize=6)
    ax.tick_params(labelsize=7)


def fig_distributions():
    fig, axes = plt.subplots(2, 2, figsize=PAGE)
    overlaid_hist(axes[0, 0], PPO_RAW["delta_pnl"], BS_RAW["delta_pnl"],
                  "Terminal hedging error distribution (KDE overlaid)",
                  "total delta_pnl ($)", mark_stats=True)

    overlaid_hist(axes[0, 1], PPO_RAW["rebalances"].astype(float),
                  BS_RAW["rebalances"].astype(float),
                  "Rebalance count per episode", "rebalances (|action| > 0.01)",
                  bins=np.arange(-0.5, 60.5, 2))

    ax = axes[1, 0]
    bp = ax.boxplot([PPO_RAW["net_pnl"], BS_RAW["net_pnl"]],
                    tick_labels=["PPO", "BS"], showmeans=True, patch_artist=True)
    for patch, c in zip(bp["boxes"], [C_PPO, C_BS]):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
    ax.set_title(f"Net episode P&L across 1000 episodes\n"
                 f"variance: PPO {PPO_M['pnl_variance']:.2f} vs "
                 f"BS {BS_M['pnl_variance']:.2f} $²", fontsize=9)
    ax.set_ylabel("net P&L ($)", fontsize=8)
    ax.tick_params(labelsize=7)

    ax = axes[1, 1]
    ax.scatter(BS_RAW["cost"], BS_RAW["delta_pnl"], s=5, alpha=0.4,
               color=C_BS, label="BS")
    ax.scatter(PPO_RAW["cost"], PPO_RAW["delta_pnl"], s=5, alpha=0.4,
               color=C_PPO, label="PPO")
    ax.set_title("Transaction cost vs hedging error (one point per episode)",
                 fontsize=9)
    ax.set_xlabel("total transaction cost ($)", fontsize=8)
    ax.set_ylabel("terminal hedging error ($)", fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)

    fig.suptitle("Comparison distributions — PPO vs BS delta (1000 episodes)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def fig_training_curve():
    ts = np.array([r["timesteps"] for r in TRAIN])
    mu = np.array([r["total_reward_mean"] for r in TRAIN])
    sd = np.array([r["total_reward_std"] for r in TRAIN])
    best_i = int(np.argmax(mu))

    fig, axes = plt.subplots(2, 1, figsize=PAGE)
    ax = axes[0]
    ax.plot(ts, mu, color=C_PPO, lw=1.5, label="PPO eval reward (100 episodes)")
    ax.fill_between(ts, mu - sd, mu + sd, color=C_PPO, alpha=0.2,
                    label="mean ± std")
    ax.axhline(BS_M["total_reward_mean"], color=C_BS, ls="--",
               label=f"BS delta baseline ({BS_M['total_reward_mean']:.2f})")
    ax.scatter([ts[best_i]], [mu[best_i]], color="k", zorder=5,
               label=f"best checkpoint @ {ts[best_i]:,} steps")
    ax.set_xlabel("training timesteps")
    ax.set_ylabel("mean episode reward")
    ax.set_title("Training reward curve (held-out evaluation every 50k steps)")
    ax.legend(fontsize=8)

    ax = axes[1]
    pv = np.array([r["pnl_variance"] for r in TRAIN])
    ax.plot(ts, pv, color=C_PPO, lw=1.5, label="PPO P&L variance")
    ax.axhline(BS_M["pnl_variance"], color=C_BS, ls="--",
               label=f"BS baseline ({BS_M['pnl_variance']:.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("training timesteps")
    ax.set_ylabel("P&L variance ($²), log scale")
    ax.set_title("Held-out P&L variance during training")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- #
# Text/table pages
# --------------------------------------------------------------------- #
def text_page(title, body, image=None, image_height=0.32):
    fig = plt.figure(figsize=PAGE)
    fig.text(0.08, 0.94, title, fontsize=15, weight="bold")
    fig.text(0.08, 0.91, body, fontsize=8, family="monospace", va="top")
    if image is not None:
        ax = fig.add_axes([0.05, 0.04, 0.9, image_height])
        ax.imshow(plt.imread(image))
        ax.axis("off")
    return fig


def metrics_block(name, m):
    return (
        f"{name}\n"
        f"  Total reward                 {m['total_reward_mean']:>10.4f} ± {m['total_reward_std']:.4f}\n"
        f"  Total transaction cost ($)   {m['total_cost_mean']:>10.4f} ± {m['total_cost_std']:.4f}\n"
        f"  Terminal hedging error ($)   {m['terminal_hedging_error_mean']:>10.4f} ± {m['terminal_hedging_error_std']:.4f}\n"
        f"  Rebalance count              {m['rebalance_count_mean']:>10.4f} ± {m['rebalance_count_std']:.4f}\n"
        f"  P&L variance ($²)            {m['pnl_variance']:>10.4f}\n"
    )


def fig_summary_table():
    def imp_low(p, b):   # lower is better
        return (b - p) / abs(b) * 100
    def imp_high(p, b):  # higher is better
        return (p - b) / abs(b) * 100

    rows = [
        ("Total reward",
         f"{PPO_M['total_reward_mean']:.3f} ± {PPO_M['total_reward_std']:.3f}",
         f"{BS_M['total_reward_mean']:.3f} ± {BS_M['total_reward_std']:.3f}",
         imp_high(PPO_M["total_reward_mean"], BS_M["total_reward_mean"])),
        ("Total transaction cost ($)",
         f"{PPO_M['total_cost_mean']:.3f} ± {PPO_M['total_cost_std']:.3f}",
         f"{BS_M['total_cost_mean']:.3f} ± {BS_M['total_cost_std']:.3f}",
         imp_low(PPO_M["total_cost_mean"], BS_M["total_cost_mean"])),
        ("|Terminal hedging error| mean ($)",
         f"{PPO_M['terminal_hedging_error_mean']:.4f}",
         f"{BS_M['terminal_hedging_error_mean']:.4f}",
         imp_low(abs(PPO_M["terminal_hedging_error_mean"]),
                 abs(BS_M["terminal_hedging_error_mean"]))),
        ("Terminal hedging error std ($)",
         f"{PPO_M['terminal_hedging_error_std']:.3f}",
         f"{BS_M['terminal_hedging_error_std']:.3f}",
         imp_low(PPO_M["terminal_hedging_error_std"],
                 BS_M["terminal_hedging_error_std"])),
        ("Rebalance count",
         f"{PPO_M['rebalance_count_mean']:.2f} ± {PPO_M['rebalance_count_std']:.2f}",
         f"{BS_M['rebalance_count_mean']:.2f} ± {BS_M['rebalance_count_std']:.2f}",
         imp_low(PPO_M["rebalance_count_mean"], BS_M["rebalance_count_mean"])),
        ("P&L variance ($²)",
         f"{PPO_M['pnl_variance']:.3f}",
         f"{BS_M['pnl_variance']:.3f}",
         imp_low(PPO_M["pnl_variance"], BS_M["pnl_variance"])),
    ]

    fig = plt.figure(figsize=PAGE)
    fig.text(0.08, 0.93, "Summary — PPO vs BS delta (1000 held-out episodes)",
             fontsize=15, weight="bold")
    ax = fig.add_axes([0.05, 0.45, 0.9, 0.42])
    ax.axis("off")
    cells = [[r[0], r[1], r[2], f"{r[3]:+.1f}%"] for r in rows]
    tbl = ax.table(
        cellText=cells,
        colLabels=["Metric (mean ± std)", "PPO", "BS delta", "PPO improvement"],
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.8)
    tbl.auto_set_column_width(col=list(range(4)))
    underperf = []
    for i, r in enumerate(rows, start=1):
        if r[3] < 0:
            underperf.append(r[0])
            for j in range(4):
                tbl[i, j].set_facecolor("#ffd6d6")

    note = ""
    if underperf:
        note = (
            "Highlighted rows: agent did not outperform baseline on this metric.\n"
            + "\n".join(f"  - {m}: Agent did not outperform baseline on this metric."
                        for m in underperf)
            + "\n\nWARNING: PPO did not outperform BS baseline on P&L variance.\n"
            "Do not interpret this as a passing result."
        )
    fig.text(0.08, 0.40, note, fontsize=9, color="#990000", va="top",
             family="monospace")
    fig.text(
        0.08, 0.24,
        "Improvement convention: higher-is-better for total reward;\n"
        "lower-is-better for cost, |hedging error|, error std, rebalances,\n"
        "and P&L variance. Positive % = PPO better. Both agents were\n"
        "evaluated on identical episode seeds (paired comparison).",
        fontsize=8, family="monospace", va="top",
    )
    return fig


# --------------------------------------------------------------------- #
# Build the report
# --------------------------------------------------------------------- #
def main():
    sanity = subprocess.run(
        [sys.executable, "sanity_check.py"], capture_output=True, text=True
    )
    if sanity.returncode != 0:
        raise RuntimeError("Stage 1 sanity checks failed during report build:\n"
                           + sanity.stdout + sanity.stderr)
    sanity_text = sanity.stdout

    samples = pick_sample_seeds()
    print("Sample episodes:", {k: v for k, v in samples.items()})
    items = list(samples.items())

    figures = {
        "stage4_training_curve.png": fig_training_curve(),
        "stage4_episodes_p1.png": fig_episode_page(items[:3], "1/2"),
        "stage4_episodes_p2.png": fig_episode_page(items[3:], "2/2"),
        "stage4_distributions.png": fig_distributions(),
        "stage4_summary_table.png": fig_summary_table(),
    }
    for name, fig in figures.items():
        fig.savefig(f"{FIG_DIR}/{name}", dpi=150)

    today = date.today().isoformat()
    with PdfPages("results/hedging_report.pdf") as pdf:
        # Page 1 — title
        fig = plt.figure(figsize=PAGE)
        fig.text(0.5, 0.62, "Reinforcement Learning for Options Hedging",
                 ha="center", fontsize=20, weight="bold")
        fig.text(0.5, 0.56, f"PPO vs Black-Scholes delta hedging — {today}",
                 ha="center", fontsize=12)
        fig.text(
            0.5, 0.34,
            "Underlying: GBM, sigma=18% ann., r=5%, S0 ~ U[400, 500]\n"
            "Book: short 3 European calls, K ~ U[0.85, 1.15]·S0,\n"
            "expiry ~ U[21, 63] trading days, re-randomised per episode\n"
            "Costs: 0.05% of traded notional; risk aversion lambda = 0.5\n"
            "Reward: delta_pnl - cost - lambda·delta_pnl²  (self-financing book)\n\n"
            "Agent: PPO (stable-baselines3), actor/critic MLP [256, 256] tanh,\n"
            "orthogonal init, 1M timesteps, 8 parallel envs,\n"
            "lr 3e-4 -> 1e-5 linear, eval every 50k steps\n"
            "Baseline: Black-Scholes delta hedger",
            ha="center", fontsize=10, family="monospace",
        )
        pdf.savefig(fig)

        # Page 2 — environment + Stage 1 sanity results
        pdf.savefig(text_page(
            "Environment and Stage 1 sanity checks",
            "OptionHedgingEnv (gymnasium): 19-dim state (per option: BS delta,\n"
            "gamma, vega, time-to-expiry, moneyness; portfolio: 20d realised vol,\n"
            "hedge position, net delta, net gamma). Action: position adjustment\n"
            "in [-2, 2]; total hedge clipped to [-3, 3]. One step = 1 trading day;\n"
            "episode ends at the minimum option expiry, where the hedge is closed\n"
            "(with cost) and expiring options settle at intrinsic payoff.\n\n"
            "Sanity checker output (re-run at report build time):\n\n" + sanity_text,
            image=f"{FIG_DIR}/stage1_sanity.png", image_height=0.20))

        # Page 3 — BS baseline
        pdf.savefig(text_page(
            "Stage 2: Black-Scholes delta baseline (1000 episodes)",
            metrics_block("BS delta hedger", BS_M) +
            "\nThe initial environment omitted the self-financing cash account,\n"
            "biasing mean terminal hedging error to +4.04 (38 std errors from 0).\n"
            "After adding interest on (short premium - stock funding), the mean\n"
            f"error is {BS_M['terminal_hedging_error_mean']:.4f} — consistent with"
            " zero, as required under GBM.",
            image=f"{FIG_DIR}/stage2_bs_baseline.png", image_height=0.22))

        # Pages 4-5 — training curve and PPO evaluation
        pdf.savefig(figures["stage4_training_curve.png"])
        pdf.savefig(text_page(
            "Stage 3: PPO evaluation (best checkpoint, 1000 episodes)",
            metrics_block("PPO (best checkpoint)", PPO_M) + "\n" +
            metrics_block("BS delta hedger (same episode seeds)", BS_M) +
            "\nWARNING: PPO did not outperform BS baseline on P&L variance\n"
            f"({PPO_M['pnl_variance']:.2f} vs {BS_M['pnl_variance']:.2f} $²). "
            "Do not interpret this as a passing result.\n\n"
            "PPO converged to a policy statistically indistinguishable from\n"
            "delta hedging: unbiased hedging error, near-identical costs and\n"
            "rebalancing. Under exact GBM/BS dynamics the baseline is already\n"
            "near-optimal, leaving the learned policy no measurable edge."))

        # Pages 6-8 — comparison figures
        pdf.savefig(figures["stage4_episodes_p1.png"])
        pdf.savefig(figures["stage4_episodes_p2.png"])
        pdf.savefig(figures["stage4_distributions.png"])

        # Page 9 — summary table
        pdf.savefig(figures["stage4_summary_table.png"])

    plt.close("all")
    print("Report written to results/hedging_report.pdf")


if __name__ == "__main__":
    main()
