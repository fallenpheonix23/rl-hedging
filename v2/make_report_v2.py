"""Stage 3: hedging_v2 report -> results/hedging_report_v2.pdf.

Headline figures:
1. PPO advantage (P&L-variance and total-cost reduction %) vs cost_bps,
   against both the naive delta and the tuned-band baselines.
2. No-trade-band emergence: same sample path hedged by the 5 bps and the
   200 bps PPO agents, vs the BS delta target.
3. Rebalance count vs cost_bps for all three strategies, plus traded
   notional — PPO shrinks trade SIZE rather than trade COUNT, so both views
   are shown (the count metric alone would misrepresent the policy).
4. Per-cost comparison tables, rows highlighted where PPO fails to beat the
   tuned band.
"""

import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from stable_baselines3 import PPO

from env import OptionHedgingEnv
from bs_baseline import BSDeltaHedger

FIG_DIR = "results/figures"
PAGE = (8.5, 11)
COSTS = [5, 25, 50, 100, 200]
C_PPO, C_NAIVE, C_BAND = "#d62728", "#1f77b4", "#2ca02c"
AGENTS = [("ppo", "PPO", C_PPO), ("naive_delta", "naive delta", C_NAIVE),
          ("tuned_band", "tuned band", C_BAND)]

with open("results/sweep_eval.json") as f:
    SWEEP = {int(k): v for k, v in json.load(f).items()}
with open("results/tuned_bands.json") as f:
    TUNED = {int(k): float(v) for k, v in json.load(f).items()}
with open("results/stage0_reeval.json") as f:
    STAGE0 = json.load(f)


# --------------------------------------------------------------------- #
# Figure 1 — PPO advantage vs cost
# --------------------------------------------------------------------- #
def fig_advantage():
    fig, axes = plt.subplots(2, 1, figsize=PAGE)
    var_red_naive = [(SWEEP[c]["naive_delta"]["pnl_variance"]
                      - SWEEP[c]["ppo"]["pnl_variance"])
                     / SWEEP[c]["naive_delta"]["pnl_variance"] * 100 for c in COSTS]
    var_red_band = [(SWEEP[c]["tuned_band"]["pnl_variance"]
                     - SWEEP[c]["ppo"]["pnl_variance"])
                    / SWEEP[c]["tuned_band"]["pnl_variance"] * 100 for c in COSTS]
    cost_red_naive = [(SWEEP[c]["naive_delta"]["total_cost_mean"]
                       - SWEEP[c]["ppo"]["total_cost_mean"])
                      / SWEEP[c]["naive_delta"]["total_cost_mean"] * 100 for c in COSTS]
    cost_red_band = [(SWEEP[c]["tuned_band"]["total_cost_mean"]
                      - SWEEP[c]["ppo"]["total_cost_mean"])
                     / SWEEP[c]["tuned_band"]["total_cost_mean"] * 100 for c in COSTS]

    ax = axes[0]
    ax.plot(COSTS, var_red_naive, "o-", color=C_NAIVE, label="vs naive delta")
    ax.plot(COSTS, var_red_band, "s-", color=C_BAND, label="vs tuned band")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(COSTS, [str(c) for c in COSTS])
    ax.set_xlabel("transaction cost (bps, one-way)")
    ax.set_ylabel("P&L variance reduction by PPO (%)")
    ax.set_title("Main result: PPO ≈ delta at 5 bps, increasingly ahead as cost rises\n"
                 "(negative at 5–25 bps = PPO's ~2–5% approximation overhead; "
                 "flagged, not hidden)")
    for c, v in zip(COSTS, var_red_band):
        ax.annotate(f"{v:+.1f}%", (c, v), textcoords="offset points",
                    xytext=(0, 8), fontsize=8, ha="center", color=C_BAND)
    ax.legend()

    ax = axes[1]
    ax.plot(COSTS, cost_red_naive, "o-", color=C_NAIVE, label="vs naive delta")
    ax.plot(COSTS, cost_red_band, "s-", color=C_BAND, label="vs tuned band")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(COSTS, [str(c) for c in COSTS])
    ax.set_xlabel("transaction cost (bps, one-way)")
    ax.set_ylabel("total-cost reduction by PPO (%)")
    ax.set_title("Transaction-cost reduction (positive = PPO spends less; the tuned band\n"
                 "deliberately spends even less than PPO at 100–200 bps)")
    ax.legend()
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- #
# Figure 2 — no-trade-band emergence on one fixed path
# --------------------------------------------------------------------- #
def run_episode(agent, cost, seed):
    env = OptionHedgingEnv(cost_bps=cost)
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        obs, r, done, trunc, info = env.step(action)
    return env.render()


def fig_band_emergence(seed=400_007):
    ppo5 = PPO.load("checkpoints/best_cost5bps", device="cpu")
    ppo200 = PPO.load("checkpoints/best_cost200bps", device="cpu")
    h5 = run_episode(ppo5, 5, seed)
    h200 = run_episode(ppo200, 200, seed)
    hbs = run_episode(BSDeltaHedger(), 5, seed)
    assert np.allclose(h5["S"], h200["S"]) and np.allclose(h5["S"], hbs["S"])
    target = -np.array(hbs["net_delta"])  # BS delta target, path-determined
    t = np.arange(len(target))

    fig, axes = plt.subplots(3, 2, figsize=PAGE, sharex=True)
    for col, (h, cost, ppo_label) in enumerate(
            [(h5, 5, "PPO @ 5 bps"), (h200, 200, "PPO @ 200 bps")]):
        ax = axes[0, col]
        ax.plot(t, h["S"], color="k", lw=1.2)
        for K in h["strikes"]:
            ax.axhline(K, color="gray", ls=":", lw=0.8)
        ax.set_title(f"Underlying path (seed {seed}), cost {cost} bps")
        ax.set_ylabel("S")

        ax = axes[1, col]
        ax.plot(t, target, color=C_NAIVE, lw=1.5, label="BS delta target")
        ax.plot(t, h["hedge_pos"], color=C_PPO, lw=1.5, label=ppo_label)
        ax.set_title("Hedge position: tight tracking when cheap,"
                     if cost == 5 else
                     "Hedge position: sticky / partial moves when expensive")
        ax.set_ylabel("position")
        ax.legend(fontsize=8)

        ax = axes[2, col]
        resid = np.array(h["hedge_pos"]) - target
        ax.plot(t, resid, color=C_PPO, lw=1.2, label="PPO hedge − BS target")
        band = TUNED[cost]
        if band > 0:
            ax.axhspan(-band, band, color=C_BAND, alpha=0.15,
                       label=f"tuned band ±{band:g}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-1.0, 1.0)
        ax.set_title("Tracking residual")
        ax.set_xlabel("trading day")
        ax.legend(fontsize=8)
    fig.suptitle("No-trade-band emergence: same path, low vs high friction",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


# --------------------------------------------------------------------- #
# Figure 3 — rebalance count and traded volume vs cost
# --------------------------------------------------------------------- #
def fig_rebalancing():
    fig, axes = plt.subplots(2, 1, figsize=PAGE)
    ax = axes[0]
    for key, label, color in AGENTS:
        ax.plot(COSTS, [SWEEP[c][key]["rebalance_count_mean"] for c in COSTS],
                "o-", color=color, label=label)
    ax.set_xscale("log")
    ax.set_xticks(COSTS, [str(c) for c in COSTS])
    ax.set_xlabel("transaction cost (bps)")
    ax.set_ylabel("rebalances per episode (|action| > 0.01)")
    ax.set_title("Rebalance COUNT: the band abstains outright; PPO keeps trading\n"
                 "every day but shrinks its trades (count alone is misleading)")
    ax.legend()

    ax = axes[1]
    for key, label, color in AGENTS:
        notional = [SWEEP[c][key]["total_cost_mean"] / (c / 1e4) for c in COSTS]
        ax.plot(COSTS, notional, "o-", color=color, label=label)
    ax.set_xscale("log")
    ax.set_xticks(COSTS, [str(c) for c in COSTS])
    ax.set_xlabel("transaction cost (bps)")
    ax.set_ylabel("traded notional per episode ($)")
    ax.set_title("Traded VOLUME: PPO cuts notional ~as the band does — "
                 "trade-size, not trade-count, adaptation")
    ax.legend()
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- #
# Figure 4 — per-cost tables
# --------------------------------------------------------------------- #
METRICS = [
    ("Total reward", "total_reward_mean", "high", "{:.3f}"),
    ("Total cost ($)", "total_cost_mean", "low", "{:.3f}"),
    ("P&L variance ($²)", "pnl_variance", "low", "{:.3f}"),
    ("|Hedging error mean| ($)", "terminal_hedging_error_mean", "abs_low", "{:.4f}"),
    ("Hedging error std ($)", "terminal_hedging_error_std", "low", "{:.3f}"),
    ("Rebalance count", "rebalance_count_mean", None, "{:.2f}"),  # descriptive
]


def cost_table(ax, cost):
    d = SWEEP[cost]
    cells, hl_rows = [], []
    for i, (label, key, direction, fmt) in enumerate(METRICS):
        vals = {a: d[a][key] for a, _, _ in AGENTS}
        cells.append([label] + [fmt.format(vals[a]) for a, _, _ in AGENTS])
        if direction is None:
            continue
        p, b = vals["ppo"], vals["tuned_band"]
        if direction == "abs_low":
            p, b = abs(p), abs(b)
        worse = p < b if direction == "high" else p > b
        if worse:
            hl_rows.append(i + 1)
    ax.axis("off")
    beats = d["ppo_beats_tuned_band_on_pnl_variance"]
    ax.set_title(
        f"cost_bps = {cost} (tuned band h = {TUNED[cost]:g}) — PPO "
        f"{'BEATS' if beats else 'DOES NOT BEAT'} tuned band on P&L variance",
        fontsize=10, color=("#006600" if beats else "#990000"), loc="left")
    tbl = ax.table(cellText=cells,
                   colLabels=["Metric", "PPO", "naive delta", "tuned band"],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.5)
    tbl.auto_set_column_width(col=list(range(4)))
    for r in hl_rows:
        for j in range(4):
            tbl[r, j].set_facecolor("#ffd6d6")


def fig_tables(costs, note=""):
    fig, axes = plt.subplots(len(costs), 1, figsize=PAGE)
    if len(costs) == 1:
        axes = [axes]
    for ax, c in zip(axes, costs):
        cost_table(ax, c)
    if note:
        fig.text(0.08, 0.04, note, fontsize=8, family="monospace", va="bottom")
    fig.suptitle("Per-cost comparison (1000 shared held-out episodes, paired seeds)\n"
                 "highlighted rows: PPO fails to beat the tuned-band baseline",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    return fig


# --------------------------------------------------------------------- #
# Supporting — training curves
# --------------------------------------------------------------------- #
def fig_training_curves():
    fig, axes = plt.subplots(len(COSTS), 1, figsize=PAGE, sharex=True)
    for ax, c in zip(axes, COSTS):
        with open(f"results/training_eval_cost{c}.json") as f:
            data = json.load(f)
        ts = [r["timesteps"] for r in data["records"]]
        mu = np.array([r["total_reward_mean"] for r in data["records"]])
        sd = np.array([r["total_reward_std"] for r in data["records"]])
        ax.plot(ts, mu, color=C_PPO, lw=1.2)
        ax.fill_between(ts, mu - sd, mu + sd, color=C_PPO, alpha=0.2)
        ax.axhline(SWEEP[c]["tuned_band"]["total_reward_mean"], color=C_BAND,
                   ls="--", lw=1, label="tuned band (final eval)")
        ext = " — extended to 2M steps (not plateaued at 1M)" if data["extended"] else ""
        ax.set_title(f"cost_bps={c}{ext}", fontsize=9)
        ax.set_ylabel("eval reward", fontsize=8)
        ax.legend(fontsize=7, loc="lower right")
    axes[-1].set_xlabel("training timesteps")
    fig.suptitle("Training curves (held-out eval every 50k steps, mean ± std)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def fig_title():
    fig = plt.figure(figsize=PAGE)
    fig.text(0.5, 0.66, "RL Options Hedging v2:\nthe friction regime",
             ha="center", fontsize=20, weight="bold")
    fig.text(0.5, 0.55,
             '"RL recovers delta hedging in frictionless markets and\n'
             'outperforms it under transaction costs by learning a no-trade band."',
             ha="center", fontsize=12, style="italic")
    fig.text(
        0.5, 0.30,
        "Setup: short 3 European calls on GBM (sigma=18%, r=5%), verified v1\n"
        "environment (greeks, self-financing cash account) reused unchanged.\n"
        "Cost sweep: one-way proportional cost in {5, 25, 50, 100, 200} bps.\n\n"
        "Agents: PPO ([256,256] tanh, 1-2M steps per cost level) vs naive\n"
        "BS delta vs band-width-tuned delta (the serious baseline; band\n"
        "h tuned per cost on 200 calibration episodes: 0 / 0 / 0.1 / 0.15 / 0.4).\n\n"
        "Evaluation: 1000 shared held-out seeds, paired across all agents\n"
        "and cost levels, deterministic policies.\n\n"
        f"Stage 0 finding: the v1 frictionless 'tie' has a small real residual —\n"
        f"PPO variance gap vs BS delta {STAGE0['gap_pct']:+.1f}% "
        f"(95% CI [{STAGE0['gap_ci95'][0]:+.2f}, {STAGE0['gap_ci95'][1]:+.2f}] $²).",
        ha="center", fontsize=9, family="monospace",
    )
    fig.text(0.5, 0.08, "hedging_v2 — generated from results/sweep_eval.json",
             ha="center", fontsize=8, color="gray")
    return fig


def main():
    figs = {
        "v2_advantage.png": fig_advantage(),
        "v2_band_emergence.png": fig_band_emergence(),
        "v2_rebalancing.png": fig_rebalancing(),
        "v2_training_curves.png": fig_training_curves(),
    }
    for name, fig in figs.items():
        fig.savefig(f"{FIG_DIR}/{name}", dpi=150)

    note = ("Rebalance count is descriptive (not highlighted): PPO adapts trade "
            "size, not count.\nAt 100 bps the tuned band wins total reward while "
            "PPO wins P&L variance.")
    with PdfPages("results/hedging_report_v2.pdf") as pdf:
        pdf.savefig(fig_title())
        pdf.savefig(figs["v2_advantage.png"])
        pdf.savefig(figs["v2_band_emergence.png"])
        pdf.savefig(figs["v2_rebalancing.png"])
        pdf.savefig(fig_tables([5, 25, 50]))
        pdf.savefig(fig_tables([100, 200], note=note))
        pdf.savefig(figs["v2_training_curves.png"])
    plt.close("all")
    print("Report written to results/hedging_report_v2.pdf")


if __name__ == "__main__":
    main()
