# RL Options Hedging: PPO vs Black-Scholes Delta, With and Without Friction

Two linked experiments on whether reinforcement learning adds value in options
hedging:

- **v1** — train PPO to hedge a short option book under *frictionless-ish*
  GBM/Black-Scholes dynamics (5 bps transaction cost) and compare against the
  analytic BS delta hedge.
- **v2** — sweep transaction costs from 5 to 200 bps, add a properly tuned
  no-trade-band baseline, and find the regime where RL actually beats the
  best classical strategy.

**Headline:** PPO re-derives delta hedging from scratch when trading is cheap
(matching the analytic optimum to within a few percent), and beats both naive
delta *and* a cost-tuned no-trade-band hedger on P&L variance once one-way
costs reach ~50 bps. See [Did we show what the report claims?](#did-we-show-what-the-report-claims)
for the honest scorecard, including where the thesis is only partially
supported.

---

## The setup (both versions)

- **Underlying:** GBM calibrated to SPY-like dynamics — annualised vol 18%,
  risk-free rate 5%, drift = r (risk-neutral), 1 step = 1 trading day,
  S₀ ~ U[400, 500] per episode.
- **Book:** short 3 European calls per episode, strikes ~ U[0.85, 1.15]·S₀,
  expiries ~ U[21, 63] trading days, re-randomised every episode. Episode ends
  at the minimum expiry; the hedge is closed (with cost) and expiring options
  settle at intrinsic value.
- **State (19-dim):** per option — BS delta, gamma, vega, time-to-expiry,
  moneyness; portfolio — 20-day realised vol, hedge position, net delta,
  net gamma.
- **Action:** continuous hedge adjustment in [−2, 2]; position clipped to
  [−3, 3].
- **Reward:** `delta_pnl − transaction_cost − λ·delta_pnl²`, λ = 0.5. The
  P&L is self-financing (premium minus stock funding earns r), so a perfect
  delta hedge has exactly zero expected P&L — this was the one real bug found
  and fixed in v1 (see below).
- **Agent:** PPO (stable-baselines3), separate actor/critic MLPs [256, 256]
  with tanh and orthogonal init; n_steps 2048, batch 256, 10 epochs,
  γ = 0.99, GAE λ = 0.95, clip 0.2, ent 0.01, lr 3e-4 → 1e-5 linear;
  8 parallel envs.
- **Evaluation:** `evaluate_agent()` runs deterministic policies on fixed
  held-out seed blocks, so every agent at every cost level is scored on the
  **identical** 1000 portfolios and price paths (paired comparison).
  Seed-block hygiene: training / checkpoint evals (50k) / band calibration
  (300k) / final evaluation (400k) never overlap.

## Repo layout

```
v1/   environment, sanity checker, BS baseline, PPO training, report
      → results/hedging_report.pdf
v2/   cost sweep, banded baseline + tuning, PPO sweep, report
      → results/hedging_report_v2.pdf   (v2/README.md has per-file details)
```

All checkpoints, evaluation JSONs, figures, logs, and both PDF reports are
committed, so the results below can be inspected without retraining.

---

## v1 — PPO vs BS delta at 5 bps

Built in four verified stages: (1) `OptionHedgingEnv` + sanity checker
(greeks validated against an independent closed-form implementation, finite
differences, and canonical textbook values; 11 checks), (2) BS delta
baseline, (3) PPO training (1M steps), (4) PDF report.

**Bug found by the stage-2 check:** the delta-hedged book initially showed a
mean terminal hedging error of **+4.04** (38 standard errors from zero). The
cause was a missing self-financing cash account — without interest on
(premium received − stock funding), the hedged book drifts by
r·(δS − C)·dt ≈ +4.1/episode, matching the observed bias almost exactly.
After the fix the mean error is 0.018 ± 0.084 (SE), consistent with zero.

**Result (1000 paired episodes, deterministic):**

| Metric | PPO | BS delta |
|---|---|---|
| Total reward | −5.07 ± 6.43 | −4.90 ± 6.20 |
| Total transaction cost ($) | 1.281 | 1.282 |
| Terminal hedging error ($) | 0.019 ± 2.70 | 0.018 ± 2.66 |
| Rebalance count | 27.6 | 27.0 |
| **P&L variance ($²)** | **7.80** | **7.52** |

PPO did **not** beat the baseline — and that is the correct outcome, not a
failure: under exact GBM/BS dynamics with tiny costs, BS delta is already
(near-)optimal, so the best an RL agent can do is rediscover it. The v1
report flags the variance shortfall explicitly rather than spinning it.

## v2 — the friction sweep

**Stage 0 — is the v1 "tie" real?** Re-evaluating the v1 checkpoint on 1000
*fresh* held-out seeds: PPO's P&L variance is **+5.5%** above BS delta
(paired bootstrap 95% CI [+0.24, +0.69] $²). So the frictionless result is
"matched to within a small but statistically real approximation gap", not an
exact tie. This sets the bar PPO must clear at higher cost.

**Stage 1 — stronger baseline.** `BandedDeltaHedger(h)` holds until the hedge
drifts more than `h` from the BS target, then rebalances fully. `h` was
grid-searched per cost level on 200 calibration episodes (objective:
P&L variance + mean cost):

| cost (bps) | 5 | 25 | 50 | 100 | 200 |
|---|---|---|---|---|---|
| tuned h | 0.00 | 0.00 | 0.10 | 0.15 | 0.40 |

The tuned band widens monotonically with cost — the classical no-trade-band
pattern — and is the *serious* baseline PPO must beat. The sanity suite was
extended (never weakened) with an exact cost-linearity check and passes at
200 bps.

**Stage 2 — retrain PPO per cost level.** Same architecture/hyperparameters,
1M steps, extended to 2M wherever the held-out reward had not plateaued
(every level except 5 bps). All agents evaluated on 1000 shared seeds.

**Result — P&L variance, 1000 paired episodes:**

| cost (bps) | PPO | naive delta | tuned band | PPO beats tuned band? |
|---|---|---|---|---|
| 5 | 8.73 | 8.50 | 8.50 | **NO** (−2.6%) |
| 25 | 14.12 | 13.95 | 13.95 | **NO** (−1.2%) |
| 50 | 26.22 | 29.22 | 31.27 | **YES** (+16.2%) |
| 100 | 82.24 | 87.99 | 85.28 | **YES** (+3.6%) |
| 200 | 267.2 | 318.4 | 276.2 | **YES** (+3.3%) |

At 200 bps PPO also cuts transaction spend vs naive delta by 15.6%
($44.5 vs $52.7 per episode) while carrying far less risk (267 vs 318 $²).

---

## Did we show what the report claims?

The v2 report's thesis: *"RL recovers delta hedging in frictionless markets
and outperforms it under transaction costs by learning a no-trade band."*
Scoring each clause against the evidence:

1. **"Recovers delta hedging in frictionless markets" — supported, with a
   caveat.** PPO's policy is statistically indistinguishable from BS delta on
   cost, bias, and rebalancing, but its P&L variance stays ~2–5% above the
   optimum (CI excludes zero). "Recovers approximately" is accurate;
   "matches exactly" would not be.

2. **"Outperforms it under transaction costs" — supported for ≥ 50 bps.**
   PPO beats both the naive delta and the cost-tuned band on P&L variance at
   50/100/200 bps on paired seeds. It does **not** win at 25 bps (−1.2%),
   so the crossover sits between 25 and 50 bps, not "any cost > 0". One
   mixed cell: at 100 bps the tuned band achieves better *total reward*
   (−27.69 vs −28.44) while PPO wins on variance — PPO's edge there is on
   the risk dimension, not across the board. At 50 and 200 bps PPO wins both.

3. **"By learning a no-trade band" — partially supported; the mechanism is
   subtler.** Qualitatively yes: at 200 bps the agent's hedge is sticky and
   its tracking residual roams within roughly the tuned ±0.4 band
   (report fig. 2). But PPO never learns to literally abstain: its rebalance
   *count* stays ~27/episode at every cost level (the band's drops 27 → 3),
   while its traded *notional* falls roughly in parallel with the band's
   ($2,630 → $2,220/episode). The learned policy is better described as
   **trade-size shrinkage toward a soft band** than a hard no-trade band.
   The report shows both views side by side rather than letting the count
   metric (or the thesis sentence) overstate the result.

**Net verdict:** the economic story holds — RL ties the analytic optimum when
friction is negligible and beats the best classical baseline we could build
once friction is material — but with quantified caveats on the exact-tie
claim, the crossover point, the 100 bps reward cell, and the band mechanism.
Both PDF reports highlight every metric where PPO loses rather than hiding it.

---

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

cd v1
../.venv/bin/python sanity_check.py        # 11 checks, ~30 s
../.venv/bin/python bs_baseline.py         # BS baseline eval, ~2 min
../.venv/bin/python train_ppo.py           # 1M-step training, ~20 min on CPU
../.venv/bin/python make_report.py         # → results/hedging_report.pdf

cd ../v2
../.venv/bin/python sanity_check.py --cost-bps 200   # 12 checks
../.venv/bin/python stage0_reeval.py       # needs v1 checkpoint (committed)
../.venv/bin/python band_baseline.py       # band tuning, ~5 min
../.venv/bin/python train_sweep.py         # 5 levels, 1–2M steps each, ~80 min
../.venv/bin/python make_report_v2.py      # → results/hedging_report_v2.pdf
```

Tested with Python 3.12, gymnasium 1.2.3, stable-baselines3 2.8.0,
torch 2.12.0, numpy 2.4.6, scipy 1.17.1 (CPU only). Training is seeded
(seed 42) but bit-exact reproduction across platforms is not guaranteed;
committed checkpoints and JSONs preserve the reported runs.

### Provenance notes

- v2 was developed under a strict protocol where v1 was read-only;
  `v2/results/original_checksums_before.txt` holds the SHA-256 snapshot used
  to verify v1 was byte-for-byte unchanged throughout.
- The repo copies differ from the development trees only in two
  path adjustments: `v2/stage0_reeval.py` points at `../v1/checkpoints/`
  and `v1/make_report.py` invokes the sanity subprocess via
  `sys.executable`.
