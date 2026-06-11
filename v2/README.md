# hedging_v2 — RL hedging under transaction-cost frictions

Experimental redesign of the RL options-hedging project. The v1 result
(`../v1/`, treated as **strictly read-only** during the v2 work) showed PPO
converging to match Black-Scholes delta hedging under frictionless GBM/BS
dynamics — the correct analytic outcome. v2 searches for the regime where RL
adds value: **proportional transaction costs**, where the optimal policy is a
no-trade band rather than continuous delta tracking.

Thesis: *RL recovers delta hedging in frictionless markets and outperforms it
under transaction costs by learning a no-trade band.*

## Layout

- `env.py` — `OptionHedgingEnv`, copied verbatim from v1 (verified greeks,
  self-financing cash account). Stage 1 adds a `cost_bps` constructor
  parameter without changing existing logic.
- `sanity_check.py` — v1 sanity checker, copied verbatim.
- `evaluate.py` — `evaluate_agent()` (deterministic, paired seeds).
- `bs_baseline.py` — naive `BSDeltaHedger`.
- `band_baseline.py` — `BandedDeltaHedger` + per-cost band-width tuning
  (Stage 1).
- `stage0_reeval.py` — re-evaluates the v1 best checkpoint (read-only) on
  fresh held-out seeds.
- `train_sweep.py` — PPO training across the cost sweep [5, 25, 50, 100, 200]
  bps (Stage 2).
- `make_report_v2.py` — figures + `results/hedging_report_v2.pdf` (Stage 3).
- `checkpoints/`, `results/` — all v2 artifacts live here.

## Integrity

`results/original_checksums_before.txt` holds SHA-256 hashes of every v1
project file (excluding `.venv`), taken before any v2 work; the v1 project is
never written to. This project has its own `.venv`.

## Run

```bash
.venv/bin/python sanity_check.py
.venv/bin/python stage0_reeval.py
.venv/bin/python band_baseline.py     # Stage 1: tune bands per cost level
.venv/bin/python train_sweep.py       # Stage 2: PPO sweep (long)
.venv/bin/python make_report_v2.py    # Stage 3: PDF report
```
