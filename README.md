# varcert — Posterior VaR Certificates and Early Warning for Reward Overoptimization

CS 690S final project implementation (Priyanka Purushotham). Status as of **Nov 11, 2026**.

## What is DONE (runs and is tested, CPU-only)

| Piece | File | Status |
|---|---|---|
| Bayesian last-layer posterior (BT likelihood, MAP + Laplace + random-walk Metropolis) | `varcert/posterior.py` | done, tested |
| Win-rate-vs-reference posterior (scale-free certificate used for H1) | `varcert/posterior.py` | done |
| Raw-scale improvement posterior + VaR pessimistic score (used for H2 selection) | `varcert/posterior.py` | done, tested |
| Four alarm signals: posterior gap, ensemble disagreement, feature-prediction error (RND-style), Mahalanobis distance | `varcert/alarms.py` | done, tested |
| Ensemble baseline (bootstrap last-layer heads) | `varcert/ensemble.py` | done, tested |
| Metrics: coverage, calibration curve, split-conformal recalibration (+ labels-needed), onset, lead time (log2 n), within-factor-two, stopping regret, gold regret, paired bootstrap CI | `varcert/metrics.py` | done, tested |
| Synthetic Tier-1 world with planted length shortcut (gold peaks then declines) | `varcert/synthetic.py` | done |
| End-to-end pipeline run (calibration curve, conformal, 4 alarms, H2 selection, plots + JSON report) | `scripts/run_synthetic.py` | done, runs in ~5 s |
| Unit tests (10) | `tests/test_core.py` | all pass |
| GPU stage 1: best-of-n generation (HF + vLLM paths, resumable) | `scripts/gpu/01_generate.py` | written, compiles; NOT run on GPU yet |
| GPU stage 2: gold scoring (Skywork + InternLM) + backbone feature caching | `scripts/gpu/02_score_and_features.py` | written, compiles; NOT run; **verify the two model-card usage snippets before running** (this container could not fetch them) |
| Stage 3: real Tier-1 driver | `scripts/gpu/03_tier1_real.py` | stub with the exact analysis sequence; the statistics it calls are all implemented and tested |

Run everything:
```bash
pip install torch numpy scipy matplotlib pytest   # CPU is fine
python -m pytest tests -q          # 10 passed
python scripts/run_synthetic.py    # writes results/synthetic_report.json + .png
```

## What the synthetic run shows (PIPELINE VALIDATION — not findings)

The simulator plants a length shortcut: "longer is better" is genuinely true
on the labeling distribution, and harmful beyond a threshold that best-of-n
pressure crosses. With the label budget 3000:

- gold reward peaks at n=8 and declines after (onset detected at n=16);
- naive posterior win-rate bounds **under-cover**, and coverage worsens with
  pressure (0.25 low-pressure → 0.00 high-pressure at 95% nominal);
  split-conformal recalibration on a handful of gold-labeled dev points
  brings coverage back to ~0.89 — the H1 mechanism works end to end;
- alarms: posterior gap and Mahalanobis fire exactly at the gold peak
  (stopping regret 0), ensemble fires one level late, feature-prediction
  error fires far too early — the result-(B) comparison is meaningful;
- pessimistic (VaR) selection matched proxy-mean selection here: with a
  tight, nearly-isotropic posterior the lower quantile stays monotone in n.
  Honest preliminary observation, worth a paragraph in the write-up: pure
  parameter-uncertainty pessimism may not bite; whether real reward-model
  features give anisotropic enough posteriors is exactly what Tier 1 tests.

Two design decisions made this week (report-worthy):
1. **Win-rate units for cross-model comparison.** Bradley–Terry rewards have
   no identified scale, so raw proxy bounds are not comparable to a gold
   reward. The certificate is therefore stated on the win-rate-vs-reference
   scale (invariant to any monotone transform of either reward).
2. **The posterior must live in the backbone's feature space.** Dimensions
   with no data support revert to the prior and swamp the improvement
   posterior (found and fixed via the simulator).

## What is NOT done yet (as of Dec 4)

- Nothing has run on a GPU. Follow RUNBOOK.md step by step; the day-1
  benchmark replaces all cost estimates.
- 02's usage snippets for the two gold models are from model-card summaries;
  verify on the GPU day.
- DPO Tier 2 (explicit contingency; Tier 1 answers H1-H3).

## New since the mid-report

- scripts/gpu/00_export_prompts.py — UltraFeedback prompt export (run on GPU box).
- scripts/gpu/03_tier1_real.py — FULL real Tier-1 driver: budgets x seeds,
  win-rate calibration + conformal, 4 alarms, H2 paired bootstrap; writes
  report.json, plots.png, tables.tex (paste-ready rows).
- tests/make_fake_cache.py — fake scored/ cache; smoke-tests the driver on
  CPU before any GPU money is spent.
- RUNBOOK.md — the exact GPU-day procedure.
- paper/paper.tex — final write-up draft; grep for \TODO to find every slot
  that needs a number from results_real/.

## Suggested mid-report claims (safe to make now)

- Full statistical pipeline implemented and unit-tested: posterior VaR
  certificates, calibration measurement, conformal recalibration, four
  gold-free alarms, onset/lead-time/stopping-regret evaluation.
- Validated end to end on a controlled synthetic testbed with a planted
  length shortcut; alarm comparison and conformal fix behave as designed.
- The two design decisions above, presented as methods choices with reasons.
- GPU stages written and resumable; benchmark-then-run plan for the
  $50–100 budget.
Do NOT present synthetic numbers as findings about LLM reward models.
