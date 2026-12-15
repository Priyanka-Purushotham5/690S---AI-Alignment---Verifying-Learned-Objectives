# varcert - Posterior VaR Certificates and Early Warning for Reward Overoptimization

CS 690S (AI Alignment) final project, Fall 2026 - Priyanka Purushotham.

When a policy is optimized against a learned reward model, it eventually exploits
the model's errors instead of improving true quality (reward overoptimization).
This project asks two questions: can the preference data behind a reward model
also yield a *certificate* - a high-confidence lower bound on a policy's win rate
over a reference - and can any *gold-free* signal warn near the point where true
quality peaks? Full write-up: `paper/paper.pdf`.

## Findings (details and tables in the paper)

- **Naive 95% certificates from a last-layer Bayesian posterior are
  catastrophically overconfident on real reward models**: coverage 0.17 at low
  optimization pressure, 0.00 under strong pressure. The posterior cannot see
  backbone error, which is exactly what best-of-n selection exploits.
- **Split-conformal recalibration repairs them with nine gold labels**: test
  coverage 0.81 / 0.89 / 0.78 against a 0.80 nominal across label budgets.
- **The posterior mean–quantile gap is a free early-warning signal**: at the
  500-label budget it fires exactly at the gold peak (stopping regret 0).
- **A replicated null (H2)**: VaR-pessimistic and proxy-mean selection agree in
  18/18 runs across two gold model families - parameter uncertainty alone does
  not induce caution.
- All results replicate under a second gold reward model (InternLM2-7B) from a
  different family; the two golds disagree about the well-trained proxy's peak,
  underscoring that gold models are themselves proxies.

## Repository layout

| Path | Contents |
|---|---|
| `varcert/` | Core library: Bayesian last-layer posterior (`posterior.py`), win-rate certificates and conformal recalibration (`metrics.py`), four gold-free alarms (`alarms.py`, `ensemble.py`), synthetic testbed (`synthetic.py`) |
| `scripts/run_synthetic.py` | End-to-end synthetic experiment (CPU, ~10 s): writes `results/synthetic_report.json` and `results/synthetic_plots.png` |
| `scripts/gpu/` | Real-model pipeline: prompt export (00), best-of-256 generation with vLLM (01), gold scoring + feature caching for both gold models (02), analysis drivers for Skywork (03_tier1_real) and InternLM (03_tier1_gold2) |
| `unity/` | SLURM batch scripts used on the UMass Unity cluster |
| `results/` | Synthetic testbed outputs |
| `results_real/`, `results_gold2/` | Real-run outputs for the two gold models (report.json, tables.tex, plots) |
| `tests/` | Unit tests (10) and a fake-cache smoke test for the GPU driver |
| `paper/` | Final paper (`paper.pdf`, `paper.tex`) and the main results figure |

## Reproducing

CPU-only (library, tests, synthetic experiment):

```bash
pip install torch numpy scipy matplotlib pytest
python -m pytest tests -q          # 10 passed
python scripts/run_synthetic.py    # ~10 s; writes results/
```

Real experiments (run on the Unity cluster; ~1.5 GPU-hours generation,
~4.7 GPU-hours scoring on L4/RTX-Pro):

```bash
sbatch unity/01_generate.sbatch    # 400 UltraFeedback prompts x 256 candidates
sbatch unity/02_score.sbatch       # Skywork-8B + InternLM2-7B scores, backbone features
python scripts/gpu/03_tier1_real.py    # -> results_real/
python scripts/gpu/03_tier1_gold2.py   # -> results_gold2/
```

The raw generated candidates and scored feature arrays (~500 MB) are not in the
repository; they are available on request.

## Models and data

Policy: Qwen2.5-1.5B-Instruct. Gold reward models: Skywork-Reward-V2-Llama-3.1-8B
(primary) and InternLM2-7B-reward (replication). Prompts: 400 from UltraFeedback.
Proxies: last-layer heads on frozen policy features (PCA 1536→256), trained on
gold-relabeled pairs with known Bradley–Terry noise at budgets {500, 2000, 8000}.
