# Agent-Mind

A multi-agent pipeline for media bias detection and neutral rewriting. Agent-Mind runs end-to-end — from lexicon construction through statistical significance testing — and is designed to be fully reproducible from a fresh clone.

---

## System Requirements

| Component | Requirement                                                                |
| --------- | -------------------------------------------------------------------------- |
| OS        | Windows 10/11, Ubuntu 20.04+, or macOS 12+                                 |
| Python    | 3.10 or higher                                                             |
| RAM       | 16 GB minimum — 32 GB recommended if you're running the full BABE pipeline |
| GPU       | Optional, but an RTX 4050 or equivalent will speed things up by 2–3×       |
| Ollama    | Required for pipeline evaluation                                           |

---

## Step 0 — Install Dependencies

Start by pulling the two LLM models Agent-Mind relies on, then install the Python packages.

```bash
# Install Ollama first: https://ollama.ai
# Then pull the required models:
ollama pull llama3.1:8b
ollama pull llama3.2:3b

# Install Python dependencies
pip install -r requirements.txt
```

---

## Step 1 — Build the Bias Lexicon

This is always the first thing to run. The script downloads BABE (expert-annotated, κ≈0.76) and MBIC (crowd-sourced, κ≈0.54), computes expert-weighted PMI across all n-grams, and produces two output files the rest of the pipeline depends on:

* `knowledge/bias_lexicon.json` — the detection lexicon used by EvidenceAgent
* `knowledge/residual_bias_lexicon.json` — the rewrite-check lexicon used by NeutralRewriteAgent

```bash
# Full build using both datasets — use this for the complete experiment setup
python knowledge/build_lexicon.py --datasets babe mbic --babe-weight 3.0

# Faster dev run (500 records per dataset)
python knowledge/build_lexicon.py --limit 500

# BABE only — purest expert-annotated signal
python knowledge/build_lexicon.py --datasets babe

# Preview statistics without writing any files
python knowledge/build_lexicon.py --dry-run --show-top 30
```

**Expected output (full build):**

```
Terms after statistical filters (wPMI≥0.40, χ²≥3.84, wBR≥0.58): ~180–250
Merged total terms: ~700–750 (524 hand-curated + data-derived additions)
Residual (high-conf): ~80–120 terms
```

> **Why is BABE weighted ×3.0?** BABE annotations come from professional journalists with inter-annotator agreement κ≈0.76, which is substantially higher than MBIC's crowd-sourced κ≈0.54. Expert-verified signals should dominate the lexicon when building a high-quality detection resource.

---

## Step 2 — Run the Pipeline on the BABE Test Set

This runs the full MAPBD v5.0 pipeline against the BABE test partition — the last 20% of the dataset, roughly 740 articles. Results land in a `.jsonl` file ready for evaluation.

```bash
# Standard run — takes 4–8 hours depending on your hardware
python evaluation/run_batch.py --dataset mbib --split test --limit 200 --skip-rewrite

# With neutral rewriting enabled (slower, but generates the BRS metric)
python evaluation/run_batch.py --dataset mbib --split test --limit 100

# Resume an interrupted run
python evaluation/run_batch.py --dataset mbib --split test --resume
```

To run directly on BABE using `evaluate_system.py`:

```bash
python evaluation/evaluate_system.py \
    --dataset babe \
    --run-pipeline \
    --limit 200 \
    --output outputs/metrics/babe_evaluation.json
```

Results are written to: `outputs/results/`

---

## Step 3 — Evaluate the System

Once pipeline results exist, this step computes classification, span, and bias-reduction metrics against ground truth.

```bash
# Evaluate on BABE (primary benchmark)
python evaluation/evaluate_system.py \
    --dataset babe \
    --results outputs/results/babe_test_results.jsonl \
    --latex \
    --output outputs/metrics/system_evaluation.json

# Evaluate across both datasets
python evaluation/evaluate_system.py \
    --dataset babe mbic \
    --results outputs/results/system_results.jsonl \
    --latex

# Test the evaluation infrastructure without Ollama (synthetic predictions — NOT real metrics)
python evaluation/evaluate_system.py --dataset babe --mock --limit 200
```

Key output: `outputs/metrics/system_evaluation.json`

Contains: accuracy, precision, recall, F1, span F1, BRS, and per-type breakdown.

---

## Step 4 — Run Baseline Comparisons

```bash
# Mock mode — no GPU needed, just confirms the code paths work
python experiments/baseline_comparison.py --mock

# Real mode — requires a GPU and the transformers library
# Uncomment torch and transformers in requirements.txt before running
python experiments/baseline_comparison.py \
    --results outputs/results/system_results.jsonl
```

---

## Step 5 — Ablation Study

```bash
# Mock mode
python experiments/ablation_study.py --mock

# Real mode — each ablation condition is defined in evaluation/ablation_study.py:ABLATION_CONFIGS
python experiments/ablation_study.py \
    --results outputs/results/system_results.jsonl
```

---

## Step 6 — Statistical Significance Tests

Run this after Steps 2 and 4 have both produced result files.

```bash
python evaluation/significance_tests.py \
    --system   outputs/results/system_results.jsonl \
    --baseline outputs/results/roberta_results.jsonl \
    --metric   f1 \
    --n-bootstrap 10000 \
    --output   outputs/metrics/significance_tests.json
```

If the system performs as designed, expect p < 0.05 against all baselines.

---

## Step 7 — Error Analysis

```bash
python evaluation/error_analysis.py \
    --results outputs/results/system_results.jsonl \
    --output  outputs/error_analysis_report.json
```

---

## Step 8 — Run the Full Experiment Suite

```bash
# Mock mode — tests all code paths, takes about 2 minutes
bash scripts/run_all_experiments.sh

# With real pipeline results
bash scripts/run_all_experiments.sh \
    --results outputs/results/system_results.jsonl
```

---

## Step 9 — Interactive Analysis (Notebooks)

```bash
jupyter notebook notebooks/
```

| Notebook                            | What's inside                                         |
| ----------------------------------- | ----------------------------------------------------- |
| `01_Comprehensive_Validation.ipynb` | Full metrics with visualizations                      |
| `02_Ablation_Study.ipynb`           | Per-component contribution breakdown                  |
| `03_MBIB_Dataset_Validation.ipynb`  | MBIC-specific evaluation                              |
| `04_Error_Analysis.ipynb`           | False positive / false negative analysis by bias type |

---

## Output File Reference

| File                                       | What it contains                    |
| ------------------------------------------ | ----------------------------------- |
| `outputs/results/*.jsonl`                  | Per-article pipeline predictions    |
| `outputs/metrics/system_evaluation.json`   | All evaluation metrics              |
| `outputs/metrics/baseline_comparison.json` | System vs. baseline scores          |
| `outputs/metrics/significance_tests.json`  | p-values from paired bootstrap      |
| `outputs/metrics/runtime_analysis.json`    | Latency and throughput data         |
| `outputs/error_analysis_report.json`       | FP/FN breakdown                     |
| `knowledge/bias_lexicon.json`              | Detection lexicon (built in Step 1) |
| `knowledge/residual_bias_lexicon.json`     | High-confidence rewrite lexicon     |

---

## A Note on Reported Numbers

* Every number in `outputs/metrics/system_evaluation.json` is derived directly from the pipeline.
* The README may show target or reference numbers based on architecture design — not final evaluation output.
* Mock mode (`--mock`) generates synthetic predictions for testing the evaluation infrastructure only. These are **not** real metrics and should not be reported as experimental results.
* For rigorous evaluation, run Steps 1 through 7 in full, then update reported numbers using values from `outputs/metrics/system_evaluation.json`.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'ollama'`**

```bash
pip install ollama
```

**`No module named 'datasets'`**

```bash
pip install datasets huggingface_hub
```

**Ollama times out on longer articles**

Increase the timeout in `config.py`:

```python
OLLAMA_CONFIG = {"timeout": 300}  # seconds
```

**BABE/MBIC download is slow**

Both datasets are hosted on HuggingFace and are around 50 MB combined. If the download is taking a while, run with `--limit 200` first for a quick sanity check before committing to the full build.
