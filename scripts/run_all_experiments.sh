#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# run_all_experiments.sh — Full MLNLP Experiment Suite
#
# Runs all four experiments and saves outputs to outputs/{metrics,figures,logs}
#
# Usage:
#   bash scripts/run_all_experiments.sh                    # mock mode (no Ollama)
#   bash scripts/run_all_experiments.sh --real             # real pipeline results
#   bash scripts/run_all_experiments.sh --results path.jsonl
#
# Requirements:
#   pip install -r requirements.txt
#   Ollama running at localhost:11434 (for --real mode)
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

MOCK_FLAG="--mock"
RESULTS_PATH=""

# ── Parse arguments ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --real)      MOCK_FLAG=""; shift ;;
        --results)   RESULTS_PATH="$2"; shift 2 ;;
        *)           echo "Unknown argument: $1"; exit 1 ;;
    esac
done

RESULTS_ARG=""
if [[ -n "$RESULTS_PATH" ]]; then
    RESULTS_ARG="--results $RESULTS_PATH"
fi

echo "============================================================"
echo "MLNLP EXPERIMENT SUITE — Multi-Agent Bias Detection v4.0"
echo "============================================================"
echo "Project root : $PROJECT_ROOT"
echo "Mode         : ${MOCK_FLAG:-real}"
echo "Results path : ${RESULTS_PATH:-none (using mock)}"
echo "------------------------------------------------------------"

# Create output directories
mkdir -p outputs/metrics outputs/figures outputs/logs outputs/predictions

LOG_FILE="outputs/logs/experiments_$(date +%Y%m%d_%H%M%S).log"
echo "Log file: $LOG_FILE"

# ── Experiment 1: Baseline Comparison ────────────────────────────────────────
echo ""
echo "[1/5] Baseline Comparison..."
python experiments/baseline_comparison.py $MOCK_FLAG $RESULTS_ARG 2>&1 | tee -a "$LOG_FILE"

# ── Experiment 2: Ablation Study ─────────────────────────────────────────────
echo ""
echo "[2/5] Ablation Study..."
python experiments/ablation_study.py $MOCK_FLAG $RESULTS_ARG 2>&1 | tee -a "$LOG_FILE"

# ── Experiments 3 & 4: Bias Reduction + Span Evaluation ──────────────────────
echo ""
echo "[3/5] Bias Reduction + Span Evaluation..."
python evaluation/run_experiments.py $MOCK_FLAG \
    ${RESULTS_PATH:+--results "$RESULTS_PATH"} \
    --exp rewrite span 2>&1 | tee -a "$LOG_FILE"

# ── Statistical Significance ─────────────────────────────────────────────────
echo ""
echo "[4/6] Statistical Significance Tests..."
if [[ -n "$RESULTS_PATH" ]]; then
    python evaluation/significance_tests.py --system "$RESULTS_PATH" \
        --output outputs/metrics/significance_tests.json 2>&1 | tee -a "$LOG_FILE"
else
    echo "  Skipped (no --results provided)"
fi

# ── Runtime Analysis ───────────────────────────────────────────────────────────
echo ""
echo "[5/6] Runtime Analysis..."
python evaluation/runtime_analysis.py ${RESULTS_PATH:+--results "$RESULTS_PATH"} \
    --output outputs/metrics/runtime_analysis.json 2>&1 | tee -a "$LOG_FILE"

# ── Error Analysis ────────────────────────────────────────────────────────────
echo ""
echo "[6/7] Error Analysis..."
if [[ -n "$RESULTS_PATH" ]]; then
    python evaluation/error_analysis.py --results "$RESULTS_PATH" \
        --output outputs/error_analysis_report.json 2>&1 | tee -a "$LOG_FILE"
else
    echo "  Skipped (no --results provided)"
fi

# ── Full experiment summary ───────────────────────────────────────────────────
echo ""
echo "[7/7] Full Experiment Summary..."
python evaluation/run_experiments.py $MOCK_FLAG --all \
    ${RESULTS_PATH:+--results "$RESULTS_PATH"} 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "============================================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "  Metrics  : outputs/metrics/"
echo "  Figures  : outputs/figures/"
echo "  Logs     : $LOG_FILE"
echo "============================================================"
