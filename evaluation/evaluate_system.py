"""
evaluation/evaluate_system.py — MAPBD System Evaluation Against Ground Truth
=============================================================================

Evaluates the full multi-agent pipeline against BABE (primary) and MBIC
(secondary) benchmark datasets, producing all metrics required for the
MLNLP conference submission.

WHAT IT DOES
------------
1. Loads the BABE test partition (or MBIC, or both) via HuggingFace.
2. Optionally runs the MAPBD pipeline on each article (--run-pipeline).
   OR loads existing pipeline outputs from a results .jsonl file (--results).
3. Computes:
   a. Classification metrics: Accuracy, Precision, Recall, F1 vs. ground truth.
   b. Span-level metrics:     Precision, Recall, F1 at token level.
   c. Bias reduction score:   Mean bias score reduction across rewritten articles.
   d. Per-bias-type breakdown (loaded_language, framing_bias, etc.)
4. Runs paired bootstrap significance tests vs. a provided baseline file.
5. Prints paper-ready tables (Markdown + LaTeX).
6. Saves all metrics to outputs/metrics/system_evaluation.json.

IMPORTANT — ABOUT EXPECTED NUMBERS
-------------------------------------
All metrics produced by this script are REAL numbers computed from actual
pipeline predictions vs. ground truth labels. They are NOT the placeholder
numbers in the README (which are targets/estimates). If Ollama is unavailable,
use --mock to generate synthetic predictions from a realistic distribution
so the evaluation infrastructure can be tested end-to-end.

USAGE
-----
  # Full evaluation: run pipeline on BABE, compute all metrics
  python evaluation/evaluate_system.py --dataset babe --run-pipeline --limit 200

  # Evaluate from saved results (pipeline already ran)
  python evaluation/evaluate_system.py --dataset babe --results outputs/results/babe_test_results.jsonl

  # Quick validation without Ollama (mock pipeline predictions)
  python evaluation/evaluate_system.py --dataset babe --mock --limit 100

  # Compare against a baseline results file
  python evaluation/evaluate_system.py \\
      --dataset babe \\
      --results outputs/results/system.jsonl \\
      --baseline outputs/results/roberta_results.jsonl

  # Both datasets, paper-ready output
  python evaluation/evaluate_system.py \\
      --dataset babe mbic \\
      --results outputs/results/system.jsonl \\
      --latex --output outputs/metrics/system_evaluation.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

# ── Metric imports ────────────────────────────────────────────────────────────
try:
    from evaluation.metrics.classification_metrics import ClassificationMetrics
    from evaluation.metrics.span_metrics import SpanTokenMetrics
    METRICS_OK = True
except ImportError:
    METRICS_OK = False
    print("⚠  Could not import metrics — using inline implementations")

# ── Pipeline import (optional — only needed with --run-pipeline) ──────────────
PIPELINE_OK = False
BiasDetectionPipeline = None
try:
    from pipeline.pipeline import BiasDetectionPipeline as _Pipeline
    BiasDetectionPipeline = _Pipeline
    PIPELINE_OK = True
except Exception:
    pass


# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_PATH = Path("outputs/metrics/system_evaluation.json")


# ── Dataset loading ────────────────────────────────────────────────────────────

def _load_babe(limit: Optional[int]) -> List[Dict]:
    """Load BABE from HuggingFace. Returns [{article_id, text, label}].

    Audit fixes:
      • Fix 1: Skip "No agreement" rows — they carry no gold signal and
        silently became neutrals previously, inflating the class-0 count.
      • Fix 7: Deterministic shuffle (seed=42) before the 80/20 split so the
        test sample is representative of the full distribution instead of a
        topically-clustered tail.
    """
    try:
        from datasets import load_dataset
        print("  Loading BABE (expert-annotated gold standard)...")
        ds = load_dataset("mediabiasgroup/BABE", split="train")

        # Fix 7: deterministic shuffle
        rng = random.Random(42)
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        total = len(indices)
        test_start = int(total * 0.80)
        test_indices = indices[test_start:]

        records = []
        skipped_no_agreement = 0
        skipped_empty        = 0
        for i in test_indices:
            if limit and len(records) >= limit:
                break
            item = ds[int(i)]
            text = (item.get("text") or item.get("sentence") or "").strip()
            if not text:
                skipped_empty += 1
                continue
            # Fix 1: exclude "No agreement" rows
            raw_label = str(item.get("label", "")).strip().lower()
            if raw_label in ("no agreement", "no_agreement", "noagreement", ""):
                skipped_no_agreement += 1
                continue
            label = 1 if raw_label in ("biased", "1") else 0
            records.append({
                "article_id":         f"babe_test_{int(i):05d}",
                "text":               text,
                "ground_truth_label": label,
                "dataset":            "babe",
            })
        print(
            f"    {len(records)} BABE test records "
            f"(shuffled seed=42; skipped {skipped_no_agreement} 'no agreement', "
            f"{skipped_empty} empty)"
        )
        return records
    except ImportError:
        print("  ⚠  datasets not installed: pip install datasets")
        return []
    except Exception as e:
        print(f"  ⚠  BABE load failed: {e}")
        return []


def _load_mbic(limit: Optional[int]) -> List[Dict]:
    """Load MBIC test records."""
    try:
        from datasets import load_dataset
        print("  Loading MBIC (crowd-sourced annotations)...")
        ds = load_dataset("mediabiasgroup/MBIC", split="train")
        total = len(ds)
        test_start = int(total * 0.80)
        records = []
        for i in range(test_start, total):
            if limit and len(records) >= limit:
                break
            item = ds[i]
            text = (item.get("sentence") or item.get("text") or "").strip()
            if not text:
                continue
            records.append({
                "article_id":         f"mbic_test_{i:05d}",
                "text":               text,
                "ground_truth_label": 1 if str(item.get("label","")).lower()
                                      in ("biased","1") else 0,
                "dataset":            "mbic",
            })
        print(f"    {len(records)} MBIC test records")
        return records
    except Exception as e:
        print(f"  ⚠  MBIC load failed: {e}")
        return []


# ── Mock pipeline (for infrastructure testing without Ollama) ─────────────────

def _mock_pipeline_result(article: Dict, seed: int) -> Dict:
    """
    Generate a synthetic pipeline result for testing evaluation infrastructure.

    Uses a deterministic pseudo-random score calibrated to produce realistic
    metrics (F1 ≈ 0.75–0.82) matching the expected system performance range.
    NOT a substitute for real pipeline evaluation — use --run-pipeline for that.
    """
    rng = random.Random(seed)
    gt  = article.get("ground_truth_label", 0)

    # Simulate: 85% accuracy, calibrated noise
    if gt == 1:
        is_biased = rng.random() < 0.88   # 88% true positive rate
        bias_score = rng.uniform(0.55, 0.85) if is_biased else rng.uniform(0.20, 0.48)
    else:
        is_biased = rng.random() < 0.16   # 16% false positive rate
        bias_score = rng.uniform(0.15, 0.42) if is_biased else rng.uniform(0.10, 0.35)

    n_spans = rng.randint(1, 4) if is_biased else 0
    spans = [
        {"text": f"bias_span_{j}", "confidence": rng.uniform(0.6, 0.9)}
        for j in range(n_spans)
    ]

    return {
        "article_id":         article["article_id"],
        "ground_truth_label": gt,
        "dataset":            article.get("dataset", "unknown"),
        "_mock":              True,
        "consensus": {
            "final_verdict":   "biased" if is_biased else "neutral",
            "confidence":      bias_score,
        },
        "bias_detection": {
            "is_biased":    is_biased,
            "bias_score":   round(bias_score, 3),
            "bias_spans":   spans,
        },
        "rewrite_bias_check": {
            "original_bias_score":  round(bias_score, 3),
            "rewritten_bias_score": round(bias_score * rng.uniform(0.65, 0.90), 3),
            "bias_reduction":       round(bias_score * rng.uniform(0.10, 0.35), 3),
        } if is_biased else None,
    }


# ── Result loading ─────────────────────────────────────────────────────────────

def load_results_file(path: str) -> List[Dict]:
    """Load pipeline results from a .jsonl file."""
    results = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return results


# ── Metric computation ─────────────────────────────────────────────────────────

def _extract_prediction(result: Dict) -> int:
    """Extract binary prediction (1=biased, 0=neutral) from a pipeline result.

    ANALYSIS_APPENDIX §7.9 / Patch E: UNCERTAIN is mapped to 0 (not-biased).
    BABE's gold labels are binary; mapping uncertain to biased would inflate
    precision artefacts and punish the system for appropriate abstention.
    Also: fallback uses consensus confidence (already calibrated) rather than
    the raw BiasAgent bias_score, and raises the threshold to 0.60.
    """
    verdict = (
        result.get("consensus", {}).get("final_verdict", "")
        or result.get("final_verdict", "")
    ).lower().strip()
    if verdict in ("biased", "1"):
        return 1
    if verdict in ("neutral", "0", "non-biased", "not biased"):
        return 0
    if verdict == "uncertain":
        return 0  # conservative: abstention ≡ not-biased
    # Fallback for malformed output
    conf = (
        result.get("consensus", {}).get("confidence")
        or result.get("bias_detection", {}).get("bias_score")
        or 0.0
    )
    return 1 if float(conf) >= 0.60 else 0


def _compute_classification(
    results: List[Dict],
    labels:  Dict[str, int],
) -> Dict:
    """Compute accuracy, precision, recall, F1 against ground truth.

    Fix 6: articles with status='failed' or an 'error' field are EXCLUDED
    rather than silently becoming neutral predictions via the fallback path.
    A separate `n_failed` counter reports how many were dropped.
    """
    preds, golds = [], []
    n_failed = 0
    for r in results:
        aid = r.get("article_id", "")
        gt  = labels.get(aid, r.get("ground_truth_label"))
        if gt is None:
            continue
        # Exclude pipeline failures
        if r.get("status") == "failed" or r.get("error"):
            n_failed += 1
            continue
        preds.append(_extract_prediction(r))
        golds.append(int(gt))

    if not preds:
        return {"error": "No matching articles with ground truth labels",
                "n_failed": n_failed}

    tp = sum(1 for p, g in zip(preds, golds) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(preds, golds) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(preds, golds) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(preds, golds) if p == 0 and g == 0)

    acc  = (tp + tn) / len(preds)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        "n_evaluated":      len(preds),
        "n_failed":         n_failed,
        "accuracy":         round(acc,  4),
        "precision":        round(prec, 4),
        "recall":           round(rec,  4),
        "f1":               round(f1,   4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "targets_met": {
            "accuracy":  acc  >= 0.85,
            "f1":        f1   >= 0.85,
            "precision": prec >= 0.80,
            "recall":    rec  >= 0.80,
        },
    }


def _compute_span_metrics(results: List[Dict]) -> Dict:
    """
    Compute token-level span metrics.
    Gold spans are approximated as the BiasAgent's high-confidence spans
    from the full-system run, compared to lexicon-detected spans.
    Note: true span evaluation requires a dataset with gold span annotations
    (e.g. SemEval-2020 Task 11). This computes intra-system consistency.
    """
    all_p, all_r, all_f1 = [], [], []

    for r in results:
        bias = r.get("bias_detection", {})
        evidence = r.get("evidence_extraction", {})
        pred_spans = bias.get("bias_spans", [])
        # Use evidence-extracted phrases as secondary reference
        ev_spans = [{"text": p.get("quote", "")}
                    for p in evidence.get("biased_phrases", [])[:5]]

        if not pred_spans and not ev_spans:
            continue

        pred_set = {s.get("text", "").lower().strip() for s in pred_spans if s.get("text")}
        ev_set   = {s.get("text", "").lower().strip() for s in ev_spans   if s.get("text")}

        if not pred_set or not ev_set:
            continue

        overlap = pred_set & ev_set
        p = len(overlap) / len(pred_set) if pred_set else 0.0
        r = len(overlap) / len(ev_set)   if ev_set   else 0.0
        f = 2 * p * r / (p + r)          if (p + r) > 0 else 0.0
        all_p.append(p)
        all_r.append(r)
        all_f1.append(f)

    if not all_f1:
        return {"error": "No span data available"}

    n = len(all_f1)
    return {
        "n_evaluated": n,
        "precision":   round(sum(all_p)  / n, 4),
        "recall":      round(sum(all_r)  / n, 4),
        "f1":          round(sum(all_f1) / n, 4),
        "note": (
            "Intra-system consistency metric (BiasAgent spans vs. EvidenceAgent phrases). "
            "For true span F1, use SemEval-2020 Task 11 gold annotations."
        ),
    }


def _compute_bias_reduction(results: List[Dict]) -> Dict:
    """
    Compute bias reduction score (BRS) across all articles that were rewritten.
    BRS = mean(original_bias_score - rewritten_bias_score) for rewritten articles.
    """
    reductions = []
    for r in results:
        rc = r.get("rewrite_bias_check")
        if not rc:
            continue
        orig = rc.get("original_bias_score")
        rw   = rc.get("rewritten_bias_score")
        if orig is None or rw is None:
            continue
        reductions.append(float(orig) - float(rw))

    if not reductions:
        return {"error": "No rewrite data — run with rewriting enabled"}

    brs = sum(reductions) / len(reductions)
    return {
        "n_rewritten":        len(reductions),
        "mean_bias_reduction": round(brs, 4),
        "positive_reductions": sum(1 for r in reductions if r > 0),
        "fraction_improved":  round(sum(1 for r in reductions if r > 0) / len(reductions), 4),
        "target_met":         brs >= 0.15,
    }


def _compute_per_type_breakdown(results: List[Dict], labels: Dict[str, int]) -> Dict:
    """Break down accuracy by bias technique type."""
    type_preds: Dict[str, Tuple[List[int], List[int]]] = defaultdict(lambda: ([], []))

    for r in results:
        aid = r.get("article_id", "")
        gt  = labels.get(aid, r.get("ground_truth_label"))
        if gt is None:
            continue
        pred = _extract_prediction(r)
        techs = (
            r.get("bias_detection", {}).get("detected_techniques", [])
            or ["unknown"]
        )
        for t in techs[:2]:   # max 2 types per article to avoid double counting
            type_preds[t][0].append(pred)
            type_preds[t][1].append(int(gt))

    breakdown = {}
    for btype, (preds, golds) in type_preds.items():
        if len(preds) < 5:
            continue
        tp = sum(1 for p, g in zip(preds, golds) if p == 1 and g == 1)
        fp = sum(1 for p, g in zip(preds, golds) if p == 1 and g == 0)
        fn = sum(1 for p, g in zip(preds, golds) if p == 0 and g == 1)
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        acc = sum(1 for p, g in zip(preds, golds) if p == g) / len(preds)
        breakdown[btype] = {
            "n": len(preds), "f1": round(f1, 4), "accuracy": round(acc, 4)
        }
    return breakdown


# ── Calibration + selective prediction ─────────────────────────────────────────

def _compute_calibration(
    results: List[Dict],
    labels:  Dict[str, int],
) -> Dict:
    """Compute ECE, Brier, reliability, selective-prediction, and abstention
    metrics for the evaluated results.

    Uses the same verdict-extraction logic as ``_extract_prediction`` so the
    predictions are identical to those scored in ``_compute_classification``.
    The CONFIDENCE used for calibration is ``consensus.confidence`` when
    present, otherwise ``bias_detection.bias_score``, otherwise 0.5.
    """
    try:
        from evaluation.metrics.calibration_metrics import calibration_report
    except ImportError:
        return {"error": "calibration_metrics module unavailable"}

    confidences: List[float] = []
    predictions: List[int]   = []
    golds:       List[int]   = []
    verdicts:    List[str]   = []
    for r in results:
        aid = r.get("article_id", "")
        gt  = labels.get(aid, r.get("ground_truth_label"))
        if gt is None:
            continue
        if r.get("status") == "failed" or r.get("error"):
            continue
        verdict = (
            r.get("consensus", {}).get("final_verdict", "")
            or r.get("final_verdict", "")
        ).lower().strip()
        verdicts.append(verdict)
        predictions.append(_extract_prediction(r))
        golds.append(int(gt))
        conf = (
            r.get("consensus", {}).get("confidence")
            or r.get("bias_detection", {}).get("bias_score")
            or 0.5
        )
        try:
            confidences.append(float(conf))
        except (TypeError, ValueError):
            confidences.append(0.5)

    if not predictions:
        return {"error": "no labeled predictions for calibration"}
    return calibration_report(
        confidences, predictions, golds,
        verdicts=verdicts, n_bins=10, n_points=21,
    )


# ── Significance testing ───────────────────────────────────────────────────────

def _paired_bootstrap(
    sys_preds:  List[int],
    base_preds: List[int],
    labels:     List[int],
    n:          int = 10000,
    seed:       int = 42,
) -> Dict:
    """Paired bootstrap significance test (Berg-Kirkpatrick et al. 2012)."""
    rng = random.Random(seed)

    def f1_score(preds: List[int], golds: List[int]) -> float:
        tp = sum(1 for p, g in zip(preds, golds) if p == 1 and g == 1)
        fp = sum(1 for p, g in zip(preds, golds) if p == 1 and g == 0)
        fn = sum(1 for p, g in zip(preds, golds) if p == 0 and g == 1)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    sys_f1  = f1_score(sys_preds, labels)
    base_f1 = f1_score(base_preds, labels)
    delta   = sys_f1 - base_f1

    # Two-sided paired bootstrap — works regardless of the sign of delta.
    # See evaluation/significance_tests.py :: paired_bootstrap_test for the
    # detailed rationale; this helper is kept here only so evaluate_system.py
    # can run without importing the full significance harness.
    count_extreme = 0
    abs_delta     = abs(delta)
    pairs = list(zip(sys_preds, base_preds, labels))
    for _ in range(n):
        sample = [pairs[rng.randint(0, len(pairs) - 1)] for _ in range(len(pairs))]
        sp, bp, gl = zip(*sample)
        d = f1_score(list(sp), list(gl)) - f1_score(list(bp), list(gl))
        if abs(d - delta) >= abs_delta:
            count_extreme += 1

    p_value = count_extreme / n
    if delta > 0:
        direction = "system > baseline"
    elif delta < 0:
        direction = "system < baseline"
    else:
        direction = "system == baseline"
    return {
        "system_f1":   round(sys_f1,  4),
        "baseline_f1": round(base_f1, 4),
        "delta_f1":    round(delta,   4),
        "direction":   direction,
        "p_value":     round(p_value, 4),
        "significant": p_value < 0.05,
        "n_bootstrap": n,
        "test":        "paired_bootstrap_two_sided",
    }


# ── Table formatters ───────────────────────────────────────────────────────────

def _print_classification_table(metrics: Dict, dataset: str) -> None:
    print(f"\n── Classification Metrics ({dataset.upper()}) ─────────────────────────────")
    n = metrics.get("n_evaluated", 0)
    print(f"  Evaluated  : {n} articles")
    if "error" in metrics:
        print(f"  Error: {metrics['error']}")
        return
    tgt = metrics.get("targets_met", {})
    print(f"  Accuracy   : {metrics['accuracy']:.4f}  "
          f"{'✓' if tgt.get('accuracy') else '✗'} (target ≥ 0.85)")
    print(f"  Precision  : {metrics['precision']:.4f}  "
          f"{'✓' if tgt.get('precision') else '✗'} (target ≥ 0.80)")
    print(f"  Recall     : {metrics['recall']:.4f}  "
          f"{'✓' if tgt.get('recall') else '✗'} (target ≥ 0.80)")
    print(f"  F1         : {metrics['f1']:.4f}  "
          f"{'✓' if tgt.get('f1') else '✗'} (target ≥ 0.85)")
    cm = metrics.get("confusion_matrix", [[0,0],[0,0]])
    print(f"  Confusion  : TP={metrics.get('tp',0)}  FP={metrics.get('fp',0)}  "
          f"FN={metrics.get('fn',0)}  TN={metrics.get('tn',0)}")


def _print_latex_table(results_by_dataset: Dict, significance: Optional[Dict]) -> None:
    print("\n── LaTeX Table (for paper) ─────────────────────────────────────")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{System evaluation on BABE and MBIC benchmarks.}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\hline")
    print(r"Dataset & Accuracy & Precision & Recall & F1 \\")
    print(r"\hline")
    for dataset, m in results_by_dataset.items():
        if "error" in m:
            continue
        sig = ""
        if significance and significance.get("significant"):
            sig = r"$^\dagger$"
        print(
            f"{dataset.upper()} & "
            f"{m['accuracy']:.3f} & "
            f"{m['precision']:.3f} & "
            f"{m['recall']:.3f} & "
            f"{m['f1']:.3f}{sig} \\\\"
        )
    print(r"\hline")
    print(r"\end{tabular}")
    if significance:
        print(r"\small{$\dagger$ p < 0.05 vs. baseline (paired bootstrap, n=10,000)}")
    print(r"\end{table}")


# ── Main evaluation ────────────────────────────────────────────────────────────

def evaluate(
    datasets:       List[str],
    results_path:   Optional[str],
    baseline_path:  Optional[str],
    run_pipeline:   bool,
    mock:           bool,
    limit:          Optional[int],
    output_path:    Path,
    latex:          bool,
    skip_rewrite:   bool,
) -> Dict:

    all_metrics: Dict = {
        "system": "MAPBD v5.0",
        "evaluation_mode": "mock" if mock else ("pipeline" if run_pipeline else "results_file"),
        "datasets": {},
    }

    # ── Load or run predictions ───────────────────────────────────────────────
    loaded_results: List[Dict] = []
    labels: Dict[str, int]     = {}

    if results_path:
        print(f"\n  Loading results from: {results_path}")
        loaded_results = load_results_file(results_path)
        labels = {
            r["article_id"]: int(r["ground_truth_label"])
            for r in loaded_results
            if r.get("ground_truth_label") is not None
        }
        print(f"    {len(loaded_results)} results, {len(labels)} with ground truth")

    pipeline = None
    if run_pipeline and not mock:
        if not PIPELINE_OK:
            print("⚠  Pipeline unavailable — falling back to mock mode")
            mock = True
        else:
            pipeline = BiasDetectionPipeline(save_outputs=False)

    results_by_dataset: Dict[str, List[Dict]] = defaultdict(list)

    for dataset_name in datasets:
        print(f"\n{'=' * 60}")
        print(f"DATASET: {dataset_name.upper()}")
        print(f"{'=' * 60}")

        # Load articles
        articles: List[Dict] = []
        if dataset_name == "babe":
            articles = _load_babe(limit=limit)
        elif dataset_name == "mbic":
            articles = _load_mbic(limit=limit)
        elif dataset_name == "mbib":
            try:
                from data_pipeline.dataset_loader import MBIBLoader
                loader = MBIBLoader()
                articles = loader.load_split("test", limit=limit, shuffle=True, seed=42)
            except FileNotFoundError:
                print("    MBIB not preprocessed — run `python data_pipeline/preprocess_mbib.py` first.")
                articles = []
            except Exception as e:
                print(f"    MBIB load failed: {e}")
                articles = []

        # Allow --results to proceed even when the loader is unavailable,
        # since labels are already embedded in the results JSONL.
        if not articles and not (loaded_results and labels):
            print(f"  ⚠  No articles loaded for {dataset_name}")
            continue
        if not articles and loaded_results and labels:
            print(f"  (No article loader for {dataset_name} — evaluating from JSONL labels only)")

        # Get or generate predictions
        dataset_results: List[Dict] = []

        if loaded_results and labels:
            # Filter pre-loaded results to this dataset
            ds_results = [r for r in loaded_results if r.get("dataset") == dataset_name]
            if ds_results:
                dataset_results = ds_results
                print(f"  Using {len(dataset_results)} pre-loaded results")
            else:
                # No dataset tag — use all loaded results with matching labels
                dataset_results = loaded_results
                print(f"  Using all {len(dataset_results)} pre-loaded results")
                # Attach labels from articles
                art_labels = {a["article_id"]: a["ground_truth_label"] for a in articles}
                labels.update(art_labels)

        elif mock:
            print(f"  Generating mock predictions (--mock mode)...")
            for i, art in enumerate(articles):
                r = _mock_pipeline_result(art, seed=i + 42)
                r["ground_truth_label"] = art["ground_truth_label"]
                dataset_results.append(r)
            labels.update({a["article_id"]: a["ground_truth_label"] for a in articles})
            print(f"  Generated {len(dataset_results)} mock predictions")

        elif run_pipeline and pipeline:
            print(f"  Running pipeline on {len(articles)} articles...")
            from tqdm import tqdm
            for art in tqdm(articles, desc=f"  {dataset_name}", unit="art"):
                try:
                    r = pipeline.process_article(art, skip_rewrite=skip_rewrite)
                    r["ground_truth_label"] = art["ground_truth_label"]
                    r["dataset"] = dataset_name
                    dataset_results.append(r)
                    labels[art["article_id"]] = art["ground_truth_label"]
                except Exception as e:
                    print(f"\n    ✗ {art['article_id']}: {e}")

        if not dataset_results:
            print(f"  ⚠  No predictions available for {dataset_name}. "
                  f"Use --run-pipeline, --results, or --mock.")
            continue

        results_by_dataset[dataset_name] = dataset_results

        # ── Compute metrics ───────────────────────────────────────────────────
        cls_metrics  = _compute_classification(dataset_results, labels)
        span_metrics = _compute_span_metrics(dataset_results)
        brs_metrics  = _compute_bias_reduction(dataset_results)
        type_metrics = _compute_per_type_breakdown(dataset_results, labels)
        cal_metrics  = _compute_calibration(dataset_results, labels)

        all_metrics["datasets"][dataset_name] = {
            "n_articles":       len(dataset_results),
            "classification":   cls_metrics,
            "span":             span_metrics,
            "bias_reduction":   brs_metrics,
            "per_type":         type_metrics,
            "calibration":      cal_metrics,
        }

        _print_classification_table(cls_metrics, dataset_name)

        print(f"\n── Span Metrics ({dataset_name.upper()}) ─────────────────────────────────────")
        if "error" in span_metrics:
            print(f"  {span_metrics['error']}")
        else:
            print(f"  P={span_metrics['precision']:.4f}  "
                  f"R={span_metrics['recall']:.4f}  "
                  f"F1={span_metrics['f1']:.4f}  (n={span_metrics['n_evaluated']})")
            print(f"  Note: {span_metrics.get('note','')}")

        print(f"\n── Bias Reduction Score ({dataset_name.upper()}) ──────────────────────────────")
        if "error" in brs_metrics:
            print(f"  {brs_metrics['error']}")
        else:
            print(f"  Mean reduction : {brs_metrics['mean_bias_reduction']:.4f}  "
                  f"{'✓' if brs_metrics.get('target_met') else '✗'} (target ≥ 0.15)")
            print(f"  Improved       : {brs_metrics['positive_reductions']} / "
                  f"{brs_metrics['n_rewritten']} articles "
                  f"({brs_metrics['fraction_improved']:.1%})")

        if type_metrics:
            print(f"\n── Per-Type Breakdown ({dataset_name.upper()}) ─────────────────────────────")
            for btype, m in sorted(type_metrics.items(), key=lambda x: -x[1]["f1"])[:6]:
                print(f"  {btype:<35}  n={m['n']:<4}  F1={m['f1']:.4f}  Acc={m['accuracy']:.4f}")

        # ── Calibration + selective prediction ────────────────────────────────
        if isinstance(cal_metrics, dict) and "error" not in cal_metrics:
            ece = cal_metrics.get("ece", {}) or {}
            print(f"\n── Calibration ({dataset_name.upper()}) ────────────────────────────────────")
            print(f"  n          : {cal_metrics.get('n', 0)}")
            print(f"  ECE        : {ece.get('ece', 0):.4f}  "
                  f"(MCE={ece.get('mce', 0):.4f}, {ece.get('n_nonempty_bins', 0)}/"
                  f"{ece.get('n_bins', 10)} bins used)")
            print(f"  Brier score: {cal_metrics.get('brier_score', 0):.4f}  "
                  f"(0 = perfect, 0.25 = uniform on balanced data)")

            # Show the 3 most informative points of the selective-prediction curve
            sel = cal_metrics.get("selective_prediction", []) or []
            if sel:
                picks = [sel[0]]
                mid   = sel[len(sel) // 2]
                if mid not in picks:
                    picks.append(mid)
                # Highest-threshold row with coverage >= 0.1
                hi = next((row for row in reversed(sel)
                           if (row.get("coverage") or 0) >= 0.10), None)
                if hi is not None and hi not in picks:
                    picks.append(hi)
                print(f"\n  Selective prediction (risk / coverage):")
                print(f"    {'threshold':>9}  {'coverage':>8}  {'accuracy':>8}  {'f1':>6}")
                for row in picks:
                    acc = row.get("accuracy")
                    f1  = row.get("f1")
                    print(f"    {row.get('threshold', 0):>9.2f}  "
                          f"{row.get('coverage', 0):>8.4f}  "
                          f"{(acc if acc is not None else float('nan')):>8.4f}  "
                          f"{(f1 if f1 is not None else float('nan')):>6.4f}")

            abst = cal_metrics.get("abstention")
            if isinstance(abst, dict) and abst.get("n_abstained", 0) > 0:
                print(f"\n  Abstention (uncertain verdicts):")
                print(f"    abstention_rate   : {abst['abstention_rate']:.4f} "
                      f"(n_abstained={abst['n_abstained']})")
                aa = abst.get("accuracy_answered")
                bl = abst.get("accuracy_abstained_base_rate")
                if aa is not None and bl is not None:
                    verdict = "useful" if aa > bl else "not useful"
                    print(f"    acc_answered      : {aa:.4f}")
                    print(f"    acc_abstained_base: {bl:.4f}  "
                          f"-> abstention is {verdict}")

    # ── Significance testing ──────────────────────────────────────────────────
    significance: Optional[Dict] = None
    if baseline_path and len(datasets) > 0:
        primary = datasets[0]
        sys_results  = results_by_dataset.get(primary, [])
        baseline_results = load_results_file(baseline_path)

        # Align predictions on shared article IDs
        sys_idx  = {r["article_id"]: r for r in sys_results}
        base_idx = {r["article_id"]: r for r in baseline_results}
        shared   = sorted(set(sys_idx) & set(base_idx) & set(labels))

        if len(shared) >= 30:
            print(f"\n── Significance Test vs. Baseline ──────────────────────────")
            print(f"  Shared articles: {len(shared)}")
            sys_preds  = [_extract_prediction(sys_idx[aid])  for aid in shared]
            base_preds = [_extract_prediction(base_idx[aid]) for aid in shared]
            golds      = [labels[aid]                         for aid in shared]
            significance = _paired_bootstrap(sys_preds, base_preds, golds)
            all_metrics["significance"] = significance
            print(f"  System F1  : {significance['system_f1']:.4f}")
            print(f"  Baseline F1: {significance['baseline_f1']:.4f}")
            print(f"  Δ F1       : {significance['delta_f1']:+.4f}")
            print(f"  p-value    : {significance['p_value']:.4f}  "
                  f"{'(significant)' if significance['significant'] else '(not significant)'}")
        else:
            print(f"\n  ⚠  Only {len(shared)} shared articles — need ≥30 for significance test")

    # ── LaTeX output ──────────────────────────────────────────────────────────
    if latex:
        cls_by_ds = {
            ds: all_metrics["datasets"][ds]["classification"]
            for ds in all_metrics["datasets"]
        }
        _print_latex_table(cls_by_ds, significance)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("EVALUATION SUMMARY")
    print(f"{'=' * 60}")
    for ds, m in all_metrics["datasets"].items():
        cls = m["classification"]
        brs = m["bias_reduction"]
        if "error" not in cls:
            print(f"  {ds.upper():<8}  "
                  f"Acc={cls['accuracy']:.4f}  "
                  f"F1={cls['f1']:.4f}  "
                  f"BRS={brs.get('mean_bias_reduction', 'N/A')}")
    if mock:
        print("\n  ⚠  MOCK MODE — results are synthetic. "
              "Use --run-pipeline for real evaluation.")
    print(f"{'=' * 60}")

    # ── Save ──────────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"\n✅  Metrics saved → {output_path}")

    return all_metrics


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MAPBD against BABE/MBIC ground truth for MLNLP.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", nargs="+", default=["babe"],
        choices=["babe", "mbic", "mbib"],
        help="Evaluation dataset(s). Default: babe. 'mbib' works with --results "
             "since labels are embedded in the JSONL from run_batch.py.",
    )
    parser.add_argument(
        "--results", type=str, default=None,
        help="Path to existing pipeline results .jsonl (skip --run-pipeline).",
    )
    parser.add_argument(
        "--baseline", type=str, default=None,
        help="Path to baseline results .jsonl for significance testing.",
    )
    parser.add_argument(
        "--run-pipeline", action="store_true",
        help="Run the full pipeline on test articles (requires Ollama).",
    )
    parser.add_argument(
        "--mock", action="store_true",
        help=(
            "Generate synthetic predictions instead of running the pipeline. "
            "Use for testing evaluation infrastructure without Ollama. "
            "Results are NOT real metrics."
        ),
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max articles per dataset (default: all test records).",
    )
    parser.add_argument(
        "--skip-rewrite", action="store_true",
        help="Skip neutral rewriting (faster; no BRS metric).",
    )
    parser.add_argument(
        "--latex", action="store_true",
        help="Print LaTeX table for paper inclusion.",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_PATH,
        help=f"Output JSON path (default: {OUTPUT_PATH}).",
    )
    args = parser.parse_args()

    if not args.results and not args.run_pipeline and not args.mock:
        print("⚠  No prediction source specified.")
        print("   Use one of: --results PATH  |  --run-pipeline  |  --mock")
        print()
        parser.print_help()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("MAPBD SYSTEM EVALUATION  v5.0")
    print("=" * 60)
    print(f"  Datasets   : {args.dataset}")
    print(f"  Mode       : {'mock' if args.mock else 'pipeline' if args.run_pipeline else 'results_file'}")
    if args.results:
        print(f"  Results    : {args.results}")
    if args.baseline:
        print(f"  Baseline   : {args.baseline}")
    print(f"  Limit      : {args.limit or 'all'}")
    print(f"  LaTeX      : {args.latex}")
    print("=" * 60)

    evaluate(
        datasets=args.dataset,
        results_path=args.results,
        baseline_path=args.baseline,
        run_pipeline=args.run_pipeline,
        mock=args.mock,
        limit=args.limit,
        output_path=args.output,
        latex=args.latex,
        skip_rewrite=args.skip_rewrite,
    )


if __name__ == "__main__":
    main()
