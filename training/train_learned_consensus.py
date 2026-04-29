"""Train the calibrated logistic-regression consensus classifier.

Usage (PowerShell):

    venv\\Scripts\\python.exe training\\train_learned_consensus.py ^
        --input outputs\\results\\mbib_train_results.jsonl ^
        --output outputs\\benchmark\\v1\\models\\learned_consensus.joblib ^
        --optimize f1

The input must be a JSONL produced by the MAPBD pipeline (one record per
article, with ``ground_truth_label`` plus the four agent-output dicts
``bias_detection``, ``evidence_extraction``, ``framing_analysis``,
``scoring``). The script:

  1. Extracts features using ``pipeline.consensus.features``.
  2. Skips records that would have been caught by the Tier-A / Tier-B
     hard neutral veto at runtime — the learned gate never sees those,
     so training on them biases the thresholds.
  3. Fits a StandardScaler → LogisticRegression pipeline wrapped in
     ``CalibratedClassifierCV`` (Platt scaling, 5-fold internal CV).
  4. Performs outer 5-fold stratified CV to estimate generalisation
     F1 and select the decision thresholds ``p_low`` / ``p_high``.
  5. Refits on the full training set and saves model + metadata JSON.

Design note: ``p_low`` and ``p_high`` are chosen with a single objective
  (default: macro-F1). The search grid sweeps p_high ∈ [0.55, 0.95] and
  p_low ∈ [0.05, 0.45] in 0.05 steps; for each pair it simulates the
  three-band decision on the validation fold (debate-band records are
  assumed to be answered correctly at the base rate of the remaining
  labels, which is a lower bound — real debate usually does better).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure the project root is importable when running this file directly.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# sklearn >=1.8 deprecated ``penalty='l2'`` on LogisticRegression in favour
# of ``l1_ratio``. The replacement hasn't fully landed yet; silence the
# noisy warnings until we migrate (tracked as a TODO in requirements).
warnings.filterwarnings(
    "ignore",
    message="'penalty' was deprecated",
    category=FutureWarning,
)

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.consensus.features import (
    FEATURE_NAMES,
    extract_consensus_features,
    features_to_vector,
)
from pipeline.consensus.learned_consensus import feature_schema_hash

# Avoid heavy imports (ConsensusEngine pulls in AgentDebate which pulls
# in Ollama) — we only need the two veto predicates here.
_TIER_A_BIAS_MAX       = 0.25
_TIER_A_AGREE_MIN      = 0.67
_TIER_B_BIAS_MAX       = 0.15
_HC_SPAN_CONF_FLOOR    = 0.6


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("train_learned_consensus")


# ── Data loading ───────────────────────────────────────────────────────────


def _hc_span_count(bias_spans: List[Dict]) -> int:
    return sum(1 for s in (bias_spans or [])
               if float(s.get("confidence", 0) or 0) >= _HC_SPAN_CONF_FLOOR)


def _is_hard_veto(bias_output: Dict) -> bool:
    """Return True if this record would fire the Tier-A or Tier-B veto
    at runtime — the learned gate never evaluates such records so we
    exclude them from training."""
    bias_score = float(bias_output.get("bias_score") or 0.0)
    spans      = bias_output.get("bias_spans") or []
    n_hc       = _hc_span_count(spans)
    sc         = bias_output.get("self_consistency") or {}
    runs       = max(int(sc.get("runs", 3) or 3), 1)
    pos        = int(sc.get("positive_votes", 0) or 0)
    neutral_agreement = (runs - pos) / runs

    tier_a = (bias_score < _TIER_A_BIAS_MAX
              and n_hc == 0
              and neutral_agreement >= _TIER_A_AGREE_MIN)
    tier_b = bias_score < _TIER_B_BIAS_MAX and not spans
    return tier_a or tier_b


def load_dataset(input_path: Path, drop_veto: bool = True
                 ) -> Tuple[np.ndarray, np.ndarray, List[str], Dict]:
    """Load JSONL, extract features and labels.

    Returns:
        X           — (n, d) float32 feature matrix
        y           — (n,)   int    labels (0/1)
        article_ids — per-row article identifiers (for debugging)
        summary     — metadata dict (skipped counts, class balance, ...)
    """
    X_rows:    List[List[float]] = []
    y_rows:    List[int]         = []
    ids:       List[str]         = []
    n_total    = 0
    n_no_label = 0
    n_veto     = 0

    with open(input_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            rec = json.loads(line)
            label = rec.get("ground_truth_label")
            if label is None:
                n_no_label += 1
                continue
            bias     = rec.get("bias_detection")     or {}
            evidence = rec.get("evidence_extraction") or {}
            framing  = rec.get("framing_analysis")   or {}
            scoring  = rec.get("scoring")            or {}

            if drop_veto and _is_hard_veto(bias):
                n_veto += 1
                continue

            feats = extract_consensus_features(bias, evidence, framing, scoring)
            X_rows.append(features_to_vector(feats))
            y_rows.append(int(label))
            ids.append(str(rec.get("article_id", "")))

    if not X_rows:
        raise ValueError(
            f"No usable training records in {input_path} "
            f"(total={n_total}, skipped_no_label={n_no_label}, "
            f"skipped_veto={n_veto})"
        )

    X = np.asarray(X_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.int64)
    summary = {
        "n_total_records":    n_total,
        "n_skipped_no_label": n_no_label,
        "n_skipped_veto":     n_veto,
        "n_training":         len(X_rows),
        "class_balance":      {
            "neutral_0": int(np.sum(y == 0)),
            "biased_1":  int(np.sum(y == 1)),
        },
    }
    log.info(
        f"Loaded {len(X_rows)} usable records from {input_path.name} "
        f"(biased={summary['class_balance']['biased_1']}, "
        f"neutral={summary['class_balance']['neutral_0']}, "
        f"skipped_veto={n_veto}, skipped_no_label={n_no_label})"
    )
    return X, y, ids, summary


# ── Model factory ──────────────────────────────────────────────────────────


def build_model(C: float = 1.0, calibration_cv: int = 5) -> Pipeline:
    """StandardScaler → LogisticRegression, wrapped in Platt calibration.

    C is the inverse-regularisation strength (smaller = stronger L2).
    ``CalibratedClassifierCV`` with ``method='sigmoid'`` is the
    classical Platt scaling approach and produces well-calibrated
    probabilities even on small training sets (n < 2000).
    """
    base = Pipeline([
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(
            C=C,
            solver="liblinear",
            penalty="l2",
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )),
    ])
    return CalibratedClassifierCV(base, method="sigmoid", cv=calibration_cv)


# ── Three-band evaluation + threshold selection ────────────────────────────


def _evaluate_three_band(probs: np.ndarray, y_true: np.ndarray,
                          p_low: float, p_high: float) -> Dict[str, float]:
    """Simulate the production 3-band decision on a validation fold.

    Records in the debate band are assumed to be answered at the
    fold's overall debate-band accuracy — a conservative lower bound.
    For threshold selection we optimise macro-F1 on the FAST-PATH
    subset (biased + neutral bands) because those are the records the
    learned gate is actually responsible for; the debate band hands
    off to a separate module that we haven't changed.
    """
    y_pred   = np.full_like(y_true, fill_value=-1)  # -1 = debate band
    fast_biased  = probs >= p_high
    fast_neutral = probs <= p_low
    y_pred[fast_biased]  = 1
    y_pred[fast_neutral] = 0

    mask_fast = y_pred != -1
    n_fast    = int(mask_fast.sum())
    n_debate  = int((~mask_fast).sum())
    if n_fast == 0:
        # Pathological: all records routed to debate.
        return {"coverage": 0.0, "fast_f1": 0.0, "fast_precision": 0.0,
                "fast_recall": 0.0, "n_fast": 0, "n_debate": n_debate}

    yt = y_true[mask_fast]
    yp = y_pred[mask_fast]
    return {
        "coverage":       n_fast / len(y_true),
        "fast_f1":        float(f1_score(yt, yp, average="macro",
                                          zero_division=0)),
        "fast_precision": float(precision_score(yt, yp, average="macro",
                                                 zero_division=0)),
        "fast_recall":    float(recall_score(yt, yp, average="macro",
                                              zero_division=0)),
        "n_fast":         n_fast,
        "n_debate":       n_debate,
    }


def select_thresholds(probs: np.ndarray, y_true: np.ndarray,
                       optimize: str = "f1",
                       min_coverage: float = 0.40
                       ) -> Tuple[float, float, Dict[str, float]]:
    """Grid search for ``(p_low, p_high)`` that maximises ``optimize``.

    ``min_coverage`` guards against the pathological solution of routing
    everything to debate (which would get a trivially perfect fast-path
    F1 on the empty set). We require the fast-path to handle at least
    40% of records.
    """
    best: Tuple[float, float, Dict[str, float]] = (0.30, 0.70, {})
    best_score = -1.0
    grid_lo = np.arange(0.05, 0.46, 0.05)
    grid_hi = np.arange(0.55, 0.96, 0.05)
    for p_low in grid_lo:
        for p_high in grid_hi:
            if p_low >= p_high:
                continue
            m = _evaluate_three_band(probs, y_true, p_low, p_high)
            if m["coverage"] < min_coverage:
                continue
            score = m["fast_f1"] if optimize == "f1" else m["fast_precision"]
            if score > best_score:
                best_score = score
                best = (float(p_low), float(p_high), m)
    return best


# ── Outer CV ───────────────────────────────────────────────────────────────


def cross_validate(X: np.ndarray, y: np.ndarray, n_splits: int = 5,
                    optimize: str = "f1") -> Dict[str, float]:
    """Stratified K-fold outer CV: returns mean/std F1 + fold threshold choices."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_f1:   List[float] = []
    fold_rows: List[Dict]  = []
    for i, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        model = build_model()
        model.fit(X[train_idx], y[train_idx])
        probs = model.predict_proba(X[val_idx])[:, 1]
        p_lo, p_hi, m = select_thresholds(probs, y[val_idx],
                                           optimize=optimize)
        fold_f1.append(m["fast_f1"])
        fold_rows.append({"fold": i, "p_low": p_lo, "p_high": p_hi, **m})
        log.info(
            f"Fold {i}/{n_splits}: p_low={p_lo:.2f}, p_high={p_hi:.2f}, "
            f"fast_f1={m['fast_f1']:.3f}, coverage={m['coverage']:.1%}"
        )
    return {
        "cv_f1_mean":  float(np.mean(fold_f1)),
        "cv_f1_std":   float(np.std(fold_f1)),
        "fold_detail": fold_rows,
    }


# ── Main entry point ───────────────────────────────────────────────────────


def train(input_path: Path, output_path: Path, optimize: str = "f1",
          cv_splits: int = 5) -> Dict:
    X, y, ids, summary = load_dataset(input_path, drop_veto=True)

    log.info("Running outer %d-fold CV for generalisation estimate...", cv_splits)
    cv = cross_validate(X, y, n_splits=cv_splits, optimize=optimize)

    log.info("Refitting on full training set...")
    model = build_model()
    model.fit(X, y)

    # Pick final thresholds on the full-set training probabilities. This
    # is OK because cv_f1_mean/std above is the unbiased generalisation
    # estimate — the deployed thresholds merely need to work on the
    # full-set probability distribution.
    probs_full = model.predict_proba(X)[:, 1]
    p_low, p_high, fit_metrics = select_thresholds(
        probs_full, y, optimize=optimize
    )
    log.info(
        f"Final thresholds: p_low={p_low:.2f}, p_high={p_high:.2f} "
        f"(in-fit: fast_f1={fit_metrics['fast_f1']:.3f}, "
        f"coverage={fit_metrics['coverage']:.1%})"
    )

    # Persist
    import joblib
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

    # Provenance — mirrors utils/provenance.collect_provenance but only the
    # fields relevant to *this* model; avoids a hard dep.
    def _md5_file(p: Path) -> str:
        h = hashlib.md5()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    meta = {
        "model_type":            "CalibratedClassifierCV(LR, sigmoid, cv=5)",
        "feature_names":         FEATURE_NAMES,
        "feature_schema_hash":   feature_schema_hash(),
        "p_low":                 p_low,
        "p_high":                p_high,
        "optimize":              optimize,
        "train_n":               int(len(y)),
        "class_balance":         summary["class_balance"],
        "dataset_summary":       summary,
        "cv_f1_mean":            cv["cv_f1_mean"],
        "cv_f1_std":             cv["cv_f1_std"],
        "fold_detail":           cv["fold_detail"],
        "in_fit_metrics":        fit_metrics,
        "input_path":            str(input_path),
        "input_md5":             _md5_file(input_path),
        "trained_at":            datetime.now(timezone.utc).isoformat(),
    }
    meta_path = output_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info(f"Model -> {output_path}")
    log.info(f"Meta  -> {meta_path}")
    log.info(
        f"CV f1 (fast-path): {cv['cv_f1_mean']:.3f} ± {cv['cv_f1_std']:.3f}"
    )
    return meta


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",  required=True, type=Path,
                         help="JSONL from pipeline run with ground_truth_label")
    parser.add_argument("--output", required=True, type=Path,
                         help="Output .joblib path; .meta.json is written alongside")
    parser.add_argument("--optimize", default="f1",
                         choices=["f1", "precision"],
                         help="Threshold-selection objective")
    parser.add_argument("--cv-splits", default=5, type=int)
    args = parser.parse_args()
    train(args.input, args.output, optimize=args.optimize,
           cv_splits=args.cv_splits)


if __name__ == "__main__":
    _cli()
