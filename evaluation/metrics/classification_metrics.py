"""
Classification Metrics — evaluation/metrics/classification_metrics.py

Accuracy, Precision, Recall, F1 for binary bias classification.
"""
from typing import List, Dict, Any

try:
    from sklearn.metrics import (
        accuracy_score, precision_recall_fscore_support, confusion_matrix
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class ClassificationMetrics:
    """Binary classification metrics for bias detection."""

    @staticmethod
    def compute(predictions: List[int], labels: List[int]) -> Dict[str, Any]:
        if not predictions:
            return {"error": "No predictions provided"}

        if SKLEARN_AVAILABLE:
            acc              = float(accuracy_score(labels, predictions))
            prec, rec, f1, _ = precision_recall_fscore_support(
                labels, predictions, average="binary", zero_division=0
            )
            cm = confusion_matrix(labels, predictions).tolist()
        else:
            tp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 1)
            fp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 0)
            fn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 1)
            tn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 0)
            acc  = (tp + tn) / len(labels)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            cm   = [[tn, fp], [fn, tp]]

        return {
            "n_samples":        len(predictions),
            "accuracy":         round(float(acc), 4),
            "precision":        round(float(prec), 4),
            "recall":           round(float(rec), 4),
            "f1":               round(float(f1), 4),
            "confusion_matrix": cm,
            "targets_met": {
                "accuracy": float(acc) >= 0.85,
                "f1":       float(f1) >= 0.85,
            },
        }

    @staticmethod
    def print_report(metrics: Dict[str, Any]) -> None:
        print("\n── Classification Metrics ─────────────────────────────")
        print(f"  Accuracy  : {metrics.get('accuracy', 0):.4f}  {'✓' if metrics.get('targets_met',{}).get('accuracy') else '✗'} (target ≥ 0.85)")
        print(f"  Precision : {metrics.get('precision', 0):.4f}")
        print(f"  Recall    : {metrics.get('recall', 0):.4f}")
        print(f"  F1        : {metrics.get('f1', 0):.4f}  {'✓' if metrics.get('targets_met',{}).get('f1') else '✗'} (target ≥ 0.85)")
