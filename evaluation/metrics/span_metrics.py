"""
Span Token Metrics — evaluation/metrics/span_metrics.py

Token-level precision, recall, F1 for bias span detection.

Upgrade §5 — Token-Level Span Evaluation:
    Precision = overlap_tokens / predicted_span_tokens
    Recall    = overlap_tokens / gold_span_tokens
    F1        = 2 * (precision * recall) / (precision + recall)
"""
import re
from typing import List, Dict, Any, Set


def _tokenize(text: str) -> List[str]:
    """Simple whitespace tokenizer with lowercasing."""
    return re.findall(r"\w+", text.lower())


def _token_positions(text: str, span_text: str) -> Set[int]:
    """Return token indices in text that overlap with span_text."""
    tokens = _tokenize(text)
    span_tokens = set(_tokenize(span_text))
    return {i for i, t in enumerate(tokens) if t in span_tokens}


# ── Change §9: Standalone span F1 function ───────────────────────────────────────

def span_f1(pred: List[str], gold: List[str]) -> float:
    """
    Change §9: Compute span-level F1 score.

    Args:
        pred : list of predicted span texts
        gold : list of gold span texts

    Returns:
        F1 score in [0.0, 1.0]

    Formula:
        tp        = |pred ∩ gold|
        precision = tp / (tp + fp)  where fp = |pred| - tp
        recall    = tp / (tp + fn)  where fn = |gold| - tp
        F1        = 2 × precision × recall / (precision + recall)
    """
    pred_set = {s.strip().lower() for s in pred if s.strip()}
    gold_set = {s.strip().lower() for s in gold if s.strip()}

    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0

    tp = len(pred_set & gold_set)
    fp = len(pred_set) - tp
    fn = len(gold_set) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return round(f1, 4)


def span_precision(pred: List[str], gold: List[str]) -> float:
    """Span-level precision: what fraction of predicted spans are correct."""
    pred_s = {s.strip().lower() for s in pred if s.strip()}
    gold_s = {s.strip().lower() for s in gold if s.strip()}
    if not pred_s: return 1.0
    return round(len(pred_s & gold_s) / len(pred_s), 4)


def span_recall(pred: List[str], gold: List[str]) -> float:
    """Span-level recall: what fraction of gold spans were found."""
    pred_s = {s.strip().lower() for s in pred if s.strip()}
    gold_s = {s.strip().lower() for s in gold if s.strip()}
    if not gold_s: return 1.0
    if not pred_s: return 0.0   # no predictions → nothing recalled
    return round(len(pred_s & gold_s) / len(gold_s), 4)


class SpanTokenMetrics:
    """
    Token-level span evaluation for bias span detection.

    Target metrics (Architecture Upgrade Plan §14):
        Span Precision : ≥ 0.75
        Span Recall    : ≥ 0.72 (raised from previous ≥ 0.72)
        Span F1        : ≥ 0.75
    """

    PRECISION_TARGET = 0.75
    RECALL_TARGET    = 0.72
    F1_TARGET        = 0.75

    @staticmethod
    def compute_token_overlap(
        pred_spans: List[Dict],
        gold_spans: List[Dict],
        article_text: str = "",
    ) -> Dict[str, float]:
        """
        Compute token-level Precision, Recall, F1.

        Args:
            pred_spans   : [{text, start, end, ...}]
            gold_spans   : [{text, start, end, ...}]
            article_text : full article (used for position-based matching)
        """
        if not gold_spans and not pred_spans:
            return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
        if not gold_spans:
            return {"precision": 0.0, "recall": 1.0, "f1": 0.0}
        if not pred_spans:
            return {"precision": 1.0, "recall": 0.0, "f1": 0.0}

        # Build token sets from span texts
        pred_tokens: Set[str] = set()
        for s in pred_spans:
            pred_tokens.update(_tokenize(s.get("text", "")))

        gold_tokens: Set[str] = set()
        for s in gold_spans:
            gold_tokens.update(_tokenize(s.get("text", "")))

        if not pred_tokens or not gold_tokens:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        overlap   = pred_tokens & gold_tokens
        precision = len(overlap) / len(pred_tokens)
        recall    = len(overlap) / len(gold_tokens)
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        return {
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
        }

    def evaluate_batch(
        self,
        results: List[Dict],
        gold_spans: Dict[str, List[Dict]],
    ) -> Dict[str, Any]:
        """Compute aggregate token-level span metrics over a batch."""
        all_p, all_r, all_f1 = [], [], []

        for r in results:
            aid  = r.get("article_id", "")
            if aid not in gold_spans:
                continue
            bias_det   = r.get("bias_detection") or r.get("bias_agent") or {}
            pred       = bias_det.get("bias_spans", [])
            art_text   = r.get("preprocessing", {}).get("cleaned_text", "")
            metrics    = self.compute_token_overlap(pred, gold_spans[aid], art_text)
            all_p.append(metrics["precision"])
            all_r.append(metrics["recall"])
            all_f1.append(metrics["f1"])

        n = len(all_f1)
        if n == 0:
            return {"error": "No matching articles"}

        agg_p  = round(sum(all_p)  / n, 4)
        agg_r  = round(sum(all_r)  / n, 4)
        agg_f1 = round(sum(all_f1) / n, 4)

        return {
            "n_evaluated": n,
            "precision":   agg_p,
            "recall":      agg_r,
            "f1":          agg_f1,
            "targets_met": {
                "precision": agg_p  >= self.PRECISION_TARGET,
                "recall":    agg_r  >= self.RECALL_TARGET,
                "f1":        agg_f1 >= self.F1_TARGET,
            },
        }

    def print_report(self, report: Dict[str, Any]) -> None:
        print("\n── Token-Level Span Metrics ───────────────────────────")
        print(f"  Articles evaluated : {report.get('n_evaluated', 0)}")
        print(f"  Precision : {report.get('precision', 0):.4f}  "
              f"{'✓' if report.get('targets_met',{}).get('precision') else '✗'} (target ≥ {self.PRECISION_TARGET})")
        print(f"  Recall    : {report.get('recall',    0):.4f}  "
              f"{'✓' if report.get('targets_met',{}).get('recall') else '✗'} (target ≥ {self.RECALL_TARGET})")
        print(f"  F1        : {report.get('f1',        0):.4f}  "
              f"{'✓' if report.get('targets_met',{}).get('f1') else '✗'} (target ≥ {self.F1_TARGET})")
