"""
evaluation/metrics/bias_reduction_metric.py

Thin re-export shim.  The canonical implementation lives in:
    evaluation/bias_reduction_metric.py      — BiasReductionEvaluator + BRS helpers
    (BiasReductionScore is defined there directly)

All logic belongs in the canonical module.  This file exists only for
backward-compatible imports.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from evaluation.bias_reduction_metric import (   # noqa: F401  (re-export)
    BiasReductionEvaluator,
    compute_span_f1,
    compute_token_span_f1,
    compute_bleu,
)

# BiasReductionScore may be defined in this module in older installs.
# Try canonical location first; fall back to local definition.
try:
    from evaluation.bias_reduction_metric import BiasReductionScore  # noqa: F401
except ImportError:
    pass


def compute_bias_reduction(original_bias: float, rewritten_bias: float) -> float:
    """BRS = clamp(B(original) - B(rewrite), 0, 1). Thin wrapper."""
    return round(max(0.0, min(1.0, float(original_bias) - float(rewritten_bias))), 4)

BiasReductionMetric = BiasReductionEvaluator  # backward-compat alias
