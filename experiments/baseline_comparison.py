"""
Baseline Comparison — experiments/baseline_comparison.py

Compares the multi-agent pipeline against five transformer and LLM baselines.

Baselines:
    1. Single-Prompt LLM      ~73%
    2. DistilRoBERTa-base     ~76%
    3. RoBERTa-base           ~78%
    4. DeBERTa-v3-base        ~82%
    5. BERT-large-uncased     ~83%
    6. Multi-Agent v4.0       85–88% (target)

Usage:
    python experiments/baseline_comparison.py --mock
    python experiments/baseline_comparison.py --results outputs/results/mbib_test.jsonl
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from baselines.baseline_comparison import BaselineComparison


def run(results_path: str = None, mock: bool = True) -> dict:
    print("\n" + "=" * 65)
    print("BASELINE COMPARISON — Experiment 1")
    print("=" * 65)

    results = []
    gold_labels = {}
    if results_path:
        with open(results_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    results.append(r)
                    gt = r.get("ground_truth_label")
                    if gt is not None:
                        gold_labels[r["article_id"]] = 1 if gt else 0
                except: pass

    texts  = [r.get("preprocessing", {}).get("cleaned_text", "") for r in results[:60]]
    labels = [gold_labels.get(r.get("article_id",""), 0) for r in results[:60]]

    cmp    = BaselineComparison(use_mock=mock or not results)
    report = cmp.run_all(
        train_texts=texts[:48], train_labels=labels[:48],
        test_texts=texts[48:],  test_labels=labels[48:],
        multi_agent_results=results, gold_labels=gold_labels or None,
    )
    cmp.print_report(report)

    out = config.METRICS_DIR / "baseline_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  ✓ Saved to {out}")
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=None)
    p.add_argument("--mock",    action="store_true", default=True)
    args = p.parse_args()
    run(results_path=args.results, mock=args.mock)
