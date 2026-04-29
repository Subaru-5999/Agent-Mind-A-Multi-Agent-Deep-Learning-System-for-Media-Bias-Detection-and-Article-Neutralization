"""
Statistical Significance Tests — evaluation/significance_tests.py

Change §8: Paired bootstrap significance testing for MLNLP submission.

Tests whether multi-agent system improvements over baselines are statistically
significant using:
    1. Paired Bootstrap Test     — non-parametric, recommended for NLP (Efron & Tibshirani 1994)
    2. McNemar's Test            — for paired binary classification comparisons
    3. Approximate Randomisation — for F1 and span metrics

Usage:
    python evaluation/significance_tests.py \\
        --system  outputs/results/multisystem_results.jsonl \\
        --baseline outputs/results/roberta_results.jsonl \\
        --metric accuracy --n-bootstrap 10000

Required for ML conferences: "We report significance at p < 0.05 using
paired bootstrap resampling (n=10,000 iterations)."
"""
import json
import random
import math
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Bootstrap helpers ─────────────────────────────────────────────────────────

def _accuracy(preds: List[int], labels: List[int]) -> float:
    if not labels: return 0.0
    return sum(p == l for p, l in zip(preds, labels)) / len(labels)


def _f1(preds: List[int], labels: List[int]) -> float:
    tp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 1)
    fp = sum(1 for p, l in zip(preds, labels) if p == 1 and l == 0)
    fn = sum(1 for p, l in zip(preds, labels) if p == 0 and l == 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


METRIC_FNS = {"accuracy": _accuracy, "f1": _f1}


def paired_bootstrap_test(
    system_preds:   List[int],
    baseline_preds: List[int],
    labels:         List[int],
    metric:         str  = "accuracy",
    n_bootstrap:    int  = 10000,
    seed:           int  = 42,
) -> Dict[str, Any]:
    """
    Paired Bootstrap Significance Test.

    Tests H₀: system and baseline have the same performance.

    Algorithm (Efron & Tibshirani 1994 / Berg-Kirkpatrick et al. 2012):
      1. Compute observed delta = metric(system) - metric(baseline)
      2. For each bootstrap sample b:
           sample n pairs with replacement
           compute delta_b
      3. p-value = fraction of bootstrap samples where delta_b >= 2 × observed_delta

    Args:
        system_preds   : predictions from the proposed system
        baseline_preds : predictions from the baseline
        labels         : gold labels
        metric         : "accuracy" or "f1"
        n_bootstrap    : number of bootstrap iterations (10,000 recommended)
        seed           : random seed for reproducibility

    Returns:
        {
          "system_score", "baseline_score", "delta",
          "p_value", "significant_p05", "significant_p01",
          "n_bootstrap", "metric"
        }
    """
    if metric not in METRIC_FNS:
        raise ValueError(f"metric must be one of {list(METRIC_FNS)}")
    fn = METRIC_FNS[metric]

    sys_score  = fn(system_preds, labels)
    base_score = fn(baseline_preds, labels)
    delta_obs  = sys_score - base_score

    n = len(labels)
    rng = random.Random(seed)

    # Paired samples: each element is (system_pred, baseline_pred, label)
    pairs = list(zip(system_preds, baseline_preds, labels))

    # Two-sided paired bootstrap (Berg-Kirkpatrick et al. 2012, Eq. 2).
    #
    # FIX (2026-04-25): the previous one-sided test used
    #     count = #{delta_b >= 2 * delta_obs}
    # which is only meaningful when delta_obs > 0 (system >= baseline).
    # When the system is worse than the baseline, 2*delta_obs is negative
    # and nearly every bootstrap sample satisfies the inequality, so the
    # reported p-value was 1.0 by accident rather than by evidence.
    #
    # The two-sided formulation centres the null distribution on the observed
    # delta and asks how often a paired bootstrap would produce a delta at
    # least as extreme (in absolute value) as the observed one. This works
    # regardless of sign and recovers the classical interpretation:
    #   p = P(|delta_b - delta_obs| >= |delta_obs| | H0: no true difference)
    count_extreme = 0
    abs_delta_obs = abs(delta_obs)
    for _ in range(n_bootstrap):
        sample = [pairs[rng.randint(0, n - 1)] for _ in range(n)]
        s_p, b_p, l = zip(*sample)
        delta_b = fn(list(s_p), list(l)) - fn(list(b_p), list(l))
        # Centre on delta_obs: under H0 the recentred delta has mean 0.
        if abs(delta_b - delta_obs) >= abs_delta_obs:
            count_extreme += 1

    p_value = count_extreme / n_bootstrap

    # Make the direction of the comparison explicit so downstream readers
    # cannot misinterpret a significant result as "system better" when
    # delta_obs is negative.
    if delta_obs > 0:
        direction = "system > baseline"
    elif delta_obs < 0:
        direction = "system < baseline"
    else:
        direction = "system == baseline"

    if p_value < 0.05:
        if delta_obs > 0:
            interp = f"System significantly OUTPERFORMS baseline (p={p_value:.4f})"
        elif delta_obs < 0:
            interp = f"System significantly UNDERPERFORMS baseline (p={p_value:.4f})"
        else:
            interp = f"Exact tie (delta=0, p={p_value:.4f})"
    else:
        interp = f"No significant difference (p={p_value:.4f})"

    return {
        "metric":           metric,
        "system_score":     round(sys_score,  4),
        "baseline_score":   round(base_score, 4),
        "delta":            round(delta_obs,  4),
        "direction":        direction,
        "p_value":          round(p_value,    4),
        "significant_p05":  p_value < 0.05,
        "significant_p01":  p_value < 0.01,
        "n_bootstrap":      n_bootstrap,
        "test":             "paired_bootstrap_two_sided",
        "interpretation":   interp,
    }


def mcnemar_test(
    system_preds:   List[int],
    baseline_preds: List[int],
    labels:         List[int],
) -> Dict[str, Any]:
    """
    McNemar's Test for paired binary classification comparisons.

    Computes:
        b = cases where system correct, baseline wrong
        c = cases where system wrong, baseline correct
        chi² = (|b - c| - 1)² / (b + c)
        p ≈ chi²(1 df) using normal approximation

    More powerful than bootstrap for binary metrics when n is large.
    """
    b, c = 0, 0
    for sp, bp, l in zip(system_preds, baseline_preds, labels):
        s_correct = int(sp == l)
        b_correct = int(bp == l)
        if s_correct == 1 and b_correct == 0: b += 1
        if s_correct == 0 and b_correct == 1: c += 1

    if b + c == 0:
        return {"chi2": 0.0, "p_value": 1.0, "b": 0, "c": 0,
                "significant_p05": False, "test": "mcnemar"}

    chi2  = (abs(b - c) - 1.0) ** 2 / (b + c)
    # Normal approximation to chi²(1) — p = 2 × P(Z > sqrt(chi2))
    # Using complementary error function approximation
    z     = math.sqrt(chi2)
    t     = 1.0 / (1.0 + 0.2316419 * z)
    poly  = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
    p_one = (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * z * z) * poly
    p_two = 2.0 * p_one

    return {
        "test":            "mcnemar",
        "b":               b,
        "c":               c,
        "chi2":            round(chi2, 4),
        "p_value":         round(min(p_two, 1.0), 4),
        "significant_p05": p_two < 0.05,
        "significant_p01": p_two < 0.01,
    }


# ── Paired record loading (align by article_id) ──────────────────────────────
#
# The previous ``load_preds_labels`` returned two parallel lists in file
# order, which silently produces WRONG comparisons if two JSONLs contain
# the same article_ids but in different orders. The v5.3 runs failed
# with ``"length mismatch"`` precisely because this alignment was fragile.
# The loader below keys on ``article_id`` so alignment is explicit and
# any missing ID on either side is logged (not silently dropped).


def load_records(path: "str | Path") -> "Dict[str, Dict[str, Any]]":
    """Load a predictions JSONL into ``{article_id: {...}}`` form.

    Each value dict contains at least ``pred``, ``label``, ``confidence``,
    and ``bias_type``. Compatible with both MAPBD pipeline outputs
    (``consensus.final_verdict``) and baseline outputs written by
    ``evaluation/run_baselines.py`` (same schema).
    """
    path = Path(path)
    out: Dict[str, Dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            aid = r.get("article_id")
            if aid is None:
                continue
            cons = r.get("consensus", {}) or {}
            verdict = cons.get("final_verdict") or r.get("final_verdict") or ""
            pred = 1 if str(verdict).lower() == "biased" else 0
            confidence = (
                cons.get("confidence")
                if cons.get("confidence") is not None
                else r.get("confidence", 0.5)
            )
            label = r.get("ground_truth_label")
            if label is None:
                continue   # unlabelled records cannot contribute to significance
            out[str(aid)] = {
                "pred":       int(pred),
                "label":      1 if int(label) else 0,
                "confidence": float(confidence),
                "bias_type":  r.get("bias_type", "unknown"),
            }
    return out


def align_by_article_id(
    system: "Dict[str, Dict[str, Any]]",
    baseline: "Dict[str, Dict[str, Any]]",
) -> "Dict[str, Any]":
    """Return paired prediction / label / confidence lists aligned on the
    intersection of article_ids.

    Returns:
        {
            n_paired, n_system_only, n_baseline_only,
            ids, system_preds, baseline_preds, labels,
            system_conf, baseline_conf,
        }
    The label column comes from the **system** file (baselines should
    agree; a disagreement indicates upstream data corruption and is
    logged as a warning count).
    """
    sys_ids  = set(system)
    base_ids = set(baseline)
    paired   = sorted(sys_ids & base_ids)
    sys_only  = sorted(sys_ids - base_ids)
    base_only = sorted(base_ids - sys_ids)

    system_preds:   "List[int]"   = []
    baseline_preds: "List[int]"   = []
    labels:         "List[int]"   = []
    system_conf:    "List[float]" = []
    baseline_conf:  "List[float]" = []
    label_disagreements = 0
    for aid in paired:
        s, b = system[aid], baseline[aid]
        if s["label"] != b["label"]:
            label_disagreements += 1
        system_preds.append(s["pred"])
        baseline_preds.append(b["pred"])
        labels.append(s["label"])
        system_conf.append(s["confidence"])
        baseline_conf.append(b["confidence"])
    return {
        "n_paired":        len(paired),
        "n_system_only":   len(sys_only),
        "n_baseline_only": len(base_only),
        "label_disagreements": label_disagreements,
        "ids":             paired,
        "system_preds":    system_preds,
        "baseline_preds":  baseline_preds,
        "labels":          labels,
        "system_conf":     system_conf,
        "baseline_conf":   baseline_conf,
    }


# ── Full comparison suite ────────────────────────────────────────────────────
# Change §12: Paired t-test

def paired_ttest(
    system_scores:   "List[float]",
    baseline_scores: "List[float]",
    alpha:           float = 0.05,
) -> "Dict[str, Any]":
    """
    Change §12: Paired t-test for significance testing.

    Tests H₀: no difference in per-article scores between system and baseline.
    Uses scipy.stats.ttest_rel when available; falls back to a manual
    Welch t-test approximation otherwise.

    Args:
        system_scores   : per-article confidence/F1 scores from the proposed system
        baseline_scores : per-article scores from the baseline
        alpha           : significance threshold (default 0.05)

    Returns:
        {t_statistic, p_value, significant, df, method}
    """
    import math

    if len(system_scores) != len(baseline_scores) or len(system_scores) < 2:
        return {"error": "Need equal-length lists with ≥ 2 samples"}

    try:
        from scipy.stats import ttest_rel
        t, p = ttest_rel(system_scores, baseline_scores)
        method = "scipy.stats.ttest_rel"
        df     = len(system_scores) - 1
    except ImportError:
        # Manual paired t-test
        diffs  = [a - b for a, b in zip(system_scores, baseline_scores)]
        n      = len(diffs)
        mean_d = sum(diffs) / n
        var_d  = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se     = math.sqrt(var_d / n)
        t      = mean_d / se if se > 0 else 0.0
        df     = n - 1
        # Two-tailed p-value approximation via t-distribution (normal approx for df > 30)
        z    = abs(t)
        poly = 1 / (1 + 0.2316419 * z)
        p_hi = (1 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * z * z) *                poly * (0.319381530 + poly * (-0.356563782 + poly * (1.781477937 +
               poly * (-1.821255978 + poly * 1.330274429))))
        p    = 2 * p_hi
        method = "manual_approximation"

    # Handle NaN p_value (occurs when all diffs are identical — e.g., t=0)
    import math as _math
    p_safe = 1.0 if (_math.isnan(float(p)) or _math.isinf(float(p))) else float(p)
    t_safe = 0.0 if _math.isnan(float(t)) else float(t)
    return {
        "t_statistic": round(t_safe, 4),
        "p_value":     round(p_safe, 4),
        "df":          int(df),
        "significant": p_safe < alpha,
        "alpha":       alpha,
        "method":      method,
        "interpretation": (
            f"Paired t-test: t({df})={t_safe:.3f}, p={p_safe:.4f} — "
            f"{'significant' if p_safe < alpha else 'not significant'} at α={alpha}"
        ),
    }


class SignificanceTester:
    """
    Run all significance tests for multi-agent vs baseline comparisons.

    Covers (per MLNLP requirements):
        - Multi-Agent vs RoBERTa
        - Multi-Agent vs Single-Prompt LLM
        - Multi-Agent vs DeBERTa
        - Multi-Agent vs BERT-Large

    Usage:
        tester = SignificanceTester()
        report = tester.run_all(system_preds, comparisons, labels)
        tester.print_report(report)
    """

    def run_pair(
        self,
        system_records:   "Dict[str, Dict[str, Any]]",
        baseline_records: "Dict[str, Dict[str, Any]]",
        baseline_name:    str,
        n_bootstrap:      int = 10000,
    ) -> "Dict[str, Any]":
        """Run the full paired-test suite on one (system, baseline) pair.

        Inputs are ``{article_id: record}`` dicts; alignment happens here.
        Returns a result dict with alignment diagnostics + test outputs.
        """
        aligned = align_by_article_id(system_records, baseline_records)
        if aligned["n_paired"] == 0:
            return {"error": "no overlapping article_ids", "alignment": aligned}

        sp, bp, lab = aligned["system_preds"], aligned["baseline_preds"], aligned["labels"]
        result: Dict[str, Any] = {
            "baseline":   baseline_name,
            "alignment": {
                "n_paired":            aligned["n_paired"],
                "n_system_only":       aligned["n_system_only"],
                "n_baseline_only":     aligned["n_baseline_only"],
                "label_disagreements": aligned["label_disagreements"],
            },
            "system_scores": {
                "accuracy": round(_accuracy(sp, lab), 4),
                "f1":       round(_f1(sp, lab), 4),
            },
            "baseline_scores": {
                "accuracy": round(_accuracy(bp, lab), 4),
                "f1":       round(_f1(bp, lab), 4),
            },
            "bootstrap_accuracy": paired_bootstrap_test(
                sp, bp, lab, metric="accuracy", n_bootstrap=n_bootstrap,
            ),
            "bootstrap_f1": paired_bootstrap_test(
                sp, bp, lab, metric="f1", n_bootstrap=n_bootstrap,
            ),
            "mcnemar": mcnemar_test(sp, bp, lab),
            "ttest_confidence": paired_ttest(
                aligned["system_conf"], aligned["baseline_conf"],
            ),
        }
        result["significant"] = (
            result["bootstrap_accuracy"]["significant_p05"]
            and result["bootstrap_f1"]["significant_p05"]
        )
        return result

    def run_all(
        self,
        system_preds:  List[int],
        comparisons:   Dict[str, List[int]],   # {"RoBERTa": [...], ...}
        labels:        List[int],
        n_bootstrap:   int = 10000,
    ) -> Dict[str, Any]:
        """Legacy entry point: assumes caller has already aligned inputs.

        Prefer :meth:`run_pair` for new code — it aligns records by
        ``article_id`` so mismatched input orderings can never silently
        compare the wrong pairs.
        """
        results = {}
        for baseline_name, baseline_preds in comparisons.items():
            if len(baseline_preds) != len(labels):
                results[baseline_name] = {"error": "length mismatch"}
                continue
            bootstrap_acc = paired_bootstrap_test(
                system_preds, baseline_preds, labels,
                metric="accuracy", n_bootstrap=n_bootstrap,
            )
            bootstrap_f1 = paired_bootstrap_test(
                system_preds, baseline_preds, labels,
                metric="f1", n_bootstrap=n_bootstrap,
            )
            mcnemar = mcnemar_test(system_preds, baseline_preds, labels)
            results[baseline_name] = {
                "bootstrap_accuracy": bootstrap_acc,
                "bootstrap_f1":       bootstrap_f1,
                "mcnemar":            mcnemar,
                "significant":        bootstrap_acc["significant_p05"] and bootstrap_f1["significant_p05"],
            }
        return {
            "comparisons":  results,
            "n_bootstrap":  n_bootstrap,
            "n_samples":    len(labels),
            "system_scores": {
                "accuracy": _accuracy(system_preds, labels),
                "f1":       _f1(system_preds, labels),
            },
        }

    @staticmethod
    def print_report(report: Dict[str, Any]) -> None:
        print("\n" + "=" * 70)
        print("STATISTICAL SIGNIFICANCE REPORT")
        print(f"  n_samples  = {report.get('n_samples', '?')}")
        print(f"  n_bootstrap = {report.get('n_bootstrap', '?')}")
        ss = report.get("system_scores", {})
        print(f"  System  →  accuracy={ss.get('accuracy',0):.4f}  F1={ss.get('f1',0):.4f}")
        print("=" * 70)
        for name, r in report.get("comparisons", {}).items():
            if "error" in r:
                print(f"  {name}: ERROR — {r['error']}")
                continue
            ba = r["bootstrap_accuracy"]
            bf = r["bootstrap_f1"]
            mc = r["mcnemar"]
            sig = "✓ SIGNIFICANT" if r["significant"] else "✗ not significant"
            print(f"\n  vs {name}:")
            print(f"    Bootstrap Accuracy: Δ={ba['delta']:+.4f}  p={ba['p_value']:.4f}  {sig}")
            print(f"    Bootstrap F1:       Δ={bf['delta']:+.4f}  p={bf['p_value']:.4f}")
            print(f"    McNemar:            χ²={mc['chi2']:.3f}  p={mc['p_value']:.4f}")
        print("=" * 70 + "\n")

    @staticmethod
    def save_report(report: Dict[str, Any], output_path: str) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[SignificanceTester] Report saved to {output_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Paired significance tests with article_id alignment. "
            "Supports two modes: --benchmark-root for auto-discovery over "
            "outputs/benchmark/<v>/predictions/, or --system + --baselines "
            "for explicit paths."
        )
    )
    parser.add_argument("--system",     required=False,
                        help="System predictions JSONL (legacy / explicit mode).")
    parser.add_argument("--baselines",  nargs="*", default=None,
                        help="Baseline JSONLs as name=path pairs (legacy mode).")
    parser.add_argument("--benchmark-root", type=Path, default=None,
                        help=("Root of a benchmark directory, e.g. "
                              "outputs/benchmark/v1. Auto-discovers all "
                              "predictions/*.jsonl and runs pair-wise tests "
                              "against --system-name."))
    parser.add_argument("--system-name", default="mapbd_v5",
                        help="Stem of the system predictions file inside "
                             "<benchmark-root>/predictions/ (default: mapbd_v5).")
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--output", default=None,
                        help="Output JSON path. In benchmark mode this is"
                             " ignored — per-pair outputs go to "
                             "<benchmark-root>/significance/.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ── Mode: benchmark auto-discovery ─────────────────────────────────
    if args.benchmark_root is not None:
        bench_root = args.benchmark_root.resolve()
        pred_dir   = bench_root / "predictions"
        sig_dir    = bench_root / "significance"
        if not pred_dir.exists():
            raise SystemExit(f"ERROR: {pred_dir} not found.")
        sig_dir.mkdir(parents=True, exist_ok=True)

        system_path = pred_dir / f"{args.system_name}.jsonl"
        if not system_path.exists():
            raise SystemExit(
                f"ERROR: system predictions not found: {system_path}. "
                "Run `run_v5_cold.py --split-file ...` first."
            )

        print(f"\n{'='*70}")
        print(f"SIGNIFICANCE — benchmark mode")
        print(f"  root    : {bench_root}")
        print(f"  system  : {system_path.name}")
        print(f"  n_boot  : {args.n_bootstrap}")
        print(f"{'='*70}\n")

        sys_records = load_records(system_path)
        print(f"  {len(sys_records):>5} system records loaded")
        if not sys_records:
            raise SystemExit("ERROR: system JSONL had no labelled records.")

        baseline_files = sorted(
            p for p in pred_dir.glob("*.jsonl")
            if p.stem != args.system_name
        )
        if not baseline_files:
            raise SystemExit(
                f"ERROR: no baseline JSONLs found in {pred_dir}. "
                "Run `evaluation/run_baselines.py --split-file ...` first."
            )

        tester  = SignificanceTester()
        summary = {
            "benchmark_root": str(bench_root),
            "system":         args.system_name,
            "system_path":    str(system_path),
            "n_system":       len(sys_records),
            "n_bootstrap":    args.n_bootstrap,
            "comparisons":    {},
        }
        print(f"  {len(baseline_files):>5} baseline files discovered\n")

        for bl_path in baseline_files:
            name = bl_path.stem
            print(f"  {name}...")
            bl_records = load_records(bl_path)
            result     = tester.run_pair(
                sys_records, bl_records,
                baseline_name=name,
                n_bootstrap=args.n_bootstrap,
            )
            out_path = sig_dir / f"{args.system_name}_vs_{name}.json"
            out_path.write_text(
                json.dumps(result, indent=2, default=str),
                encoding="utf-8",
            )
            if "error" in result:
                print(f"    ERROR: {result['error']}")
                summary["comparisons"][name] = {"error": result["error"]}
                continue

            sc = result["system_scores"]
            bc = result["baseline_scores"]
            ba = result["bootstrap_accuracy"]
            bf = result["bootstrap_f1"]
            mc = result["mcnemar"]
            align = result["alignment"]
            marker = "SIG" if result["significant"] else "ns"
            print(
                f"    n={align['n_paired']:>4}  "
                f"sys(acc={sc['accuracy']:.3f} f1={sc['f1']:.3f})  "
                f"base(acc={bc['accuracy']:.3f} f1={bc['f1']:.3f})  "
                f"\u0394F1={bf['delta']:+.3f}  "
                f"p_boot={bf['p_value']:.4f}  "
                f"p_mcn={mc['p_value']:.4f}  [{marker}]"
            )
            if align["n_system_only"] or align["n_baseline_only"]:
                print(
                    f"    (dropped sys_only={align['n_system_only']} "
                    f"base_only={align['n_baseline_only']})"
                )
            summary["comparisons"][name] = {
                "n_paired":         align["n_paired"],
                "system_f1":        sc["f1"],
                "baseline_f1":      bc["f1"],
                "delta_f1":         bf["delta"],
                "p_boot_f1":        bf["p_value"],
                "p_boot_accuracy":  ba["p_value"],
                "p_mcnemar":        mc["p_value"],
                "significant_p05":  result["significant"],
                "output_path":      str(out_path),
            }

        summary_path = sig_dir / "significance_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"\n  Summary saved -> {summary_path}")
        print(f"{'='*70}\n")
        sys.exit(0)

    # ── Mode: legacy explicit paths ────────────────────────────────────────
    if args.system is None or not args.baselines:
        parser.error(
            "either --benchmark-root or both --system and --baselines are required."
        )
    sys_records = load_records(args.system)
    if not sys_records:
        raise SystemExit(f"ERROR: no labelled records in {args.system}")

    tester  = SignificanceTester()
    report  = {
        "n_bootstrap":   args.n_bootstrap,
        "system_path":   args.system,
        "system_scores": {},
        "comparisons":   {},
    }

    # Pre-compute system scores using any baseline's labels (they
    # should all be identical since labels come from the same gold set).
    first_labels = None
    for spec in args.baselines:
        name, path = spec.split("=", 1)
        bl_records = load_records(path)
        result     = tester.run_pair(
            sys_records, bl_records,
            baseline_name=name,
            n_bootstrap=args.n_bootstrap,
        )
        report["comparisons"][name] = result
        if first_labels is None and "alignment" in result and result["alignment"]["n_paired"]:
            report["system_scores"] = result.get("system_scores", {})
            first_labels = True

    out_path = Path(args.output or "outputs/metrics/significance_tests.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Saved {out_path}")
