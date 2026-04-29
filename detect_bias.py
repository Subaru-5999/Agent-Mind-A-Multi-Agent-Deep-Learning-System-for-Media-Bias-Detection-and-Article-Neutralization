#!/usr/bin/env python3
"""
User-Friendly Bias Detection Interface
Allows users to input their own articles for bias analysis
"""
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from pipeline.pipeline import BiasDetectionPipeline
import config


def print_banner():
    print("\n" + "=" * 80)
    print("🔍 MULTI-AGENT BIAS DETECTION SYSTEM  v5.0")
    print("=" * 80)
    print("Analyze news articles for bias using 10 specialized AI agents")
    print("Optimized for RTX 4050 + 16GB RAM")
    print("=" * 80 + "\n")


def get_article_from_user():
    print("Please paste your article text (press Enter twice when done):")
    print("-" * 80)
    lines      = []
    empty_count = 0
    while empty_count < 2:
        try:
            line = input()
            if line.strip() == "":
                empty_count += 1
            else:
                empty_count = 0
                lines.append(line)
        except EOFError:
            break
    return "\n".join(lines).strip()


def bar(score: float, width: int = 20) -> str:
    """Return a simple text progress bar for a 0–1 score."""
    filled = round(score * width)
    return "█" * filled + "░" * (width - filled)


def _fmt(text: str, max_len: int = 120) -> str:
    """Clip text to max_len chars and append '...' if clipped."""
    text = str(text)
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def print_result_summary(results: dict):
    print("\n" + "=" * 80)
    print("📊 ANALYSIS RESULTS")
    print("=" * 80)

    # ── Agent 1: Preprocessing ───────────────────────────────────────────────
    if "preprocessing" in results:
        pre = results["preprocessing"]
        print(f"\n📋 [Agent 1] Preprocessing")
        print(f"   Word Count : {pre.get('word_count', 'N/A')}")
        print(f"   Truncated  : {pre.get('is_truncated', False)}")
        print(f"   Time       : {pre.get('time', 0):.2f}s")

    # ── Agent 2: Bias Detection ──────────────────────────────────────────────
    if "bias_detection" in results:
        bias  = results["bias_detection"]
        techs = bias.get("detected_techniques", [])
        cats  = bias.get("mbib_categories", [])
        # Guard: bias_score is None when BiasAgent fails all JSON parse runs
        bias_score = bias.get("bias_score") or 0.0
        print(f"\n🔍 [Agent 2] Bias Detection")
        if bias.get("bias_score") is None:
            print(f"   ⚠️  WARNING: All BiasAgent runs failed JSON parse — score defaulted to 0.0")
        print(f"   Is Biased  : {bias.get('is_biased')}")
        print(f"   Bias Score : {bias_score:.2f}  {bar(bias_score)}")
        print(f"   Confidence : {bias.get('confidence', 0):.1%}")
        if techs:
            print(f"   Techniques : {', '.join(techs)}")
        if cats:
            print(f"   MBIB Labels: {', '.join(cats)}")
        print(f"   Time       : {bias.get('time', 0):.2f}s")

    # ── Agent 3: Evidence Extraction ─────────────────────────────────────────
    if "evidence_extraction" in results:
        ev      = results["evidence_extraction"]
        phrases = ev.get("biased_phrases", [])
        loaded  = ev.get("loaded_terms", [])
        claims  = ev.get("unsupported_claims", [])
        print(f"\n🧾 [Agent 3] Evidence Extraction")
        if ev.get("parse_failed"):
            print(f"   ⚠️  WARNING: LLM response could not be parsed — counts are 0 (not real)")
        if ev.get("fallback_used"):
            print(f"   ⚠️  NOTE: Data recovered via fallback parser (approximate)")
        print(f"   Biased Phrases     : {len(phrases)}")
        print(f"   Loaded Terms       : {len(loaded)}")
        print(f"   Unsupported Claims : {len(claims)}")
        if phrases:
            top = phrases[0]
            conf_str = f"  (conf: {top.get('confidence', '?'):.2f})" if 'confidence' in top else ""
            # Fallback chain: quote → span → text (models use different key names)
            raw_q  = top.get('quote', '') or top.get('span', '') or top.get('text', '')
            # Trim cleanly at word boundary, max 80 chars
            if len(raw_q) > 80:
                trimmed = raw_q[:80].rsplit(' ', 1)[0].rstrip('.,;') + '…'
            else:
                trimmed = raw_q
            print(f"   Top phrase : \"{trimmed}\"{conf_str}")
        if loaded:
            print(f"   Top term   : '{loaded[0].get('term', '')}'"
                  f" → '{loaded[0].get('neutral_alternative', '')}'")
        print(f"   Time       : {ev.get('time', 0):.2f}s")

    # ── Agent 4: Framing Analysis ─────────────────────────────────────────────
    if "framing_analysis" in results:
        fr   = results["framing_analysis"]
        tone = fr.get("emotional_tone", {})
        lang = fr.get("language_analysis", {})
        persp = fr.get("perspective_bias", {})
        print(f"\n🖼️  [Agent 4] Framing Analysis")
        if fr.get("parse_failed"):
            print(f"   ⚠️  WARNING: LLM response could not be parsed — framing data unavailable")
        print(f"   Emotional Tone  : {tone.get('primary', 'N/A')} "
              f"(intensity: {tone.get('intensity', 'N/A')})")
        print(f"   Favored View    : {persp.get('favored', 'N/A')}")
        print(f"   Us/Them Language: {lang.get('us_them', False)}")
        print(f"   Summary         : {_fmt(fr.get('framing_summary', 'N/A'))}")
        print(f"   Time            : {fr.get('time', 0):.2f}s")

    # ── Agent 5: Scoring — visual scorecard ──────────────────────────────────
    if "scoring" in results:
        sc     = results["scoring"]
        scores = sc.get("scores", {})
        has_headline = bool(
            results.get("preprocessing", {}).get("metadata", {}).get("headline")
        )
        print(f"\n📐 [Agent 5] Bias Scorecard")
        print(f"   {'Dimension':<30}  {'Score':>6}  {'Bar'}")
        print(f"   {'-'*60}")
        dims = [
            ("political_bias",        "Political Bias",        True),
            ("emotional_manipulation", "Emotional Manipulation",True),
            ("factual_support",        "Factual Support",       False),
            ("source_balance",         "Source Balance",        False),
        ]
        for key, label, higher_is_worse in dims:
            val   = scores.get(key, 0.0)
            if higher_is_worse:
                # e.g. political_bias, emotional_manipulation: high = bad
                if val > 0.6:
                    arrow = "⬆ bad"
                elif val < 0.4:
                    arrow = "✅ ok"
                else:
                    arrow = "⚠️  mid"
            else:
                # e.g. factual_support, source_balance: high = good, low = bad
                if val < 0.4:
                    arrow = "⬇ bad"
                elif val > 0.6:
                    arrow = "✅ ok"
                else:
                    arrow = "⚠️  mid"
            print(f"   {label:<30}  {val:>5.2f}  {bar(val)} {arrow}")

        print(f"\n   Overall Bias Score : {sc.get('overall_bias_score', 0):.2f}  "
              f"{bar(sc.get('overall_bias_score', 0))}")
        print(f"   Time               : {sc.get('time', 0):.2f}s")

    # ── Agent 6: Consensus ────────────────────────────────────────────────────
    if "consensus" in results:
        con     = results["consensus"]
        verdict = con.get("final_verdict", "unknown").lower()
        emoji   = "⚠️  BIASED" if verdict == "biased" else "✅ NEUTRAL"
        rule    = " (rule-based)" if con.get("rule_based") else ""
        # FIX (§2.2): agent_agreement is stored as a 0-1 fraction — display as %
        agreement_pct = con.get("agent_agreement", 0)
        print(f"\n⚖️  [Agent 6] Consensus{rule}")
        print(f"   Final Verdict   : {emoji}")
        print(f"   Confidence      : {con.get('confidence', 0):.1%}")
        print(f"   Agent Agreement : {agreement_pct:.0%}")
        print(f"   Reasoning       : {_fmt(con.get('reasoning', 'N/A'))}")
        print(f"   Time            : {con.get('time', 0):.2f}s")

    # ── Agent 7: Neutral Rewrite ──────────────────────────────────────────────
    if "neutral_rewrite" in results:
        rw      = results["neutral_rewrite"]
        changes = rw.get("changes_made", [])
        print(f"\n✏️  [Agent 7] Neutral Rewrite")
        if not rw.get("rewrite_needed") and rw.get("skip_reason"):
            print(f"   Status  : SKIPPED — {rw.get('skip_reason')}")
        elif rw.get("rewrite_failed"):
            if rw.get("rewrite_worse"):
                orig_s = results.get("rewrite_bias_check", {}).get("original_span_count", "?")
                rw_s   = results.get("rewrite_bias_check", {}).get("rewritten_span_count", "?")
                print(f"   Status  : ❌ DISCARDED — rewrite introduced new bias ({rw_s} spans vs {orig_s} original)")
            else:
                print(f"   Status  : ❌ FAILED — model returned original text on all attempts")
            print(f"   Attempts: {rw.get('attempt', '?')}")
        else:
            print(f"   Rewrite Needed : {rw.get('rewrite_needed', False)}")
            # Show total attempts run and which produced the best result
            total_attempts = len(rw.get('quality_scores', []))
            best_attempt   = rw.get('attempt', 1)
            if total_attempts > 1:
                print(f"   Attempts       : {total_attempts} total, best was attempt {best_attempt}")
            # parse_ok=False means the fallback plain-text extractor was used
            fallback_used = rw.get("parse_ok") is False
            if fallback_used:
                print(f"   Changes Made   : unknown (plain-text fallback used — JSON parse failed)")
            else:
                print(f"   Changes Made   : {len(changes)}")
            if changes:
                c = changes[0]
                print(f"   Example        : \"{c.get('original', '')}\" → \"{c.get('replacement', '')}\"")
        print(f"   Time    : {rw.get('time', 0):.2f}s")

    # ── Agent 8: Quality Verification ────────────────────────────────────────
    if "quality_verification" in results:
        qv = results["quality_verification"]
        print(f"\n✅ [Agent 8] Quality Verification")

        # FIX (§2.3 — Quality Verification Bug):
        # Previously, quality verification ran even when no rewrite occurred,
        # producing 0% scores (because the agent received an empty/None rewritten_text).
        # Now the pipeline sets skipped=True when no rewrite ran, and this block
        # correctly shows "SKIPPED" instead of meaningless 0% values.
        if qv.get("skipped"):
            print(f"   Status  : SKIPPED — {qv.get('skip_reason', 'no rewrite performed')}")
        elif qv.get("parse_failed"):
            print(f"   ⚠️  WARNING: LLM response could not be parsed — scores are defaults")
            print(f"   Meaning Preserved : N/A")
            print(f"   Neutrality Score  : N/A")
            print(f"   Coherence Score   : N/A")
            print(f"   Overall Quality   : N/A")
            print(f"   Approved          : N/A")
        else:
            print(f"   Meaning Preserved : {qv.get('meaning_preservation_score', 0):.1%}  "
                  f"{bar(qv.get('meaning_preservation_score', 0))}")
            print(f"   Neutrality Score  : {qv.get('neutrality_score', 0):.1%}  "
                  f"{bar(qv.get('neutrality_score', 0))}")
            print(f"   Coherence Score   : {qv.get('coherence_score', 0):.1%}  "
                  f"{bar(qv.get('coherence_score', 0))}")
            print(f"   Overall Quality   : {qv.get('overall_quality', 0):.1%}  "
                  f"{bar(qv.get('overall_quality', 0))}")
            print(f"   Approved          : {qv.get('approved', False)}")
            issues = qv.get("remaining_issues", [])
            if issues:
                print(f"   Remaining Issues  : {', '.join(str(i) for i in issues[:2])}")
        print(f"   Time    : {qv.get('time', 0):.2f}s")

    # ── Bias Reduction Check ─────────────────────────────────────────────────
    if "rewrite_bias_check" in results:
        rc = results["rewrite_bias_check"]
        orig  = rc.get("original_bias_score") or 0.0
        rw    = rc.get("rewritten_bias_score") or 0.0
        print(f"\n🔁 Bias Reduction Check")
        print(f"   Original Bias Score  : {orig:.2f}  {bar(orig)}")
        print(f"   Rewritten Bias Score : {rw:.2f}  {bar(rw)}")

        orig_spans = rc.get("original_span_count")
        rw_spans   = rc.get("rewritten_span_count")
        if orig_spans is not None and rw_spans is not None:
            span_arrow = "⬇ good" if rw_spans < orig_spans else ("⬆ worse" if rw_spans > orig_spans else "= same")
            print(f"   Bias Spans           : {orig_spans} → {rw_spans}  {span_arrow}")

        reduction = rc.get("bias_reduction") or 0.0
        if rc.get("rewrite_worse"):
            arrow = "❌ rewrite introduced bias"
        elif reduction >= 0.3:
            arrow = "✅ good"
        elif reduction > 0:
            arrow = "⚠️  partial"
        else:
            arrow = "❌ none"
        print(f"   Bias Reduction       : {reduction:.2f}  {arrow}")

    # ── Summary ───────────────────────────────────────────────────────────────
    time_taken = results.get("total_processing_time") or 0
    print(f"\n⏱️  Total Processing Time : {time_taken:.2f} seconds")
    print("\n" + "=" * 80 + "\n")


def save_results(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath  = output_dir / f"bias_analysis_{timestamp}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"💾 Full results saved to: {filepath}")
    return filepath


def main():
    parser = argparse.ArgumentParser(description="Detect bias in news articles")
    parser.add_argument("--text",        type=str,  help="Article text (or use --file)")
    parser.add_argument("--file",        type=Path, help="Path to article text file")
    parser.add_argument("--output",      type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--no-rewrite",  action="store_true", help="Skip rewriting (faster)")
    parser.add_argument("--no-cache",    action="store_true", help="Disable LLM response cache")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    print_banner()

    if args.no_cache:
        config.PERFORMANCE_CONFIG["enable_caching"] = False

    if args.interactive or (not args.text and not args.file):
        article_text = get_article_from_user()
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            article_text = f.read().strip()
        print(f"📄 Loaded article from: {args.file}")
    else:
        article_text = args.text

    if not article_text:
        print("❌ No article text provided!")
        return 1

    print(f"\n📝 Article length : {len(article_text.split())} words")
    print("\n🚀 Starting analysis with 10 AI agents...")
    print("   This may take 1-4 minutes depending on article length\n")

    try:
        pipeline = BiasDetectionPipeline(save_outputs=False)
    except Exception as e:
        print(f"\n❌ Error initializing pipeline: {e}")
        print("\nMake sure Ollama is running:  ollama serve")
        print("And models are pulled:")
        print("  ollama pull llama3.2:3b")
        print("  ollama pull llama3.1:8b")
        return 1

    try:
        article_data = {
            "text":       article_text,
            "article_id": f"user_article_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "metadata":   {"source": "user_input"},
        }

        results = pipeline.process_article(article_data, skip_rewrite=args.no_rewrite)

        print_result_summary(results)
        save_results(results, args.output)

        if results.get("consensus", {}).get("final_verdict", "").lower() == "biased":
            if args.no_rewrite:
                print("💡 Tip: Remove --no-rewrite to get a neutral version")
            elif results.get("neutral_rewrite", {}).get("rewrite_failed"):
                print("\n⚠️  Neutral rewrite failed — model returned original text on all attempts.")
                print("   Try running again; llama3.2:3b occasionally refuses to rewrite low-bias articles.")
            elif results.get("neutral_rewrite", {}).get("rewritten_text"):
                rw_text = results["neutral_rewrite"]["rewritten_text"]
                # Guard: don't print if the model echoed the prompt template
                # placeholder (e.g. "Complete neutral article here...") or if
                # the text is suspiciously short compared to the original.
                _echo_markers = (
                    "complete neutral article here",
                    "the complete neutral article goes here",
                    "your rewritten article here",
                    "use \\n between paragraphs",
                )
                # Strip echo prefix if present rather than blocking the whole rewrite.
                # The model sometimes prepends the template placeholder before the
                # real article text — strip the prefix and show what follows.
                rw_lower = rw_text.lower()
                for marker in _echo_markers:
                    if rw_lower.startswith(marker):
                        rest = rw_text.find('\n\n', len(marker))
                        if rest != -1:
                            rw_text = rw_text[rest:].strip()
                        else:
                            rw_text = rw_text[len(marker):].strip(' .,\n')
                        rw_lower = rw_text.lower()
                        break

                is_echo = any(m in rw_lower[:100] for m in _echo_markers)
                is_too_short = len(rw_text.split()) < len(article_text.split()) * 0.20
                if is_echo or is_too_short or not rw_text.strip():
                    print("\n⚠️  Neutral version unavailable — model returned a template "
                          "placeholder instead of a rewrite. Re-run to retry.")
                else:
                    print("\n📖 Full Neutral Version:")
                    print("-" * 80)
                    print(rw_text)
                    print("-" * 80)

        return 0

    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())