"""Quality Verification Agent"""
import re
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional

sys.path.append(str(Path(__file__).parent.parent))
from agents.base_agent import BaseAgent
from utils.common import extract_json_from_text


def _safe_float(v, default: float = 0.5) -> float:
    if isinstance(v, list):
        v = v[0] if v else default
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default


def _regex_extract_scores(response: str) -> Optional[Dict]:
    """
    Regex-based fallback when JSON extraction fails.
    Scans for individual score keys so we never return all-0.5 defaults
    just because the model omitted <answer> tags or added extra prose.
    """
    extracted = {}
    for key in ("meaning_preservation_score", "neutrality_score",
                "coherence_score", "confidence"):
        pat = r'"' + key + r'"\s*:\s*([0-9]+\.?[0-9]*)'
        m = re.search(pat, response)
        if m:
            extracted[key] = float(m.group(1))

    m_ap = re.search(r'"approved"\s*:\s*(true|false)', response, re.IGNORECASE)
    if m_ap:
        extracted["approved"] = m_ap.group(1).lower() == "true"

    m_ri = re.search(r'"remaining_issues"\s*:\s*\[(.*?)\]', response, re.DOTALL)
    if m_ri:
        extracted["remaining_issues"] = [
            s.strip().strip('"').strip("'")
            for s in re.split(r',\s*"', m_ri.group(1))
            if s.strip().strip('"').strip("'")
        ]

    return extracted if extracted else None


class QualityVerificationAgent(BaseAgent):
    """Agent responsible for verifying quality of neutral rewrites."""

    def __init__(self, model: str, ollama_host: str = "http://localhost:11434", **kwargs):
        super().__init__(name="QualityVerificationAgent", model=model,
                         ollama_host=ollama_host, **kwargs)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Verify quality of rewritten article."""
        self.validate_input(input_data, ["original_text", "rewritten_text"])

        original_text  = input_data["original_text"]
        rewritten_text = input_data["rewritten_text"]
        article_id     = input_data.get("article_id", "unknown")

        prompt = f"""You are evaluating the quality of a neutral rewrite of a biased news article.

Original (BIASED — contains loaded language):
<original>{original_text}</original>

Rewritten (should be NEUTRAL — loaded language replaced):
<rewritten>{rewritten_text}</rewritten>

Score each dimension from 0.0 to 1.0. Be generous when the rewrite has done its job correctly.

1. meaning_preservation_score
   Are the key FACTS preserved? Named people, organisations, numbers, statistics,
   percentages, dates, and source attributions.
   HIGH (0.8-1.0): all facts and attributions intact, only wording changed
   MID  (0.5-0.7): minor facts missing or slightly altered
   LOW  (0.0-0.4): major facts, names, or figures are missing or wrong

2. neutrality_score
   Does the REWRITTEN TEXT use neutral, non-loaded language?
   Assess the rewritten text on its own merits — NOT how it compares to the original.
   HIGH (0.8-1.0): reads like AP/Reuters wire copy, no loaded adjectives or attack verbs
   MID  (0.5-0.7): mostly neutral but 1-2 mild loaded phrases remain
   LOW  (0.0-0.4): obvious bias terms still present (e.g. rammed through, steamrolled,
                   reckless, wrecking ball, cynical, lambasted, devastating)

   CRITICAL rules for neutrality_score:
   - Removing loaded phrases IS CORRECT — it should RAISE this score, not lower it
   - Paraphrasing a quote into neutral attribution IS CORRECT and should score HIGH
   - A rewrite less dramatic than the original IS DOING ITS JOB — score HIGH
   - Only score LOW if loaded language is still clearly present in the rewritten text

3. coherence_score
   Does the rewrite read as natural, grammatically correct prose?
   HIGH (0.8-1.0): complete sentences, flows naturally
   MID  (0.5-0.7): mostly readable with minor awkward phrasings
   LOW  (0.0-0.4): broken sentences or grammatically malformed text

DO NOT include in remaining_issues:
  - Removal of loaded phrases (correct rewrite behaviour)
  - The rewrite being less dramatic than the original
  - Quotes paraphrased as neutral attribution
Only list an issue if: obvious bias terms remain, key facts are wrong/missing,
or sentences are broken.

Return ONLY the JSON object inside <answer> tags. No other text.

<answer>
{{
  "meaning_preservation_score": 0.5,
  "neutrality_score": 0.5,
  "coherence_score": 0.5,
  "remaining_issues": ["only list if bias terms remain or facts are wrong"],
  "approved": false,
  "confidence": 0.5
}}
</answer>"""

        response = self.generate_streaming(
            prompt=prompt, temperature=0.2,
            response_format=self.json_format,
        )

        # Strategy 1: standard JSON extractor (handles <answer> tags, fenced blocks, bare JSON)
        result     = extract_json_from_text(response)
        parse_failed = False

        # Strategy 2: regex key-by-key fallback
        if result is None:
            result = _regex_extract_scores(response)
            if result:
                self.logger.info(
                    f"[{article_id}] QualityVerificationAgent: "
                    f"recovered scores via regex fallback"
                )
            else:
                self.logger.warning(
                    f"[{article_id}] QualityVerificationAgent: "
                    f"JSON extraction failed — using defaults. "
                    f"Raw (first 300): {response[:300]!r}"
                )
                result = {}
                parse_failed = True

        mp      = _safe_float(result.get("meaning_preservation_score", 0.5))
        ns      = _safe_float(result.get("neutrality_score",           0.5))
        cs      = _safe_float(result.get("coherence_score",            0.5))
        overall = round((mp + ns + cs) / 3, 4)

        # Fix: derive `approved` from actual scores, not model opinion.
        # The model frequently says approved=False even when all scores are good
        # (model hallucination / conservative bias). Use score-based rule instead.
        score_approved = overall >= 0.70 and ns >= 0.60
        return {
            "article_id":                 article_id,
            "meaning_preservation_score": mp,
            "neutrality_score":           ns,
            "coherence_score":            cs,
            "overall_quality":            overall,
            "facts_preserved":            result.get("facts_preserved", []),
            "bias_removed":               result.get("bias_removed", []),
            "remaining_issues":           result.get("remaining_issues", []),
            "approved":                   score_approved,
            "confidence":                 _safe_float(result.get("confidence", 0.5)),
            "parse_failed":               parse_failed,
            "raw_response":               response,
        }