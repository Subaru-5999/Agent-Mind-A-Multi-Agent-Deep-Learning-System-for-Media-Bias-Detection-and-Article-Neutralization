"""Bias Scoring Agent — scores article across multiple bias dimensions"""
import sys
from pathlib import Path
from typing import Dict, Any, Optional

sys.path.append(str(Path(__file__).parent.parent))
from agents.base_agent import BaseAgent
from utils.common import extract_json_from_text


def safe_float(value, default: float = 0.5) -> float:
    """Safely convert a value to float — handles strings, None, sentences, etc."""
    if value is None:
        return default
    try:
        return max(0.0, min(1.0, float(value)))
    except (ValueError, TypeError):
        import re
        match = re.search(r'\d+\.?\d*', str(value))
        if match:
            num = float(match.group())
            return max(0.0, min(1.0, num / 100 if num > 1 else num))
        return default


# ── Speaker attribution detection for source balance (Issue #3 in improvement doc) ─
# More robust than simple keyword matching — detects attributed speech acts.

import re as _re

_ATTRIBUTION_VERBS = (
    "said", "says", "argued", "argues", "warned", "warns",
    "claimed", "claims", "stated", "states", "noted", "notes",
    "added", "suggested", "suggests", "insisted", "insists",
    "confirmed", "denied", "declared", "announced", "admitted",
    "acknowledged", "asserted", "contended", "maintained",
    "alleged", "emphasized", "stressed", "urged", "called",
)

# Speaker type classifiers
_GOV_SPEAKERS = (
    "government", "administration", "minister", "official", "president",
    "prime minister", "secretary", "spokesperson", "cabinet",
    "chancellor", "governor", "mayor", "senator", "congressman",
    "mp", "lawmaker", "policymaker", "white house", "treasury",
    # Civic/institutional speakers
    "council", "commissioner", "director", "authority",
    "department", "agency", "board", "committee",
    "bank", "central bank", "regulator", "inspector",
    "court", "judge", "police", "chief",
)
_CRITICAL_SPEAKERS = (
    "critic", "opposition", "analyst", "expert", "economist",
    "researcher", "professor", "watchdog", "activist", "protester",
    "parent", "teacher", "citizen", "voter", "union", "ngo",
    "civil society", "independent", "challenger",
    # Additional critical/external viewpoint holders
    "industry", "business", "association", "group", "coalition",
    "advocacy", "campaign", "lobby", "trade", "federation",
    "member", "lawmaker", "leader", "representative",
)
_NEUTRAL_SPEAKERS = (
    "reporter", "journalist", "source", "official", "spokesperson",
    "witness", "observer",
)

_verb_alts = "|".join(_ATTRIBUTION_VERBS)
_ATTR_PATTERN = _re.compile(
    "([A-Za-z][A-Za-z\\s\\-]{1,50}?)\\s+(?:" + _verb_alts + ")\\b",
    _re.IGNORECASE,
)


def _classify_speaker(speaker: str) -> str:
    """Return 'government', 'critic', 'neutral', or 'unknown'."""
    s = speaker.lower()
    if any(kw in s for kw in _GOV_SPEAKERS):
        return "government"
    if any(kw in s for kw in _CRITICAL_SPEAKERS):
        return "critic"
    if any(kw in s for kw in _NEUTRAL_SPEAKERS):
        return "neutral"
    return "unknown"


def _count_viewpoints(article_text: str) -> int:
    """
    Count distinct viewpoint sides using speaker attribution detection.

    Extracts speaker phrases before attribution verbs (said, argued, warned…),
    classifies each speaker as government/critic/neutral, then counts how many
    distinct sides are represented.

    Returns: int — number of distinct viewpoint sides (0, 1, or 2+).
    """
    text_lower = article_text.lower()
    viewpoint_sides = set()

    # Strategy 1: attributed speech detection
    matches = _ATTR_PATTERN.findall(article_text)
    for speaker_phrase in matches:
        label = _classify_speaker(speaker_phrase)
        if label in ("government", "critic"):
            viewpoint_sides.add(label)

    # Strategy 2: fallback noun-phrase scanning for implicit viewpoints
    # (handles "critics argue..." where there's no clean attribution pattern)
    if "government" not in viewpoint_sides:
        gov_terms = ("government", "administration", "minister", "official",
                     "president", "prime minister", "white house", "treasury",
                     "council", "commissioner", "mayor", "authority", "department",
                     "central bank", "regulator", "board", "committee", "agency")
        if any(t in text_lower for t in gov_terms):
            viewpoint_sides.add("government")

    if "critic" not in viewpoint_sides:
        crit_terms = ("critics", "opposition", "analyst", "economist",
                      "expert", "researcher", "watchdog", "activist",
                      "industry", "business group", "coalition", "association",
                      "advocacy group", "independent assessment", "voted against",
                      "raised concerns", "called on", "urged lawmakers")
        if any(t in text_lower for t in crit_terms):
            viewpoint_sides.add("critic")

    # Third viewpoint: independent/neutral sources (boosts balance score)
    if len(viewpoint_sides) < 2:
        neutral_terms = ("independent", "assessment", "audit", "review",
                         "parliamentary budget", "budget office", "think tank",
                         "academic", "university", "institute", "study")
        if any(t in text_lower for t in neutral_terms):
            viewpoint_sides.add("independent")

    return len(viewpoint_sides)


class ScoringAgent(BaseAgent):
    """
    Agent that produces a detailed multi-dimensional bias scorecard.
    Runs after Evidence Extraction and Framing Analysis.
    """

    def __init__(self, model: str, ollama_host: str = "http://localhost:11434", **kwargs):
        super().__init__(name="ScoringAgent", model=model, ollama_host=ollama_host, **kwargs)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Score the article across multiple bias dimensions."""
        self.validate_input(input_data, ["text"])

        article_text = input_data["text"]
        article_id   = input_data.get("article_id", "unknown")

        bias_det = input_data.get("bias_detection", {})
        evidence = input_data.get("evidence_extraction", {})
        framing  = input_data.get("framing_analysis", {})

        # Pull bias_detection_score for use in the aggregation formula (§2.4)
        bias_detection_score = safe_float(bias_det.get("bias_score"), 0.5)

        prompt = f"""You are a precise bias analyst. Score the following article on FOUR dimensions.
Each score MUST be a number between 0.0 and 1.0 — do NOT write sentences or explanations as the score value.

Article:
<article>
{article_text}
</article>

Context from earlier analysis:
- Bias Detection: {"Biased" if bias_det.get("is_biased") else "Neutral"} (score: {bias_det.get("bias_score", "N/A")})
- Biased phrases found: {len(evidence.get("biased_phrases", []))}
- Loaded terms found: {len(evidence.get("loaded_terms", []))}
- Framing summary: {framing.get("framing_summary", "N/A")}

SCORING RULES (decimals only — 0.3, 0.7, 1.0 — NOT sentences):

1. emotional_manipulation — Does it use fear, outrage, or emotional language?
   0.0 = purely factual | 1.0 = heavily manipulative

2. factual_support — Are claims backed by evidence or sources?
   0.0 = no evidence | 1.0 = every claim well-sourced  (higher = LESS biased)

3. source_balance — Are multiple perspectives represented?
   0.0 = one viewpoint | 1.0 = balanced  (higher = LESS biased)

4. political_bias — Does the article favor or attack a political side?
   0.0 = balanced | 1.0 = strongly one-sided

STRICT OUTPUT RULES:
- Return ONLY valid JSON inside <answer> tags
- Do NOT include comments, markdown, or any text outside the tags

<answer>
{{
  "emotional_manipulation": 0.0,
  "factual_support": 0.0,
  "source_balance": 0.0,
  "political_bias": 0.0,
  "emotional_manipulation_explanation": "one sentence",
  "factual_support_explanation": "one sentence",
  "source_balance_explanation": "one sentence",
  "political_bias_explanation": "one sentence",
  "confidence": 0.0
}}
</answer>"""

        response = self.generate_streaming(
            prompt=prompt,
            system_prompt=(
                "You are an expert media bias analyst. "
                "Return ONLY valid JSON with numeric scores between 0.0 and 1.0."
            ),
            temperature=0.2,
            response_format=self.json_format,
        )

        result = extract_json_from_text(response) or {}

        if result is None:
            self.logger.warning(
                f"[{article_id}] ScoringAgent: JSON extraction failed. "
                f"Using defaults. Raw (first 300): {response[:300]!r}"
            )
            result = {}

        # Parse component scores
        emotional = safe_float(result.get("emotional_manipulation"), 0.5)
        factual   = safe_float(result.get("factual_support"),        0.5)
        balance   = safe_float(result.get("source_balance"),         0.5)
        political = safe_float(result.get("political_bias"),         0.5)

        # Issue #8 fix: Override source_balance using viewpoint counting.
        # If fewer than 2 distinct sides are represented, cap balance at 0.30
        # regardless of what the LLM returned — a single-source article cannot
        # be balanced even if the LLM assigns a high score.
        #
        # v5.3 refinement: the 0.30 cap is only meaningful for long-form
        # articles where we'd expect multiple quoted sources. Short-form
        # content (tweets, comments, personal opinions < 80 words) cannot
        # structurally have 2 distinct quoted viewpoints — applying the cap
        # systematically inflated the scorecard for short NEUTRAL content,
        # pushing it over the fast-path threshold (see v4 FPs 1, 21, 59, 74
        # which were all short neutral comments). For short articles we
        # preserve the LLM's own balance assessment.
        word_count = len(article_text.split())
        viewpoint_count = _count_viewpoints(article_text)
        if viewpoint_count < 2 and word_count >= 80:
            corrected_balance = min(balance, 0.30)
            if corrected_balance != balance:
                self.logger.info(
                    f"[{article_id}] ScoringAgent: source_balance overridden "
                    f"{balance:.2f} → {corrected_balance:.2f} "
                    f"(viewpoints detected: {viewpoint_count}, "
                    f"word_count={word_count})"
                )
            balance = corrected_balance
        elif word_count < 80:
            # Short article: raise balance floor to avoid unfair imbalance
            # penalty on content that cannot structurally have 2 sources.
            balance = max(balance, 0.50)

        # FIX (§2.4 — Scorecard Aggregation):
        # Previous formula:
        #   (political + emotional + (1-factual) + (1-balance) + (1-headline)) / 5
        # This ignored the bias_detection_score entirely, causing the scorecard
        # to report 0.00 when component scores were all favourable even when the
        # detection agent had scored 0.15.  The report's suggested formula anchors
        # 40% of the overall score to the detection agent's bias_score so that the
        # two values stay in the same range:
        #
        #   overall = 0.40 * bias_detection_score
        #           + 0.20 * emotional_manipulation
        #           + 0.20 * (1 - factual_support)      ← penalty for low evidence
        #           + 0.20 * (1 - source_balance)        ← penalty for imbalance
        #
        # Expected result for the community-garden article:
        #   bias_detection_score ≈ 0.15
        #   emotional ≈ 0.00, factual ≈ 1.00, balance ≈ 1.00
        #   overall = 0.40*0.15 + 0.20*0.00 + 0.20*(1-1.00) + 0.20*(1-1.00)
        #           = 0.06 + 0.00 + 0.00 + 0.00 = 0.06  → consistent with detection 0.15
        #
        # Note: political_bias is retained in the scores dict for display/audit
        # but excluded from the primary formula (it is already captured implicitly
        # by the detection score when politics are the bias driver).
        overall = (
            0.40 * bias_detection_score
            + 0.20 * emotional
            + 0.20 * (1.0 - factual)
            + 0.20 * (1.0 - balance)
        )
        overall = round(max(0.0, min(1.0, overall)), 3)

        self.logger.debug(
            f"[{article_id}] ScoringAgent: "
            f"det={bias_detection_score:.2f} emo={emotional:.2f} "
            f"fac={factual:.2f} bal={balance:.2f} "
            f"→ overall={overall:.3f}"
        )

        return {
            "article_id": article_id,
            "scores": {
                "political_bias":        political,
                "emotional_manipulation": emotional,
                "factual_support":       factual,
                "source_balance":        balance,
            },
            "explanations": {
                "political_bias":        result.get("political_bias_explanation", ""),
                "emotional_manipulation": result.get("emotional_manipulation_explanation", ""),
                "factual_support":       result.get("factual_support_explanation", ""),
                "source_balance":        result.get("source_balance_explanation", ""),
            },
            "overall_bias_score": overall,
            "confidence":         safe_float(result.get("confidence"), 0.5),
            "raw_response":       response,
        }