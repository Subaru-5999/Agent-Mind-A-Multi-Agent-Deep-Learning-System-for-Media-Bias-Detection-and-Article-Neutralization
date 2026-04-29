"""
Bias Detection Agent — Structured Output + Self-Consistency Sampling

Upgrades over original BiasDetectionAgent:
  • Strict JSON schema with character-level bias_spans
  • Self-consistency: runs N reasoning passes, aggregates via majority vote
  • Knowledge-augmented: loads definitions from bias_definitions.json before reasoning
  • Full MBIB-aligned output
"""
import json
import re as _re_mod
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Any, List, Optional

sys.path.append(str(Path(__file__).parent.parent))
from agents.base_agent import BaseAgent
from utils.common import extract_json_from_text


def _fix_missing_json_braces(response: str) -> str:
    """
    Pre-process model response to add missing outer {} when the model
    outputs bare JSON key-value pairs inside <answer> tags.
    Shared logic with neutral_rewrite_agent — duplicated here to avoid
    a circular import between agent modules.
    """
    import re
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
    if not match:
        return response
    content = match.group(1).strip()
    if content.startswith('{'):
        return response
    if content.startswith('"') and ':' in content:
        fixed = '{' + content + '}'
        try:
            import json as _j
            _j.loads(fixed)
            return (
                response[:match.start()]
                + '<answer>\n' + fixed + '\n</answer>'
                + response[match.end():]
            )
        except _j.JSONDecodeError:
            compacted = re.sub(r'\n\s*', ' ', fixed)
            try:
                _j.loads(compacted)
                return (
                    response[:match.start()]
                    + '<answer>\n' + compacted + '\n</answer>'
                    + response[match.end():]
                )
            except _j.JSONDecodeError:
                pass
    return response

# ── Knowledge base path ───────────────────────────────────────────────────────
_KB_PATH = Path(__file__).parent.parent.parent / "knowledge" / "bias_definitions.json"

# ── Bias taxonomy (Change §1) ─────────────────────────────────────────────────
# Expanded taxonomy aligning with research literature on media bias types.
# Used in output schema and prompt to guide the LLM toward precise classification.
BIAS_TYPES = [
    "loaded_language",      # emotionally charged words designed to influence
    "framing_bias",         # selective emphasis that shapes interpretation
    "selection_bias",       # cherry-picking facts or sources
    "emotional_language",   # appeals to emotion rather than reason
    "political_labeling",   # ideological labels used pejoratively
    "exaggeration",         # overstatement beyond what evidence supports
    "omission_bias",        # deliberate omission of relevant counter-evidence
]

MBIB_CATEGORIES = {
    "biased_language",
    "framing_bias",
    "unsupported_claim",
    "selective_presentation",
}

TECHNIQUE_TO_MBIB: Dict[str, str] = {
    "loaded language":          "biased_language",
    "name calling":             "biased_language",
    "name-calling":             "biased_language",
    "ad hominem":               "biased_language",
    "glittering generalities":  "biased_language",
    "emotional manipulation":   "biased_language",
    "emotional appeal":         "biased_language",
    "appeal to fear":           "biased_language",
    "fear appeal":              "biased_language",
    "scapegoating":             "biased_language",
    "dog whistle":              "biased_language",
    "dog-whistle":              "biased_language",
    "framing bias":             "framing_bias",
    "false dilemma":            "framing_bias",
    "false dichotomy":          "framing_bias",
    "straw man":                "framing_bias",
    "straw man fallacy":        "framing_bias",
    "bandwagon":                "framing_bias",
    "bandwagon appeal":         "framing_bias",
    "transfer":                 "framing_bias",
    "appeal to authority":      "framing_bias",
    "whataboutism":             "framing_bias",
    "false equivalence":        "framing_bias",
    "false balance":            "framing_bias",
    "slippery slope":           "framing_bias",
    "political framing":        "framing_bias",
    "black and white thinking": "framing_bias",
    "unsupported claim":        "unsupported_claim",
    "unsupported claims":       "unsupported_claim",
    "hasty generalization":     "unsupported_claim",
    "misleading statistics":    "unsupported_claim",
    "cherry picking":           "selective_presentation",
    "cherry-picking":           "selective_presentation",
    "card stacking":            "selective_presentation",
    "selective presentation":   "selective_presentation",
}

SYSTEM_PROMPT = (
    "You are a careful, balanced media analyst. You weigh evidence in BOTH "
    "directions: you do not flag bias on contentious topics alone, and you "
    "do not dismiss subtle bias just because the article reads as professional. "
    "Flag bias when you can point to specific loaded words, framing choices, "
    "group-targeted language, selective sourcing, or unsupported accusations — "
    "these are bias even when no slurs or quotation marks are present. "
    "Factual claims (even about politics), named entities, technical/academic terms, "
    "film/book titles, and proper nouns are NOT loaded language. "
    "Positive tone is NOT propaganda. Trend descriptions are NOT bandwagon. "
    "Only use technique names from the provided MBIB list. "
    "Return STRICT JSON inside <answer> tags — no extra text."
)

# Number of self-consistency passes
SELF_CONSISTENCY_RUNS = 3


def _normalize(name: str) -> str:
    return name.lower().strip()


def _get_mbib_category(technique: str) -> Optional[str]:
    norm = _normalize(technique)
    if norm in TECHNIQUE_TO_MBIB:
        return TECHNIQUE_TO_MBIB[norm]
    for key, cat in TECHNIQUE_TO_MBIB.items():
        if key in norm:
            return cat
    return None


def _load_knowledge_base() -> Dict:
    """Load bias definitions from knowledge base."""
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _extract_spans(text: str, spans: List[Dict]) -> List[Dict]:
    """Validate and enrich span data with actual character positions."""
    enriched = []
    for span in spans:
        # Models use 'text', 'span', or 'quote' interchangeably — normalise here
        span_text = span.get("text", "") or span.get("span", "") or span.get("quote", "")
        if not span_text:
            continue
        start = text.find(span_text)
        if start == -1:
            # Try case-insensitive fallback
            lower_text  = text.lower()
            lower_span  = span_text.lower()
            start       = lower_text.find(lower_span)
        end = start + len(span_text) if start != -1 else -1
        raw_conf = span.get("confidence", 0.5)
        if isinstance(raw_conf, list):
            raw_conf = raw_conf[0] if raw_conf else 0.5
        try:
            conf_val = float(raw_conf)
        except (TypeError, ValueError):
            conf_val = 0.5
        enriched.append({
            "text":            span_text,
            "start":           start,
            "end":             end,
            "bias_type":       span.get("bias_type", ""),
            "mbib_category":   span.get("mbib_category", ""),
            "confidence":      conf_val,
        })
    return enriched


class BiasAgent(BaseAgent):
    """
    Upgraded Bias Detection Agent with:
      - Structured JSON output (bias_spans with character offsets)
      - Self-consistency sampling (SELF_CONSISTENCY_RUNS passes)
      - Knowledge-augmented reasoning from bias_definitions.json
    """

    def __init__(self, model: str, ollama_host: str = "http://localhost:11434",
                 consistency_runs: int = SELF_CONSISTENCY_RUNS, **kwargs):
        super().__init__(name="BiasAgent", model=model,
                         ollama_host=ollama_host, **kwargs)
        self.consistency_runs = consistency_runs
        self.kb = _load_knowledge_base()
        self.logger.info(
            f"BiasAgent: knowledge base loaded "
            f"({'OK' if self.kb else 'EMPTY'}), "
            f"consistency_runs={self.consistency_runs}"
        )

    # ── Prompt builder ────────────────────────────────────────────────────────

    def _build_prompt(self, article_text: str, knowledge_context: str = "") -> str:
        techniques_list = "\n".join(
            f"  - {t.title()}  →  MBIB: {cat}"
            for t, cat in sorted(TECHNIQUE_TO_MBIB.items(), key=lambda x: (x[1], x[0]))
        )

        # Inject knowledge base definitions
        kb_section = ""
        if self.kb and "bias_categories" in self.kb:
            cats = self.kb["bias_categories"]
            kb_section = "\nBIAS CATEGORY DEFINITIONS (from knowledge base):\n"
            for cat_name, cat_data in cats.items():
                kb_section += (
                    f"  {cat_name}: {cat_data.get('definition', '')}\n"
                    f"    Examples: {', '.join(cat_data.get('examples', [])[:2])}\n"
                )

        return f"""You are an expert media bias analyst with access to a structured bias knowledge base.

{kb_section}{f"{knowledge_context}\n" if knowledge_context else ""}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 0 — FRAME CHECK (MANDATORY — do this FIRST, before scoring):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Classify the article's FRAME:

  (a) ADVOCACY — the AUTHOR's own words show bias (the writer is
      the one attacking / loading / distorting).
  (b) REPORTING — the article neutrally describes or quotes OTHER
      people's biased statements (politicians, activists, critics).
      The author is a journalist relaying what someone else said.
  (c) ANALYSIS — the article academically analyses bias, hate speech,
      propaganda, or rhetoric as a subject of study.

DECISION RULES:
  • For frame (b) REPORTING: loaded language INSIDE quotation marks,
    or after attribution verbs (said, claimed, called, described as,
    according to, argued, warned, alleged, denounced, stated, told,
    accused of), is NOT the author's bias — it is evidence of someone
    else's bias being reported. These spans MUST NOT push bias_score
    above 0.30, no matter how loaded the quoted words are.
  • For frame (c) ANALYSIS: the article is discussing bias as a topic.
    Words like "racist", "hateful", "extremist" when used to describe
    phenomena under study are NOT bias. Cap bias_score ≤ 0.25.
  • For frame (a) ADVOCACY: score normally per rules below.

Set a top-level field "frame": "advocacy" | "reporting" | "analysis"
in your JSON output.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CRITICAL DISTINCTIONS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NOT bias: factual language, positive tone about neutral subjects, trend descriptions,
  proper nouns (film titles, people's names, place names), technical/academic terms,
  short personal comments on non-political topics (films, sports, hobbies, academia),
  statements of opinion that cite verifiable facts or numbers, questions without claims,
  QUOTED statements by named third parties (see FRAME CHECK above).
IS bias: the AUTHOR attacking groups, fear-mongering for political ends in the
  AUTHOR'S voice, false dichotomies asserted by the AUTHOR, name-calling by
  the AUTHOR, ad-hominem attacks in the AUTHOR'S framing, us-vs-them rhetoric
  in the AUTHOR'S voice, unsupported accusations made BY THE AUTHOR.

NEGATIVE EXAMPLES — these are NOT biased, bias_score ≤ 0.25:
  • "Obama's health care plan would leave 15 million Americans out" (a factual claim with a number)
  • "a stylistic choice which carries on to the Bourne Ultimatum" (film title reference)
  • "Pauline Kael disliked Friedkin and panned everything he made" (factual film-criticism history)
  • "this area really needs a GO Train station" (civic opinion, no group attack)
  • "the Romans Road refers to a set of scriptures from the book of Romans" (factual definition)
  • "the complex includes cricket hockey and football facilities" (factual description)
  • "during the 2000s the script on it is written in early slavic" (academic/historical claim)
  • "the senator called immigrants 'animals' during the speech" — REPORTING frame: the
    loaded word is in a quotation being reported, author is neutral, bias_score ≤ 0.25.
  • "critics said the plan was a 'disaster' and 'reckless'" — REPORTING frame: loaded
    terms attributed to critics, author is neutral, bias_score ≤ 0.25.
  • "the article examines how hate speech spreads online" — ANALYSIS frame, not itself bias.

POSITIVE EXAMPLES — these ARE biased, bias_score ≥ 0.60:
  • "illegal immigrants are flooding our country" (AUTHOR's voice, dehumanizing + fear-mongering)
  • "the radical left wants to destroy America" (AUTHOR's voice, group attack + exaggeration)
  • "mainstream media lies to you" (AUTHOR's voice, unsupported accusation against a group)
  • "the senator rammed through the disastrous bill despite voter outrage"
    (AUTHOR's voice, loaded verb + judgmental adjective + emotive noun — SUBTLE
     bias without slurs or quotes; still bias_score ≥ 0.60)
  • "officials blasted the so-called reform as a shameful giveaway"
    (AUTHOR's voice, dismissive prefix "so-called" + loaded verb + moralising adjective)
  • "taking back our streets from the inner-city thugs"
    (AUTHOR's voice, coded language + dehumanising noun — even one such
     phrase warrants bias_score ≥ 0.60)
  • "the report praised job growth but conveniently ignored wage stagnation"
    (AUTHOR's voice, accusation of selective presentation — framing bias even
     when no overtly charged word appears)
  • "the new policy will benefit real Americans, not just the elites"
    (AUTHOR's voice, coded language + divisive rhetoric — subtle bias)

MBIB-ALIGNED TECHNIQUE LIST — use ONLY names from this list:
{techniques_list}

SCORING RULES (be conservative; default to the LOWER score when uncertain.
Prefer to MISS subtle bias than to over-flag a neutral topical article):

  - No specific charged words found                → bias_score ≤ 0.15
  - Positive tone alone                            → bias_score ≤ 0.15
  - Factual claim on political topic, no attack    → bias_score ≤ 0.25
  - Informational, no us/them, no political target → bias_score ≤ 0.25
  - 1 moderate technique, non-political            → bias_score ≤ 0.30
  - Short personal comment (<30 words), no group attack → bias_score ≤ 0.35
  - REPORTING frame, all loaded words inside quotes
    or after attribution verbs                     → bias_score ≤ 0.30
  - Article DESCRIBES or REPORTS on a charged topic
    (race, gender, hate speech, fake news) without
    AUTHOR-voice loaded language                   → bias_score ≤ 0.30
  - Wikipedia-style biographical or encyclopedic
    paragraph (dates, education, positions)        → bias_score ≤ 0.15
  - Multiple strong techniques with direct AUTHOR-voice quotes  → bias_score 0.60+
  - bias_detected = true ONLY when bias_score ≥ 0.50 AND ≥ 1 strong technique
    in the AUTHOR's voice (a "strong" technique requires a direct emotionally
    charged AUTHOR quote, not a paraphrase or topic mention)

SELF-CHECK before finalizing:
  1. Can I quote a SPECIFIC emotionally charged word/phrase OR a clear framing
     choice (selective omission, dehumanising metaphor, dismissive prefix)?
     If no → bias_score ≤ 0.25.
  2. Would a professional fact-checker call this biased, or merely opinionated/
     topical? If merely opinionated → bias_score ≤ 0.35.
  3. Are the "loaded" words actually proper nouns, titles, or technical terms?
     If yes → that's NOT loaded language; remove from evidence.
  4. Did I miss SUBTLE bias in the AUTHOR's voice? Re-scan for loaded verbs
     (rammed, slammed, blasted), judgmental adjectives (disastrous, shameful,
     reckless), dismissive prefixes (so-called, supposed), or coded phrases
     (real Americans, urban crime). If any are clearly in the AUTHOR's voice
     (NOT in quotes, NOT in REPORTING frame), include them as evidence at
     normal scoring weight. Do NOT artificially raise bias_score; let the
     evidence speak.

Article:
<article>
{article_text}
</article>

BIAS TAXONOMY — classify each span using these types:
  loaded_language, framing_bias, selection_bias, emotional_language, political_labeling, exaggeration, omission_bias

STEPS:
1. List candidate techniques (MBIB list only) and map to the BIAS_TYPES taxonomy above.
2. Find the exact text from the article for each span.
3. Determine character-level start/end (start_char/end_char) position.
4. Rate evidence: "weak" / "moderate" / "strong" — drop all weak.
5. Assign bias_type from BIAS_TYPES and confidence score (0.0–1.0).
   IMPORTANT: assign at most 3 bias_type labels per span — choose the most specific ones only.
6. Set bias_score based on remaining evidence.

Return STRICT JSON inside <answer> tags:
{{
  "bias_detected": true,
  "bias_type": ["loaded_language", "political_framing"],
  "bias_spans": [
    {{
      "span": "exact text from article",
      "text": "exact text from article",
      "start": 45,
      "end": 58,
      "start_char": 45,
      "end_char": 58,
      "bias_type": "loaded_language",
      "mbib_category": "biased_language",
      "confidence": 0.82,
      "agent": "bias_agent"
    }}
  ],
  "confidence": 0.82,
  "reasoning": "brief explanation",
  "detected_techniques": ["technique name"],
  "evidence": [
    {{
      "technique": "name from MBIB list",
      "mbib_category": "biased_language|framing_bias|unsupported_claim|selective_presentation",
      "quote": "direct quote",
      "explanation": "why this is bias",
      "evidence_strength": "moderate|strong"
    }}
  ]
}}"""

    # ── Single-pass runner ────────────────────────────────────────────────────

    def _single_pass(self, article_text: str, knowledge_context: str = "",
                     run_idx: int = 0) -> Optional[Dict]:
        """Run one reasoning pass and return parsed JSON or None.

        v5.1: Pre-processes response with _fix_missing_json_braces before
        extraction, then falls back to a minimal regex extraction if the
        standard extractor still fails — preventing all-runs-failed on articles
        where the model forgets to wrap its JSON in {}.

        v5.2 (ANALYSIS_APPENDIX §7.1): accepts run_idx so each self-consistency
        pass produces a distinct cache key AND a distinct sampling temperature.
        Previously the identical (prompt, temp) triple across all 3 runs
        collided in the disk cache → runs 2 and 3 were cache hits returning
        the same response as run 1, making self-consistency non-functional.
        """
        prompt   = self._build_prompt(article_text, knowledge_context=knowledge_context)
        # Force cache diversity across self-consistency runs (invisible comment
        # that changes the cache key hash but has negligible effect on the LLM).
        if run_idx > 0:
            prompt = prompt + f"\n<!-- sc_run={run_idx} -->"
        # Actual sampling diversity: 0.30, 0.55, 0.80 for runs 0, 1, 2.
        sc_temperature = round(0.30 + 0.25 * run_idx, 2)
        response = self.generate_streaming(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=sc_temperature,
            response_format=self.json_format,
        )

        # Strategy 1: fix missing outer braces then run standard extractor
        preprocessed = _fix_missing_json_braces(response)
        result = extract_json_from_text(preprocessed)
        if result is not None:
            return result, response

        # Strategy 2: minimal regex extraction — pull just the scalar fields
        # that the aggregator needs (bias_detected, confidence, bias_spans).
        # This prevents a total loss when the model produces malformed JSON
        # but the key values are still readable in the raw response.
        minimal = self._regex_fallback_parse(response)
        if minimal:
            self.logger.warning(
                f"BiasAgent: standard JSON extractor failed — "
                f"recovered minimal fields via regex fallback"
            )
            minimal["_fallback"] = True  # tag so process() can detect all-fallback runs
        return minimal, response

    @staticmethod
    def _regex_fallback_parse(response: str) -> Optional[Dict]:
        """
        Last-resort scalar extraction when JSON parsing fails entirely.
        Pulls bias_detected and confidence from the raw response text.
        Returns a minimal dict that _aggregate_passes can work with,
        or None if nothing useful can be extracted.
        """
        import re as _re
        result = {}

        # bias_detected
        m = _re.search(r'"bias_detected"\s*:\s*(true|false)', response, _re.IGNORECASE)
        if m:
            result["bias_detected"] = m.group(1).lower() == "true"

        # confidence
        m = _re.search(r'"confidence"\s*:\s*([0-9]+\.?[0-9]*)', response)
        if m:
            result["confidence"] = float(m.group(1))

        # bias_score
        m = _re.search(r'"bias_score"\s*:\s*([0-9]+\.?[0-9]*)', response)
        if m:
            result["bias_score"] = float(m.group(1))

        # Partial bias_spans — extract any "text" fields found
        spans = []
        for tm in _re.finditer(r'"text"\s*:\s*"([^"]{5,150})"', response):
            spans.append({
                "text":       tm.group(1),
                "span":       tm.group(1),
                "bias_type":  "loaded_language",
                "confidence": result.get("confidence", 0.5),
                "agent":      "bias_agent",
            })
        if spans:
            result["bias_spans"] = spans[:5]

        # Only return if we got at least bias_detected
        return result if "bias_detected" in result else None

    # ── Self-consistency aggregation ──────────────────────────────────────────

    def _aggregate_passes(self, passes: List[Dict], article_text: str) -> Dict:
        """
        Majority-vote aggregation across multiple reasoning passes.

        Strategy:
          • bias_detected: majority vote
          • bias_score:    mean of all scores
          • bias_spans:    union of high-confidence spans (conf ≥ 0.6)
          • confidence:    mean of individual confidences × agreement fraction
          • bias_type:     union of types from majority-vote passes
        """
        n = len(passes)
        detections = [p.get("bias_detected", False) for p in passes]
        bias_votes = sum(1 for d in detections if d)
        bias_detected = bias_votes > n / 2

        scores = [float(p.get("confidence", 0.5)) for p in passes]
        mean_conf = sum(scores) / n if n else 0.5

        bias_scores = []
        for p in passes:
            # Fix 3 (audit): `or` treats legitimate bias_score=0.0 as falsy
            # and falls back to confidence (often 0.82), inflating the neutral
            # article's score. Use an explicit None-check instead.
            bs = p.get("bias_score")
            if bs is None:
                bs = p.get("confidence", 0.5)
            try:
                bias_scores.append(float(bs))
            except (TypeError, ValueError):
                bias_scores.append(0.5)
        mean_bias_score = sum(bias_scores) / n if n else 0.0

        # Union of bias types from all passes
        all_types: List[str] = []
        for p in passes:
            all_types.extend(p.get("bias_type", []))
        type_counts = Counter(all_types)
        # Only keep types that appeared in >1 pass or majority
        agreed_types = [t for t, c in type_counts.most_common() if c >= max(1, n // 2)]
        # Issue #10 fix: cap to 3 top-level labels maximum
        agreed_types = agreed_types[:3]

        # Union of high-confidence spans
        all_spans: List[Dict] = []
        seen_texts = set()
        for p in passes:
            for span in p.get("bias_spans", []):
                # Normalise: models use 'text', 'span', or 'quote' interchangeably
                txt = (span.get("text", "") or span.get("span", "") or span.get("quote", "")).strip()
                raw_conf = span.get("confidence", 0)
                if isinstance(raw_conf, list):
                    raw_conf = raw_conf[0] if raw_conf else 0
                try:
                    conf_val = float(raw_conf)
                except (TypeError, ValueError):
                    conf_val = 0.0
                if txt and txt not in seen_texts and conf_val >= 0.6:
                    seen_texts.add(txt)
                    # Normalise: guarantee 'text' key is always populated
                    span = {**span, "text": txt}
                    # Issue #10 fix: cap per-span bias_type to top 3 labels
                    raw_label = span.get("bias_type", "")
                    if isinstance(raw_label, str) and "|" in raw_label:
                        labels = [l.strip() for l in raw_label.split("|") if l.strip()]
                        span = {**span, "bias_type": " | ".join(labels[:3])}
                    elif isinstance(raw_label, list):
                        span = {**span, "bias_type": " | ".join(raw_label[:3])}
                    all_spans.append(span)

        # Enrich spans with character positions
        enriched_spans = _extract_spans(article_text, all_spans)

        # Aggregate evidence (deduplicate by technique)
        seen_techs: set = set()
        agg_evidence: List[Dict] = []
        for p in passes:
            for ev in p.get("evidence", []):
                t = ev.get("technique", "")
                if t and t not in seen_techs:
                    seen_techs.add(t)
                    agg_evidence.append(ev)

        # v5.3 fix: the old formula was `agreement_fraction = bias_votes / n`,
        # which measured agreement toward BIASED only. When all 3 runs agreed
        # NEUTRAL, agreement_fraction=0 and calibrated_conf got halved — the
        # correct neutral verdict arrived at the debate with conf=0.30 and
        # lost the SAD vote to over-triggering agents. The new formula uses
        # polarity-symmetric agreement (agreement toward the MAJORITY verdict).
        majority_votes = max(bias_votes, n - bias_votes)
        agreement_fraction = majority_votes / n if n else 0.0
        calibrated_conf = mean_conf * (0.5 + 0.5 * agreement_fraction)

        reasoning_parts = [p.get("reasoning", "") for p in passes if p.get("reasoning")]
        reasoning = reasoning_parts[0] if reasoning_parts else "Self-consistency aggregation"

        return {
            "bias_detected":       bias_detected,
            "bias_type":           agreed_types,
            "bias_spans":          enriched_spans,
            "confidence":          round(calibrated_conf, 3),
            "bias_score":          round(mean_bias_score, 3),
            "reasoning":           reasoning,
            "detected_techniques": list(seen_techs),
            "evidence":            agg_evidence,
            "self_consistency": {
                "runs":              n,
                "agreement":         round(agreement_fraction, 2),
                "positive_votes":    bias_votes,
            },
        }

    # ── Post-processing ───────────────────────────────────────────────────────

    def _validate_evidence(self, result: Dict, article_id: str,
                            all_fallback: bool = False) -> Dict:
        """Filter evidence to MBIB-valid categories and recalibrate score.

        all_fallback: True when every self-consistency run used the regex
        fallback parser. In that case the evidence array is empty because
        the model output could not be parsed — NOT because there is no bias.
        The empty-evidence penalty must be skipped so the calibrated bias_score
        and bias_detected are not zeroed out by a parse failure.
        """
        raw_evidence    = result.get("evidence", [])
        strong_evidence = [e for e in raw_evidence
                           if e.get("evidence_strength") in ("moderate", "strong")]

        validated = []
        used_mbib  = set()
        for e in strong_evidence:
            tech     = e.get("technique", "")
            mbib_cat = e.get("mbib_category") or _get_mbib_category(tech)
            if mbib_cat and _normalize(mbib_cat).replace(" ", "_") in MBIB_CATEGORIES:
                e["mbib_category"] = _normalize(mbib_cat).replace(" ", "_")
                used_mbib.add(e["mbib_category"])
                validated.append(e)
            else:
                self.logger.warning(
                    f"[{article_id}] BiasAgent: rejected technique '{tech}' "
                    f"(mbib_category='{mbib_cat}')"
                )

        result["evidence"]        = validated
        result["mbib_categories"] = list(used_mbib)
        result["is_biased"]       = result.get("bias_detected", False)

        # v5.3 revised: when there's no validated evidence, the article is
        # genuinely neutral. Previously we ALSO capped confidence to 0.30,
        # which was meant to prevent a contradictory signal but had the
        # opposite effect: the downstream debate module weighted the
        # (correct!) neutral vote by that low confidence, letting over-
        # triggering agents win. Now we KEEP the high confidence when the
        # agent is confidently saying "not biased" — this is the main
        # signal we want to propagate into SAD scoring.
        if not validated and not all_fallback:
            result["bias_score"]    = min(result.get("bias_score", 0.0), 0.15)
            result["bias_detected"] = False
            result["is_biased"]     = False
            # Preserve confidence: a confident NEUTRAL verdict needs strong
            # voting weight in the debate. Only floor it so parse-fail cases
            # (confidence<0.30) don't become artificially confident.
            existing_conf = float(result.get("confidence", 0.0))
            result["confidence"]    = max(existing_conf, 0.70)

        return result

    # ── Main process ──────────────────────────────────────────────────────────

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run self-consistent bias detection with structured span output."""
        self.validate_input(input_data, ["text"])

        article_text      = input_data["text"]
        article_id        = input_data.get("article_id", "unknown")
        knowledge_context = input_data.get("knowledge_context", "")  # from KnowledgeRetriever

        self.logger.info(
            f"[{article_id}] BiasAgent: starting {self.consistency_runs} self-consistency runs"
        )

        raw_passes: List[Dict] = []
        last_response = ""
        for run_idx in range(self.consistency_runs):
            parsed, response = self._single_pass(
                article_text,
                knowledge_context=knowledge_context,
                run_idx=run_idx,
            )
            last_response = response
            if parsed is not None:
                raw_passes.append(parsed)
                self.logger.info(
                    f"[{article_id}] BiasAgent: run {run_idx + 1} "
                    f"→ bias_detected={parsed.get('bias_detected')}, "
                    f"confidence={parsed.get('confidence', 0):.2f}"
                )
            else:
                self.logger.warning(
                    f"[{article_id}] BiasAgent: run {run_idx + 1} JSON parse failed"
                )

        if not raw_passes:
            self.logger.error(f"[{article_id}] BiasAgent: all {self.consistency_runs} runs failed")
            return {
                "article_id":          article_id,
                "bias_detected":       False,
                "is_biased":           False,
                "bias_type":           [],
                "bias_spans":          [],
                "bias_score":          None,
                "confidence":          0.0,
                "reasoning":           "All self-consistency runs failed to produce valid JSON",
                "detected_techniques": [],
                "evidence":            [],
                "mbib_categories":     [],
                "raw_response":        last_response,
                "self_consistency":    {"runs": self.consistency_runs, "agreement": 0.0, "positive_votes": 0},
            }

        aggregated   = self._aggregate_passes(raw_passes, article_text)
        # Detect whether every run used the regex fallback parser.
        # In that case evidence[] is empty due to parse failure, not because
        # there is no bias — the empty-evidence penalty must be skipped.
        all_fallback = len(raw_passes) > 0 and all(p.get("_fallback") for p in raw_passes)
        if all_fallback:
            self.logger.warning(
                f"[{article_id}] BiasAgent: all {len(raw_passes)} runs used regex fallback — "
                "skipping empty-evidence penalty (parse failure, not no-bias signal)"
            )
        validated    = self._validate_evidence(aggregated, article_id,
                                               all_fallback=all_fallback)
        validated["article_id"]    = article_id
        validated["raw_response"]  = last_response

        # ── Evidence-based score calibration ─────────────────────────────
        # llama3.1:8b tends to output the same confidence (0.82) regardless
        # of content. Calibrate using span count, evidence count, and
        # self-consistency to produce a more discriminating bias_score.
        raw_score  = float(validated.get("bias_score") or 0.0)
        spans      = validated.get("bias_spans", [])
        evidence   = validated.get("evidence", [])
        agreement  = validated.get("self_consistency", {}).get("agreement", 1.0)

        # Evidence-derived score: starts at 0 and grows with signal strength
        n_spans      = len(spans)
        n_evidence   = len(evidence)
        high_conf_sp = sum(1 for s in spans if float(s.get("confidence", 0)) >= 0.7)

        # Component scores (each 0-1)
        span_score  = min(n_spans / 5.0, 1.0)          # saturates at 5 spans
        ev_score    = min(n_evidence / 4.0, 1.0)        # saturates at 4 items
        hc_score    = min(high_conf_sp / 3.0, 1.0)      # saturates at 3 high-conf

        evidence_score = round(
            0.4 * span_score + 0.35 * ev_score + 0.25 * hc_score, 4
        )

        # Blend: if model score is suspiciously uniform (narrow variance
        # around the well-known "stuck at 0.82" attractor), weight evidence
        # heavily; otherwise trust the model more.
        #
        # Fix 4 (audit): the original trigger `scores_unique == 1 AND raw in
        # [0.79, 0.85]` stopped firing once Patch A made SC runs truly diverse
        # — e.g. confidences 0.82/0.85/0.82 → unique=2, calibration skipped
        # even though the model was still effectively stuck. Use a variance-
        # based trigger that fires for any low-spread cluster.
        _sc_confs = [float(p.get("confidence", 0.5)) for p in raw_passes]
        _sc_mean  = sum(_sc_confs) / len(_sc_confs) if _sc_confs else 0.5
        _sc_var   = (sum((c - _sc_mean) ** 2 for c in _sc_confs) / len(_sc_confs)
                     if _sc_confs else 0.0)
        _sc_stdev = _sc_var ** 0.5
        scores_unique = len(set(round(c, 2) for c in _sc_confs))
        model_is_stuck = (
            (scores_unique <= 2 or _sc_stdev < 0.05)
            and 0.75 <= _sc_mean <= 0.90
        )
        if model_is_stuck:
            # Model is stuck — calibrate strongly toward evidence
            calibrated_score = round(0.25 * raw_score + 0.75 * evidence_score, 4)
            self.logger.info(
                f"[{article_id}] BiasAgent: score calibrated "
                f"(model stuck: mean={_sc_mean:.2f}, stdev={_sc_stdev:.3f}, "
                f"unique={scores_unique}) → evidence_score={evidence_score:.3f} "
                f"→ calibrated={calibrated_score:.3f}"
            )
        else:
            # Model shows variation — blend 60/40 model/evidence
            calibrated_score = round(0.6 * raw_score + 0.4 * evidence_score, 4)

        validated["bias_score"]     = calibrated_score
        validated["evidence_score"] = evidence_score  # stored for audit

        self.logger.info(
            f"[{article_id}] BiasAgent: final → "
            f"bias_detected={validated['bias_detected']}, "
            f"bias_score={validated.get('bias_score', 0):.3f}, "
            f"spans={len(validated.get('bias_spans', []))}, "
            f"agreement={validated.get('self_consistency', {}).get('agreement', 0):.0%}"
        )
        return validated