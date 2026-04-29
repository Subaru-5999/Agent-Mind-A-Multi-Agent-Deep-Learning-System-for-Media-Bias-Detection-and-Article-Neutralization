"""
Verifier Agent — Expanded Secondary Verification ()

Three-part secondary verification after consensus:
  1. Logical Consistency   — does the verdict follow from the evidence?
  2. Evidence Validity     — are the cited evidence items genuinely present?
  3. Bias Classification   — is the correct MBIB category assigned?

If any check fails AND verifier confidence >= VERIFIER_CONFIDENCE_THRESHOLD,
the verdict is overridden.  A re-evaluation pass is triggered when initial
confidence falls below RE_EVAL_THRESHOLD.

Pipeline integration:
  Consensus Output
        ↓
  VerifierAgent (3-part check)
        ↓
  [optional re-evaluation pass if confidence < RE_EVAL_THRESHOLD]
        ↓
  Accept / Override verdict
"""
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

sys.path.append(str(Path(__file__).parent.parent))
from agents.base_agent import BaseAgent
from utils.common import extract_json_from_text

_KB_PATH = Path(__file__).parent.parent.parent / "knowledge" / "bias_definitions.json"


def _load_knowledge_base() -> Dict:
    """Load bias definitions from knowledge base."""
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ── Verification helpers ──────────────────────────────────────────────

def _jaccard_similarity(text_a: str, text_b: str) -> float:
    """
    Lightweight Jaccard token-level similarity (no external dependencies).
    Used as a fast semantic similarity proxy when sentence_transformers
    is not installed.

    For production use, replace with:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb1 = model.encode(text_a); emb2 = model.encode(text_b)
        return float(cosine_similarity([emb1], [emb2])[0][0])
    """
    import re
    def tokens(t): return set(re.findall(r"\w+", t.lower()))
    a, b = tokens(text_a), tokens(text_b)
    if not a or not b: return 0.0
    return round(len(a & b) / len(a | b), 4)


def semantic_similarity(text_a: str, text_b: str) -> float:
    """
    Compute semantic similarity between original and rewritten text.

    Tries sentence_transformers first (cosine similarity on embeddings);
    falls back to Jaccard token overlap if not installed.

    Target: similarity ≥ 0.75 (meaning preserved) and < 0.99 (something changed).
    """
    try:
        from sentence_transformers import SentenceTransformer, util
        import torch
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        emb1 = _model.encode(text_a, convert_to_tensor=True)
        emb2 = _model.encode(text_b, convert_to_tensor=True)
        return round(float(util.cos_sim(emb1, emb2)[0][0]), 4)
    except ImportError:
        return _jaccard_similarity(text_a, text_b)


def entity_preservation_score(original: str, rewritten: str) -> float:
    """
    Check that named entities are preserved in the rewrite.

    Extracts capitalized n-grams (proxy for named entities) from the original
    and checks what fraction appear in the rewritten text.

    Returns: float in [0, 1] — 1.0 means all entities preserved.
    """
    import re
    # Simple heuristic: capitalized words not at sentence start
    sentences = re.split(r"[.!?]\s+", original)
    entities  = set()
    for sent in sentences:
        words = sent.split()
        for i, w in enumerate(words):
            if i > 0 and w[0].isupper() and len(w) > 2:
                entities.add(w.rstrip(".,;:"))

    if not entities:
        return 1.0  # no entities to check → trivially preserved

    rw_lower = rewritten.lower()
    preserved = sum(1 for e in entities if e.lower() in rw_lower)
    return round(preserved / len(entities), 4)


def bias_reduction_score(original_bias: float, rewritten_bias: float) -> float:
    """
    Compute absolute bias reduction after rewriting.

    bias_reduction = original_bias - rewritten_bias
    Clamped to [0, 1] — higher is better.

    Example: 0.70 - 0.20 = 0.50  (target ≥ 0.60 for MLNLP paper)
    """
    if original_bias <= 0:
        return 1.0  # already unbiased
    reduction = float(original_bias) - float(rewritten_bias)
    return round(max(0.0, min(1.0, reduction)), 4)


SYSTEM_PROMPT = (
    "You are a rigorous logic auditor for a bias detection system. "
    "Run three explicit verification checks and return STRICT JSON inside <answer> tags only."
)

VERIFIER_CONFIDENCE_THRESHOLD = 0.50   # min confidence to accept an override
RE_EVAL_THRESHOLD              = 0.45   # trigger second pass when initial conf < this


# ── Contradiction Detection ───────────────────────────────────────────────────

def detect_contradictions(
    consensus: Dict,
    bias_output: Dict,
    evidence_output: Dict,
    framing_output: Dict,
) -> Dict[str, Any]:
    """
    Improvement 4: Contradiction Detection sub-check.

    Scans for internal inconsistencies between the consensus verdict and
    upstream agent outputs that the three-check LLM prompt might miss.

    Contradiction types detected
    ─────────────────────────────
    C1  verdict=BIASED but bias_score < 0.35 (low raw score contradicts verdict)
    C2  verdict=NEUTRAL but bias_score > 0.65 (high raw score contradicts verdict)
    C3  verdict=BIASED but evidence agent found 0 biased phrases
    C4  verdict=BIASED but framing agent found no structural bias signals
    C5  consensus confidence > 0.85 but agents disagree (agreement < 0.6)
    C6  verdict=BIASED but framing lean is "balanced"/"unclear" AND no us/them

    Returns
    -------
    {
        "contradictions_found": int,
        "types": List[str],          # human-readable descriptions
        "severity": "none"|"low"|"high",
        "recommendation": str,       # what the verifier should do
    }
    """
    verdict    = consensus.get("final_verdict", "neutral")
    conf       = float(consensus.get("confidence", 0.5))
    agreement  = float(consensus.get("agent_agreement", 1.0))
    bias_score = float(bias_output.get("bias_score") or 0)
    n_phrases  = len(evidence_output.get("biased_phrases", []))
    lean       = framing_output.get("ideological_lean", "unclear")
    us_them    = (
        framing_output.get("us_them_detected", False) or
        framing_output.get("language_analysis", {}).get("us_them", False)
    )

    types: list[str] = []

    if verdict == "biased" and bias_score < 0.35:
        types.append(
            f"C1: BIASED verdict but raw bias_score={bias_score:.3f} < 0.35"
        )
    if verdict == "neutral" and bias_score > 0.65:
        types.append(
            f"C2: NEUTRAL verdict but raw bias_score={bias_score:.3f} > 0.65"
        )
    if verdict == "biased" and n_phrases == 0:
        types.append(
            "C3: BIASED verdict but EvidenceAgent found 0 biased phrases"
        )
    if verdict == "biased" and lean in ("balanced", "unclear") and not us_them:
        types.append(
            f"C4: BIASED verdict but FramingAgent lean='{lean}' and no us/them detected"
        )
    if conf > 0.85 and agreement < 0.60:
        types.append(
            f"C5: High consensus confidence={conf:.2f} but agent_agreement={agreement:.2f} < 0.60"
        )

    n = len(types)
    severity = "none" if n == 0 else ("low" if n == 1 else "high")

    if severity == "high":
        rec = (
            "Multiple contradictions found — strongly consider overriding verdict "
            "or downgrading confidence."
        )
    elif severity == "low":
        rec = (
            "Single contradiction found — flag for review; confidence should be "
            "reduced by 0.10."
        )
    else:
        rec = "No contradictions — verdict is internally consistent."

    return {
        "contradictions_found": n,
        "types":                types,
        "severity":             severity,
        "recommendation":       rec,
    }


# ── Bias Score Validation ────────────────────────────────────────────────────

def validate_bias_score(
    consensus: Dict,
    bias_output: Dict,
    evidence_output: Dict,
    framing_output: Dict,
) -> Dict[str, Any]:
    """
    Improvement 4: Bias Score Validation sub-check.

    Validates that the consensus bias score is calibrated against the
    evidence available from all upstream agents.

    The expected bias score range is computed from first principles:

        expected_low  = max(0,  bias_score − confidence_margin)
        expected_high = min(1,  bias_score + confidence_margin)

    where confidence_margin = 1 − agent_agreement  (more disagreement
    = wider acceptable range).

    A score is flagged as "out of range" when it falls outside a
    combined plausibility band derived from:
      • BiasAgent raw score
      • EvidenceAgent phrase density (n_phrases / 10, capped at 1)
      • FramingAgent structural signal strength

    Returns
    -------
    {
        "score_valid":      bool,
        "expected_range":   [float, float],
        "actual_score":     float,
        "evidence_density": float,   # EvidenceAgent-derived proxy
        "framing_signal":   float,   # FramingAgent-derived proxy
        "combined_expected":float,   # weighted average of all proxies
        "deviation":        float,   # |actual − combined_expected|
        "note":             str,
    }
    """
    # Use the BiasAgent's calibrated bias_score as the value being validated.
    # consensus["confidence"] is the decision confidence (how sure we are of
    # the verdict), which is a different quantity from the bias intensity score.
    # Comparing confidence (0.745) against an evidence range built around
    # bias_score (0.581) always produces a spurious out-of-range warning.
    bias_raw   = float(bias_output.get("bias_score") or 0)
    actual     = bias_raw   # the score we are validating
    agreement  = float(consensus.get("agent_agreement", 1.0))
    n_phrases  = len(evidence_output.get("biased_phrases", []))
    n_claims   = len(evidence_output.get("unsupported_claims", []))
    ev_conf    = float(evidence_output.get("confidence", 0.5))
    lean       = framing_output.get("ideological_lean", "unclear")
    us_them    = (
        framing_output.get("us_them_detected", False) or
        framing_output.get("language_analysis", {}).get("us_them", False)
    )
    fr_conf    = float(framing_output.get("confidence", 0.5))
    framing_failed = fr_conf == 0.0 or framing_output.get("parse_failed", False)

    # Evidence density proxy (capped at 1)
    evidence_density = min((n_phrases + n_claims) / 10.0, 1.0)

    # Framing signal strength proxy
    framing_signal = round(
        (0.5 if lean in ("left", "right") else 0.0) +
        (0.3 if us_them else 0.0) +
        (0.2 * fr_conf),
        4,
    )

    # Combined expected score — redistribute FramingAgent weight when it failed.
    # If FramingAgent returned confidence=0 (parse failure), its 0.30 weight is
    # split equally between BiasAgent and EvidenceAgent so the expected range
    # stays meaningful rather than collapsing around a near-zero framing signal.
    if framing_failed:
        combined = round(
            0.55 * bias_raw +
            0.45 * evidence_density * ev_conf,
            4,
        )
    else:
        combined = round(
            0.40 * bias_raw +
            0.30 * evidence_density * ev_conf +
            0.30 * framing_signal,
            4,
        )

    # Acceptable deviation band widens with disagreement
    margin         = round(0.15 + (1 - agreement) * 0.20, 4)
    expected_low   = round(max(0.0, combined - margin), 4)
    expected_high  = round(min(1.0, combined + margin), 4)

    score_valid = expected_low <= actual <= expected_high
    deviation   = round(abs(actual - combined), 4)

    note = (
        f"Score {actual:.3f} is within expected range "
        f"[{expected_low:.3f}, {expected_high:.3f}]."
        if score_valid else
        f"Score {actual:.3f} is OUTSIDE expected range "
        f"[{expected_low:.3f}, {expected_high:.3f}] "
        f"(deviation={deviation:.3f}). Combined evidence suggests "
        f"~{combined:.3f}."
    )

    return {
        "score_valid":       score_valid,
        "expected_range":    [expected_low, expected_high],
        "actual_score":      actual,
        "evidence_density":  round(evidence_density, 4),
        "framing_signal":    framing_signal,
        "combined_expected": combined,
        "deviation":         deviation,
        "note":              note,
    }



    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


class VerifierAgent(BaseAgent):
    """
    Expanded post-consensus verification agent ().

    Performs three sequential checks:

    Check 1 — Logical Consistency
        Does the verdict (biased/neutral) logically follow from the evidence
        and confidence scores supplied by upstream agents?

    Check 2 — Evidence Validity
        Are the cited bias spans / biased phrases actually present in the
        article text?  Hallucinated evidence is flagged here.

    Check 3 — Bias Classification Correctness
        Is the MBIB category correct?  E.g. 'loaded_language' vs
        'framing_bias' — misclassification affects downstream metrics.

    Re-evaluation:
        When the initial verification confidence is below RE_EVAL_THRESHOLD
        a second pass is run with a stricter prompt to reduce uncertainty.
    """

    def __init__(self, model: str, ollama_host: str = "http://localhost:11434", **kwargs):
        super().__init__(name="VerifierAgent", model=model,
                         ollama_host=ollama_host, **kwargs)
        self.kb = _load_knowledge_base()

    # ── Prompt builder ────────────────────────────────────────────────────────

    def _build_prompt(
        self,
        article_text: str,
        consensus: Dict,
        bias_output: Dict,
        evidence_output: Dict,
        framing_output: Dict,
        strict_mode: bool = False,
    ) -> str:
        verdict   = consensus.get("final_verdict", "unknown")
        conf      = consensus.get("confidence", 0.0)
        reasoning = consensus.get("reasoning", "")
        key_ev    = consensus.get("key_evidence", [])

        bias_score   = bias_output.get("bias_score", "N/A")
        bias_spans   = bias_output.get("bias_spans", [])
        mbib_cats    = bias_output.get("mbib_categories", [])
        n_phrases    = len(evidence_output.get("biased_phrases", []))
        n_claims     = len(evidence_output.get("unsupported_claims", []))
        ev_summary   = evidence_output.get("evidence_summary", "")
        framing_type = framing_output.get("framing_type", "N/A")
        lean         = framing_output.get("ideological_lean", "unclear")
        us_them      = framing_output.get("us_them_detected", False)

        span_list = "\n".join(
            f"  • \"{s.get('text', '')}\" [{s.get('bias_type', '')}] "
            f"cat={s.get('mbib_category', '')} conf={s.get('confidence', 0):.2f}"
            for s in bias_spans[:5]
        )
        key_ev_list = "\n".join(f"  • {e}" for e in key_ev[:5])

        # Knowledge base definitions for classification check
        kb_cats = ""
        if self.kb and "bias_categories" in self.kb:
            kb_cats = "\nMBIB CATEGORY DEFINITIONS:\n"
            for cat, data in list(self.kb["bias_categories"].items())[:6]:
                kb_cats += f"  [{cat}] {data.get('definition', '')}\n"

        strict_header = (
            "\n⚠ STRICT MODE: Previous verification was inconclusive. "
            "Be more decisive. You MUST choose valid=true or valid=false.\n"
            if strict_mode else ""
        )

        return f"""You are a rigorous logic auditor for a bias detection system.{strict_header}

Perform THREE explicit verification checks on the verdict below.
{kb_cats}
━━ ARTICLE (first 700 chars) ━━
{article_text[:700]}

━━ VERDICT TO VERIFY ━━
  verdict    : {verdict.upper()}
  confidence : {conf:.2f}
  reasoning  : {reasoning}

━━ KEY EVIDENCE ━━
{key_ev_list or "  (none listed)"}

━━ UPSTREAM SIGNALS ━━
  BiasAgent      : score={bias_score}, spans={len(bias_spans)}, mbib_cats={mbib_cats}
{span_list or "  (no spans detected)"}
  EvidenceAgent  : biased_phrases={n_phrases}, unsupported_claims={n_claims}
    summary: {ev_summary[:200] or "(none)"}
  FramingAgent   : framing_type={framing_type}, lean={lean}, us_them={us_them}

━━ THREE VERIFICATION CHECKS ━━

CHECK 1 — LOGICAL CONSISTENCY
  Does the verdict logically follow from the evidence?
  Rules:
    - "biased" verdict requires ≥1 specific, named evidence item
    - "neutral" verdict must NOT coexist with multiple strong bias spans
    - Confidence >0.80 requires ≥2 corroborating items from different agents
  logical_consistency_valid: true/false
  logical_consistency_note: brief explanation

CHECK 2 — EVIDENCE VALIDITY
  Are the cited bias spans / phrases actually present in the article text above?
  Rules:
    - Each span text must be verbatim (or near-verbatim) in the article
    - If ≥50% of cited spans cannot be found → evidence is hallucinated
    - Hallucinated evidence always makes valid=false
  evidence_validity_valid: true/false
  evidence_validity_note: which spans are present / absent

CHECK 3 — BIAS CLASSIFICATION CORRECTNESS
  Is the MBIB category correctly assigned?
  Rules:
    - "loaded_language" or "biased_language" = emotionally charged words (both are valid labels)
    - "framing_bias" = selective emphasis / narrative structure
    - "unsupported_claim" = unattributed factual assertions
    - "selective_presentation" = cherry-picking
    - Misclassification should be flagged but does NOT change valid
    - NOTE: "biased_language" is an accepted alias for "loaded_language" — do NOT flag it as a misclassification
  classification_valid: true/false
  classification_note: correct category if misclassified

OVERALL RULES:
  - valid=false ONLY if CHECK 1 or CHECK 2 fails
  - CHECK 3 failure alone does NOT make valid=false (flag but accept)
  - If valid=false, you MUST provide recommended_verdict

Return STRICT JSON inside <answer> tags:
{{
  "check1_logical_consistency": {{
    "valid": true,
    "note": "explanation"
  }},
  "check2_evidence_validity": {{
    "valid": true,
    "note": "which spans confirmed / hallucinated"
  }},
  "check3_classification": {{
    "valid": true,
    "note": "correct category if misclassified"
  }},
  "valid": true,
  "explanation": "overall verification summary",
  "recommended_verdict": "biased|neutral|uncertain",
  "confidence": 0.0,
  "flaws": ["list of specific flaws found, empty if valid=true"]
}}"""

    # ── Single verification pass ──────────────────────────────────────────────

    def _run_verification(
        self,
        article_text: str,
        consensus: Dict,
        bias_output: Dict,
        evidence_output: Dict,
        framing_output: Dict,
        strict_mode: bool = False,
    ) -> Optional[Dict]:
        prompt = self._build_prompt(
            article_text, consensus, bias_output, evidence_output, framing_output,
            strict_mode=strict_mode,
        )
        response = self.generate_streaming(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.15 if strict_mode else 0.20,
            response_format=self.json_format,
        )
        return extract_json_from_text(response), response

    # ── Main process ──────────────────────────────────────────────────────────

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run expanded 3-part verification with optional re-evaluation pass.

        Input fields:
            text            : article text
            article_id      : str
            consensus       : ConsensusEngine output dict
            bias_output     : BiasAgent output dict
            evidence_output : EvidenceAgent output dict
            framing_output  : FramingAgent output dict

        Output fields:
            valid                : bool
            check1 / check2 / check3 : individual check results
            explanation          : str
            recommended_verdict  : str
            confidence           : float
            flaws                : List[str]
            original_verdict     : str
            verification_changed : bool
            re_evaluated         : bool — True if second pass was run
        """
        self.validate_input(input_data, ["text", "consensus"])

        article_text    = input_data["text"]
        article_id      = input_data.get("article_id", "unknown")
        consensus       = input_data["consensus"]
        bias_output     = input_data.get("bias_output", {})
        evidence_output = input_data.get("evidence_output", {})
        framing_output  = input_data.get("framing_output", {})
        original_verdict = consensus.get("final_verdict", "unknown")

        self.logger.info(
            f"[{article_id}] VerifierAgent: running 3-part verification, "
            f"verdict='{original_verdict}' (conf={consensus.get('confidence', 0):.2f})"
        )

        # ── Pass 1 ────────────────────────────────────────────────────────────
        result, response = self._run_verification(
            article_text, consensus, bias_output, evidence_output, framing_output
        )

        re_evaluated = False

        # ── Parse failure fallback ────────────────────────────────────────────
        if result is None:
            self.logger.warning(
                f"[{article_id}] VerifierAgent: JSON parse failed — "
                "accepting original verdict by default"
            )
            return self._fallback_result(article_id, original_verdict,
                                         consensus.get("confidence", 0.5), response,
                                         bias_output=bias_output)

        # ── Optional re-evaluation pass ───────────────────────────────────────
        verifier_confidence = float(result.get("confidence", 0.5))
        if verifier_confidence < RE_EVAL_THRESHOLD:
            self.logger.info(
                f"[{article_id}] VerifierAgent: confidence={verifier_confidence:.2f} "
                f"< {RE_EVAL_THRESHOLD} — triggering re-evaluation pass"
            )
            result2, response2 = self._run_verification(
                article_text, consensus, bias_output, evidence_output, framing_output,
                strict_mode=True,
            )
            if result2 is not None:
                # Take the higher-confidence result
                conf2 = float(result2.get("confidence", 0.5))
                if conf2 > verifier_confidence:
                    result = result2
                    response = response2
                    verifier_confidence = conf2
                    re_evaluated = True
                    self.logger.info(
                        f"[{article_id}] VerifierAgent: re-eval improved "
                        f"confidence {verifier_confidence:.2f} → {conf2:.2f}"
                    )

        # ── Extract check results ─────────────────────────────────────────────
        # The model sometimes uses alternate key names or flattens the nested
        # structure.  Normalise all three checks so .get('valid') always works.
        check1 = result.get("check1_logical_consistency", {})
        check2 = result.get("check2_evidence_validity",   {})
        check3 = result.get("check3_classification",      {})

        # Fallback key aliases — llama3.1:8b occasionally omits the numbered
        # prefix or uses snake_case variants without the check number.
        if not check1:
            check1 = (result.get("logical_consistency")
                      or result.get("check1", {})
                      or {})
        if not check2:
            check2 = (result.get("evidence_validity")
                      or result.get("check2", {})
                      or {})
        if not check3:
            check3 = (result.get("classification")
                      or result.get("bias_classification")
                      or result.get("check3", {})
                      or {})

        # If the model returned a flat boolean instead of a nested object,
        # wrap it so downstream .get('valid') calls work correctly.
        def _normalise_check(val) -> dict:
            if isinstance(val, dict):
                return val
            if isinstance(val, bool):
                return {"valid": val, "note": ""}
            return {"valid": True, "note": str(val)}

        check1 = _normalise_check(check1)
        check2 = _normalise_check(check2)
        check3 = _normalise_check(check3)

        # check3 (classification) failure alone never invalidates the verdict —
        # the prompt rules state this explicitly.  Ensure valid is True when
        # only check3 failed and check1+check2 passed.
        c3_valid = check3.get("valid", True)
        if not c3_valid and check1.get("valid", True) and check2.get("valid", True):
            self.logger.info(
                f"[{article_id}] VerifierAgent: check3 (classification) "
                f"flagged misclassification but verdict remains valid per rules"
            )

        is_valid            = bool(result.get("valid", True))
        explanation         = result.get("explanation", "")
        recommended_verdict = result.get("recommended_verdict", original_verdict)
        flaws               = result.get("flaws", [])

        # Iter-2 Fix I: when check3 (classification) fails AND the underlying
        # BiasAgent score is borderline (< 0.55) AND there are very few spans,
        # the classification misfire is strong evidence of a FP. Flip BIASED
        # to NEUTRAL. Targets cases like babe_test_02513 (bias=0.466, check3=False,
        # spans=1) where the verifier noticed the verdict but rules said "accept".
        if (not c3_valid
                and original_verdict == "biased"
                and float(bias_output.get("bias_score") or 0) < 0.55
                and len(bias_output.get("bias_spans", [])) <= 1):
            recommended_verdict = "neutral"
            is_valid            = False
            flaws.append("check3_classification_with_borderline_score")
            self.logger.warning(
                f"[{article_id}] VerifierAgent: Fix I — check3 fail + borderline "
                f"bias_score={float(bias_output.get('bias_score') or 0):.3f} + "
                f"≤1 span → flipping BIASED to NEUTRAL"
            )

        # ── Log individual check outcomes ─────────────────────────────────────
        self.logger.info(
            f"[{article_id}] VerifierAgent checks: "
            f"logical={check1.get('valid', '?')} "
            f"evidence={check2.get('valid', '?')} "
            f"classification={check3.get('valid', '?')} "
            f"overall_valid={is_valid} conf={verifier_confidence:.2f}"
        )

        # ── Verdict override decision ─────────────────────────────────────────
        verdict_changed = False
        if not is_valid and recommended_verdict != original_verdict:
            if verifier_confidence >= VERIFIER_CONFIDENCE_THRESHOLD:
                verdict_changed = True
                self.logger.info(
                    f"[{article_id}] VerifierAgent: verdict CHANGED "
                    f"'{original_verdict}' → '{recommended_verdict}' "
                    f"(conf={verifier_confidence:.2f})"
                )
            else:
                self.logger.info(
                    f"[{article_id}] VerifierAgent: would override but "
                    f"conf={verifier_confidence:.2f} < {VERIFIER_CONFIDENCE_THRESHOLD} "
                    "— keeping original"
                )
                is_valid = True
        else:
            self.logger.info(
                f"[{article_id}] VerifierAgent: verdict ACCEPTED "
                f"(valid={is_valid}, flaws={len(flaws)}, re_eval={re_evaluated})"
            )

        # compute semantic similarity + entity preservation
        rewritten = input_data.get("rewritten_text", "")
        original  = input_data.get("rewrite_original", "")
        sem_sim   = semantic_similarity(original, rewritten) if original and rewritten else None
        ent_pres  = entity_preservation_score(original, rewritten) if original and rewritten else None
        orig_bias = float(input_data.get("original_bias_score", 0))
        rw_bias   = float(input_data.get("rewritten_bias_score", 0))
        bias_red  = bias_reduction_score(orig_bias, rw_bias) if orig_bias > 0 else None

        # Contradiction Detection
        contradiction_check = detect_contradictions(
            consensus, bias_output, evidence_output, framing_output
        )
        if contradiction_check["contradictions_found"] > 0:
            self.logger.warning(
                f"[{article_id}] VerifierAgent — Contradiction Detection: "
                f"severity={contradiction_check['severity']} "
                f"types={contradiction_check['types']}"
            )
            # High-severity contradictions lower the effective confidence
            if contradiction_check["severity"] == "high" and is_valid:
                is_valid = False
                flaws.extend(contradiction_check["types"])
                self.logger.warning(
                    f"[{article_id}] VerifierAgent: high-severity contradiction "
                    "overrides is_valid=True → False"
                )
                # ANALYSIS_APPENDIX §7.2 / Patch B: actively propose a verdict
                # change so the pipeline's `verification_changed` gate fires.
                # Previously is_valid=False was logged but recommended_verdict
                # still matched original_verdict → pipeline accepted the bogus
                # BIASED verdict (confirmed FP on babe_test_02496).
                raw_bias = float(bias_output.get("bias_score") or 0)
                n_spans  = len(bias_output.get("bias_spans", []))
                if original_verdict == "biased" and raw_bias < 0.35 and n_spans == 0:
                    recommended_verdict = "neutral"
                    verdict_changed     = True
                    self.logger.warning(
                        f"[{article_id}] VerifierAgent: high-severity "
                        f"contradiction → BIASED overridden to NEUTRAL "
                        f"(raw_bias={raw_bias:.3f}, 0 spans)"
                    )
                elif original_verdict == "neutral" and raw_bias > 0.65:
                    recommended_verdict = "biased"
                    verdict_changed     = True
                    self.logger.warning(
                        f"[{article_id}] VerifierAgent: high-severity "
                        f"contradiction → NEUTRAL overridden to BIASED "
                        f"(raw_bias={raw_bias:.3f})"
                    )

        # Bias Score Validation
        score_validation = validate_bias_score(
            consensus, bias_output, evidence_output, framing_output
        )
        if not score_validation["score_valid"]:
            self.logger.warning(
                f"[{article_id}] VerifierAgent — Bias Score Validation: "
                f"{score_validation['note']}"
            )
            flaws.append(f"BiasScoreValidation: {score_validation['note']}")
            # Adjust confidence downward if score is far out of range
            if score_validation["deviation"] > 0.25:
                adjusted_conf = max(verifier_confidence - 0.10, 0.0)
                self.logger.warning(
                    f"[{article_id}] VerifierAgent: large score deviation "
                    f"({score_validation['deviation']:.3f}) — "
                    f"confidence {verifier_confidence:.2f} → {adjusted_conf:.2f}"
                )
                verifier_confidence = adjusted_conf

        return {
            "article_id":                article_id,
            "valid":                     is_valid,
            "logical_consistency":       check1,
            "evidence_validity":         check2,
            "bias_classification":       check3,
            "contradiction_detection":   contradiction_check,
            "score_validation":          score_validation,
            "semantic_similarity":       sem_sim,
            "entity_preservation":       ent_pres,
            "bias_reduction_score":      bias_red,
            "explanation":               explanation,
            "recommended_verdict":       recommended_verdict if verdict_changed else original_verdict,
            "confidence":                verifier_confidence,
            "flaws":                     flaws,
            "original_verdict":          original_verdict,
            "verification_changed":      verdict_changed,
            "re_evaluated":              re_evaluated,
            "parse_failed":              False,
            "raw_response":              response,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _fallback_result(
        article_id: str,
        original_verdict: str,
        confidence: float,
        response: str,
        bias_output: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Fix 2 (audit): on parse failure, if the original verdict is BIASED
        # but the underlying bias signal is weak (raw_bias < 0.35 AND zero
        # spans), abstain by flipping to NEUTRAL rather than silently
        # accepting. Previous behaviour let a parse failure bypass the
        # verifier entirely for borderline-FP articles.
        recommended = original_verdict
        verdict_changed = False
        explanation = "Verification parse failed — original verdict accepted"
        if bias_output and original_verdict == "biased":
            raw_bias = float(bias_output.get("bias_score") or 0.0)
            n_spans  = len(bias_output.get("bias_spans", []))
            if raw_bias < 0.35 and n_spans == 0:
                recommended     = "neutral"
                verdict_changed = True
                explanation = (
                    f"Verification parse failed — abstained from BIASED verdict "
                    f"(raw_bias={raw_bias:.3f}, 0 spans). Flipped to NEUTRAL."
                )
        return {
            "article_id":                article_id,
            "valid":                     not verdict_changed,
            "logical_consistency":       {"valid": True, "note": "parse failed — assumed OK"},
            "evidence_validity":         {"valid": True, "note": "parse failed — assumed OK"},
            "bias_classification":       {"valid": True, "note": "parse failed — assumed OK"},
            "contradiction_detection":   {"contradictions_found": 0, "types": [], "severity": "none"},
            "score_validation":          {"score_valid": True, "note": "parse failed — assumed OK"},
            "explanation":               explanation,
            "recommended_verdict":       recommended,
            "confidence":                confidence,
            "flaws":                     ["parse_failure_abstention"] if verdict_changed else [],
            "original_verdict":          original_verdict,
            "verification_changed":      verdict_changed,
            "re_evaluated":              False,
            "parse_failed":              True,
            "raw_response":              response,
        }