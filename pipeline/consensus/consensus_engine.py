"""
Consensus Engine — Upgraded Aggregator with Debate Integration

Replaces the original ConsensusAgent with:
  • Integration with AgentDebate module for conflict resolution
  • Structured JSON output from all upstream agents
  • Improved calibration using span evidence counts
  • Dual-model verification support
  • Full audit trail of the consensus process
"""
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

sys.path.append(str(Path(__file__).parent.parent))
from utils.common import extract_json_from_text, setup_logger
from pipeline.debate.agent_debate import AgentDebate, identify_conflicts
# Learned-consensus gate (opt-in). Imported at module level so the
# type hint on __init__ works without a string forward ref.
from pipeline.consensus.learned_consensus import (
    LearnedConsensus,
    BIASED as _LC_BIASED,
    NEUTRAL as _LC_NEUTRAL,
    DEBATE as _LC_DEBATE,
)

# ── Thresholds ─────────────────────────────────────────────────────────────────
# Fast-path fires only on very strong / very clear signals.
# Cases in the DEBATE_ZONE trigger the agent debate module instead.
# Iter-2 Fix J: 0.75 → 0.82. Many BABE borderline FPs scored combined=0.77-0.81
# (e.g. 02499, 02508, 02513) and took the fast-path without ever reaching SAD.
# Raising the bar routes more articles through the debate module where the
# iter-2 SAD gate (biased<0.50 OR uncertain dominates) can rescue neutrals.
COMBINED_BIAS_THRESHOLD  = 0.82
SCORECARD_BIAS_THRESHOLD = 0.75   # kept (scorecard path now also requires bias_score≥0.50 — Fix H)
DETECTION_BIAS_THRESHOLD = 0.70   # kept
# ANALYSIS_APPENDIX §7.7 / Patch E: raised from 0.15 to 0.35 to match the
# post-calibration bias_score scale. BiasAgent's minimum calibrated score for
# neutral articles is ~0.25–0.30 (stuck-at-0.82 → calibrated via evidence),
# so the previous 0.15 ceiling made the neutral fast-path unreachable.
NEUTRAL_CEILING          = 0.35
SPAN_WEIGHT              = 0.15   # bonus per validated bias_span

# Borderline range: debate always runs here (0.35 ≤ blended_score < 0.82)
# Iter-2 Fix J: widened upper bound from 0.75 to 0.82 to match the new
# COMBINED_BIAS_THRESHOLD so scores in the raised gap still route to debate.
DEBATE_ZONE_LOW          = 0.35
DEBATE_ZONE_HIGH         = 0.82

MBIB_CATEGORIES = {
    "biased_language",
    "framing_bias",
    "unsupported_claim",
    "selective_presentation",
}


# ── Standalone weighted consensus formula ─────────────────────────────

def weighted_consensus(agent_outputs: "List[Dict]") -> float:
    """
    Explicit confidence-weighted consensus formula.

    Implements:
        final_score = Σ(weight_i × confidence_i × bias_score_i) / Σ(weight_i × confidence_i)

    Each agent contributes proportionally to:
      (a) its assigned weight (reflecting reliability/role)
      (b) its expressed confidence in the current prediction

    This is stronger than static majority vote for research purposes because:
      - Uncertain agents (low confidence) contribute less to the final decision
      - Confident, evidence-backed agents drive the consensus
      - Weights encode architectural knowledge about agent quality

    Args:
        agent_outputs: list of dicts, each with:
            "confidence" : float (0–1)
            "bias_score" : float (0–1, or None)
            "weight"     : float (optional; defaults to equal weight)

    Returns:
        float weighted consensus score in [0.0, 1.0]
    """
    if not agent_outputs:
        return 0.0

    total_weight  = 0.0
    weighted_sum  = 0.0

    for out in agent_outputs:
        w     = float(out.get("weight", 1.0 / len(agent_outputs)))
        conf  = float(out.get("confidence", 0.5))
        bs    = out.get("bias_score")
        score = float(bs) if bs is not None else 0.0

        effective_weight = w * conf
        weighted_sum    += effective_weight * score
        total_weight    += effective_weight

    if total_weight == 0:
        return 0.0
    return round(min(weighted_sum / total_weight, 1.0), 4)


class ConsensusEngine:
    """
    Multi-signal consensus aggregator with integrated debate module.

    Decision flow:
      1. Fast-path rule checks (strong/clear signals)
      2. Agent debate for ambiguous / conflicting signals
      3. Calibrated confidence computation
      4. Structured output with full audit trail
    """

    def __init__(self, debate: Optional[AgentDebate] = None,
                 learned: Optional[LearnedConsensus] = None,
                 logger=None):
        """
        Args:
            debate   — optional AgentDebate module for Path C.
            learned  — optional LearnedConsensus gate. When provided, the
                       learned P(biased) with its learned ``(p_low, p_high)``
                       thresholds REPLACES the hand-tuned strong-biased
                       fast-path and the hand-tuned debate-routing band.
                       The Tier-A / Tier-B hard neutral veto still runs
                       first (precision guard) and the single-agent
                       short-circuit still runs for the ablation.
        """
        self.debate  = debate
        self.learned = learned
        self.logger  = logger or setup_logger("ConsensusEngine")
        if learned is not None:
            self.logger.info(
                f"ConsensusEngine: learned gate ACTIVE "
                f"(p_low={learned.p_low:.2f}, p_high={learned.p_high:.2f})"
            )

    # ── Score helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _combined_score(bias_score: float, overall_score: float) -> float:
        return round(0.5 * bias_score + 0.5 * overall_score, 3)

    @staticmethod
    def _confidence_weighted_score(
        bias_output: Dict, evidence_output: Dict, framing_output: Dict,
        scoring_output: Dict,
    ) -> float:
        """
        Confidence-weighted consensus formula.

        final_score = Σ(weight_i × confidence_i × decision_i)

        Where decision_i = 1 if agent_i predicts biased, else 0.
        Weights: bias=0.40, evidence=0.30, framing=0.30

        This calibrates the final score by each agent's expressed certainty,
        not just its binary vote — stronger signals get proportionally more weight.
        """
        # Bias agent component
        bias_conf    = float(bias_output.get("confidence") or bias_output.get("bias_score") or 0.0)
        bias_det     = 1.0 if (bias_output.get("bias_detected") or bias_output.get("is_biased")) else 0.0
        bias_comp    = 0.40 * bias_conf * bias_det

        # Evidence agent component
        n_evidence   = len(evidence_output.get("biased_phrases", [])) +                        len(evidence_output.get("unsupported_claims", []))
        ev_conf      = float(evidence_output.get("confidence", 0.5))
        ev_det       = 1.0 if n_evidence >= 1 else 0.0
        evidence_comp = 0.30 * ev_conf * ev_det

        # Framing agent component — ANALYSIS_APPENDIX §7.10 / Patch D
        # Same calibration as agent-agreement vote: abstain on parse failure,
        # require lean AND adequate confidence to fire.
        fr_conf      = float(framing_output.get("confidence", 0.5))
        if fr_conf == 0.0 or framing_output.get("parse_failed"):
            fr_det = 0.0
        else:
            us_them = framing_output.get("language_analysis", {}).get("us_them", False)
            lean    = framing_output.get("ideological_lean", "unclear")
            fr_det  = 1.0 if (
                (lean in ("left", "right") and fr_conf >= 0.70)
                or (us_them and lean in ("left", "right") and fr_conf >= 0.75)
            ) else 0.0
        framing_comp = 0.30 * fr_conf * fr_det

        return round(min(bias_comp + evidence_comp + framing_comp, 1.0), 4)

    @staticmethod
    def _span_bonus(bias_spans: List[Dict]) -> float:
        """Extra score contribution from validated bias spans."""
        high_conf_spans = [s for s in bias_spans if float(s.get("confidence", 0)) >= 0.6]
        return min(len(high_conf_spans) * SPAN_WEIGHT, 0.30)

    @staticmethod
    def _calibrate_confidence(
        raw_confidence: float,
        agent_agreement: float,
        evidence_count: int,
        scorecard_score: float = 0.0,
        span_count: int = 0,
    ) -> float:
        if scorecard_score >= SCORECARD_BIAS_THRESHOLD or span_count >= 2:
            evidence_strength = 0.75
        else:
            evidence_strength = {0: 0.20, 1: 0.45, 2: 0.65}.get(
                min(evidence_count, 2), 0.85
            )
        calibrated = agent_agreement * evidence_strength
        blended    = (calibrated + raw_confidence) / 2.0
        if agent_agreement < 0.70:
            blended = min(blended, 0.60)
        return round(max(0.0, min(1.0, blended)), 3)

    @staticmethod
    def _normalize_agreement(value: float) -> float:
        if value > 1.0:
            value = value / 100.0
        return max(0.0, min(1.0, value))

    # ── v5.4 Phase 2 — Per-agent voting with metacognitive ABSTAIN ────────────
    #
    # Each voter returns 1 (biased), 0 (neutral), or None (abstain). Abstentions
    # are EXCLUDED from both the numerator and denominator of agreement, so a
    # 3B-model parse failure no longer dilutes the verdict.
    #
    # Motivation (v5.3 diagnostics): FramingAgent + EvidenceAgent run on
    # llama3.2:3b which emits spurious signals on ~30% of neutral BABE sentences.
    # Previously these votes were forced to 0/1 and always counted. Now a low-
    # confidence or parse-failed agent says "I don't know" and its vote is
    # removed from the agreement calculation.

    @staticmethod
    def _bias_vote(bias_det: Dict) -> int:
        """BiasAgent (llama3.1:8b ×3 SC) — authoritative, always votes."""
        return 1 if (bias_det.get("bias_detected") or bias_det.get("is_biased")) else 0

    @staticmethod
    def _evidence_vote(evidence: Dict, bias_spans: List[Dict]) -> Optional[int]:
        """EvidenceAgent vote with cross-validation against BiasAgent spans.

        v5.4 Fix 3: phrases now only count toward a BIASED vote if they OVERLAP
        with a BiasAgent span OR are flagged evidence_strength="strong". This
        kills the 3B model's 1-2 spurious-phrase noise on neutral content
        without raising the global phrase-count threshold (which previously
        made the vote insensitive to genuinely moderate evidence).

        Returns:
            1  — enough cross-validated evidence to vote BIASED
            0  — evidence was examined and does not support BIASED
            None — EvidenceAgent parse failed / skipped (ABSTAIN)
        """
        if evidence.get("parse_failed") or evidence.get("skipped"):
            return None

        bias_span_texts = [
            (s.get("text", "") or s.get("span", "") or "").lower().strip()
            for s in (bias_spans or [])
            if s.get("text") or s.get("span")
        ]
        bias_span_texts = [t for t in bias_span_texts if t]

        def _phrase_supported(phrase: Dict) -> bool:
            # "strong" evidence bypasses the overlap check
            if str(phrase.get("evidence_strength", "")).lower() == "strong":
                return True
            ptext = (phrase.get("phrase") or phrase.get("text") or "").lower().strip()
            if not ptext:
                return False
            # Accept if the phrase matches ANY bias span (either direction of
            # containment) — short span text may be inside a longer phrase
            # and vice versa.
            return any(ptext in bt or bt in ptext for bt in bias_span_texts)

        biased_phrases = evidence.get("biased_phrases", []) or []
        supported = [p for p in biased_phrases if _phrase_supported(p)]
        n_supported   = len(supported)
        n_unsupported = len(biased_phrases) - n_supported
        n_loaded      = len(evidence.get("loaded_terms", []) or [])
        n_claims      = len(evidence.get("unsupported_claims", []) or [])

        # BIASED vote when cross-validated evidence accumulates
        if (
            n_supported >= 2
            or n_claims   >= 1
            or n_loaded   >= 4
        ):
            return 1

        # Examined and confidently nothing: NEUTRAL vote
        if (
            len(biased_phrases) == 0
            and n_loaded <= 1
            and n_claims  == 0
        ):
            return 0

        # Spurious-only signal: ≤1 supported phrase, 2-3 unsupported phrases,
        # or 2-3 loaded terms with no bias-span backing. Agent cannot
        # distinguish — ABSTAIN rather than contribute noise.
        if n_supported <= 1 and (n_unsupported >= 1 or 2 <= n_loaded <= 3):
            return None

        return 0

    @staticmethod
    def _framing_vote(framing: Dict) -> Optional[int]:
        """FramingAgent vote with explicit ABSTAIN state.

        v5.4 Fix 2: previously a parse failure was forced to ``framing_biased =
        False`` which cast a phantom NEUTRAL vote and reduced agent_agreement
        even when BiasAgent and FramingAgent really agreed. Now a parse
        failure / low-confidence output returns None (ABSTAIN) and is excluded
        from agreement entirely.
        """
        if framing.get("parse_failed") or framing.get("skipped"):
            return None
        fr_conf = float(framing.get("confidence", 0.5) or 0.0)
        if fr_conf == 0.0:
            return None
        # Require high confidence for a BIASED vote to clear the 3B noise floor
        favored = framing.get("perspective_bias", {}).get("favored", "")
        us_them = framing.get("language_analysis", {}).get("us_them", False)
        lean    = framing.get("ideological_lean", "unclear")
        if fr_conf < 0.60:
            return None   # low-confidence — agent is guessing
        framing_biased = (
            (lean in ("left", "right") and fr_conf >= 0.70)
            or (us_them and lean in ("left", "right") and fr_conf >= 0.75)
            or (
                bool(favored)
                and favored.lower() not in ("none", "balanced", "")
                and lean in ("left", "right")
                and fr_conf >= 0.70
            )
        )
        if framing_biased:
            return 1
        # Confident NEUTRAL: lean is unambiguously center/none AND not us_them
        if (lean in ("none", "balanced", "center", "unclear")
                and not us_them
                and fr_conf >= 0.65):
            return 0
        # Mid-confidence, inconclusive signals → ABSTAIN
        return None

    @staticmethod
    def _scoring_vote(scoring: Dict) -> int:
        """ScoringAgent vote — always votes based on the aggregated scorecard."""
        return 1 if float(scoring.get("overall_bias_score", 0.0) or 0.0) >= SCORECARD_BIAS_THRESHOLD else 0

    @staticmethod
    def _compute_agent_agreement(
        bias_det: Dict, evidence: Dict, framing: Dict, scoring: Dict
    ) -> float:
        """Agreement = fraction of NON-ABSTAINING agents on the majority side.

        Abstentions (returned as ``None`` by per-agent vote helpers) are
        excluded from both numerator and denominator.
        """
        bias_spans = bias_det.get("bias_spans", []) or []
        raw_votes = [
            ConsensusEngine._bias_vote(bias_det),
            ConsensusEngine._evidence_vote(evidence, bias_spans),
            ConsensusEngine._framing_vote(framing),
            ConsensusEngine._scoring_vote(scoring),
        ]
        votes = [v for v in raw_votes if v is not None]
        if not votes:
            return 1.0   # vacuous agreement — no voters contributed

        majority = round(sum(votes) / len(votes))
        agreeing = sum(1 for v in votes if v == majority)
        return round(agreeing / len(votes), 2)

    @staticmethod
    def _framing_bias_detected(bias_det: Dict, framing: Dict) -> bool:
        mbib_cats = bias_det.get("mbib_categories", [])
        if "framing_bias" in mbib_cats or "biased_language" in mbib_cats:
            return True
        favored = framing.get("perspective_bias", {}).get("favored", "")
        if favored and favored.lower() not in ("none", "balanced", ""):
            return True
        lean = framing.get("ideological_lean", "unclear")
        return lean in ("left", "right")

    # ── Result builders ───────────────────────────────────────────────────────

    @staticmethod
    def _make_result(
        article_id: str,
        final_verdict: str,
        confidence: float,
        agent_agreement: float,
        reasoning: str,
        explanation: str,
        key_evidence: List[str],
        rule_based: bool,
        debate_metadata: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        result = {
            "article_id":          article_id,
            "final_verdict":       final_verdict,
            "confidence":          confidence,
            "agent_agreement":     agent_agreement,
            "reasoning":           reasoning,
            "key_evidence":        key_evidence,
            "verdict_explanation": explanation,
            "rule_based":          rule_based,
        }
        if debate_metadata:
            result["debate"] = debate_metadata
        return result

    # ── Main aggregation ──────────────────────────────────────────────────────

    def aggregate(
        self,
        article_text: str,
        article_id:   str,
        bias_output:  Dict,
        evidence_output: Dict,
        framing_output:  Dict,
        scoring_output:  Dict,
        skip_debate: bool = False,
    ) -> Dict[str, Any]:
        """
        Aggregate all agent outputs into a final consensus verdict.

        Includes:
          - Span-aware scoring
          - Agent debate for conflict resolution
          - Full audit trail
        """
        # ── Structural fix: single-agent short-circuit ─────────────────────
        # If evidence and framing are stubbed (ablation: skip_evidence &
        # skip_framing & skip_debate) then the downstream fallbacks all require
        # ≥2 agent votes and would force NEUTRAL regardless of BiasAgent's
        # opinion. Detect the ablation and base the verdict directly on
        # BiasAgent + ScoringAgent.
        if (skip_debate
                and evidence_output.get("skipped")
                and framing_output.get("skipped")):
            bs = float(bias_output.get("bias_score") or 0.0)
            sc = float(scoring_output.get("overall_bias_score", bs))
            combined_sa = 0.5 * bs + 0.5 * sc
            verdict_sa = "biased" if combined_sa >= 0.50 else "neutral"
            conf_sa = max(0.5, min(0.95, combined_sa))
            self.logger.info(
                f"[{article_id}] ConsensusEngine: SINGLE-AGENT MODE "
                f"(bias={bs:.3f}, scorecard={sc:.3f}, combined={combined_sa:.3f}) "
                f"→ {verdict_sa.upper()}"
            )
            return self._make_result(
                article_id, verdict_sa, round(conf_sa, 3),
                1.0,   # agent_agreement is vacuously 1.0 with one agent
                reasoning=f"Single-agent mode: BiasAgent bias_score={bs:.3f}, scorecard={sc:.3f}",
                explanation=f"Ablation single_agent: combined={combined_sa:.3f} >= 0.50 → {verdict_sa}",
                key_evidence=[f"Bias Score: {bs:.3f}", f"Scorecard: {sc:.3f}"],
                rule_based=True,
            )

        bias_score    = float(bias_output.get("bias_score") or bias_output.get("confidence") or 0.0)
        num_phrases   = len(evidence_output.get("biased_phrases", []))
        num_loaded    = len(evidence_output.get("loaded_terms", []))
        num_claims    = len(evidence_output.get("unsupported_claims", []))
        overall_score = float(scoring_output.get("overall_bias_score", bias_score))
        us_them       = framing_output.get("language_analysis", {}).get("us_them", False)
        evidence_count = num_phrases + num_claims
        bias_spans     = bias_output.get("bias_spans", [])
        span_bonus     = self._span_bonus(bias_spans)

        combined           = self._combined_score(bias_score, overall_score) + span_bonus
        combined           = min(combined, 1.0)
        # confidence-weighted score for calibrated decision
        conf_weighted      = self._confidence_weighted_score(
            bias_output, evidence_output, framing_output, scoring_output
        )
        # Blend static combined with confidence-weighted for final decision signal
        blended_score      = round(0.6 * combined + 0.4 * conf_weighted, 4)

        agent_agreement = self._compute_agent_agreement(
            bias_output, evidence_output, framing_output, scoring_output
        )

        self.logger.info(
            f"[{article_id}] ConsensusEngine: "
            f"bias={bias_score:.2f} scorecard={overall_score:.2f} "
            f"combined={combined:.2f} conf_weighted={conf_weighted:.2f} "
            f"blended={blended_score:.2f} spans={len(bias_spans)} "
            f"span_bonus={span_bonus:.2f} agreement={agent_agreement:.0%}"
        )

        # ── LLM-CAPACITY-AWARE HARD NEUTRAL VETO (v5.3) ────────────────────
        #
        # Rationale (tuned to actual LLM assignments — see config.MODELS):
        #   • BiasAgent runs llama3.1:8b with 3-pass SELF-CONSISTENCY and the
        #     tightest prompt → this is the system's authoritative signal.
        #   • EvidenceAgent + FramingAgent run llama3.2:3b (3B!) → prone to
        #     default over-triggering (us_them=true, spurious phrases). Their
        #     signals should NEVER override a confident 8B BiasAgent neutral.
        #
        # 8B-model empirical noise floor: when llama3.1:8b sees genuinely
        # neutral content it clusters bias_score at 0.09-0.25 (never exactly 0).
        # Scores ≥ 0.30 start indicating real signal. We therefore set the veto
        # threshold at 0.25 (strictly inside the noise floor) but ALSO require
        # self-consistency agreement so a single outlier pass cannot trigger it.
        #
        # Tiered veto logic — any tier fires ⇒ NEUTRAL:
        #   Tier A (strongest): bias_score<0.25, ≥2/3 self-consistency agreement,
        #                       no high-confidence spans (conf ≥ 0.6)
        #   Tier B (absolute floor): bias_score<0.15 AND no spans at all
        #                       (below any plausible 8B-model bias signal)
        hc_spans = [s for s in bias_spans if float(s.get("confidence", 0)) >= 0.6]
        n_hc_spans = len(hc_spans)
        sc_meta = bias_output.get("self_consistency", {}) or {}
        # self_consistency.positive_votes = # of passes that voted BIASED.
        # Agreement-toward-NEUTRAL = (runs - positive_votes) / runs.
        sc_runs = int(sc_meta.get("runs", 3) or 3)
        sc_pos_votes = int(sc_meta.get("positive_votes", 0) or 0)
        neutral_agreement = (sc_runs - sc_pos_votes) / max(sc_runs, 1)

        tier_a = (
            bias_score < 0.25
            and n_hc_spans == 0
            and neutral_agreement >= 0.67   # ≥2/3 passes agreed NEUTRAL
        )
        tier_b = bias_score < 0.15 and len(bias_spans) == 0

        if tier_a or tier_b:
            tier_name = "TIER-A (8B self-consistency)" if tier_a else "TIER-B (below noise floor)"
            self.logger.info(
                f"[{article_id}] ConsensusEngine: HARD NEUTRAL VETO — {tier_name} "
                f"(bias={bias_score:.2f}, spans={len(bias_spans)}, "
                f"hc_spans={n_hc_spans}, sc_neutral_agreement={neutral_agreement:.2f})"
            )
            conf = self._calibrate_confidence(0.90, agent_agreement, evidence_count)
            return self._make_result(
                article_id, "neutral", conf, agent_agreement,
                reasoning=(
                    f"BiasAgent (llama3.1:8b ×3) confidently neutral: "
                    f"bias_score={bias_score:.2f}, "
                    f"{sc_runs - sc_pos_votes}/{sc_runs} passes agree NEUTRAL, "
                    f"{n_hc_spans} high-confidence spans. "
                    "3B-model signals from Evidence/Framing cannot override this."
                ),
                explanation=f"Hard neutral veto — {tier_name}.",
                key_evidence=[
                    f"Bias Score: {bias_score:.2f}",
                    f"Self-consistency (NEUTRAL): "
                    f"{sc_runs - sc_pos_votes}/{sc_runs} passes",
                    f"High-confidence spans: {n_hc_spans}",
                ],
                rule_based=True,
            )

        # ══════════════════════════════════════════════════════════════════
        # v5.4 Phase 3 — SIMPLIFIED 3-PATH CONSENSUS
        # ══════════════════════════════════════════════════════════════════
        # Replaces the previous 7-path fast-path/veto/guard structure with:
        #
        #   Path A: HARD NEUTRAL VETO          — fires above (Tier-A / Tier-B)
        #   Path B: STRONG BIASED fast-path    — precision-maximizing
        #   Path C: DEBATE (everything else)   — all ambiguous cases
        #
        # Removed paths (superseded):
        #   • Combined-threshold fast-path          (signals_misaligned patches
        #                                            proved most signals were
        #                                            noisy when only combined
        #                                            fired)
        #   • Scorecard-alone fast-path             (circularly coupled to
        #                                            BiasAgent, ~0 new info)
        #   • Detection+framing fast-path           (FramingAgent noise at 3B
        #                                            made this FP-heavy)
        #   • Clearly-neutral fast-path             (subsumed by Tier-A veto)
        #   • Precision-guard fast-path             (subsumed by stricter
        #                                            strong-biased rule below)
        #   • Disagreement-routed debate override   (merged into default
        #                                            debate path — a single
        #                                            agent_agreement threshold
        #                                            decided both)
        #
        # Compute per-agent votes ONCE here (with abstain-awareness) so the
        # strong-biased fast-path can cross-validate without recomputing.
        bias_vote_val     = self._bias_vote(bias_output)
        evidence_vote_val = self._evidence_vote(evidence_output, bias_spans)
        framing_vote_val  = self._framing_vote(framing_output)
        n_secondary_biased = int(evidence_vote_val == 1) + int(framing_vote_val == 1)
        self.logger.info(
            f"[{article_id}] ConsensusEngine: votes → "
            f"bias={bias_vote_val}, "
            f"evidence={'ABSTAIN' if evidence_vote_val is None else evidence_vote_val}, "
            f"framing={'ABSTAIN'  if framing_vote_val  is None else framing_vote_val}"
        )

        # ── Path B′: LEARNED GATE (opt-in) ────────────────────────────────
        # When a trained LearnedConsensus classifier is attached, it
        # supersedes BOTH the hand-tuned strong-biased fast-path AND the
        # debate-routing band. The model outputs a calibrated P(biased)
        # and returns one of three bands:
        #   "biased"  — fast-path BIASED, skip debate
        #   "neutral" — fast-path NEUTRAL, skip debate
        #   "debate"  — ambiguous, fall through to Path C (debate)
        #
        # Thresholds ``(p_low, p_high)`` were chosen on a held-out CV fold
        # to maximise macro-F1 subject to coverage >= 40%, which is a
        # principled replacement for the six hand-tuned threshold dials
        # (``COMBINED_BIAS_THRESHOLD``, ``SCORECARD_BIAS_THRESHOLD``,
        # ``DETECTION_BIAS_THRESHOLD``, ``NEUTRAL_CEILING``, ``SPAN_WEIGHT``,
        # ``DEBATE_ZONE_{LOW,HIGH}``).
        if self.learned is not None:
            lg_band, lg_p, lg_features = self.learned.decide_from_agents(
                bias_output, evidence_output, framing_output, scoring_output
            )
            self.logger.info(
                f"[{article_id}] LearnedConsensus: P(biased)={lg_p:.3f} "
                f"→ band={lg_band} "
                f"(p_low={self.learned.p_low:.2f}, "
                f"p_high={self.learned.p_high:.2f})"
            )
            if lg_band == _LC_BIASED:
                conf = self._calibrate_confidence(
                    raw_confidence=lg_p,
                    agent_agreement=agent_agreement,
                    evidence_count=evidence_count,
                    scorecard_score=overall_score,
                    span_count=len(bias_spans),
                )
                return self._make_result(
                    article_id, "biased", conf, agent_agreement,
                    reasoning=(
                        f"Learned consensus P(biased)={lg_p:.3f} "
                        f">= p_high={self.learned.p_high:.2f}. "
                        f"bias_score={bias_score:.2f}, "
                        f"hc_spans={n_hc_spans}, "
                        f"secondary_biased={n_secondary_biased}/2."
                    ),
                    explanation=(
                        f"Learned consensus fast-path (BIASED): "
                        f"P={lg_p:.3f} >= {self.learned.p_high:.2f}."
                    ),
                    key_evidence=[
                        f"P(biased): {lg_p:.3f}",
                        f"Bias Score: {bias_score:.2f}",
                        f"High-confidence spans: {n_hc_spans}",
                    ],
                    rule_based=False,     # learned, not hand-coded
                )
            if lg_band == _LC_NEUTRAL:
                conf = self._calibrate_confidence(
                    raw_confidence=1.0 - lg_p,
                    agent_agreement=agent_agreement,
                    evidence_count=evidence_count,
                    scorecard_score=overall_score,
                    span_count=len(bias_spans),
                )
                return self._make_result(
                    article_id, "neutral", conf, agent_agreement,
                    reasoning=(
                        f"Learned consensus P(biased)={lg_p:.3f} "
                        f"<= p_low={self.learned.p_low:.2f}. "
                        f"Secondary-agent noise insufficient to flip verdict."
                    ),
                    explanation=(
                        f"Learned consensus fast-path (NEUTRAL): "
                        f"P={lg_p:.3f} <= {self.learned.p_low:.2f}."
                    ),
                    key_evidence=[
                        f"P(biased): {lg_p:.3f}",
                        f"Bias Score: {bias_score:.2f}",
                    ],
                    rule_based=False,
                )
            # lg_band == DEBATE → fall through to Path C below
            # (but preserve the P value in the debate metadata downstream)

        # ── Path B: STRONG BIASED fast-path (precision-maximizing) ────────
        # Hand-tuned fallback when no learned gate is attached. Fires only when:
        #   • BiasAgent (8B, ×3 SC) says biased with high score (≥ 0.70)
        #   • ≥ 2 high-confidence spans (≥0.6) were found
        #   • ≥ 1 non-abstaining secondary agent (Evidence OR Framing) CONFIRMS
        strong_biased = (
            self.learned is None
            and bias_score >= 0.70
            and n_hc_spans >= 2
            and bias_vote_val == 1
            and n_secondary_biased >= 1
        )
        if strong_biased:
            conf = self._calibrate_confidence(
                raw_confidence=min(0.70 + 0.25 * bias_score, 0.95),
                agent_agreement=agent_agreement,
                evidence_count=evidence_count,
                scorecard_score=overall_score,
                span_count=len(bias_spans),
            )
            self.logger.info(
                f"[{article_id}] ConsensusEngine: STRONG-BIASED fast-path "
                f"(bias={bias_score:.2f}, hc_spans={n_hc_spans}, "
                f"secondary_biased={n_secondary_biased}/2)"
            )
            return self._make_result(
                article_id, "biased", conf, agent_agreement,
                reasoning=(
                    f"BiasAgent (llama3.1:8b ×3) bias_score={bias_score:.2f} with "
                    f"{n_hc_spans} high-confidence spans, confirmed by "
                    f"{n_secondary_biased} secondary agent(s)."
                ),
                explanation=(
                    "Strong-biased fast-path: BiasAgent + ≥1 cross-validating "
                    "secondary agent. All weaker signals route to debate."
                ),
                key_evidence=[
                    f"Bias Score: {bias_score:.2f}",
                    f"High-confidence spans: {n_hc_spans}",
                    f"Evidence vote: {evidence_vote_val}",
                    f"Framing vote: {framing_vote_val}",
                ],
                rule_based=True,
            )

        # ── Path C: DEBATE — all remaining cases ──────────────────────────
        # Every article that survived Tier-A/Tier-B veto and didn't hit the
        # strong-biased fast-path is ambiguous by construction. Send it to
        # the full multi-agent debate. Fallback to weighted majority vote
        # only when the debate module is unavailable or has been disabled
        # via the ablation flag.
        if self.debate and not skip_debate:
            self.logger.info(
                f"[{article_id}] ConsensusEngine: PATH C — routing to debate "
                f"(bias={bias_score:.2f}, hc_spans={n_hc_spans}, "
                f"agreement={agent_agreement:.0%}, blended={blended_score:.2f})"
            )
            debate_result = self.debate.run_debate(
                article_text=article_text,
                bias_output=bias_output,
                evidence_output=evidence_output,
                framing_output=framing_output,
                article_id=article_id,
            )
            final_verdict    = debate_result.final_verdict
            final_confidence = self._calibrate_confidence(
                debate_result.confidence,
                debate_result.agent_agreement,
                evidence_count,
                scorecard_score=overall_score,
                span_count=len(bias_spans),
            )
            debate_meta = {
                "rounds":            debate_result.debate_rounds,
                "conflict_resolved": debate_result.conflict_resolved,
                "positions":         debate_result.positions,
                "agreement":         debate_result.agent_agreement,
            }
            self.logger.info(
                f"[{article_id}] ConsensusEngine: debate resolved → "
                f"verdict={final_verdict}, conf={final_confidence:.3f}"
            )
            return self._make_result(
                article_id, final_verdict, final_confidence,
                debate_result.agent_agreement,
                reasoning=debate_result.reasoning,
                explanation=f"Resolved via agent debate ({debate_result.debate_rounds} round(s)).",
                key_evidence=debate_result.key_evidence,
                rule_based=False,
                debate_metadata=debate_meta,
            )

        # ── Path C fallback: debate disabled → abstain-aware majority vote
        # Only reached when --skip-debate is set (ablation) OR self.debate is
        # None. Uses the same abstain-aware vote helpers as _compute_agent_
        # agreement so this path is consistent with the upstream voting logic.
        raw_votes = [
            bias_vote_val,
            evidence_vote_val,
            framing_vote_val,
            self._scoring_vote(scoring_output),
        ]
        active_votes = [v for v in raw_votes if v is not None]
        if active_votes:
            n_biased    = sum(1 for v in active_votes if v == 1)
            n_neutral   = sum(1 for v in active_votes if v == 0)
            # Tie-break toward NEUTRAL — matches the precision-first design
            # goal (reduce FPs rather than chase marginal recall).
            verdict = "biased" if n_biased > n_neutral else "neutral"
        else:
            verdict, n_biased, n_neutral = "neutral", 0, 0

        conf = self._calibrate_confidence(0.5, agent_agreement, evidence_count, overall_score)
        self.logger.info(
            f"[{article_id}] ConsensusEngine: majority fallback (no debate) "
            f"→ {verdict.upper()} (biased={n_biased}, neutral={n_neutral}, "
            f"abstained={len(raw_votes) - len(active_votes)})"
        )
        return self._make_result(
            article_id, verdict, conf, agent_agreement,
            reasoning=(
                f"Abstain-aware majority vote: {n_biased} biased, "
                f"{n_neutral} neutral, {len(raw_votes) - len(active_votes)} abstained."
            ),
            explanation="Resolved via majority vote (debate unavailable or skipped).",
            key_evidence=[f"Biased votes: {n_biased}", f"Neutral votes: {n_neutral}"],
            rule_based=True,
        )