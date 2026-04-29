"""
Agent Debate Module

Implements a structured debate protocol between agents to resolve conflicts
in bias detection verdicts.

Architecture:
  1. collect_agent_outputs()   — gather structured outputs from all agents
  2. identify_conflicts()      — find disagreements between agent verdicts
  3. resolve_conflicts()       — run a structured debate round
  4. produce_final_decision()  — aggregate into consensus verdict

Each agent argues its position; the arbitrator resolves via weighted reasoning.
"""
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

# ── Agent weight distribution ─────────────────────────────────────
# v5.3: re-weighted to reflect actual LLM capacity (see config.MODELS).
# BiasAgent runs llama3.1:8b ×3 self-consistency passes with the tightest
# prompt — it is empirically 2-3× more reliable than either 3B-model agent.
# The previous 0.40/0.30/0.30 split gave the two 3B agents combined weight
# 0.60, so they could out-vote BiasAgent even when BiasAgent had unanimous
# self-consistency.  New split gives BiasAgent a majority share.
#
#   Agent          | Weight | Model            | Rationale
#   ───────────────|────────|──────────────────|───────────────────────────
#   BiasAgent      |  0.50  | llama3.1:8b ×3   | Authoritative primary detector
#   EvidenceAgent  |  0.25  | llama3.2:3b ×1   | 3B model; prone to spurious phrases
#   FramingAgent   |  0.25  | llama3.2:3b ×1   | 3B model; prone to default us_them
#
# Canonical agent weights — used by SAD scoring (see StructuredArgumentDebate)
# Must match the weights in pipeline/method_formalization.py AGENT_REGISTRY.
AGENT_WEIGHTS: Dict[str, float] = {
    "BiasAgent":     0.50,   # A1 — 8B ×3 self-consistency
    "EvidenceAgent": 0.25,   # A2 — 3B ×1 (discounted for capacity)
    "FramingAgent":  0.25,   # A3 — 3B ×1 (discounted for capacity)
}

WEIGHTED_BIAS_THRESHOLD          = 0.50   # weighted score >= this -> biased verdict
ARGUMENT_QUALITY_BIAS_THRESHOLD  = 0.50   # quality score threshold

# ── Structured Argument Debate (SAD) ──────────────────────────
#
# SAD formalises the debate protocol so that it qualifies as a methodological
# contribution rather than mere engineering.
#
# Each agent submits a structured argument with four fields:
#
#   Claim          — The agent's explicit verdict (biased / neutral / uncertain)
#   Evidence       — Ordered list of supporting spans / phrases
#   Confidence     — Self-reported certainty in [0, 1]
#   Counterargument— Predicted objection the opposing side might raise
#
# Consensus is reached by weighted agreement scoring:
#
#   SAD_score = Σ_i  weight_i × confidence_i × evidence_factor_i
#               ─────────────────────────────────────────────────
#                     Σ_i  weight_i × confidence_i
#
# where evidence_factor_i = min(|evidence_i| / 3, 1.0)
# (capped at 3 items to prevent evidence flooding)

@dataclass
class SADArgument:
    """
    One agent's structured input to the Structured Argument Debate.

    Fields
    ------
    agent_name      : agent identifier
    claim           : explicit verdict — "biased" | "neutral" | "uncertain"
    evidence        : ordered list of supporting spans / phrases (≤ 5 items)
    confidence      : self-reported certainty ∈ [0, 1]
    counterargument : predicted strongest objection the opposing side might raise
    weight          : architectural weight from AGENT_WEIGHTS (set by SAD builder)
    """
    agent_name:      str
    claim:           str            # "biased" | "neutral" | "uncertain"
    evidence:        List[str]      # supporting spans / phrases
    confidence:      float          # ∈ [0, 1]
    counterargument: str            # anticipated objection (currently "" — future extension)
    weight:          float = 1.0    # from AGENT_WEIGHTS

    def evidence_factor(self) -> float:
        """
        Normalise evidence count to [0, 1], polarity-aware.

        For NEUTRAL claims, evidence_factor = 1.0 regardless of count:
        a neutral verdict is an ABSENCE claim — the agent is saying "I looked
        and found nothing", which is a valid argument even with zero supporting
        quotes. Penalising neutral votes for having zero spans lets a single
        over-triggering agent hijack the debate (see FP audit v4: 16/28 FPs
        originated in SAD where BiasAgent's correct neutral vote had w_eff≈0).

        For BIASED / UNCERTAIN claims, the old formula applies (you need
        quotes to accuse — burden of proof):
            0 items → 0.00   (claim is unfounded)
            1 item  → 0.33
            2 items → 0.67
            3+      → 1.00
        """
        if self.claim == "neutral":
            return 1.0
        return round(min(len(self.evidence) / 3.0, 1.0), 4)


class StructuredArgumentDebate:
    """
    Structured Argument Debate (SAD) protocol.

    Replaces the informal majority-vote fallback with a principled
    weighted agreement scoring formula suitable for a methods section.

    Algorithm
    ---------
    Given k agents each submitting an SADArgument:

        1. Compute each agent's effective weight:
               w_eff_i = weight_i × confidence_i × evidence_factor_i

        2. Partition agents by claim:
               S_biased   = { i : claim_i == "biased"  }
               S_neutral  = { i : claim_i == "neutral" }
               S_uncertain= { i : claim_i == "uncertain"}

        3. Compute weighted agreement score for each class:
               score(c) = Σ_{i∈S_c} w_eff_i  /  Σ_i w_eff_i

        4. Final verdict = argmax_c  score(c)
           Tie-break: prefer "uncertain" over a coin flip.

        5. Consensus confidence = score(final_verdict)

    This is logged verbatim so the paper can report:
        "We use weighted agreement scoring where each agent's vote is
        weighted by its architectural weight, self-reported confidence,
        and number of cited evidence items (SAD, §3.2)."
    """

    SAD_BIAS_THRESHOLD = 0.50   # SAD score >= this → biased verdict

    def build_argument(
        self,
        position:       "AgentPosition",
        counterargument: str = "",
    ) -> SADArgument:
        """Wrap an AgentPosition in an SADArgument."""
        w = AGENT_WEIGHTS.get(position.agent_name, 1.0 / 3.0)
        return SADArgument(
            agent_name=position.agent_name,
            claim=position.verdict,
            evidence=position.evidence[:5],
            confidence=position.confidence,
            counterargument=counterargument,
            weight=w,
        )

    def score(self, arguments: List[SADArgument]) -> Dict[str, Any]:
        """
        Run the SAD weighted agreement scoring formula.

        Returns
        -------
        {
            "verdict":    str,            # winning claim
            "confidence": float,          # SAD score of winning claim ∈ [0, 1]
            "class_scores": {             # score for every claim class
                "biased":    float,
                "neutral":   float,
                "uncertain": float,
            },
            "effective_weights": {        # per-agent w_eff
                agent_name: float, ...
            },
            "argument_table": [           # full audit trail (for paper table)
                { "agent", "claim", "confidence", "evidence_n",
                  "evidence_factor", "weight", "w_eff" }, ...
            ],
        }
        """
        if not arguments:
            return {"verdict": "neutral", "confidence": 0.0,
                    "class_scores": {}, "effective_weights": {}, "argument_table": []}

        total_w_eff = 0.0
        class_totals: Dict[str, float] = {"biased": 0.0, "neutral": 0.0, "uncertain": 0.0}
        eff_weights: Dict[str, float]  = {}
        table: List[Dict] = []

        for arg in arguments:
            ef     = arg.evidence_factor()
            w_eff  = round(arg.weight * arg.confidence * ef, 6)
            total_w_eff += w_eff
            claim_key    = arg.claim if arg.claim in class_totals else "uncertain"
            class_totals[claim_key] += w_eff
            eff_weights[arg.agent_name] = w_eff
            table.append({
                "agent":           arg.agent_name,
                "claim":           arg.claim,
                "confidence":      round(arg.confidence, 4),
                "evidence_n":      len(arg.evidence),
                "evidence_factor": ef,
                "weight":          round(arg.weight, 4),
                "w_eff":           w_eff,
            })

        if total_w_eff == 0:
            # All agents returned zero-confidence: fall back to plurality
            counts = {}
            for arg in arguments:
                counts[arg.claim] = counts.get(arg.claim, 0) + 1
            verdict = max(counts, key=counts.get)
            return {"verdict": verdict, "confidence": 0.0,
                    "class_scores": {c: 0.0 for c in class_totals},
                    "effective_weights": eff_weights,
                    "argument_table": table}

        class_scores = {c: round(v / total_w_eff, 4) for c, v in class_totals.items()}

        # Pick winner; tie-break: uncertain < neutral < biased
        winner = max(
            class_scores,
            key=lambda c: (class_scores[c], ["uncertain", "neutral", "biased"].index(c))
        )

        return {
            "verdict":          winner,
            "confidence":       class_scores[winner],
            "class_scores":     class_scores,
            "effective_weights": eff_weights,
            "argument_table":   table,
        }

    def format_argument_table(self, sad_result: Dict) -> str:
        """
        Human-readable argument table for logging / paper appendix.

        Example output
        --------------
        SAD Argument Table
        ─────────────────────────────────────────────────────────────────
        Agent                    Claim      Conf   Ev  EFact  Weight  W_eff
        ─────────────────────────────────────────────────────────────────
        BiasAgent                biased     0.80   3   1.000  0.400   0.3200
        EvidenceAgent            biased     0.70   2   0.667  0.300   0.1400
        FramingAgent             neutral    0.60   1   0.333  0.300   0.0600
        ─────────────────────────────────────────────────────────────────
        SAD Scores → biased=0.785  neutral=0.215  uncertain=0.000
        Final verdict: BIASED  (SAD confidence=0.785)
        """
        lines = [
            "SAD Argument Table",
            "─" * 69,
            f"{'Agent':<28} {'Claim':<10} {'Conf':>6} {'Ev':>4} "
            f"{'EFact':>6} {'Weight':>7} {'W_eff':>8}",
            "─" * 69,
        ]
        for row in sad_result.get("argument_table", []):
            lines.append(
                f"{row['agent']:<28} {row['claim']:<10} "
                f"{row['confidence']:>6.4f} {row['evidence_n']:>4} "
                f"{row['evidence_factor']:>6.3f} {row['weight']:>7.4f} "
                f"{row['w_eff']:>8.4f}"
            )
        cs = sad_result.get("class_scores", {})
        lines += [
            "─" * 69,
            "SAD Scores → " + "  ".join(
                f"{c}={cs.get(c, 0):.3f}" for c in ["biased", "neutral", "uncertain"]
            ),
            f"Final verdict: {sad_result.get('verdict', '?').upper()}"
            f"  (SAD confidence={sad_result.get('confidence', 0):.4f})",
        ]
        return "\n".join(lines)


sys.path.append(str(Path(__file__).parent.parent))
from utils.common import extract_json_from_text, setup_logger
from ollama import Client
import config


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class AgentPosition:
    """A single agent's stance in the debate."""
    agent_name:  str
    verdict:     str          # "biased" | "neutral" | "uncertain"
    confidence:  float
    evidence:    List[str]    # key supporting points
    reasoning:   str


@dataclass
class DebateRound:
    """
    One round of the debate exchange.
    Retained for external tooling / logging; not used by AgentDebate internally.
    """
    round_number: int
    positions:    List[AgentPosition] = field(default_factory=list)
    conflicts:    List[str]           = field(default_factory=list)
    resolution:   Optional[str]       = None


@dataclass
class DebateResult:
    """Final outcome of the debate module."""
    final_verdict:     str
    confidence:        float
    agent_agreement:   float
    debate_rounds:     int
    conflict_resolved: bool
    reasoning:         str
    key_evidence:      List[str]
    positions:         Dict[str, Dict]  # agent_name -> position dict


# ── Conflict detection ────────────────────────────────────────────────────────

def identify_conflicts(positions: List[AgentPosition]) -> List[str]:
    """
    Identify disagreements between agent positions.

    Returns a list of conflict descriptions.
    """
    verdicts = [p.verdict for p in positions]
    unique   = set(verdicts)
    conflicts = []

    if len(unique) > 1:
        biased_agents  = [p.agent_name for p in positions if p.verdict == "biased"]
        neutral_agents = [p.agent_name for p in positions if p.verdict == "neutral"]
        uncertain_agents = [p.agent_name for p in positions if p.verdict == "uncertain"]

        if biased_agents and neutral_agents:
            conflicts.append(
                f"Verdict conflict: {biased_agents} → BIASED vs {neutral_agents} → NEUTRAL"
            )
        if uncertain_agents:
            conflicts.append(
                f"Uncertain agents: {uncertain_agents} could not reach a clear verdict"
            )

    # Confidence spread conflict
    confidences = [p.confidence for p in positions]
    if max(confidences) - min(confidences) > 0.4:
        conflicts.append(
            f"Confidence spread: {min(confidences):.2f}–{max(confidences):.2f} "
            f"(spread > 0.4)"
        )

    return conflicts


# ── Debate class ──────────────────────────────────────────────────────────────

class AgentDebate:
    """
    Orchestrates a structured debate between bias detection agents.

    The debate works as follows:
      Round 1: Each agent presents its verdict and primary evidence.
      Round 2: Agents challenge the weakest opposing argument.
      Resolution: An arbitrator (LLM) synthesizes the debate into a final decision.
    """

    MAX_ROUNDS        = 2   # max arbitration rounds (kept for fallback)
    DEBATE_ROUNDS     = 3   # iterative debate: Round1=claims, Round2=critique, Round3=revised

    def __init__(self, model: str = None, ollama_host: str = None, logger=None):
        self.model       = model or config.MODELS.get("consensus", "llama3.1:8b")
        self.ollama_host = ollama_host or config.OLLAMA_HOST
        _timeout = float(config.PERFORMANCE_CONFIG.get("timeout", 120))
        self.client      = Client(host=self.ollama_host, timeout=_timeout)
        self.logger      = logger or setup_logger("AgentDebate")
        # Match the opt-in JSON-format flag the agents read in BaseAgent.
        # Both arbitration calls below emit JSON, so once the flag is set
        # they can share the same strict-JSON output guarantee.
        self.json_format = (
            "json"
            if config.PERFORMANCE_CONFIG.get("use_ollama_json_format", False)
            else None
        )

    # ── LLM arbitration ───────────────────────────────────────────────────────

    def _arbitrate(self, article_text: str, positions: List[AgentPosition],
                   conflicts: List[str]) -> Dict:
        """
        Use an LLM arbitrator to resolve the debate.

        The arbitrator receives all agent positions and the identified conflicts,
        then produces a final structured verdict.
        """
        positions_text = ""
        for p in positions:
            positions_text += (
                f"\n[{p.agent_name}]\n"
                f"  Verdict:    {p.verdict.upper()} (confidence: {p.confidence:.2f})\n"
                f"  Evidence:   {'; '.join(p.evidence[:3])}\n"
                f"  Reasoning:  {p.reasoning[:200]}\n"
            )

        conflicts_text = "\n".join(f"  - {c}" for c in conflicts) if conflicts else "  None"

        prompt = f"""You are the debate arbitrator for a bias detection system.

ARTICLE (first 600 chars):
{article_text[:600]}

AGENT POSITIONS:
{positions_text}

IDENTIFIED CONFLICTS:
{conflicts_text}

ARBITRATION RULES (burden-of-proof for BIASED claims):
1. Default verdict is NEUTRAL. To return BIASED, at least one agent MUST cite a
   direct QUOTED phrase of loaded/charged/attacking language.
2. If no agent cites a direct loaded-language quote, return NEUTRAL regardless
   of how many agents voted BIASED.
3. Structured bias_spans with character positions and high confidence (≥ 0.70)
   from BiasAgent are the strongest signal — trust them above all else.
4. Factual claims, proper nouns, film/book/place names, academic terms, civic
   commentary, and short personal opinions on non-political topics are NOT bias.
5. "us/them" detection alone is NOT sufficient for BIASED — many neutral
   articles mention two sides (council vs. residents, teams, professions).
6. When genuinely uncertain, default to "neutral" (conservative; FP hurts more
   than FN in this dataset because positive prior is already 59%).

Produce a final verdict by synthesizing all positions.

Return STRICT JSON inside <answer> tags:
{{
  "final_verdict": "biased|neutral|uncertain",
  "confidence": 0.0,
  "agent_agreement": 0.0,
  "reasoning": "synthesis of the debate",
  "key_evidence": ["most compelling evidence items"],
  "conflict_resolved": true,
  "winning_argument": "which agent's argument was most convincing and why"
}}"""

        chat_kwargs = dict(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a fair arbitrator for a bias detection debate. "
                        "Return only valid JSON inside <answer> tags."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.2},
        )
        if self.json_format:
            chat_kwargs["format"] = self.json_format
        try:
            response = self.client.chat(**chat_kwargs)
            raw = response["message"]["content"]
            return extract_json_from_text(raw) or {}
        except Exception as e:
            self.logger.error(f"AgentDebate arbitration error: {e}")
            return {}

    # ── Position builders ─────────────────────────────────────────────────────

    @staticmethod
    def _build_bias_position(bias_output: Dict) -> AgentPosition:
        # Use calibrated bias_score for verdict — more discriminating than raw flag
        bias_score = float(bias_output.get("bias_score") or 0.0)
        if bias_score >= 0.55:
            verdict = "biased"
        elif bias_score >= 0.30:
            verdict = "uncertain"
        else:
            verdict = "neutral"

        evidence = []
        for span in bias_output.get("bias_spans", [])[:3]:
            evidence.append(f"Span: '{span.get('text', '')}' [{span.get('bias_type', '')}]")
        for ev in bias_output.get("evidence", [])[:2]:
            evidence.append(f"Evidence: {ev.get('technique', '')} — {ev.get('quote', '')[:60]}")
        if not evidence:
            evidence = [bias_output.get("reasoning", "No specific evidence")]
        return AgentPosition(
            agent_name="BiasAgent",
            verdict=verdict,
            confidence=float(bias_output.get("confidence", 0.5)),
            evidence=evidence,
            reasoning=bias_output.get("reasoning", ""),
        )

    @staticmethod
    def _build_evidence_position(evidence_output: Dict) -> AgentPosition:
        n_phrases = len(evidence_output.get("biased_phrases", []))
        n_loaded  = len(evidence_output.get("loaded_terms", []))
        n_claims  = len(evidence_output.get("unsupported_claims", []))
        total     = n_phrases + n_loaded + n_claims

        if total >= 3:
            verdict = "biased"
        elif total == 0:
            verdict = "neutral"
        else:
            verdict = "uncertain"

        evidence = [evidence_output.get("evidence_summary", "No summary")]
        for p in evidence_output.get("biased_phrases", [])[:2]:
            evidence.append(f"Biased phrase: '{p.get('quote', '')[:60]}'")
        for c in evidence_output.get("unsupported_claims", [])[:1]:
            evidence.append(f"Unsupported: '{c.get('claim', '')[:60]}'")

        return AgentPosition(
            agent_name="EvidenceAgent",
            verdict=verdict,
            confidence=float(evidence_output.get("confidence", 0.5)),
            evidence=evidence,
            reasoning=(
                f"{n_phrases} biased phrases, {n_loaded} loaded terms, "
                f"{n_claims} unsupported claims"
            ),
        )

    @staticmethod
    def _build_framing_position(framing_output: Dict) -> AgentPosition:
        us_them  = framing_output.get("language_analysis", {}).get("us_them", False)
        favored  = framing_output.get("perspective_bias", {}).get("favored", "")
        lean     = framing_output.get("ideological_lean", "unclear")

        biased_lean = lean in ("left", "right")
        biased_perspective = (
            bool(favored) and favored.lower() not in ("none", "balanced", "")
        )

        # Require at least TWO signals for "biased" — us_them alone is weak
        # (many neutral factual articles have implicit us/them like council vs critics)
        strong_bias = (
            (us_them and biased_lean) or
            (us_them and biased_perspective and lean not in ("center", "unclear", "none")) or
            (biased_lean and biased_perspective)
        )
        if strong_bias:
            verdict = "biased"
        elif us_them or biased_perspective:
            verdict = "uncertain"
        else:
            verdict = "neutral"

        evidence = [framing_output.get("framing_summary", "No summary")]
        if us_them:
            evidence.extend(framing_output.get("us_them_examples", [])[:2])
        for span in framing_output.get("framing_spans", [])[:2]:
            evidence.append(f"Framing span: '{span.get('text', '')[:60]}'")

        return AgentPosition(
            agent_name="FramingAgent",
            verdict=verdict,
            confidence=float(framing_output.get("confidence", 0.5)),
            evidence=evidence,
            reasoning=(
                f"Framing type: {framing_output.get('framing_type', 'N/A')}, "
                f"lean: {lean}, us/them: {us_them}, favored: {favored}"
            ),
        )


    # -- Weighted vote score ---------------------------------------

    @staticmethod
    def _compute_weighted_score(positions: list) -> float:
        """
        Confidence-weighted vote score across agent positions.

        Each agent's vote is weighted by:
          - assigned agent weight (bias=0.50, evidence=0.25, framing=0.25)
          - agent's expressed confidence

        Returns a float in [0.0, 1.0]; >= WEIGHTED_BIAS_THRESHOLD -> biased.
        """
        # v5.3: use canonical module-level AGENT_WEIGHTS (0.50/0.25/0.25)
        # rather than redeclaring — keeps SAD and fallback path consistent.
        total_weight  = 0.0
        weighted_sum  = 0.0
        for p in positions:
            w    = AGENT_WEIGHTS.get(p.agent_name, 1.0 / max(len(positions), 1))
            conf = float(getattr(p, "confidence", 0.5))
            vote = 1.0 if getattr(p, "verdict", "neutral") == "biased" else 0.0
            weighted_sum  += w * conf * vote
            total_weight  += w * conf
        if total_weight == 0:
            return 0.0
        return round(min(weighted_sum / total_weight, 1.0), 4)

    # -- Argument quality scoring ----------------------------------

    @staticmethod
    def _compute_argument_quality_score(
        bias_output: Dict, evidence_output: Dict, framing_output: Dict,
    ) -> float:
        """
        Quality-weighted final score (Debate Improvements).

        final_score =
            0.4 * bias_confidence   (scaled by span quality)
          + 0.3 * evidence_strength (scaled by validated phrase count)
          + 0.3 * framing_strength  (scaled by structural signals)
        """
        # Bias component
        bias_conf  = float(bias_output.get("confidence") or bias_output.get("bias_score") or 0.0)
        bias_spans = bias_output.get("bias_spans", [])
        span_bonus = min(sum(0.05 for s in bias_spans if float(s.get("confidence", 0)) >= 0.6), 0.25)
        bias_component = min(bias_conf + span_bonus, 1.0) * 0.4

        # Evidence component
        n_total = len(evidence_output.get("biased_phrases", [])) + len(evidence_output.get("unsupported_claims", []))
        ev_conf  = float(evidence_output.get("confidence", 0.5))
        ev_qual  = {0: 0.0, 1: 0.3, 2: 0.5}.get(min(n_total, 2), 0.7)
        evidence_component = min(ev_qual, ev_conf) * 0.3

        # Framing component
        us_them = (framing_output.get("us_them_detected", False) or
                   framing_output.get("language_analysis", {}).get("us_them", False))
        lean    = framing_output.get("ideological_lean", "unclear")
        fr_conf = float(framing_output.get("confidence", 0.5))
        fr_sig  = (0.3 if us_them else 0.0) + (0.3 if lean in ("left", "right") else 0.0) +                   (0.2 if len(framing_output.get("framing_spans", [])) >= 2 else 0.0)
        framing_component = min(fr_sig, fr_conf) * 0.3

        return round(min(bias_component + evidence_component + framing_component, 1.0), 4)

    # ── Main debate runner ────────────────────────────────────────────────────


    # ── Multi-round iterative debate (SAD rounds 2 and 3) ───────────────────────

    def _build_critique_prompt(
        self,
        article_text:  str,
        positions:     "List[AgentPosition]",
        round_num:     int,
        prev_reasoning: str = "",
    ) -> str:
        """Build a critique/revision prompt for debate rounds 2 and 3."""
        pos_text = ""
        for p in positions:
            pos_text += (
                f"\n[{p.agent_name}] verdict={p.verdict.upper()} conf={p.confidence:.2f}\n"
                f"  Evidence: {'; '.join(p.evidence[:2])}\n"
                f"  Reasoning: {p.reasoning[:150]}\n"
            )
        # v5.3 fix: the previous prompts primed the LLM toward BIASED —
        # Round 2 asked to "identify the WEAKEST argument" (critique-heavy)
        # and Round 3 asked for a "FINAL verdict" after that critique,
        # which the 8B model systematically commits to BIASED.
        # New prompts: (a) explicit neutral default, (b) burden-of-proof
        # framing, (c) forbid inferring bias from opinionated tone alone.
        action = (
            "Identify arguments that lack concrete evidence — any BIASED claim "
            "without a direct quoted phrase is unsupported"
        ) if round_num == 2 else (
            "Produce a final verdict applying burden-of-proof"
        )
        return f"""You are mediating a debate about bias in the following article.
Round {round_num} of 3 — {action}.
{f"Previous round reasoning: {prev_reasoning[:300]}" if prev_reasoning else ""}

Article (first 500 chars):
{article_text[:500]}

Current Agent Positions:
{pos_text}

CRITICAL RULES FOR ARBITRATION:
  1. Default verdict is NEUTRAL unless at least one agent cites a DIRECT QUOTED
     phrase of loaded / charged / attacking language with high confidence (≥0.70).
  2. Factual statements, proper nouns, film/book titles, academic terms,
     short personal opinions on non-political topics, and civic commentary
     are NOT bias — do not flip to BIASED based on topic alone.
  3. "us/them" detection alone is NOT sufficient for BIASED — many neutral
     articles implicitly mention two sides (council vs. residents, etc.).
  4. If agents disagree and no agent cites a direct loaded-language quote,
     return NEUTRAL with moderate confidence (0.55-0.70).
  5. BiasAgent's bias_score is the single most reliable signal:
     - bias_score < 0.30  → almost certainly NEUTRAL
     - bias_score 0.30-0.55 → uncertain, prefer NEUTRAL unless 2+ agents say BIASED
     - bias_score ≥ 0.55  → likely BIASED

{"Round 2: For each agent claim, note whether it is substantiated by a direct quote. Unsubstantiated BIASED claims should be marked weak." if round_num == 2
 else "Round 3: Based on substantiated claims only, produce your FINAL verdict. When in doubt, return NEUTRAL."}

Return STRICT JSON inside <answer> tags:
{{
  "round": {round_num},
  "critique": {{"strongest_argument": "agent name", "weakest_argument": "agent name", "key_flaw": "explanation"}},
  "revised_verdict": "biased|neutral|uncertain",
  "revised_confidence": 0.0,
  "final_reasoning": "synthesis of all rounds"
}}"""

    def run_debate_rounds(
        self,
        article_text: str,
        positions:    "List[AgentPosition]",
        article_id:   str = "unknown",
        rounds:       int = DEBATE_ROUNDS,
    ) -> Dict:
        """
        Multi-round iterative debate — SAD rounds 2 and 3.

        Round 1: Initial claims (already built from agent positions)
        Round 2: Critique — agents challenge the weakest opposing argument
        Round 3: Revised claims — incorporate critiques, reach final verdict

        Returns:
            {final_verdict, confidence, reasoning, rounds_completed, critiques}
        """
        self.logger.info(f"[{article_id}] AgentDebate: starting {rounds}-round iterative debate")

        prev_reasoning = " | ".join(p.reasoning[:80] for p in positions)
        critiques      = []
        final_result   = {}

        for round_num in range(2, rounds + 1):   # rounds 2 and 3
            prompt   = self._build_critique_prompt(article_text, positions, round_num, prev_reasoning)
            chat_kwargs = dict(
                model=self.model,
                messages=[
                    {"role": "system",
                     "content": "You are a fair debate mediator. Return only valid JSON inside <answer> tags."},
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": 0.2},
            )
            if self.json_format:
                chat_kwargs["format"] = self.json_format
            try:
                response = self.client.chat(**chat_kwargs)
                raw    = response["message"]["content"]
                result = extract_json_from_text(raw) or {}
            except Exception as e:
                self.logger.error(f"[{article_id}] Debate round {round_num} error: {e}")
                result = {}

            if result:
                critiques.append(result)
                prev_reasoning = result.get("final_reasoning", prev_reasoning)
                self.logger.info(
                    f"[{article_id}] Debate round {round_num}: "
                    f"verdict={result.get('revised_verdict','?')} "
                    f"conf={result.get('revised_confidence', 0):.2f}"
                )
                final_result = result

        if final_result:
            return {
                "final_verdict":    final_result.get("revised_verdict", "neutral"),
                "confidence":       float(final_result.get("revised_confidence", 0.5)),
                "reasoning":        final_result.get("final_reasoning", ""),
                "rounds_completed": len(critiques),
                "critiques":        critiques,
            }
        # Fallback to weighted vote
        verdicts = [p.verdict for p in positions]
        dominant = max(set(verdicts), key=verdicts.count)
        conf     = sum(p.confidence for p in positions if p.verdict == dominant) / max(verdicts.count(dominant), 1)
        return {
            "final_verdict":    dominant,
            "confidence":       round(conf, 3),
            "reasoning":        "Multi-round debate failed — fallback to majority vote",
            "rounds_completed": 0,
            "critiques":        [],
        }

    def run_debate(
        self,
        article_text: str,
        bias_output:     Dict,
        evidence_output: Dict,
        framing_output:  Dict,
        article_id:      str = "unknown",
    ) -> DebateResult:
        """
        Run the full debate protocol.

        Steps:
          1. Build initial positions from each agent's structured output.
          2. Identify conflicts between positions.
          3. If conflict exists, run LLM arbitration (up to MAX_ROUNDS).
          4. Produce final decision.
        """
        self.logger.info(f"[{article_id}] AgentDebate: starting debate")

        # Round 1: collect positions
        positions = [
            self._build_bias_position(bias_output),
            self._build_evidence_position(evidence_output),
            self._build_framing_position(framing_output),
        ]

        for p in positions:
            self.logger.info(
                f"[{article_id}] AgentDebate: {p.agent_name} → "
                f"{p.verdict.upper()} (conf={p.confidence:.2f})"
            )

        conflicts = identify_conflicts(positions)
        self.logger.info(
            f"[{article_id}] AgentDebate: {len(conflicts)} conflict(s) detected"
        )
        for c in conflicts:
            self.logger.info(f"[{article_id}]   Conflict: {c}")

        # ── SAD weighted agreement scoring ─────────────────────
        _sad = StructuredArgumentDebate()
        _sad_arguments = [_sad.build_argument(p) for p in positions]
        sad_result    = _sad.score(_sad_arguments)
        sad_verdict   = sad_result["verdict"]
        sad_confidence= sad_result["confidence"]
        class_scores  = sad_result.get("class_scores", {})
        self.logger.info(
            f"[{article_id}] SAD:\n{_sad.format_argument_table(sad_result)}"
        )

        # ── SAD gate (ANALYSIS_APPENDIX §7.5 / Patch C, iter-2 Fix G) ───────
        # When SAD says NOT-BIASED, trust it and skip the iterative 3-round
        # LLM debate. The iterative rounds systematically bias toward BIASED
        # (Round-3 "produce your FINAL verdict" after rounds of bias-focused
        # critique primes the LLM to commit). Iteration 2 loosens the gate:
        #   (a) trust SAD whenever `uncertain` dominates (regardless of conflicts)
        #   (b) raise sad_biased gate 0.30 → 0.50 and drop conflict constraint.
        # babe_test_02500 had sad_biased=0.379, uncertain=0.607, 3 conflicts
        # and was incorrectly routed to iterative debate under the v1 gate.
        sad_biased    = float(class_scores.get("biased", 0.0))
        sad_neutral   = float(class_scores.get("neutral", 0.0))
        sad_uncertain = float(class_scores.get("uncertain", 0.0))
        sad_max_nonbiased = max(sad_neutral, sad_uncertain)
        uncertain_dominates = sad_uncertain > sad_biased and sad_uncertain > sad_neutral
        # v5.3 (FP-audit fix): the old gate required sad_max_nonbiased >= sad_biased,
        # which let borderline cases (e.g. biased=0.48, neutral=0.32) skip the gate
        # and fall into the iterative LLM rounds. Rounds 2/3 systematically prime
        # the LLM toward BIASED (see _build_critique_prompt: "identify the WEAKEST
        # argument" / "produce your FINAL verdict"), producing most v4 debate FPs.
        # New rule: when sad_biased is below the 0.50 threshold we ALWAYS trust
        # SAD — the LLM rounds add noise when the structured signal is already
        # weak. This matches the burden-of-proof philosophy (claims need evidence).
        gate_fires = (sad_biased < 0.50) or uncertain_dominates
        if gate_fires:
            final_v = "neutral" if sad_neutral >= sad_uncertain else "uncertain"
            sad_conf = sad_max_nonbiased
            # Compute agreement against the SAD-chosen verdict.
            same_side = sum(1 for p in positions if p.verdict == final_v)
            sad_agreement = round(same_side / max(len(positions), 1), 2)
            self.logger.info(
                f"[{article_id}] AgentDebate: SAD gate → {final_v.upper()} "
                f"(biased={sad_biased:.3f}, neutral={sad_neutral:.3f}, "
                f"uncertain={sad_uncertain:.3f}, conflicts={len(conflicts)}, "
                f"skipping iterative rounds)"
            )
            return DebateResult(
                final_verdict=final_v,
                confidence=round(sad_conf, 3),
                agent_agreement=sad_agreement,
                debate_rounds=0,
                conflict_resolved=True,
                reasoning=(
                    f"SAD gate: biased={sad_biased:.3f}, neutral={sad_neutral:.3f}, "
                    f"uncertain={sad_uncertain:.3f}. SAD decisive against BIASED."
                ),
                key_evidence=[],
                positions={
                    p.agent_name: {
                        "verdict":    p.verdict,
                        "confidence": p.confidence,
                        "reasoning":  p.reasoning,
                    }
                    for p in positions
                },
            )

        # ── Weighted vote score ───────────────────────────────────
        weighted_score = self._compute_weighted_score(positions)
        weighted_verdict = "biased" if weighted_score >= WEIGHTED_BIAS_THRESHOLD else "neutral"

        # Compute raw majority-vote agreement (used as fallback)
        verdicts       = [p.verdict for p in positions]
        verdict_counts = {}
        for v in verdicts:
            verdict_counts[v] = verdict_counts.get(v, 0) + 1
        dominant_verdict = max(verdict_counts, key=verdict_counts.get)
        agreement = verdict_counts[dominant_verdict] / len(positions)

        # Argument quality score ()
        bias_out_raw = bias_output
        quality_score   = self._compute_argument_quality_score(bias_output, evidence_output, framing_output)
        quality_verdict = "biased" if quality_score >= ARGUMENT_QUALITY_BIAS_THRESHOLD else "neutral"

        self.logger.info(
            f"[{article_id}] AgentDebate: weighted={weighted_score:.3f} quality={quality_score:.3f} weighted_v={weighted_verdict} quality_v={quality_verdict} majority={dominant_verdict} agreement={agreement:.0%}"
        )
        self.logger.info(
            f"[{article_id}] AgentDebate: weighted_score={weighted_score:.3f} "
            f"→ weighted_verdict={weighted_verdict.upper()}, "
            f"majority={dominant_verdict.upper()} (agreement={agreement:.0%})"
        )

        # If no conflicts or full agreement: fast-path using weighted verdict
        if not conflicts or agreement >= 1.0:
            confidence = sum(
                p.confidence for p in positions if p.verdict == dominant_verdict
            ) / max(verdict_counts[dominant_verdict], 1)

            # Use SAD verdict as primary authority; fall back to quality/weighted
            fast_verdict = sad_verdict if sad_result["confidence"] >= StructuredArgumentDebate.SAD_BIAS_THRESHOLD \
                else (quality_verdict if quality_score > weighted_score else weighted_verdict)

            self.logger.info(
                f"[{article_id}] AgentDebate: fast-path → "
                f"{fast_verdict.upper()} (agreement={agreement:.0%}, "
                f"weighted={weighted_score:.3f})"
            )
            return DebateResult(
                final_verdict=fast_verdict,
                confidence=round(confidence, 3),
                agent_agreement=round(agreement, 2),
                debate_rounds=0,
                conflict_resolved=True,
                reasoning=(
                    f"Agents agree: {dominant_verdict}. "
                    f"SAD score: {sad_confidence:.3f} → {sad_verdict}. "
                    f"Weighted score: {weighted_score:.3f} → {fast_verdict}."
                ),
                key_evidence=list({e for p in positions for e in p.evidence[:1]}),
                positions={p.agent_name: {"verdict": p.verdict, "confidence": p.confidence,
                                          "reasoning": p.reasoning} for p in positions},
            )

        # Use multi-round debate when conflicts exist, fall back to single arbitration
        multi_round_result = self.run_debate_rounds(article_text, positions, article_id)
        if multi_round_result.get("rounds_completed", 0) > 0:
            # Multi-round succeeded
            arbitration_result = {
                "final_verdict":    multi_round_result["final_verdict"],
                "confidence":       multi_round_result["confidence"],
                "reasoning":        multi_round_result["reasoning"],
                "conflict_resolved": True,
                "agent_agreement":  agreement,
                "key_evidence":     [f"Multi-round debate ({multi_round_result['rounds_completed']} rounds)"],
            }
        else:
            # Fall back to single LLM arbitration
            arbitration_result = self._arbitrate(article_text, positions, conflicts)

        if arbitration_result:
            arb_verdict   = arbitration_result.get("final_verdict", dominant_verdict)
            # if arbitrator and weighted vote agree, boost confidence
            if arb_verdict == weighted_verdict:
                confidence = min(float(arbitration_result.get("confidence", 0.5)) + 0.05, 0.95)
            else:
                confidence = float(arbitration_result.get("confidence", 0.5))
            final_verdict = arb_verdict
            resolved      = bool(arbitration_result.get("conflict_resolved", True))
            reasoning     = (
                arbitration_result.get("reasoning", "Arbitration resolved conflict")
                + f" [Weighted score: {weighted_score:.3f} → {weighted_verdict}]"
            )
            key_evidence  = arbitration_result.get("key_evidence", [])
            arb_agreement = float(arbitration_result.get("agent_agreement", agreement))
        else:
            # fallback uses weighted vote instead of plain majority
            self.logger.warning(
                f"[{article_id}] AgentDebate: arbitration failed — using weighted vote"
            )
            final_verdict = weighted_verdict
            confidence    = weighted_score
            resolved      = False
            reasoning     = (
                f"Arbitration failed; weighted vote → {weighted_verdict} "
                f"(score={weighted_score:.3f})"
            )
            key_evidence  = []
            arb_agreement = agreement

        self.logger.info(
            f"[{article_id}] AgentDebate: resolved → "
            f"{final_verdict.upper()} "
            f"(conf={confidence:.2f}, agreement={arb_agreement:.0%})"
        )

        return DebateResult(
            final_verdict=final_verdict,
            confidence=round(confidence, 3),
            agent_agreement=round(arb_agreement, 2),
            debate_rounds=1,
            conflict_resolved=resolved,
            reasoning=reasoning,
            key_evidence=key_evidence,
            positions={
                p.agent_name: {
                    "verdict":    p.verdict,
                    "confidence": p.confidence,
                    "reasoning":  p.reasoning,
                }
                for p in positions
            },
        )

    def collect_agent_outputs(
        self,
        bias_output:     Dict,
        evidence_output: Dict,
        framing_output:  Dict,
    ) -> List[AgentPosition]:
        """Build a list of agent positions from their structured outputs."""
        return [
            self._build_bias_position(bias_output),
            self._build_evidence_position(evidence_output),
            self._build_framing_position(framing_output),
        ]

    def resolve_conflicts(
        self,
        article_text: str,
        positions:    List[AgentPosition],
        article_id:   str = "unknown",
    ) -> Tuple[str, float]:
        """
        Convenience method: given a list of positions, return (verdict, confidence).
        Used by the consensus engine for conflict resolution.
        """
        conflicts = identify_conflicts(positions)
        if not conflicts:
            verdicts = [p.verdict for p in positions]
            dominant = max(set(verdicts), key=verdicts.count)
            conf     = sum(p.confidence for p in positions if p.verdict == dominant) / max(verdicts.count(dominant), 1)
            return dominant, round(conf, 3)

        arb = self._arbitrate(article_text, positions, conflicts)
        if arb:
            return arb.get("final_verdict", "neutral"), float(arb.get("confidence", 0.5))
        # Fallback
        dominant = max(set([p.verdict for p in positions]),
                       key=[p.verdict for p in positions].count)
        return dominant, 0.5