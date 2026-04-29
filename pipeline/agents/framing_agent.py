"""
Framing Analysis Agent — Structured Output + Knowledge Augmentation

Upgrades over original FramingAnalysisAgent:
  • Strict JSON schema with framing_type classification
  • Knowledge-augmented: loads framing definitions before analysis
  • Ideological lean detection (left / right / neutral / unclear)
  • Structured framing_spans for traceable reasoning
"""
import json
import sys
from pathlib import Path
from typing import Dict, Any

sys.path.append(str(Path(__file__).parent.parent))
from agents.base_agent import BaseAgent
from utils.common import extract_json_from_text

# ── Knowledge base path ───────────────────────────────────────────────────────
_KB_PATH = Path(__file__).parent.parent.parent / "knowledge" / "bias_definitions.json"

SYSTEM_PROMPT = (
    "You are an expert media framing analyst. Your DEFAULT assumption is that "
    "a text is neutral with no ideological lean and no us/them framing. "
    "You flag framing bias ONLY when you can quote specific in-group/out-group "
    "language or directly partisan statements — NOT when a text merely discusses "
    "a contentious topic. Factual descriptions, opinions on non-political topics, "
    "academic/technical terms, and proper nouns do NOT constitute framing bias. "
    "Return STRICT JSON inside <answer> tags — no extra text outside the tags."
)

# ── Change §3: Research-aligned framing taxonomy ────────────────────────────────
FRAMING_TYPES = [
    "episodic",          # focuses on individual events (original)
    "thematic",          # provides context and background (original)
    "conflict",          # emphasizes disagreement between parties (original)
    "human_interest",    # focuses on emotional impact (original)
    "attribution",       # assigns responsibility (original)
    "morality",          # judges through moral lens (original)
    "economic",          # analyzes economic consequences (original)
    "economic_frame",    # tax, cost, burden framing (research taxonomy)
    "security_frame",    # threat, danger, protection framing
    "moral_frame",       # right/wrong, values-based framing
    "nationalist_frame", # us-vs-them, patriotism, sovereignty framing
    "public_health_frame", # safety, risk, population-level framing
]


def _load_knowledge_base() -> Dict:
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


class FramingAgent(BaseAgent):
    """
    Upgraded Framing Analysis Agent with:
      - Structured JSON output (framing_type, ideological_lean, framing_spans)
      - Knowledge-augmented reasoning (framing definitions retrieval)
      - Explicit us/them detection and perspective bias scoring
    """

    def __init__(self, model: str, ollama_host: str = "http://localhost:11434", **kwargs):
        super().__init__(name="FramingAgent", model=model,
                         ollama_host=ollama_host, **kwargs)
        self.kb = _load_knowledge_base()

    def _build_prompt(self, article_text: str, bias_spans: list = None,
                      evidence_summary: str = "") -> str:
        kb_section = ""
        if self.kb and "bias_categories" in self.kb:
            framing_cats = {
                k: v for k, v in self.kb["bias_categories"].items()
                if k in ("political_framing", "framing_bias", "false_balance", "selective_presentation")
            }
            if framing_cats:
                kb_section = "\nKNOWLEDGE BASE — Framing Bias Types:\n"
                for name, data in framing_cats.items():
                    kb_section += f"  [{name}] {data.get('definition', '')}\n"

        framing_types_list = "\n".join(f"  - {ft}" for ft in FRAMING_TYPES)
        # Also show the research taxonomy prominently
        research_frames = "  " + ", ".join(["economic_frame","security_frame","moral_frame","nationalist_frame","public_health_frame"])

        # ── Upgrade 3: bias_spans context from BiasAgent ──────────────────────
        context_section = ""
        if bias_spans:
            context_section = "\nBIAS SPANS FROM BIAS AGENT (cross-reference with framing):\n"
            for span in bias_spans[:5]:
                context_section += (
                    f"  • \"{span.get('text', '')}\"  "
                    f"[{span.get('bias_type', '')} / {span.get('mbib_category', '')}]\n"
                )

        # ── Evidence summary from EvidenceAgent ───────────────────────────────
        evidence_ctx = ""
        if evidence_summary:
            evidence_ctx = f"\nEVIDENCE SUMMARY FROM EVIDENCE AGENT:\n  {evidence_summary}\n"

        return f"""You are an expert media framing analyst.
{kb_section}{context_section}{evidence_ctx}
FRAMING TYPES (choose one primary type; default is "thematic" for neutral factual writing):
{framing_types_list}

IDEOLOGICAL LEAN OPTIONS: "left", "right", "center", "unclear", "none"
  Default: "none". Only set "left" / "right" if the article contains direct pro- or
  anti-policy statements, advocates for a specific party/ideology, or privileges one
  political side's talking points. Factual reporting on political topics is "none".

US/THEM DETECTION RULES (be strict — false positives are the #1 error):
  - Set us_them_detected=true ONLY if the article uses explicit in-group vs out-group
    language naming specific groups (e.g. "the radical left", "illegal immigrants",
    "the elites vs the people", "they want to destroy our way of life").
  - Do NOT set us_them_detected=true just because:
      * the article mentions multiple parties or groups
      * the article quotes critics or opponents
      * the article discusses a contentious topic
      * the article describes a conflict factually
      * the article uses the word "we" or "they" incidentally

Article:
<article>
{article_text}
</article>

Analyze the following dimensions:
1. Primary framing type and evidence (default: "thematic")
2. Emotional tone (default: "neutral" — only pick fear/outrage/etc. with a direct quote)
3. Perspective bias (default: favored="balanced", marginalized="none")
4. Language patterns (only flag if actually present)
5. Ideological lean (default: "none" — see rules above)
6. Selective presentation indicators (default: empty list)

For framing_spans, extract the specific text that demonstrates the framing technique.
If you cannot find any such text, return an empty list — that is the correct answer
for neutral articles.

NEUTRAL-TEXT SELF-CHECK before finalizing:
  1. Is the article merely discussing a contentious topic factually? → lean=none,
     us_them_detected=false, framing_spans=[].
  2. Are the supposed in-group/out-group phrases actually proper nouns, film/book
     titles, or technical terms? → us_them_detected=false.
  3. Could a neutral Wikipedia editor write this sentence? → not biased framing.

Return STRICT JSON inside <answer> tags.

Example of correct output for a NEUTRAL article:
<answer>
{{
  "framing_type": "thematic",
  "ideological_lean": "none",
  "emotional_tone": {{
    "primary": "neutral",
    "intensity": 0.1,
    "examples": []
  }},
  "perspective_bias": {{
    "favored": "balanced",
    "marginalized": "none",
    "explanation": "Article presents information factually without privileging any side."
  }},
  "us_them_detected": false,
  "us_them_examples": [],
  "selective_patterns": [],
  "language_analysis": {{
    "passive_voice": false,
    "intensifiers": [],
    "loaded_adjectives": [],
    "us_them": false
  }},
  "framing_spans": [],
  "framing_summary": "Neutral factual reporting; no clear framing bias detected.",
  "confidence": 0.15
}}
</answer>

Example of correct output for a BIASED article (only when real evidence exists):
<answer>
{{
  "framing_type": "nationalist_frame",
  "ideological_lean": "right",
  "emotional_tone": {{
    "primary": "fear",
    "intensity": 0.8,
    "examples": ["they are coming to destroy our way of life"]
  }},
  "perspective_bias": {{
    "favored": "nativist/anti-immigration viewpoint",
    "marginalized": "immigrants and their advocates",
    "explanation": "Article frames immigrants exclusively as a threat."
  }},
  "us_them_detected": true,
  "us_them_examples": ["they are coming to destroy our way of life"],
  "selective_patterns": ["only negative consequences mentioned"],
  "language_analysis": {{
    "passive_voice": false,
    "intensifiers": ["extremely"],
    "loaded_adjectives": ["invading", "dangerous"],
    "us_them": true
  }},
  "framing_spans": [
    {{
      "text": "exact text from article",
      "framing_type": "what type of framing this demonstrates",
      "explanation": "why this is a framing indicator"
    }}
  ],
  "framing_summary": "Article uses us-vs-them nationalist framing with fear appeals.",
  "confidence": 0.85
}}
</answer>

Now produce the JSON for the article above. Remember: when in doubt, default to NEUTRAL."""

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze framing patterns with structured output.

        Upgrade 3: Accepts optional ``bias_spans`` from BiasAgent and
        ``evidence_summary`` from EvidenceAgent to enable context-aware
        framing analysis.
        """
        self.validate_input(input_data, ["text"])

        article_text     = input_data["text"]
        article_id       = input_data.get("article_id", "unknown")
        # Upgrade 3 — upstream context
        bias_spans       = input_data.get("bias_spans", [])
        evidence_summary = input_data.get("evidence_summary", "")

        if bias_spans:
            self.logger.info(
                f"[{article_id}] FramingAgent: received {len(bias_spans)} bias_spans "
                f"from BiasAgent for context-aware framing analysis"
            )

        prompt   = self._build_prompt(article_text,
                                      bias_spans=bias_spans,
                                      evidence_summary=evidence_summary)

        # Attempt up to 2 passes — small models often omit outer {} braces
        result = {}
        for _attempt in range(2):
            # Use simplified prompt on retry — the full schema is too large
            # for llama3.2:3b on the first parse failure
            if _attempt == 0:
                prompt_to_use = prompt
            else:
                prompt_to_use = (
                    "Analyze this article for media framing and bias. "
                    "DEFAULT TO NEUTRAL unless you can quote explicit in-group/"
                    "out-group language or partisan advocacy.\n\n"
                    "Article:\n<article>\n" + article_text + "\n</article>\n\n"
                    "Return ONLY this JSON inside <answer> tags. "
                    "For neutral articles use framing_type=\"thematic\", "
                    "ideological_lean=\"none\", us_them_detected=false, "
                    "and empty lists:\n"
                    "<answer>\n"
                    "{\"framing_type\": \"thematic\","
                    " \"ideological_lean\": \"none\","
                    " \"us_them_detected\": false,"
                    " \"emotional_tone\": {\"primary\": \"neutral\", \"intensity\": 0.1},"
                    " \"perspective_bias\": {\"favored\": \"balanced\", \"marginalized\": \"none\", \"explanation\": \"factual reporting\"},"
                    " \"language_analysis\": {\"us_them\": false, \"intensifiers\": [], \"loaded_adjectives\": []},"
                    " \"framing_spans\": [],"
                    " \"framing_summary\": \"Neutral factual reporting\","
                    " \"confidence\": 0.15}\n"
                    "</answer>"
                )
            response = self.generate_streaming(
                prompt=prompt_to_use,
                system_prompt=SYSTEM_PROMPT,
                temperature=0.4,
                response_format=self.json_format,
            )
            # Fix missing outer braces before extraction (same pattern as BiasAgent)
            import re as _re
            _match = _re.search(r'<answer>\s*(.*?)\s*</answer>', response, _re.DOTALL)
            if _match:
                content = _match.group(1).strip()
                if content and not content.startswith('{') and '"' in content and ':' in content:
                    fixed = '{' + content + '}'
                    try:
                        import json as _j
                        _j.loads(fixed)
                        response = response[:_match.start()] + '<answer>\n' + fixed + '\n</answer>' + response[_match.end():]
                    except Exception:
                        pass
            result = extract_json_from_text(response) or {}
            if result and result.get('confidence', 0) > 0:
                break  # good parse
            if _attempt == 0:
                self.logger.warning(
                    f"[{article_id}] FramingAgent: parse failed on attempt 1 — retrying"
                )

        # If parse still failed after retries, use sensible defaults so
        # downstream agents (ConsensusEngine, VerifierAgent) don't collapse.
        # Mark parse_failed=True so the pipeline can log/handle it.
        parse_failed = not result or float(result.get('confidence', 0)) == 0.0
        if parse_failed:
            self.logger.warning(
                f"[{article_id}] FramingAgent: all parse attempts failed — "
                "using neutral defaults (confidence=0.0 signals failure to downstream)"
            )

        # Ensure backward-compatible fields for consensus agent
        perspective_bias = result.get("perspective_bias", {})
        lang_analysis    = result.get("language_analysis", {})

        # Propagate us_them to language_analysis for backward compat
        if result.get("us_them_detected") and not lang_analysis.get("us_them"):
            lang_analysis["us_them"] = True
            result["language_analysis"] = lang_analysis

        # Fix: reconcile ideological_lean with perspective_bias.
        # The model sometimes sets lean="right" when favored="critics" (anti-gov),
        # which is contradictory. Derive lean from favored view when they conflict.
        favored_raw  = perspective_bias.get("favored", "").lower()
        lean_raw     = result.get("ideological_lean", "unclear")
        ANTI_GOV     = ("critic", "opposition", "protest", "activist", "analyst",
                        "expert", "parent", "teacher", "citizen")
        PRO_GOV      = ("government", "administration", "official", "minister",
                        "supporter", "ruling")

        favored_is_critics = any(kw in favored_raw for kw in ANTI_GOV)
        favored_is_gov     = any(kw in favored_raw for kw in PRO_GOV)

        if favored_is_critics and lean_raw == "right":
            # Anti-government framing coded as right-lean is contradictory;
            # articles favouring critics of a (typically incumbent) government
            # generally lean left in framing research
            result["ideological_lean"] = "left"
            self.logger.info(
                f"[{article_id}] FramingAgent: lean corrected "
                f"right→left (favored='{favored_raw[:40]}')"
            )
        elif favored_is_gov and lean_raw == "left":
            result["ideological_lean"] = "right"
            self.logger.info(
                f"[{article_id}] FramingAgent: lean corrected "
                f"left→right (favored='{favored_raw[:40]}')"
            )

        self.logger.info(
            f"[{article_id}] FramingAgent: "
            f"framing_type={result.get('framing_type', 'N/A')}, "
            f"lean={result.get('ideological_lean', 'N/A')}, "
            f"us_them={result.get('us_them_detected', False)}, "
            f"confidence={result.get('confidence', 0):.2f}"
        )

        return {
            "article_id":          article_id,
            "framing_type":        result.get("framing_type", "thematic"),
            "ideological_lean":    result.get("ideological_lean", "unclear"),
            "emotional_tone":      result.get("emotional_tone", {}),
            "perspective_bias":    perspective_bias,
            "us_them_detected":    result.get("us_them_detected", False),
            "us_them_examples":    result.get("us_them_examples", []),
            "selective_patterns":  result.get("selective_patterns", []),
            "language_analysis":   lang_analysis,
            "framing_spans":       [
                {**s, "span": s.get("span") or s.get("text",""), "frame": s.get("frame",""), "confidence": float(s.get("confidence",0.5))}
                for s in result.get("framing_spans", [])
            ],
            "framing_summary":     result.get("framing_summary", ""),
            "confidence":          0.0 if parse_failed else float(result.get("confidence", 0.5)),
            "parse_failed":        parse_failed,
            "raw_response":        response,
        }