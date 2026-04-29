"""
Knowledge Retriever — pipeline/retrieval/knowledge_retriever.py

Retrieves relevant bias definitions and examples from the knowledge base
before each agent performs its reasoning. Injecting domain knowledge at
retrieval time reduces hallucinations and improves classification accuracy.

Updated pipeline position:
    Article
       ↓
    Preprocessing Agent
       ↓
    Knowledge Retriever  ← HERE (before any bias reasoning)
       ↓
    Bias Detection Agent
       ↓
    Evidence Extraction Agent  (receives retrieved definitions)
       ↓
    Framing Analysis Agent     (receives retrieved definitions)
       ↓
    ...

Usage:
    retriever = KnowledgeRetriever()
    context   = retriever.retrieve(article_text)
    # context["definitions"]  → matched bias category definitions
    # context["examples"]     → matched example phrases
    # context["prompt_block"] → ready-to-inject prompt string
"""
import json
import re
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

_KB_DEFINITIONS_PATH = Path(__file__).parent.parent.parent / "knowledge" / "bias_definitions.json"
_KB_EXAMPLES_PATH    = Path(__file__).parent.parent.parent / "knowledge" / "bias_examples.json"

# Number of top-matching categories to return
TOP_K = 4

# Keyword index mapping surface signals → bias categories
_KEYWORD_CATEGORY_MAP: Dict[str, List[str]] = {
    # loaded_language
    "radical":        ["loaded_language"],
    "extreme":        ["loaded_language"],
    "corrupt":        ["loaded_language"],
    "shameful":       ["loaded_language"],
    "disgrace":       ["loaded_language"],
    "evil":           ["loaded_language"],
    "dangerous":      ["loaded_language"],
    "disgusting":     ["loaded_language"],
    "traitor":        ["loaded_language"],
    "invasion":       ["loaded_language", "scapegoating"],
    "threat":         ["loaded_language", "framing_bias"],
    # framing_bias
    "both sides":     ["false_balance"],
    "either":         ["framing_bias"],
    "crisis":         ["framing_bias"],
    "regime":         ["framing_bias"],
    "narrative":      ["framing_bias"],
    # scapegoating
    "immigrants":     ["scapegoating"],
    "foreigners":     ["scapegoating"],
    "welfare":        ["scapegoating"],
    "blame":          ["scapegoating"],
    # cherry_picking
    "selectively":    ["cherry_picking"],
    "only":           ["cherry_picking"],
    "ignore":         ["cherry_picking"],
    # unsupported_claim
    "everyone knows": ["unsupported_claim"],
    "widely believed": ["unsupported_claim"],
    "studies show":   ["unsupported_claim"],
    # political_framing
    "liberal":        ["political_framing"],
    "conservative":   ["political_framing"],
    "left-wing":      ["political_framing"],
    "right-wing":     ["political_framing"],
    "agenda":         ["political_framing", "loaded_language"],
    # dog_whistle
    "urban":          ["dog_whistle"],
    "traditional":    ["dog_whistle"],
    "globalist":      ["dog_whistle"],
}


def _load_json(path: Path) -> Dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


class KnowledgeRetriever:
    """
    Retrieves bias definitions and examples relevant to a given article.

    Retrieval strategy:
        1. Keyword scan: match surface-level signals to bias categories
        2. Category lookup: load definitions from bias_definitions.json
        3. Example enrichment: load illustrative examples from bias_examples.json
        4. Prompt assembly: build an injection-ready text block

    The returned context dict contains everything agents need to do
    knowledge-augmented reasoning.
    """

    def __init__(self):
        self.definitions: Dict = _load_json(_KB_DEFINITIONS_PATH)
        self.examples:    Dict = _load_json(_KB_EXAMPLES_PATH)
        self._categories: Dict = self.definitions.get("bias_categories", {})
        self._ex_map:     Dict = self.examples.get("bias_examples", {})

    # ── Public API ─────────────────────────────────────────────────────────

    def retrieve(
        self,
        article_text: str,
        top_k: int = TOP_K,
    ) -> Dict[str, Any]:
        """
        Retrieve bias knowledge relevant to the given article.

        Args:
            article_text : raw article text
            top_k        : number of top-matching categories to return

        Returns:
            {
              "matched_categories" : List[str]      — category names
              "definitions"        : List[Dict]     — definition dicts
              "examples"           : List[str]      — example phrases
              "prompt_block"       : str            — ready-to-inject text
              "coverage"           : float          — fraction of KB covered
            }
        """
        matched = self._match_categories(article_text, top_k)
        defs    = [
            {"category": cat, **self._categories.get(cat, {})}
            for cat in matched
            if cat in self._categories
        ]
        examples = []
        for cat in matched:
            ex = self._ex_map.get(cat, {})
            examples.extend(ex.get("phrases", [])[:2])

        prompt_block = self._build_prompt_block(defs, examples)
        coverage     = len(matched) / max(len(self._categories), 1)

        return {
            "matched_categories": matched,
            "definitions":        defs,
            "examples":           examples,
            "prompt_block":       prompt_block,
            "coverage":           round(coverage, 3),
        }

    def retrieve_all(self) -> Dict[str, Any]:
        """Return the full knowledge base as a prompt block (no filtering)."""
        all_cats = list(self._categories.keys())
        defs     = [{"category": c, **self._categories[c]} for c in all_cats]
        examples = []
        for c in all_cats:
            examples.extend(self._ex_map.get(c, {}).get("phrases", [])[:1])
        return {
            "matched_categories": all_cats,
            "definitions":        defs,
            "examples":           examples,
            "prompt_block":       self._build_prompt_block(defs, examples),
            "coverage":           1.0,
        }

    def get_category(self, category_name: str) -> Optional[Dict]:
        """Look up a single bias category definition."""
        return self._categories.get(category_name)

    # ── Internals ──────────────────────────────────────────────────────────

    def _match_categories(self, text: str, top_k: int) -> List[str]:
        """Keyword-based matching: return top-k most-signalled categories."""
        text_lower = text.lower()
        scores: Dict[str, int] = {}

        for keyword, cats in _KEYWORD_CATEGORY_MAP.items():
            if keyword in text_lower:
                for cat in cats:
                    scores[cat] = scores.get(cat, 0) + 1

        # Sort by signal strength, pad with top KB categories if needed
        ranked = sorted(scores, key=scores.get, reverse=True)  # type: ignore[arg-type]
        if len(ranked) < top_k:
            for cat in self._categories:
                if cat not in ranked:
                    ranked.append(cat)
                if len(ranked) >= top_k:
                    break

        return ranked[:top_k]

    @staticmethod
    def _build_prompt_block(defs: List[Dict], examples: List[str]) -> str:
        """Assemble a clean text block suitable for LLM prompt injection."""
        if not defs:
            return ""
        lines = ["RETRIEVED BIAS KNOWLEDGE (use to guide your analysis):"]
        for d in defs:
            cat  = d.get("category", "unknown")
            defn = d.get("definition", "")
            ex   = ", ".join(d.get("examples", [])[:2])
            lines.append(f"  [{cat}] {defn}")
            if ex:
                lines.append(f"    Examples: {ex}")
        if examples:
            lines.append(f"  Matched signal phrases: {', '.join(examples[:6])}")
        return "\n".join(lines)
