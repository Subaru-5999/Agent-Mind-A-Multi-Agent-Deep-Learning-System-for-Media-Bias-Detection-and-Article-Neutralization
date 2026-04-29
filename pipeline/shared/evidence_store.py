"""
Evidence Store — pipeline/shared/evidence_store.py  (Change §4)

Shared reasoning memory that collects structured outputs from all
three parallel agents and makes them available to:
    - AgentDebate      (for conflict resolution)
    - ConsensusEngine  (for calibrated scoring)
    - VerifierAgent    (for evidence validity check)

Instead of isolated agents passing results only through function returns,
the EvidenceStore provides a single authoritative snapshot of everything
detected in the article — bias spans, evidence phrases, framing patterns,
and retrieved knowledge.

Usage:
    store = EvidenceStore(article_id="art_001")
    store.add_bias(span_dict)          # from BiasAgent
    store.add_evidence(ev_dict)        # from EvidenceAgent
    store.add_frame(frame_dict)        # from FramingAgent
    store.add_knowledge(kb_dict)       # from KnowledgeRetriever

    all_data = store.get_all()         # passed to debate / consensus
    summary  = store.summary()         # concise summary for prompts

Architecture role:

    BiasAgent ──────────────┐
    EvidenceAgent ──────────┤──► EvidenceStore ──► AgentDebate ──► Consensus
    FramingAgent ───────────┘
    KnowledgeRetriever ─────┘
"""
from typing import Dict, Any, List, Optional
from datetime import datetime


class EvidenceStore:
    """
    Shared reasoning memory for the multi-agent pipeline.

    Collects bias spans, evidence items, framing patterns, and knowledge
    context from all agents, then provides unified access for the debate
    and consensus stages.

    This strengthens the multi-agent research claim: rather than three
    isolated agents, they now contribute to a shared knowledge structure
    that the debate module can reason over holistically.
    """

    def __init__(self, article_id: str = "unknown"):
        self.article_id  = article_id
        self.bias_spans: List[Dict]     = []   # from BiasAgent
        self.evidence:   List[Dict]     = []   # from EvidenceAgent
        self.frames:     List[Dict]     = []   # from FramingAgent
        self.knowledge:  List[Dict]     = []   # from KnowledgeRetriever
        self._created_at = datetime.now().isoformat()

    # ── Write API ─────────────────────────────────────────────────────────────

    def add_bias(self, span: Dict) -> None:
        """Add a bias span detected by BiasAgent."""
        if span:
            self.bias_spans.append({
                "span":          span.get("span") or span.get("text", ""),
                "text":          span.get("text", ""),
                "start":         span.get("start", span.get("start_char", -1)),
                "end":           span.get("end",   span.get("end_char",   -1)),
                "bias_type":     span.get("bias_type", ""),
                "mbib_category": span.get("mbib_category", ""),
                "confidence":    float(span.get("confidence", 0.5)),
                "agent":         "bias_agent",
            })

    def add_evidence(self, ev: Dict) -> None:
        """Add an evidence item detected by EvidenceAgent."""
        if ev:
            self.evidence.append({
                "span":       ev.get("span") or ev.get("quote", ""),
                "quote":      ev.get("quote", ""),
                "evidence":   ev.get("evidence", ev.get("explanation", "")),
                "type":       ev.get("type", ""),
                "confidence": float(ev.get("confidence", 0.5)),
                "agent":      "evidence_agent",
            })

    def add_frame(self, frame: Dict) -> None:
        """Add a framing pattern detected by FramingAgent."""
        if frame:
            self.frames.append({
                "span":         frame.get("span") or frame.get("text", ""),
                "text":         frame.get("text", ""),
                "frame":        frame.get("frame", frame.get("framing_type", "")),
                "framing_type": frame.get("framing_type", ""),
                "confidence":   float(frame.get("confidence", 0.5)),
                "agent":        "framing_agent",
            })

    def add_knowledge(self, kb_item: Dict) -> None:
        """Add a knowledge retrieval result from KnowledgeRetriever."""
        if kb_item:
            self.knowledge.append(kb_item)

    def add_bias_spans_bulk(self, spans: List[Dict]) -> None:
        """Add all spans from a BiasAgent output at once."""
        for s in spans:
            self.add_bias(s)

    def add_evidence_bulk(self, phrases: List[Dict]) -> None:
        """Add all evidence phrases from EvidenceAgent output at once."""
        for p in phrases:
            self.add_evidence(p)

    def add_frames_bulk(self, spans: List[Dict]) -> None:
        """Add all framing spans from FramingAgent output at once."""
        for f in spans:
            self.add_frame(f)

    # ── Read API ──────────────────────────────────────────────────────────────

    def get_all(self) -> Dict[str, Any]:
        """Return all stored evidence as a structured dict."""
        return {
            "article_id": self.article_id,
            "bias":       self.bias_spans,
            "evidence":   self.evidence,
            "frames":     self.frames,
            "knowledge":  self.knowledge,
        }

    def summary(self) -> str:
        """
        Build a concise text summary suitable for injection into LLM prompts.

        Used by AgentDebate and VerifierAgent to get a compact overview
        of all evidence without repeating full JSON.
        """
        parts = [f"Evidence Store for article '{self.article_id}':"]

        if self.bias_spans:
            parts.append(f"  BiasAgent: {len(self.bias_spans)} span(s) — "
                         + "; ".join(f'"{s["span"][:40]}" [{s["bias_type"]}]'
                                     for s in self.bias_spans[:3]))

        if self.evidence:
            parts.append(f"  EvidenceAgent: {len(self.evidence)} phrase(s) — "
                         + "; ".join(f'"{e["span"][:40]}"'
                                     for e in self.evidence[:3]))

        if self.frames:
            parts.append(f"  FramingAgent: {len(self.frames)} frame(s) — "
                         + "; ".join(f'{f["frame"]} ("{f["span"][:30]}")'
                                     for f in self.frames[:3]))

        if not self.bias_spans and not self.evidence and not self.frames:
            parts.append("  No bias indicators found by any agent.")

        return "\n".join(parts)

    def high_confidence_spans(self, threshold: float = 0.60) -> List[Dict]:
        """Return bias spans above the confidence threshold."""
        return [s for s in self.bias_spans if s["confidence"] >= threshold]

    def dominant_bias_type(self) -> Optional[str]:
        """Return the most frequently detected bias type across all spans."""
        from collections import Counter
        types = [s["bias_type"] for s in self.bias_spans if s.get("bias_type")]
        if not types:
            return None
        return Counter(types).most_common(1)[0][0]

    def is_empty(self) -> bool:
        """True when no agent found any evidence."""
        return not self.bias_spans and not self.evidence and not self.frames

    def to_dict(self) -> Dict[str, Any]:
        """Full serialisable representation for logging."""
        return {
            "article_id":          self.article_id,
            "created_at":          self._created_at,
            "n_bias_spans":        len(self.bias_spans),
            "n_evidence":          len(self.evidence),
            "n_frames":            len(self.frames),
            "dominant_bias_type":  self.dominant_bias_type(),
            "high_conf_spans":     len(self.high_confidence_spans()),
            **self.get_all(),
        }
