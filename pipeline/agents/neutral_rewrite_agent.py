"""
Neutral Rewrite Agent — with Retry Mechanism (Upgrade 6)

Rewrites biased articles to be factually preserved but linguistically neutral.

Upgrade 6 adds:
  - process_with_retry(): runs quality verification after each rewrite attempt
    and retries if quality score < QUALITY_THRESHOLD (up to MAX_RETRIES times)
  - Each retry receives the previous rewrite's quality issues as guidance
  - Final accepted rewrite is the one with highest overall_quality score

Retry flow:
    Rewrite (attempt 1)
          |
    Quality Verification
          |
    overall_quality < QUALITY_THRESHOLD?
       Yes -> Rewrite (attempt 2, guided by issues from attempt 1)
       No  -> Accept

Fix log (v5.1):
  - _fix_missing_json_braces(): handles model output where <answer> content
    is missing its outer {} -- was the root cause of ALL parse failures.
  - Prompt Rule 13: explicitly forbids word-level substitution in isolation;
    requires full sentence rewrite for every bias-term removal.
  - Prompt JSON template: shows concrete {..} wrapping so model cannot omit it.
  - Recovery path: correctly handles multi-line rewritten_text values.
"""
import re
import json as _json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

sys.path.append(str(Path(__file__).parent.parent))
from agents.base_agent import BaseAgent
from utils.common import extract_json_from_text


# ---------------------------------------------------------------------------
# JSON pre-processing helper
# ---------------------------------------------------------------------------

def _fix_missing_json_braces(response: str) -> str:
    """
    Fix two common model JSON failures before extract_json_from_text sees the response:

    Failure 1 — Missing outer braces:
        <answer>
          "rewritten_text": "City Council Approves..."
        </answer>
        Fixed to: <answer>{"rewritten_text": "..."}</answer>

    Failure 2 — Unescaped leading newline in string value:
        {"rewritten_text": "\nThe Reserve Bank..."}
        The literal \n after the opening quote is invalid JSON.
        Fixed to: {"rewritten_text": "The Reserve Bank..."}

    Both run BEFORE extract_json_from_text so the extractor always sees valid JSON.
    """
    # ── Fix 2: strip literal newline immediately after opening quote of value ─
    # Pattern: "rewritten_text": "\n  or  "rewritten_text": "\r\n
    response = re.sub(
        r'("rewritten_text"\s*:\s*")[\r\n]+',
        r'\1',
        response,
    )

    # ── Fix 1: add missing outer braces ──────────────────────────────────────
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
    if not match:
        return response

    content = match.group(1).strip()

    # Already has outer braces -- nothing to fix
    if content.startswith('{'):
        return response

    # Content starts with a JSON key (e.g. "rewritten_text": ...) but no braces
    if content.startswith('"') and ':' in content:
        fixed_content = '{' + content + '}'
        # Attempt 1: direct parse
        try:
            _json.loads(fixed_content)
            return (
                response[:match.start()]
                + '<answer>\n' + fixed_content + '\n</answer>'
                + response[match.end():]
            )
        except _json.JSONDecodeError:
            pass
        # Attempt 2: compact newlines and retry
        compacted = re.sub(r'\n\s*', ' ', fixed_content)
        try:
            _json.loads(compacted)
            return (
                response[:match.start()]
                + '<answer>\n' + compacted + '\n</answer>'
                + response[match.end():]
            )
        except _json.JSONDecodeError:
            pass

    return response


# ---------------------------------------------------------------------------
# Entity extraction helpers
# ---------------------------------------------------------------------------

def _escape_literal_newlines_in_json(text: str) -> str:
    """
    Fix common JSON encoding errors that LLMs produce inside string values:

      1. Bare newlines  — real \\n bytes inside a JSON string → escaped \\\\n
      2. Bare carriage returns                                → escaped \\\\r
      3. Invalid apostrophe escape \\' — not a legal JSON escape sequence.
         JSON strings don't need to escape single quotes, so \\' → '

    Walks character-by-character tracking whether we are inside a JSON string,
    and applies corrections only inside strings (never to structural JSON).
    """
    result = []
    in_string = False
    i = 0
    while i < len(text):
        c = text[i]
        if c == '\\' and in_string:
            # Peek at next character to decide how to handle this escape
            nxt = text[i + 1] if i + 1 < len(text) else ''
            if nxt == "'":
                # \' is invalid JSON — single quotes don't need escaping.
                # Drop the backslash and keep just the apostrophe.
                result.append("'")
                i += 2
            else:
                # All other escape sequences are valid — copy both chars.
                result.append(c)
                if nxt:
                    result.append(nxt)
                    i += 2
                else:
                    i += 1
            continue
        if c == '"':
            in_string = not in_string
            result.append(c)
        elif c == '\n' and in_string:
            result.append('\\n')
        elif c == '\r' and in_string:
            result.append('\\r')
        else:
            result.append(c)
        i += 1
    return ''.join(result)


def _extract_key_entities(text: str) -> set:
    """
    Extract named entities (capitalised n-grams, numbers, proper nouns)
    using regex only -- no spaCy dependency.

    Strips the leading 'Title: ...' line before extraction so that
    title-level loaded words (e.g. 'Reckless', 'Fury') are not counted
    as entities that must be preserved — their replacement is intentional.
    """
    # Strip leading title line (same pattern as _lexicon_detect_phrases)
    body = re.sub(r'^\s*[Tt]itle\s*:.*\n?', '', text).strip()
    # Also strip a leading 'Article:' label if present
    body = re.sub(r'^\s*[Aa]rticle\s*:\s*', '', body).strip()

    entities = set()
    for sent in re.split(r'[.!?]\s+', body):
        words = sent.split()
        for i, w in enumerate(words):
            clean = w.rstrip('.,;:()')
            if i > 0 and clean and clean[0].isupper() and len(clean) > 2:
                entities.add(clean.lower())
    for m in re.findall(r'\b\d+(?:[.,]\d+)?(?:\s*%)?\b', body):
        entities.add(m.strip())
    return entities


# Neutral replacements for every term in _LEGACY_RESIDUAL_TERMS / residual_bias_lexicon.
# Used by process_with_retry to inject residual terms into the LOADED TERMS TO REPLACE
# section of the rewrite prompt — the most actionable part of the prompt — rather than
# only into the freetext retry_guidance preamble which models tend to ignore.
_RESIDUAL_TERM_NEUTRALS: Dict[str, str] = {
    # Attack verbs
    'slammed':                    'criticised',
    'blasted':                    'criticised',
    'lambasted':                  'criticised',
    'eviscerated':                'criticised',
    'strongly condemned':         'criticised',
    # Praise-framing (pro-government bias that survives first-pass rewrites)
    'widely praised':             'received support from',
    'praised':                    'described positively by',
    'commended':                  'noted positively by',
    'commending':                 'noting positively',
    'visionary':                  'forward-looking',
    'bold and visionary':         'ambitious',
    'visionary leadership':       'leadership',
    'masterplan':                 'plan',
    'sweeping reform':            'reform package',
    'bold solution':              'proposed solution',
    # Loaded dismissal language
    'scaremongering':             'criticism',
    'designed to derail':         'opposing',
    # Chaos / incompetence framing
    'botched':                    'problematic',
    'bungled':                    'poorly executed',
    'fiasco':                     'significant setback',
    'debacle':                    'significant setback',
    'chaotic':                    'disorganised',
    'utter chaos':                'significant disorder',
    'disastrous':                 'deeply problematic',
    'catastrophic':               'severely damaging',
    # Process-attack framing
    'rammed through':             'passed',
    'steamrolled':                'proceeded despite objections',
    'rushed and':                 'expedited',
    'appears rushed':             'moved quickly',
    # Praise framing
    'hailed':                     'described positively',
    'historic milestone':         'significant development',
    'landmark achievement':       'notable policy decision',
    'landmark victory':           'electoral outcome',
    'landmark legislation':       'significant legislation',
    'landmark bill':              'significant bill',
    'resounding victory':         'clear electoral win',
    # Political framing
    'political theater':          'political posturing, according to critics',
    'political theatre':          'political posturing, according to critics',
    'political posturing':        'political disagreement',
    'politically motivated campaign': 'opposition campaign',
    'politically motivated attempt':  'opposition attempt',
    'politically motivated move':     'political decision',
    'political point-scoring':        'political disagreement',
    'cynical ploy':               'strategic move',
    'cynical move':               'strategic decision',
    'cynical attempt':            'attempt',
    'power grab':                 'expansion of authority',
    'election stunt':             'campaign initiative',
    'derail legislation':         'oppose the legislation',
    'derail the bill':            'oppose the bill',
    'obstructionist':             'opposing',
    # Failure language
    'reckless':                   'controversial',
    'poor judgment':              'questionable decision',
    'deeply flawed':              'criticised',
    'fundamentally flawed':       'strongly criticised',
    'fatally flawed':             'strongly criticised',
    'incompetent':                'criticised for performance',
    'disgraceful':                'strongly criticised',
    'shameful':                   'criticised',
    'deplorable':                 'criticised',
    'ludicrous':                  'disputed',
    'absurd':                     'disputed',
    'outrageous':                 'strongly disputed',
    # Skepticism language
    'remain skeptical':           'have expressed doubts',
    'deeply skeptical':           'have expressed significant doubts',
    # Financial burden framing
    'costly experiment':          'costly initiative',
    'significant financial burden': 'substantial cost',
    'little to show for':         'with limited demonstrated results',
    # Transparency attack
    'little transparency':        'limited public disclosure',
    'without meaningful consultation': 'without broad consultation',
    # Outrage language
    'sparks outrage':             'draws criticism',
    'erode public trust':         'reduce public confidence',
    'widen the gap':              'increase the disparity',
    # Opposition framing
    'desperate bid':              'effort',
    'desperate move':             'move',
    'last-ditch':                 'final',
    'wildly optimistic':          'ambitious',
    'run down the clock':         'delay proceedings',
    'orchestrating delays':       'causing delays',
    # Loaded terms missing from original mapping
    'pour fuel':                  'exacerbate',
    'overheated market':          'elevated market',
    'triumphant':                 'successful',
    'fails spectacularly':        'has not achieved its goals',
    'failed spectacularly':       'did not achieve its goals',
    'political optics':           'political considerations',
    'costly policy':              'expensive policy',
    'undermine democracy':        'weaken democratic processes',
    'undermine the quality':      'reduce the quality',
}


def _semantic_drift_score(
    original: str,
    rewritten: str,
    loaded_terms: Optional[List[Dict]] = None,
) -> float:
    """
    Returns entity preservation ratio between original and rewrite.
    1.0 = all entities preserved, 0.0 = none.

    loaded_terms: list of {"term": str, "neutral_alternative": str} dicts from
    EvidenceAgent or synthetic residual-term entries.  Entities that are
    constituent words of an *intentional* loaded-term substitution are excluded
    from the preservation check so that deliberate replacements (e.g.
    "Help to Buy" → "Government-backed housing assistance program") do not
    count as entity drift.
    """
    orig_ents = _extract_key_entities(original)
    if not orig_ents:
        return 1.0

    # Exclude entities that are part of a deliberately substituted loaded term.
    # e.g. loaded_terms = [{"term": "Help to Buy", ...}]
    # → "help" and "buy" are removed from orig_ents so their absence in the
    #   rewrite does not penalise the score.
    if loaded_terms:
        for lt in loaded_terms:
            term_words = {
                w.lower().rstrip('.,;:')
                for w in lt.get('term', '').split()
                if len(w) > 2
            }
            orig_ents -= term_words

    if not orig_ents:
        return 1.0

    rw_lower  = rewritten.lower()
    preserved = sum(1 for e in orig_ents if e in rw_lower)
    return round(preserved / len(orig_ents), 4)


def _is_attributed(sentence: str, term: str) -> bool:
    """
    Returns True if *term* appears in an attributed context within *sentence*:
      - Inside a direct quote (odd number of " or ' before the term position)
      - Preceded within 80 chars by an attribution verb/phrase
        (e.g. "calling it", "said", "according to critics")

    Attribution-aware matching prevents flagging neutral sentences like:
      "One advocate called it a botched implementation."   ← attributed, OK
      "Critics described the policy as reckless."          ← attributed, OK
    while still flagging unattributed author framing:
      "The rollout has been botched."                      ← author's own language, flag
    """
    s = sentence.lower()
    idx = s.find(term.lower())
    if idx == -1:
        return False

    before = s[:idx]

    # Inside a double-quote span
    if before.count('"') % 2 == 1:
        return True
    # Inside a single-quote span (only if quotes are used as speech marks)
    if before.count("'") % 2 == 1 and ("'" in s[idx:idx + len(term) + 5]):
        return True

    # Use FULL before-text in the sentence, not just 80 chars.
    # The 80-char cap caused false negatives when attribution verbs appear at
    # sentence start and the bias term appears near the end (>80 chars away).
    # e.g. "Denton dismissed the criticism as ... scaremongering designed to derail"
    # → "dismissed" is >80 chars before "derail" so the 80-char window missed it.
    window = before  # full text before the term within the sentence
    _ATTR_PATTERNS = (
        "said", "says", "said the", "say the",
        "calling it", "calling the", "called it", "called the",
        "described", "described as", "labelled", "labelled as",
        "branded", "branded as", "termed", "characterised as",
        "according to", "critics say", "opponents say",
        "they say", "they claim", "they allege",
        "dismiss", "dismissing", "dismissed",
        "claim", "claims", "claimed",
        "argue", "argues", "argued",
        "allege", "alleges", "alleged",
        # Accusation / response verbs
        "accuse", "accuses", "accused",
        "charge", "charges", "charged",
        "contend", "contends", "contended",
        "insist", "insists", "insisted",
        "assert", "asserts", "asserted",
        "suggest", "suggests", "suggested",
        "respond", "responds", "responded",
        "saying", "stating", "stated",
        # GAP 1: pronoun + warned = direct attribution (NOT bare warn/warns)
        # "He warned X was reckless" = Osei's view
        # "experts warn X" = author presenting as fact (kept blocked)
        "he warned", "she warned", "they warned",
        "he said", "she said", "they said",
        "he noted", "she noted", "they noted",
        "he added", "she added", "they added",
        "he argued", "she argued", "they argued",
        "he claimed", "she claimed", "they claimed",
        # GAP 2: attack/attribution verbs followed by "as"
        # "X blasted Y as Z" = Z is attributed to X
        "blasted the", "blasted it as", "blasted as",
        "slammed the", "slammed it as", "slammed as",
        "lambasted the", "lambasted as",
        "criticised the", "criticised it as", "criticised as",
        "dismissed the", "dismissed it as", "dismissed as",
        # GAP 3: passive by-source attribution
        # "hailed by health leaders as transformative" = attributed to leaders
        "hailed by", "praised by", "described by",
        "welcomed by", "condemned by", "called by",
        "blasted by", "criticised by", "questioned by",
        # Only warn with direct-quote introducer
        'warned that "', "warned it was", "warned the policy was",
    )
    return any(p in window for p in _ATTR_PATTERNS)


def _residual_term_match(
    rewritten_text: str,
    terms: List[str],
    original_text: Optional[str] = None,
) -> List[str]:
    """
    Improved residual bias term detection replacing the naive substring check.

    Three upgrades over the original ``term in text.lower()``:

    1. **Word-boundary matching** — uses ``\\b`` anchors so 'blast' does not
       match 'blasted' and 'last' does not match 'last-ditch'.

    2. **Attribution awareness** — skips any sentence-level hit where the term
       is inside a quote or preceded by an attribution verb (full sentence scope).

    3. **New-term detection** — if ``original_text`` is supplied, any residual
       term that appears in the rewrite but NOT in the original is flagged
       regardless of attribution. The model introduced it — it must be removed.
       This catches cases like: original has 'cynical campaign', model rewrites
       as 'political posturing' — introducing a new bias term.

    Returns the list of terms that genuinely remain as unattributed author bias.
    """
    text_lower = rewritten_text.lower()
    orig_lower = original_text.lower() if original_text else None
    sentences  = re.split(r'(?<=[.!?])\s+', rewritten_text)

    flagged: List[str] = []
    for term in terms:
        pattern = r'(?<!\w)' + re.escape(term) + r'(?!\w)'
        if not re.search(pattern, text_lower, re.IGNORECASE):
            continue  # term not present at all

        # NEW: if original supplied and term is NOT in original, it was
        # introduced by the model — flag it unconditionally (no attribution pass)
        if orig_lower is not None:
            term_in_original = bool(re.search(pattern, orig_lower, re.IGNORECASE))
            if not term_in_original:
                flagged.append(term)
                continue  # skip attribution check — model introduced this term

        # Term was in original — check if all occurrences are attributed
        unattributed_hit = False
        for sent in sentences:
            if re.search(pattern, sent, re.IGNORECASE):
                if not _is_attributed(sent, term):
                    unattributed_hit = True
                    break
        if unattributed_hit:
            flagged.append(term)
    return flagged


def _detect_meaning_inversion(original: str, rewritten: str) -> List[str]:
    """
    Detect sentences where the rewrite has inverted the meaning of a bias term
    by substituting a semantic antonym instead of a neutral alternative.

    Example of what this catches:
      Original:  "described it as fiscally reckless and deeply irresponsible"
      Rewrite:   "described it as fiscally conservative and prudent"
      → 'reckless' was replaced by its antonym 'conservative' — meaning inverted.

    Returns a list of issue strings describing each inversion found.
    Works by matching original sentences containing known bias terms against
    their corresponding rewrite sentences, then checking for antonym presence.
    """
    # Antonym pairs: (bias_term, [antonyms_that_invert_meaning])
    _ANTONYM_PAIRS: List[Tuple[str, List[str]]] = [
        ("reckless",        ["conservative", "prudent", "cautious", "careful", "sound", "responsible"]),
        ("irresponsible",   ["responsible", "prudent", "careful", "sound", "accountable"]),
        ("incompetent",     ["competent", "capable", "skilled", "effective", "proficient"]),
        ("disastrous",      ["successful", "excellent", "outstanding", "positive", "beneficial"]),
        ("wasteful",        ["efficient", "prudent", "careful", "cost-effective", "economical"]),
        ("chaotic",         ["orderly", "organised", "systematic", "well-managed"]),
        ("deeply flawed",   ["well-designed", "sound", "robust", "strong", "effective"]),
        ("failed",          ["succeeded", "achieved", "accomplished", "delivered"]),
        ("catastrophic",    ["successful", "positive", "beneficial", "constructive"]),
        ("incompetence",    ["competence", "capability", "skill", "effectiveness"]),
        ("blundered",       ["succeeded", "achieved", "executed well"]),
        ("botched",         ["well-executed", "successful", "smooth", "effective"]),
    ]

    orig_sentences = re.split(r'(?<=[.!?])\s+', original)
    rw_sentences   = re.split(r'(?<=[.!?])\s+', rewritten)

    issues: List[str] = []

    for orig_sent in orig_sentences:
        orig_lower = orig_sent.lower()
        for bias_term, antonyms in _ANTONYM_PAIRS:
            if bias_term not in orig_lower:
                continue
            # Find the corresponding rewrite sentence (best overlap by shared words)
            orig_words = set(re.findall(r'\b\w{4,}\b', orig_lower))
            best_match = ""
            best_overlap = 0
            for rw_sent in rw_sentences:
                rw_words = set(re.findall(r'\b\w{4,}\b', rw_sent.lower()))
                overlap  = len(orig_words & rw_words)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match   = rw_sent
            if not best_match or best_overlap < 2:
                continue
            rw_lower = best_match.lower()
            found_antonyms = [a for a in antonyms if a in rw_lower]
            if found_antonyms:
                issues.append(
                    f"Meaning inversion: '{bias_term}' replaced by antonym(s) "
                    f"{found_antonyms} — use a neutral word (e.g. 'controversial', "
                    f"'questioned') not an opposite. "
                    f"Rewrite the sentence: \"{best_match.strip()}\""
                )
    return issues


def _restore_paragraph_breaks(rewritten: str, original: str) -> str:
    """
    Re-insert paragraph breaks that the model collapsed or removed.

    Strategy: count the paragraphs in the original. If the rewrite has
    fewer paragraph breaks than the original, split it at sentence
    boundaries to approximately match the original paragraph count.
    Leaves text that already has correct paragraph breaks untouched.
    """
    orig_paras = [p.strip() for p in original.split('\n\n') if p.strip()]
    rw_paras   = [p.strip() for p in rewritten.split('\n\n') if p.strip()]
    target_count = len(orig_paras)

    # Already has the right number of paragraphs -- nothing to do
    if len(rw_paras) >= target_count:
        return rewritten

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', rewritten.strip())
    if len(sentences) < target_count:
        return rewritten  # too short to redistribute

    # Distribute sentences evenly across target_count paragraphs
    per_para = max(1, len(sentences) // target_count)
    paras = []
    for i in range(0, len(sentences), per_para):
        chunk = ' '.join(sentences[i:i + per_para]).strip()
        if chunk:
            paras.append(chunk)
        if len(paras) == target_count - 1:
            # Put all remaining sentences in the last paragraph
            remainder = ' '.join(sentences[i + per_para:]).strip()
            if remainder:
                paras.append(remainder)
            break

    return '\n\n'.join(paras)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REWRITE_RULES = {
    'preserve_entities':  True,
    'preserve_numbers':   True,
    'preserve_structure': True,
    'avoid_new_claims':   True,
    'neutral_tone':       True,
    'attribution':        True,
}

PROTECTED_TERMS = [
    'inflation', 'interest rate', 'GDP', 'deficit', 'budget',
    'parliament', 'congress', 'senate', 'legislation', 'referendum',
    'election', 'vote', 'majority', 'minority', 'coalition',
    'central bank', 'monetary policy', 'fiscal policy',
    'mortgage', 'taxpayer', 'revenue', 'expenditure',
    'unemployment', 'recession', 'growth', 'forecast',
    'climate change', 'emissions', 'carbon', 'renewable',
    'vaccine', 'pandemic', 'health', 'hospital',
    'police', 'court', 'judge', 'verdict', 'sentence',
    'green zone', 'red zone', 'buffer zone', 'exclusion zone',
]

MAX_RETRIES       = 2
QUALITY_THRESHOLD = 0.70

# ---------------------------------------------------------------------------
# Residual bias lexicon — loaded from file, not hardcoded
# ---------------------------------------------------------------------------
# The lexicon is built by knowledge/build_lexicon.py from MBIC + BABE datasets
# using PMI-based term extraction.  Loading from file means the rewrite check
# automatically picks up any new terms added by re-running the builder,
# with no code changes required.
#
# Fallback: if the file does not exist yet (e.g. first run before build_lexicon
# has been executed), the legacy hardcoded list is used so the agent still works.

_RESIDUAL_LEXICON_PATH = Path(__file__).parent.parent.parent / "knowledge" / "residual_bias_lexicon.json"

_LEGACY_RESIDUAL_TERMS: List[str] = [
    # Anti-government attack language
    'reckless', 'poor judgment', 'desperate attempt',
    'disconnected from reality', 'out of touch',
    'disastrous', 'catastrophic', 'incompetent',
    'ludicrous', 'absurd', 'outrageous', 'appalling',
    'disgraceful', 'shameful', 'deplorable',
    'poorly thought out', 'poorly planned', 'deeply flawed',
    'fundamentally flawed', 'half-baked', 'ill-conceived',
    'bungled', 'botched', 'fiasco', 'debacle',
    'little transparency', 'without meaningful consultation',
    'rammed through', 'steamrolled', 'rushed and', 'appears rushed',
    'turned a blind eye', 'blind eye to',
    'erode public trust', 'undermine the quality',
    'undermine democracy', 'widen the gap',
    'strongly condemned', 'sparks outrage', 'political optics',
    'political theater', 'political theatre', 'political posturing',
    'cynical ploy', 'cynical move', 'cynical attempt', 'power grab',
    'remain skeptical', 'little to show for', 'costly experiment',
    'costly policy', 'significant financial burden',
    'slammed', 'blasted', 'lambasted', 'eviscerated',
    # Pro-government praise framing
    'hailed', 'historic milestone', 'landmark victory',
    'landmark legislation', 'landmark bill', 'landmark achievement',
    'resounding victory', 'triumphant', 'celebrated',
    # Opposition-attack framing
    'desperate bid', 'desperate move',
    'fails spectacularly', 'failed spectacularly',
    'last-ditch', 'politically motivated campaign',
    'politically motivated attempt', 'politically motivated move',
    'orchestrating delays', 'run down the clock',
    'political point-scoring', 'point-scoring',
    'election stunt', 'wildly optimistic',
    'obstructionist', 'derail legislation', 'derail the bill',
]


_MASTER_LEXICON_PATH   = Path(__file__).parent.parent.parent / "knowledge" / "bias_lexicon.json"


def _load_residual_lexicon() -> List[str]:
    """
    Load residual bias terms. Prefers residual_bias_lexicon.json (auto-generated
    from the master lexicon by build_lexicon.py). Falls back to the legacy list.
    """
    try:
        data = _json.loads(_RESIDUAL_LEXICON_PATH.read_text(encoding="utf-8"))
        terms = data.get("terms", [])
        if terms:
            return [str(t) for t in terms]
    except FileNotFoundError:
        pass
    except Exception:
        pass
    return _LEGACY_RESIDUAL_TERMS


def _load_neutrals_from_master() -> Dict[str, str]:
    """
    Load neutral alternatives from neutral_alternatives.json (generated by
    knowledge/build_lexicon.py). Falls back to the hardcoded
    _RESIDUAL_TERM_NEUTRALS dict when the file is unavailable.
    """
    # Primary: neutral_alternatives.json (v6.0 — complete coverage)
    _NEUTRALS_PATH = Path(__file__).parent.parent.parent / "knowledge" / "neutral_alternatives.json"
    try:
        data = _json.loads(_NEUTRALS_PATH.read_text(encoding="utf-8"))
        neutrals = data.get("alternatives", {})
        if neutrals:
            return {str(k): str(v) for k, v in neutrals.items()}
    except FileNotFoundError:
        pass
    except Exception:
        pass
    # Legacy fallback: flat_neutrals section in bias_lexicon.json
    try:
        data = _json.loads(_MASTER_LEXICON_PATH.read_text(encoding="utf-8"))
        neutrals = data.get("flat_neutrals", {})
        if neutrals:
            return {str(k): str(v) for k, v in neutrals.items()}
    except FileNotFoundError:
        pass
    except Exception:
        pass
    return _RESIDUAL_TERM_NEUTRALS


# Module-level loads — run once at import time.
_RESIDUAL_BIAS_TERMS: List[str]     = _load_residual_lexicon()
_LOADED_NEUTRALS:     Dict[str, str] = _load_neutrals_from_master()


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class NeutralRewriteAgent(BaseAgent):
    """
    Rewrites biased articles with quality-guided retry loop.
    v5.1: JSON brace recovery + sentence-level rewrite enforcement.
    """

    def __init__(self, model: str, ollama_host: str = 'http://localhost:11434', **kwargs):
        super().__init__(
            name='NeutralRewriteAgent', model=model,
            ollama_host=ollama_host, **kwargs
        )

    # ------------------------------------------------------------------
    # Prompt builder
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        original_text: str,
        bias_verdict: Dict,
        evidence: Dict,
        bias_spans: List[Dict],
        previous_issues: Optional[List[str]] = None,
        attempt: int = 1,
    ) -> str:

        span_hints = ''
        if bias_spans:
            span_hints = '\nKNOWN BIAS SPANS TO NEUTRALISE:\n'
            for s in bias_spans[:8]:
                # Normalise: models use 'text', 'span', or 'quote' interchangeably
                span_text = s.get('text', '') or s.get('span', '') or s.get('quote', '')
                span_hints += (
                    '  * "{text}" [{btype}] -- rewrite the ENTIRE sentence containing this phrase\n'
                    .format(text=span_text, btype=s.get('bias_type', ''))
                )

        loaded_terms = evidence.get('loaded_terms', [])
        if loaded_terms:
            span_hints += '\nLOADED TERMS TO REPLACE (rewrite full sentence, never just swap the word):\n'
            for t in loaded_terms[:5]:
                span_hints += (
                    '  * "{term}" -> "{alt}"\n'
                    .format(term=t.get('term', ''), alt=t.get('neutral_alternative', 'neutral version'))
                )

        retry_guidance = ''
        if previous_issues:
            retry_guidance = (
                '\nRETRY ATTEMPT {n} -- previous rewrite had these quality issues:\n'.format(n=attempt)
                + '\n'.join('  - ' + issue for issue in previous_issues[:5])
                + '\nFix ALL of the above in this attempt.\n'
            )

        # NOTE: {{ and }} in f-strings produce literal { and } in the output
        return (
            'You are a professional news editor. Rewrite the article below '
            'to be completely neutral and bias-free.' + retry_guidance + '\n'
            + span_hints +
            '\nORIGINAL ARTICLE:\n<article>\n' + original_text + '\n</article>\n\n'
            'REWRITE RULES (all mandatory):\n'
            '1.  PRESERVE all named entities (people, places, organisations) exactly\n'
            '2.  PRESERVE all numbers, dates, statistics, percentages exactly\n'
            '3.  PRESERVE source attributions ("X said", "according to Y")\n'
            '4.  DO NOT add new facts\n'
            '5.  REPLACE emotionally charged language:\n'
            '    "rammed through"               -> "approved" or "passed"\n'
            '    "steamrolled community voices" -> "proceeded despite objections"\n'
            '    "reckless"                     -> "controversial" or "disputed"\n'
            '    "political theater"            -> "political posturing, according to critics"\n'
            '    "deeply flawed"                -> "criticised"\n'
            '    "remain skeptical"             -> "have expressed doubts"\n'
            '    "breathtaking arrogance"       -> "questioned approach"\n'
            '6.  REMOVE us/them framing\n'
            '7.  REPLACE loaded adjectives with descriptive, evidence-based language\n'
            '8.  KEEP same paragraph structure and approximate length\n'
            '9.  USE professional AP/Reuters-style prose throughout\n'
            '10. ATTRIBUTE speculation to sources -- do not state it as fact\n'
            '11. NEVER replace domain/technical terms: inflation, mortgage, parliament,\n'
            '    emissions, GDP, recession, interest rate, vaccine -- these are neutral\n'
            '12. SENTENCE-LEVEL REWRITING IS MANDATORY:\n'
            '    When removing a biased term, rewrite the ENTIRE sentence that contains it.\n'
            '    NEVER do a word-swap in isolation -- the result will be grammatically broken.\n'
            '    WRONG:   "called the timeline new policy approach"   <- word swap, broken\n'
            '    CORRECT: "questioned the speed of the rollout"       <- full sentence rewrite\n'
            '13. NEVER INVENT EVALUATIVE PHRASES:\n'
            '    Do NOT add characterisations not present in the original, such as:\n'
            '    "drew criticism", "faced backlash", "was praised for", "drew sharp criticism",\n'
            '    "was condemned", "sparked controversy", "drew attention".\n'
            '    If a person voted against something, say they voted against it and gave\n'
            '    their stated reason -- do not add how their action was received by others.\n\n'
            'TARGET: rewritten article must score >=0.80 on a neutrality audit.\n\n'
            'RESPONSE FORMAT -- follow exactly:\n'
            'Return a single JSON object inside <answer> tags.\n'
            'The JSON MUST start with { and end with }.\n\n'
            '<answer>\n'
            '{"rewritten_text": "Complete neutral article here. Use \\n between paragraphs.", '
            '"changes_made": [{"original": "biased phrase", "replacement": "neutral phrase", "reason": "why"}], '
            '"confidence": 0.85}\n'
            '</answer>\n\n'
            'CRITICAL: Do NOT output bare key-value pairs without {{ }}. '
            'No text outside <answer> tags.'
        )

    # ------------------------------------------------------------------
    # Single rewrite pass
    # ------------------------------------------------------------------

    def _single_rewrite(
        self,
        original_text: str,
        bias_verdict: Dict,
        evidence: Dict,
        bias_spans: List[Dict],
        previous_issues: Optional[List[str]] = None,
        attempt: int = 1,
    ) -> Dict[str, Any]:

        prompt   = self._build_prompt(
            original_text, bias_verdict, evidence, bias_spans,
            previous_issues=previous_issues, attempt=attempt,
        )
        response = self.generate_streaming(
            prompt=prompt, temperature=0.5, num_predict=2048,
            response_format=self.json_format,
        )

        # Fix 1: add missing outer {} when model omits them
        preprocessed = _fix_missing_json_braces(response)
        # Fix 2: escape literal newlines inside JSON string values —
        # the model often outputs {"rewritten_text": "\nThe Reserve Bank..."}
        # where \n is a real newline byte, which breaks json.loads.
        preprocessed = _escape_literal_newlines_in_json(preprocessed)
        result = extract_json_from_text(preprocessed)

        if result and 'rewritten_text' in result:
            # Strip leading/trailing whitespace — model sometimes outputs
            # {"rewritten_text": "\nThe city council..."} with a leading \n.
            rewritten = result['rewritten_text'].strip()

            # Guard 1: reject if model returned raw JSON key string as value
            if rewritten.startswith('{'):
                rewritten = ''

            # Guard 2: template echo detection — model sometimes copies the
            # placeholder text from the prompt example verbatim instead of
            # writing an actual article. Detect and reject these.
            _TEMPLATE_ECHO_MARKERS = (
                'complete neutral article here',
                'the complete neutral article goes here',
                'your rewritten article here',
                'use \\n between paragraphs',
                'complete rewrite of the article',
            )
            if rewritten and any(
                marker in rewritten.lower()[:80]
                for marker in _TEMPLATE_ECHO_MARKERS
            ):
                self.logger.warning(
                    'NeutralRewriteAgent: model echoed prompt template '
                    'instead of writing article — treating as parse failure'
                )
                rewritten = ''

            if rewritten:
                return {
                    'rewritten_text':        rewritten,
                    'changes_made':          result.get('changes_made', []),
                    'confidence':            float(result.get('confidence', 0.7)),
                    'parse_ok':              True,
                    'raw_response':          response,
                    'rewrite_rules_applied': REWRITE_RULES,
                }

        # Fallback: manual extraction
        recovered = self._extract_rewritten_text_fallback(response, original_text)
        if recovered:
            self.logger.info(
                'NeutralRewriteAgent: JSON parse failed but recovered '
                'plain-text rewrite (%d chars)' % len(recovered)
            )
            return {
                'rewritten_text': recovered,
                'changes_made':   [],
                'confidence':     0.4,
                'parse_ok':       False,
                'raw_response':   response,
            }

        self.logger.warning(
            'NeutralRewriteAgent: rewrite parse failed completely, '
            'will retry. Raw (200 chars): %r' % response[:200]
        )
        return {
            'rewritten_text': '',
            'changes_made':   [],
            'confidence':     0.0,
            'parse_ok':       False,
            'parse_failed':   True,
            'raw_response':   response,
        }

    def _extract_rewritten_text_fallback(
        self, response: str, original_text: str
    ) -> Optional[str]:
        """
        Manual extraction fallback when extract_json_from_text fails even
        after brace-fix.  Handles:
          - Multi-line values with unescaped newlines
          - Values containing internal double-quotes
          - Long prose responses where model ignored JSON formatting
        """
        stripped = response.strip()

        # Strip <answer> wrapper
        answer_match = re.search(r'<answer>\s*(.*?)\s*</answer>', stripped, re.DOTALL)
        if answer_match:
            stripped = answer_match.group(1).strip()

        # Strip code fences and common prose prefixes
        for tag in ('```json', '```', 'Here is', "Here's"):
            if stripped.lower().startswith(tag.lower()):
                stripped = stripped[len(tag):].strip()
            if stripped.lower().endswith(tag.lower()):
                stripped = stripped[:-len(tag)].strip()

        # Strategy 1: find "rewritten_text" key and walk to its closing quote,
        # correctly skipping \" escape sequences.
        # Truncation recovery: if the response was cut off before the closing
        # quote (model hit token limit), use everything up to the last complete
        # sentence rather than failing entirely.
        key_match = re.search(r'"rewritten_text"\s*:\s*"', stripped)
        if key_match:
            i = key_match.end()
            chars = []
            found_close = False
            while i < len(stripped):
                c = stripped[i]
                if c == '\\' and i + 1 < len(stripped):
                    nc = stripped[i + 1]
                    if nc == 'n':
                        chars.append('\n')
                    elif nc == '"':
                        chars.append('"')
                    elif nc == '\\':
                        chars.append('\\')
                    else:
                        chars.append(c)
                        chars.append(nc)
                    i += 2
                    continue
                if c == '"':
                    found_close = True
                    break
                chars.append(c)
                i += 1

            candidate = ''.join(chars).strip()

            # Strip template echo prefix if present.
            # The model sometimes outputs:
            #   "Complete neutral article here. Use \n between paragraphs.\n\nTitle: ..."
            # The echo prefix is followed by the real rewrite. Strip the prefix
            # and keep everything after it rather than rejecting the whole value.
            _ECHO_PREFIXES = (
                'complete neutral article here',
                'the complete neutral article goes here',
                'your rewritten article here',
            )
            cand_lower = candidate.lower()
            for ep in _ECHO_PREFIXES:
                if cand_lower.startswith(ep):
                    # Find the end of the echo line (usually ends at first \n\n)
                    rest_start = candidate.find('\n\n', len(ep))
                    if rest_start != -1:
                        candidate = candidate[rest_start:].strip()
                        cand_lower = candidate.lower()
                    else:
                        # Fallthrough — strip only the marker phrase itself
                        candidate = candidate[len(ep):].strip(' .,\n')
                        cand_lower = candidate.lower()
                    break

            min_len = int(len(original_text) * 0.55)

            if found_close:
                # Normal path: complete string found
                if len(candidate) >= min_len and candidate.lower() != original_text.lower():
                    return _restore_paragraph_breaks(candidate, original_text)
            else:
                # Truncation recovery: closing quote never found -- model was cut off.
                # Trim to the last sentence boundary so we don't end mid-sentence.
                if len(candidate) >= min_len and candidate.lower() != original_text.lower():
                    last_end = max(
                        candidate.rfind('.'),
                        candidate.rfind('!'),
                        candidate.rfind('?'),
                    )
                    if last_end > int(len(original_text) * 0.4):
                        truncated = candidate[:last_end + 1].strip()
                        self.logger.warning(
                            'NeutralRewriteAgent: response truncated (token limit) — '
                            'recovered %d chars up to last sentence boundary' % len(truncated)
                        )
                        return _restore_paragraph_breaks(truncated, original_text)

        # Strategy 2: model wrapped output in <article> tags instead of JSON
        # e.g. <article>\nTitle: ...\n\nParagraph...\n</article>\n<answer>...
        # Extract only the article prose and discard everything after </article>.
        article_match = re.search(r'<article>\s*(.*?)\s*</article>', stripped, re.DOTALL)
        if article_match:
            candidate = article_match.group(1).strip()
            min_len = int(len(original_text) * 0.55)
            if (
                len(candidate) >= min_len
                and candidate.lower() != original_text.lower()
            ):
                return _restore_paragraph_breaks(candidate, original_text)

        # Strategy 3: accept raw prose if long enough and not JSON-shaped.
        # Guard: strip everything from the first <answer> tag onward so a
        # dangling JSON block at the end of the response is never included.
        if '<answer>' in stripped:
            stripped = stripped[:stripped.index('<answer>')].strip()

        min_len = int(len(original_text) * 0.6)
        # Cap at 3× original length — prevents accepting a verbose/repetitive
        # model response that is technically prose but far too long to be a rewrite.
        max_len = int(len(original_text) * 3.0)
        looks_like_json = stripped.startswith('{') or stripped.startswith('"rewritten')
        if (
            min_len <= len(stripped) <= max_len
            and stripped.lower() != original_text.lower()
            and not looks_like_json
            and ('\n' in stripped or len(stripped) > 200)
        ):
            # Restore paragraph breaks: the model often collapses \n\n into \n
            # or removes them entirely. Re-insert at sentence boundaries where
            # the original article had paragraph breaks.
            stripped = _restore_paragraph_breaks(stripped, original_text)
            return stripped

        return None

    # ------------------------------------------------------------------
    # Public: single pass (backward compat)
    # ------------------------------------------------------------------

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_input(input_data, ['original_text'])

        original_text = input_data['original_text']
        article_id    = input_data.get('article_id', 'unknown')
        bias_verdict  = input_data.get('bias_verdict', {})
        evidence      = input_data.get('evidence', {})
        bias_spans    = input_data.get('bias_spans', [])

        if bias_verdict.get('final_verdict', '').lower() == 'neutral':
            return {
                'article_id':     article_id,
                'rewritten_text': original_text,
                'changes_made':   [],
                'confidence':     0.95,
                'rewrite_needed': False,
                'attempt':        0,
                'retried':        False,
            }

        rewrite = self._single_rewrite(original_text, bias_verdict, evidence, bias_spans)
        return {
            'article_id':     article_id,
            'rewritten_text': rewrite['rewritten_text'],
            'changes_made':   rewrite['changes_made'],
            'confidence':     rewrite['confidence'],
            'rewrite_needed': True,
            'attempt':        1,
            'retried':        False,
            'raw_response':   rewrite['raw_response'],
        }

    # ------------------------------------------------------------------
    # Public: rewrite with quality-guided retry (Upgrade 6)
    # ------------------------------------------------------------------

    def process_with_retry(
        self,
        input_data: Dict[str, Any],
        quality_verifier,
    ) -> Dict[str, Any]:
        """
        Rewrite with quality verification feedback loop.
        Runs up to 1 + MAX_RETRIES attempts; returns best-quality result.
        """
        self.validate_input(input_data, ['original_text'])

        original_text = input_data['original_text']
        article_id    = input_data.get('article_id', 'unknown')
        bias_verdict  = input_data.get('bias_verdict', {})
        evidence      = input_data.get('evidence', {})
        bias_spans    = input_data.get('bias_spans', [])

        if bias_verdict.get('final_verdict', '').lower() == 'neutral':
            return {
                'article_id':      article_id,
                'rewritten_text':  original_text,
                'changes_made':    [],
                'confidence':      0.95,
                'rewrite_needed':  False,
                'attempt':         0,
                'retried':         False,
                'quality_scores':  [],
                'quality_history': [],
            }

        best_rewrite:    Optional[Dict] = None
        best_quality:    float          = -1.0
        quality_scores:  List[float]    = []
        quality_history: List[Dict]     = []
        previous_issues: List[str]      = []
        # current_evidence starts as the upstream evidence and is augmented
        # on each retry with any residual bias terms as synthetic loaded_terms
        # so they appear in the prominent LOADED TERMS TO REPLACE section of
        # the prompt — not just buried in the freetext retry_guidance.
        current_evidence: Dict          = dict(evidence)

        for attempt in range(1, MAX_RETRIES + 2):  # 1..MAX_RETRIES+1

            self.logger.info(
                '[%s] NeutralRewriteAgent: rewrite attempt %d%s'
                % (
                    article_id, attempt,
                    (' (guided by %d quality issues)' % len(previous_issues))
                    if previous_issues else ''
                )
            )

            rewrite = self._single_rewrite(
                original_text, bias_verdict, current_evidence, bias_spans,
                previous_issues=previous_issues if attempt > 1 else None,
                attempt=attempt,
            )

            rewritten_text_raw = rewrite.get('rewritten_text', '') or ''

            # Detect total failure or unchanged output -- force immediate retry
            if (
                rewrite.get('parse_failed')
                or not rewritten_text_raw
                or rewritten_text_raw.strip().lower() == original_text.strip().lower()
            ):
                self.logger.warning(
                    '[%s] NeutralRewriteAgent: attempt %d returned %s text '
                    '-- forcing retry with stricter prompt'
                    % (
                        article_id, attempt,
                        'empty' if not rewritten_text_raw else 'unchanged'
                    )
                )
                if attempt <= MAX_RETRIES:
                    previous_issues = [
                        'Your previous response did not contain a rewritten article. '
                        'You MUST rewrite the article replacing all loaded language. '
                        'Do NOT return the original text. '
                        'Respond ONLY with a JSON object inside <answer> tags. '
                        'The JSON MUST start with { and end with }. '
                        'Key: "rewritten_text" with the complete neutral article as its value.'
                    ]
                    continue
                # All retries exhausted and model never produced a real rewrite.
                # Mark as failed -- do NOT fall back to original silently, as
                # QA would then score original vs original and report 83% quality.
                self.logger.warning(
                    '[%s] NeutralRewriteAgent: all %d attempts exhausted without '
                    'a valid rewrite -- returning rewrite_failed=True'
                    % (article_id, MAX_RETRIES + 1)
                )
                return {
                    'article_id':      article_id,
                    'rewritten_text':  None,
                    'changes_made':    [],
                    'confidence':      0.0,
                    'rewrite_needed':  True,
                    'rewrite_failed':  True,
                    'attempt':         attempt,
                    'retried':         True,
                    'best_quality':    round(best_quality, 4) if best_quality > 0 else 0.0,
                    'quality_scores':  quality_scores,
                    'quality_history': quality_history,
                    'raw_response':    rewrite.get('raw_response', ''),
                }

            # Quality verification
            qa_result = quality_verifier.process({
                'original_text':  original_text,
                'rewritten_text': rewritten_text_raw,
                'article_id':     article_id,
            })
            overall_q = float(qa_result.get('overall_quality', 0.5))
            quality_scores.append(round(overall_q, 4))
            quality_history.append(qa_result)

            self.logger.info(
                '[%s] NeutralRewriteAgent: attempt %d overall_quality=%.3f (threshold=%.2f)'
                % (article_id, attempt, overall_q, QUALITY_THRESHOLD)
            )

            # NOTE: best_rewrite is updated AFTER drift and residual bias
            # penalties below, using the penalised score — not here on the
            # raw QA score. A drift-penalised truncated rewrite must not
            # beat a clean full rewrite with a slightly lower raw score.

            rewritten_text = rewritten_text_raw

            # Semantic entity drift check
            # Pass current_evidence loaded_terms so intentional substitutions
            # (e.g. "Help to Buy" → "Government-backed...") are not flagged as drift.
            drift_score = _semantic_drift_score(
                original_text, rewritten_text,
                loaded_terms=current_evidence.get('loaded_terms', []),
            )
            if drift_score < 0.70 and attempt <= MAX_RETRIES:
                self.logger.warning(
                    '[%s] NeutralRewriteAgent: entity drift detected '
                    '(preservation=%.2f) -- forcing retry'
                    % (article_id, drift_score)
                )
                qa_result.setdefault('remaining_issues', []).append(
                    'Key entities lost (preservation=%.2f) -- '
                    'preserve all named entities, numbers, and proper nouns exactly'
                    % drift_score
                )
                overall_q = min(overall_q, QUALITY_THRESHOLD - 0.01)

            # Meaning inversion check — detects sentences where the model
            # replaced a bias term with its semantic antonym instead of
            # a neutral alternative (e.g. reckless → conservative and prudent)
            inversions = _detect_meaning_inversion(original_text, rewritten_text)
            if inversions and attempt <= MAX_RETRIES:
                self.logger.warning(
                    '[%s] NeutralRewriteAgent: meaning inversion(s) detected: %s'
                    % (article_id, inversions[:2])
                )
                issues = qa_result.setdefault('remaining_issues', [])
                issues.extend(inversions[:3])
                overall_q = min(overall_q, QUALITY_THRESHOLD - 0.01)

            # Residual bias lexicon check — word-boundary + attribution-aware
            # + new-term detection (flags terms introduced by the model)
            # Terms are loaded from knowledge/residual_bias_lexicon.json at
            # startup by _load_residual_lexicon(). Re-run knowledge/build_lexicon.py
            # to refresh terms without touching this file.
            residual_bias = _residual_term_match(
                rewritten_text, _RESIDUAL_BIAS_TERMS,
                original_text=original_text,
            )

            if residual_bias:
                self.logger.warning(
                    '[%s] NeutralRewriteAgent: residual bias terms '
                    'detected in rewrite: %s -- forcing retry'
                    % (article_id, residual_bias)
                )
                issues = qa_result.setdefault('remaining_issues', [])
                for term in residual_bias:
                    issues.append(
                        "Bias term still present: '%s' -- rewrite the ENTIRE SENTENCE "
                        "containing this term; do not just swap the word in isolation" % term
                    )
                overall_q = min(overall_q, QUALITY_THRESHOLD - 0.01)

                # Inject residual terms as synthetic loaded_terms so they appear in
                # the LOADED TERMS TO REPLACE section of the next attempt's prompt.
                # This is far more actionable than the freetext retry_guidance alone.
                if attempt <= MAX_RETRIES:
                    existing_terms = {
                        lt.get('term', '').lower()
                        for lt in current_evidence.get('loaded_terms', [])
                    }
                    synthetic_terms = []
                    for term in residual_bias:
                        if term.lower() not in existing_terms:
                            neutral = _LOADED_NEUTRALS.get(term, _RESIDUAL_TERM_NEUTRALS.get(term, 'neutral equivalent'))
                            synthetic_terms.append({
                                'term':                term,
                                'neutral_alternative': neutral,
                                'explanation':         'residual bias term — must be fully rewritten',
                            })
                    if synthetic_terms:
                        current_evidence = {
                            **current_evidence,
                            'loaded_terms': current_evidence.get('loaded_terms', []) + synthetic_terms,
                        }

            # ── Update best_rewrite using penalised score ─────────────────
            # Only after drift and residual bias checks — a truncated or
            # bias-retaining rewrite must never beat a clean one on score.
            if overall_q > best_quality:
                best_quality = overall_q
                best_rewrite = {**rewrite, 'attempt': attempt, 'quality': overall_q}

            # Accept if quality good and no residual bias
            if overall_q >= QUALITY_THRESHOLD and not residual_bias:
                self.logger.info(
                    '[%s] NeutralRewriteAgent: quality threshold met on attempt %d -- accepting'
                    % (article_id, attempt)
                )
                break

            # Build guidance for next attempt
            if attempt <= MAX_RETRIES:
                previous_issues = qa_result.get('remaining_issues', [])
                if not previous_issues:
                    if float(qa_result.get('neutrality_score', 1.0)) < 0.6:
                        previous_issues.append(
                            'Loaded language still present -- neutralise ALL emotionally '
                            'charged words and rewrite every sentence that contained one'
                        )
                    if float(qa_result.get('meaning_preservation_score', 1.0)) < 0.6:
                        previous_issues.append(
                            'Key facts were altered or lost -- preserve all original information'
                        )
                    if float(qa_result.get('coherence_score', 1.0)) < 0.6:
                        previous_issues.append(
                            'Prose is incoherent -- ensure every sentence reads naturally'
                        )
                self.logger.info(
                    '[%s] NeutralRewriteAgent: retrying -- quality=%.3f < %.2f, issues=%s'
                    % (article_id, overall_q, QUALITY_THRESHOLD, previous_issues[:2])
                )

        retried = len(quality_scores) > 1
        return {
            'article_id':      article_id,
            'rewritten_text':  best_rewrite['rewritten_text'],
            'changes_made':    best_rewrite['changes_made'],
            'confidence':      best_rewrite['confidence'],
            'rewrite_needed':  True,
            'attempt':         best_rewrite['attempt'],
            'retried':         retried,
            'best_quality':    round(best_quality, 4),
            'quality_scores':  quality_scores,
            'quality_history': quality_history,
            'raw_response':    best_rewrite['raw_response'],
        }