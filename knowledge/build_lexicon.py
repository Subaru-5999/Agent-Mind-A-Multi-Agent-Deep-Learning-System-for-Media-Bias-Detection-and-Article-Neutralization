"""
knowledge/build_lexicon.py — Master Lexicon Builder  v6.0
==========================================================

SINGLE SOURCE OF TRUTH for all bias detection lexicons in the pipeline.

Covers all 22 bias types from research literature (MBIB, BABE, Horne et al.,
Lim et al., Hamborg et al.) and generates FOUR output files consumed by
different pipeline components:

  OUTPUT 1: bias_lexicon.json
    Used by: EvidenceAgent (BIAS_LEXICON, lexicon-based span detection)
    Format:  { category: { term: score } }

  OUTPUT 2: residual_bias_lexicon.json
    Used by: NeutralRewriteAgent (_RESIDUAL_BIAS_TERMS post-rewrite check)
    Format:  { terms: [str] }

  OUTPUT 3: neutral_alternatives.json          ← NEW
    Used by: NeutralRewriteAgent (loaded at startup, replaces hardcoded dict)
    Format:  { alternatives: { term: neutral } }

  OUTPUT 4: protected_terms.json               ← NEW
    Used by: EvidenceAgent (_validate_loaded_terms filter)
    Format:  { terms: [str], by_domain: { domain: [str] } }

VALIDATION SCOPE
----------------
  python knowledge/build_lexicon.py --validate
  Requires: pip install datasets
  Reports: BABE coverage%, precision, false-positive rate, protected-term audit

USAGE
-----
  python knowledge/build_lexicon.py              # build all 4 outputs
  python knowledge/build_lexicon.py --validate   # build + validate vs BABE
  python knowledge/build_lexicon.py --dry-run    # stats only, no file writes
  python knowledge/build_lexicon.py --report     # print full term list
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

KNOWLEDGE_DIR = Path(__file__).parent
OUT_LEXICON   = KNOWLEDGE_DIR / "bias_lexicon.json"
OUT_RESIDUAL  = KNOWLEDGE_DIR / "residual_bias_lexicon.json"
OUT_NEUTRALS  = KNOWLEDGE_DIR / "neutral_alternatives.json"
OUT_PROTECTED = KNOWLEDGE_DIR / "protected_terms.json"

# ══════════════════════════════════════════════════════════════════════════════
# MASTER LEXICON
# Each entry: (term, bias_score, neutral_alternative, is_residual)
#
# bias_score:  0.60=mild  0.70=moderate  0.80=strong  0.90+=very strong
# is_residual: True = check in post-rewrite (★ marks most persistent terms)
# ══════════════════════════════════════════════════════════════════════════════

MASTER_LEXICON: Dict[str, List[Tuple[str, float, str, bool]]] = {

    # ── 1. LOADED LANGUAGE ────────────────────────────────────────────────────
    "loaded_language": [
        ("reckless",                  0.85, "controversial",                        True),
        ("recklessly",                0.82, "in a disputed manner",                 False),
        ("reckless gamble",           0.90, "controversial decision",               True),
        ("deeply flawed",             0.87, "criticised",                           True),
        ("fundamentally flawed",      0.87, "strongly criticised",                  True),
        ("fatally flawed",            0.90, "strongly criticised",                  True),
        ("deeply troubling",          0.78, "concerning",                           False),
        ("deeply concerning",         0.75, "concerning",                           False),
        ("deeply alarming",           0.80, "concerning",                           False),
        ("disastrous",                0.88, "deeply problematic",                   True),
        ("catastrophic",              0.88, "severely damaging",                    True),
        ("devastating",               0.82, "significant",                          False),
        ("incompetent",               0.87, "criticised for performance",           True),
        ("gross incompetence",        0.92, "significant performance failures",     True),
        ("chaotic",                   0.82, "disorganised",                         True),
        ("utter chaos",               0.88, "significant disorder",                 True),
        ("absurd",                    0.82, "disputed",                             True),
        ("ludicrous",                 0.85, "disputed",                             True),
        ("preposterous",              0.85, "disputed",                             False),
        ("outrageous",                0.85, "strongly disputed",                    True),
        ("alarming",                  0.55, "notable",                              False),   # v5.3: demoted — common in factual reporting
        ("shocking",                  0.55, "notable",                              False),   # v5.3: demoted — common in factual reporting
        ("jaw-dropping",              0.78, "significant",                          False),
        ("appalling",                 0.85, "strongly criticised",                  True),
        ("disgraceful",               0.87, "strongly criticised",                  True),
        ("shameful",                  0.85, "criticised",                           True),
        ("scandalous",                0.85, "disputed",                             True),
        ("reprehensible",             0.88, "strongly criticised",                  False),
        ("deplorable",                0.87, "criticised",                           True),
        ("inexcusable",               0.85, "criticised",                           False),
        ("dangerous",                 0.50, "risky",                                False),   # v5.3: demoted — appears in many neutral contexts
        ("gravely dangerous",         0.85, "high-risk",                            False),
        ("toxic",                     0.80, "harmful",                              False),
        ("toxic policies",            0.85, "harmful policies",                     False),
        ("destructive",               0.78, "harmful",                              False),
        ("morally bankrupt",          0.88, "ethically questioned",                 False),
        ("hapless",                   0.80, "struggling",                           False),
        ("feckless",                  0.82, "ineffective",                          False),
        ("spineless",                 0.85, "lacking resolve",                      False),
        ("cowardly",                  0.82, "risk-averse",                          False),
        ("dishonest",                 0.85, "questioned for accuracy",              False),
        ("hypocritical",              0.82, "inconsistent",                         False),
        ("self-serving",              0.80, "acting in self-interest",              False),
        ("clueless",                  0.82, "uninformed",                           False),
        ("poor judgment",             0.80, "a questioned decision",                True),
        ("bad judgment",              0.78, "a questioned decision",                False),
    ],

    # ── 2. ATTACK VERBS ───────────────────────────────────────────────────────
    "attack_verbs": [
        ("slammed",                   0.88, "criticised",                           True),
        ("blasted",                   0.88, "criticised",                           True),
        ("lambasted",                 0.88, "criticised",                           True),
        ("savaged",                   0.90, "strongly criticised",                  True),
        ("skewered",                  0.87, "criticised",                           False),
        ("eviscerated",               0.90, "strongly criticised",                  True),
        ("torn apart",                0.85, "criticised",                           False),
        ("ripped into",               0.85, "criticised",                           False),
        ("hammered",                  0.82, "criticised",                           False),
        ("denounced",                 0.80, "criticised",                           False),
        ("strongly condemned",        0.85, "criticised",                           True),
        ("excoriated",                0.88, "strongly criticised",                  True),
        ("decried",                   0.80, "criticised",                           False),
        ("furiously attacked",        0.88, "strongly criticised",                  False),
        ("fiercely attacked",         0.85, "strongly criticised",                  False),
        ("roundly criticised",        0.78, "criticised",                           False),
        ("pilloried",                 0.85, "strongly criticised",                  False),
    ],

    # ── 3. PRAISE FRAMING ─────────────────────────────────────────────────────
    "praise_framing": [
        ("hailed",                    0.82, "described positively",                 True),
        ("hailed as",                 0.82, "described as",                         True),
        ("widely praised",            0.80, "received support from",                True),
        ("praised",                    0.58, "described positively by",              True),   # v5.3: demoted — legitimate reporting verb
        ("commended",                  0.58, "noted positively by",                  True),   # v5.3: demoted — legitimate reporting verb
        ("celebrated",                0.72, "noted positively",                     False),
        ("historic milestone",        0.82, "significant development",              True),
        ("landmark achievement",      0.85, "notable policy decision",              True),
        ("landmark victory",          0.85, "electoral outcome",                    True),
        ("landmark legislation",      0.82, "significant legislation",              True),
        ("landmark decision",         0.80, "significant decision",                 True),
        ("landmark bill",             0.82, "significant bill",                     True),
        ("resounding victory",        0.85, "clear outcome",                        True),
        ("triumphant",                0.80, "successful",                           True),
        ("historic victory",          0.80, "electoral win",                        False),
        ("transformative",            0.72, "significant",                          True),
        ("groundbreaking",            0.72, "new",                                  True),
        ("visionary",                 0.78, "forward-looking",                      True),
        ("bold and visionary",        0.82, "ambitious",                            True),
        ("visionary leadership",      0.80, "leadership",                           True),
        ("masterstroke",              0.85, "strategic decision",                   False),
        ("masterplan",                0.80, "plan",                                 True),
        ("sweeping reform",           0.72, "reform package",                       True),
        ("bold solution",             0.72, "proposed solution",                    True),
        ("bold move",                  0.55, "decision",                             False),   # v5.3: demoted — often neutral descriptor
        ("decisive corner",           0.75, "significant point",                    True),
        ("game-changer",              0.78, "significant development",              False),
        ("groundbreaking accord",     0.75, "agreement",                            True),
        ("historic accord",           0.72, "agreement",                            False),
        ("definitive proof",          0.78, "evidence",                             True),
        ("turning point",              0.55, "significant development",              False),   # v5.3: demoted — neutral analytical phrase
        ("visionary piece",           0.78, "significant piece",                    True),
        ("champion",                  0.50, "support",                              False),   # v5.3: demoted — sports/advocacy neutral
        ("championed",                0.70, "supported",                            False),
    ],

    # ── 4. PROCESS ATTACK ─────────────────────────────────────────────────────
    "process_attack": [
        ("rammed through",            0.88, "passed",                              True),
        ("steamrolled",               0.85, "proceeded despite objections",        True),
        ("railroaded",                0.85, "passed without adequate debate",      True),
        ("pushed through",            0.80, "passed",                              True),
        ("forced through",            0.80, "passed",                              True),
        ("rushed through",            0.78, "expedited",                           False),
        ("bypassed parliament",       0.85, "did not go through parliament",       True),
        ("bypassed congress",         0.85, "did not go through congress",         True),
        ("bypassed scrutiny",         0.85, "avoided scrutiny",                    True),
        ("circumvented parliament",   0.87, "bypassed parliamentary process",      False),
        ("without debate",            0.72, "without extended debate",             False),
        ("behind closed doors",       0.78, "without public consultation",         True),
        ("in secret",                 0.80, "without public disclosure",           False),
        ("without accountability",    0.80, "with limited accountability",         False),
        ("undemocratic",              0.80, "procedurally questioned",             False),
        ("secretive",                 0.75, "non-transparent",                     False),
        ("opaque",                    0.70, "non-transparent",                     False),
        ("without meaningful consultation", 0.82, "without broad consultation",    True),
        ("without proper consultation",     0.80, "without full consultation",     False),
        ("without consultation",      0.72, "without broader consultation",        False),
    ],

    # ── 5. FAILURE / INCOMPETENCE ─────────────────────────────────────────────
    "failure_incompetence": [
        ("fiasco",                    0.88, "significant setback",                 True),
        ("debacle",                   0.88, "significant setback",                 True),
        ("bungled",                   0.87, "poorly executed",                     True),
        ("botched",                   0.87, "problematic",                         True),
        ("blunder",                   0.82, "error",                               False),
        ("blundered",                 0.82, "made an error",                       False),
        ("mismanaged",                0.82, "handled poorly",                      False),
        ("ill-conceived",             0.85, "poorly designed",                     True),
        ("ill-advised",               0.80, "questioned",                          False),
        ("poorly thought out",        0.82, "poorly planned",                      False),
        ("poorly planned",            0.80, "inadequately planned",                False),
        ("half-baked",                0.85, "inadequately developed",              True),
        ("abject failure",            0.90, "significant failure",                 True),
        ("repeated failures",         0.82, "consistent underperformance",         False),
        ("failed spectacularly",      0.88, "did not achieve its goals",           True),
        ("fails spectacularly",       0.88, "has not achieved its goals",          True),
        ("track record of failure",   0.85, "history of underperformance",         False),
        ("shambolic",                 0.88, "poorly managed",                      False),
        ("amateurish",                0.85, "inexperienced",                       False),
        ("charade",                   0.85, "questioned process",                  False),
        ("farce",                     0.85, "questioned process",                  False),
    ],

    # ── 6. ARROGANCE / DISCONNECT ─────────────────────────────────────────────
    "arrogance_disconnect": [
        ("breathtaking arrogance",    0.90, "drew criticism for the approach",     True),
        ("arrogance",                 0.78, "assertive approach",                  False),
        ("arrogant",                  0.80, "assertive",                           False),
        ("out of touch",              0.82, "questioned for awareness",            True),
        ("disconnected from reality", 0.82, "questioned for awareness",            True),
        ("tone-deaf",                 0.82, "insensitive",                         True),
        ("dismissive",                0.75, "unresponsive to",                     False),
        ("ignores the concerns",      0.78, "has not addressed concerns",          False),
        ("refuses to listen",         0.80, "has not responded to",                False),
        ("stubborn",                  0.55, "firm",                                False),   # v5.3: demoted — often neutral descriptor
        ("contempt",                  0.80, "disregard",                           False),
        ("patronising",               0.78, "condescending",                       False),
    ],

    # ── 7. TRANSPARENCY ATTACK ────────────────────────────────────────────────
    "transparency_attack": [
        ("little transparency",       0.80, "limited public disclosure",           True),
        ("lack of transparency",      0.80, "limited transparency",                True),
        ("no transparency",           0.82, "without public disclosure",           False),
        ("lacking transparency",      0.78, "with limited transparency",           False),
        ("cover-up",                  0.88, "disputed handling",                   False),
        ("concealed",                 0.82, "not publicly disclosed",              False),
        ("secret agenda",             0.88, "unstated priorities",                 False),
        ("hidden agenda",             0.88, "unstated priorities",                 True),
        ("without accountability",    0.80, "with limited accountability",         False),
        ("questioned the transparency", 0.70, "raised transparency concerns",      False),
        ("transparency questions",    0.70, "transparency concerns",               False),
    ],

    # ── 8. FINANCIAL BURDEN ───────────────────────────────────────────────────
    "financial_burden": [
        ("wasteful spending",         0.85, "questioned expenditure",              True),
        ("crippling debt",            0.87, "significant debt",                    True),
        ("squandering",               0.85, "spending",                            True),
        ("significant financial burden", 0.82, "substantial cost",                 True),
        ("burden on taxpayers",       0.80, "cost to taxpayers",                   True),
        ("costly experiment",         0.82, "costly initiative",                   True),
        ("costly policy",             0.78, "expensive policy",                    True),
        ("ballooning costs",          0.82, "increasing costs",                    True),
        ("spiralling costs",          0.82, "rising costs",                        False),
        ("eye-watering cost",         0.80, "significant cost",                    False),
        ("blank cheque",              0.82, "open-ended commitment",               True),
        ("money pit",                 0.85, "costly project",                      False),
        ("financial black hole",      0.85, "significant cost overrun",            False),
        ("drain on resources",        0.78, "use of resources",                    False),
        ("fiscal recklessness",       0.85, "disputed fiscal approach",            False),
        ("little to show for",        0.82, "with limited demonstrated results",   True),
    ],

    # ── 9. POLITICAL MANIPULATION ─────────────────────────────────────────────
    "political_manipulation": [
        ("political theater",         0.85, "political posturing, according to critics", True),
        ("political theatre",         0.85, "political posturing, according to critics", True),
        ("political posturing",       0.82, "political disagreement",              True),
        ("political point-scoring",   0.82, "political disagreement",              True),
        ("political optics",          0.78, "political considerations",            True),
        ("election stunt",            0.88, "campaign initiative",                 True),
        ("campaign stunt",            0.88, "campaign initiative",                 True),
        ("political stunt",           0.85, "political initiative",                False),
        ("cynical ploy",              0.88, "strategic move",                      True),
        ("cynical move",              0.85, "strategic decision",                  True),
        ("cynical attempt",           0.85, "attempt",                             True),
        ("cynical political manoeuvre", 0.88, "political decision",                True),
        ("cynical calculation",       0.82, "strategic consideration",             False),
        ("purely political",          0.78, "politically motivated",               False),
        ("electioneering",            0.80, "electoral strategy",                  False),
        ("grandstanding",             0.82, "political posturing",                 False),
        ("scaremongering",            0.85, "criticism",                           True),
        ("fearmongering",             0.85, "alarmist claims",                     False),
        ("dog whistle",               0.88, "coded political message",             False),
        ("playing politics",          0.78, "prioritising politics",               False),
        ("virtue signalling",         0.82, "public statement of values",          False),
        ("populist move",             0.60, "broadly appealing decision",          False),   # v5.3: demoted — mostly descriptive
        ("designed to derail",        0.85, "opposing",                            True),
    ],

    # ── 10. CONSPIRACY / DELEGITIMISATION ─────────────────────────────────────
    "conspiracy_language": [
        ("power grab",                0.88, "expansion of authority",              True),
        ("orchestrating",             0.80, "coordinating",                        False),
        ("orchestrated campaign",     0.85, "coordinated campaign",                False),
        ("orchestrating delays",      0.82, "causing delays",                      True),
        ("puppet",                    0.88, "representative",                      False),
        ("lackey",                    0.90, "supporter",                           False),
        ("backroom deal",             0.85, "private agreement",                   True),
        ("cronyism",                  0.88, "questioned appointments",             False),
        ("nepotism",                  0.88, "questioned appointments",             False),
        ("collusion",                 0.85, "coordination",                        False),
        ("smokescreen",               0.85, "deflection",                          False),
        ("distraction tactic",        0.82, "diversion",                           False),
        ("manufactured crisis",       0.85, "disputed crisis characterisation",    False),
        ("deep state",                0.88, "government bureaucracy",              False),
        ("rigged",                    0.88, "questioned",                          False),
        ("rigged election",           0.90, "disputed election",                   False),
        ("hidden agenda",             0.88, "unstated priorities",                 True),
    ],

    # ── 11. OPPOSITION ATTACK ─────────────────────────────────────────────────
    "opposition_attack": [
        ("obstructionist",            0.85, "opposing",                            True),
        ("derail legislation",        0.85, "oppose the legislation",              True),
        ("derail the bill",           0.85, "oppose the bill",                     True),
        ("derail any",                0.80, "oppose",                              True),
        ("block progress",            0.80, "oppose the proposal",                 True),
        ("run down the clock",        0.82, "delay proceedings",                   True),
        ("desperate bid",             0.80, "effort",                              True),
        ("desperate move",            0.80, "move",                                True),
        ("desperate attempt",         0.82, "attempt",                             False),
        ("last-ditch",                0.78, "final",                               True),
        ("wildly optimistic",         0.80, "ambitious",                           True),
        ("politically motivated campaign", 0.85, "opposition campaign",            True),
        ("politically motivated attempt",  0.85, "opposition attempt",             True),
        ("politically motivated move",     0.82, "political decision",             True),
    ],

    # ── 12. SCEPTICISM FRAMING ────────────────────────────────────────────────
    "scepticism_framing": [
        ("remain skeptical",          0.78, "have expressed doubts",               True),
        ("remain deeply skeptical",   0.82, "have expressed significant doubts",   True),
        ("deeply skeptical",          0.80, "sceptical",                           True),
        ("growing skepticism",        0.75, "increasing doubts",                   False),
        ("raise serious doubts",      0.80, "raise questions",                     False),
        ("failed to meet expectations", 0.80, "performed below expectations",      False),
        ("uncertain benefits",        0.72, "disputed benefits",                   False),
        ("will be any different",     0.70, "may produce different results",       False),
    ],

    # ── 13. INEQUALITY FRAMING ────────────────────────────────────────────────
    "inequality_framing": [
        ("widen the gap",             0.82, "increase the disparity",              True),
        ("deepening inequality",      0.80, "increasing inequality",               False),
        ("increase the disparity",    0.70, "affect income distribution",          False),
        ("divert valuable resources", 0.78, "reallocate resources",                False),
        ("benefit the wealthy",       0.78, "primarily benefit higher-income earners", False),
        ("benefit corporations",      0.78, "primarily benefit corporations",      False),
        ("at the expense of",         0.70, "with costs borne by",                 False),
        ("profit over people",        0.85, "prioritising profitability",          False),
        ("erode public trust",        0.80, "reduce public confidence",            True),
        ("undermine democracy",       0.85, "weaken democratic processes",         True),
        ("undermine the quality",     0.75, "reduce the quality",                  True),
    ],

    # ── 14. SPECULATION / FEAR ────────────────────────────────────────────────
    "speculation_fear": [
        ("could spell disaster",      0.85, "could have significant negative consequences", False),
        ("could prove disastrous",    0.85, "could have negative consequences",    False),
        ("could destroy",             0.85, "could significantly harm",            False),
        ("on the brink",              0.80, "at risk of",                          False),
        ("teetering on",              0.78, "at risk of",                          False),
        ("inevitable collapse",       0.88, "possible decline",                    False),
        ("inevitable failure",        0.88, "risk of failure",                     False),
        ("sparks outrage",            0.82, "draws criticism",                     True),
        ("sparks fury",               0.82, "draws criticism",                     False),
        ("widespread alarm",          0.78, "significant concern",                 False),
        ("growing fears",             0.75, "increasing concern",                  False),
        ("deepening crisis",          0.78, "ongoing challenges",                  False),
        ("ticking time bomb",         0.88, "significant unresolved risk",         False),
        ("doomed to fail",            0.88, "at risk of not succeeding",           False),
        ("pour fuel on",              0.78, "exacerbate",                          True),
        ("powder keg",                0.85, "volatile situation",                  False),
    ],

    # ── 15. IDENTITY / POLITICAL LABELING ─────────────────────────────────────
    "identity_labeling": [
        ("radical left",              0.88, "left-wing",                           False),
        ("far-left",                  0.82, "left-wing",                           False),
        ("extreme left",              0.85, "left-wing",                           False),
        ("radical right",             0.88, "right-wing",                          False),
        ("far-right",                 0.82, "right-wing",                          False),
        ("extreme right",             0.85, "right-wing",                          False),
        ("the elites",                0.78, "established interests",               False),
        ("globalists",                0.85, "internationally oriented groups",     False),
        ("woke",                      0.78, "progressive",                         False),
        ("woke agenda",               0.85, "progressive agenda",                  False),
        ("climate alarmists",         0.85, "climate advocates",                   False),
        ("climate denialists",        0.82, "climate sceptics",                    False),
        ("climate denier",            0.82, "climate sceptic",                     False),
        ("eco-extremists",            0.88, "environmental advocates",             False),
        ("anti-vaxxers",              0.75, "vaccine-hesitant individuals",        False),
        ("open borders advocates",    0.80, "immigration reform advocates",        False),
    ],

    # ── 16. SENSATIONALISM ────────────────────────────────────────────────────
    "sensationalism": [
        ("bombshell",                 0.82, "significant",                         False),
        ("bombshell revelation",      0.85, "significant disclosure",              True),
        ("explosive claims",          0.82, "significant claims",                  False),
        ("shocking revelation",       0.80, "notable disclosure",                  False),
        ("seismic shift",             0.80, "significant change",                  False),
        ("unprecedented crisis",      0.78, "significant crisis",                  False),
        ("total disaster",            0.88, "major setback",                       False),
        ("in tatters",                0.85, "significantly damaged",               False),
        ("lies in ruins",             0.88, "has failed",                          False),
        ("descent into chaos",        0.88, "period of disorder",                  False),
        ("spiralling out of control", 0.85, "deteriorating",                       False),
        ("war on",                    0.78, "campaign against",                    False),
        ("battle against",             0.50, "effort to address",                   False),   # v5.3: demoted — common neutral metaphor
    ],

    # ── 17. US/THEM FRAMING ───────────────────────────────────────────────────
    "us_them_framing": [
        ("ordinary working families", 0.72, "working families",                    False),
        ("hard-working taxpayers",    0.75, "taxpayers",                           False),
        ("the people vs",             0.82, "the public vs",                       False),
        ("real Australians",          0.88, "Australians",                         False),
        ("real Americans",            0.88, "Americans",                           False),
        ("true patriots",             0.88, "patriotic citizens",                  False),
        ("invasion",                  0.82, "significant increase",                False),
        ("flood of",                  0.80, "large number of",                     False),
        ("swamped",                   0.82, "experiencing large numbers of",       False),
        ("infested",                  0.90, "affected by",                         False),
        ("them vs us",                0.85, "competing interests",                 False),
    ],

    # ── 18. ECONOMIC FRAMING ─────────────────────────────────────────────────
    "economic_framing": [
        ("economic masterplan",       0.78, "economic plan",                       False),
        ("economic miracle",          0.82, "economic improvement",                False),
        ("economic catastrophe",      0.88, "economic downturn",                   False),
        ("economic disaster",         0.85, "economic challenge",                  False),
        ("broken economy",            0.85, "underperforming economy",             True),
        ("economic mismanagement",    0.85, "questioned economic management",      False),
        ("tax grab",                  0.85, "tax increase",                        False),
        ("tax hike",                  0.60, "tax increase",                        False),   # v5.3: demoted — commonly used factually
        ("job-killing",               0.85, "employment-affecting",                False),
        ("job-destroying",            0.85, "employment-reducing",                 False),
        ("crippling regulations",     0.85, "significant regulations",             False),
        ("red tape",                  0.58, "regulation",                          False),   # v5.3: demoted — common neutral descriptor
        ("overheated market",         0.72, "elevated market",                     True),
    ],

    # ── 19. IMMIGRATION FRAMING ───────────────────────────────────────────────
    "immigration_framing": [
        ("illegal immigrants",        0.80, "undocumented immigrants",             False),
        ("illegal aliens",            0.85, "undocumented immigrants",             False),
        ("bogus asylum seekers",      0.90, "asylum seekers",                      True),
        ("benefit tourists",          0.90, "benefits recipients",                 True),
        ("benefit cheats",            0.88, "people who misuse benefits",          True),
        ("border chaos",              0.85, "border management challenges",        True),
        ("border crisis",             0.78, "border management challenges",        False),
        ("migrant surge",             0.80, "increase in migration",               False),
        ("wave of migrants",          0.80, "significant migration",               False),
        ("uncontrolled immigration",  0.82, "immigration without restrictions",    False),
        ("mass immigration",          0.62, "large-scale immigration",             False),   # v5.3: demoted — descriptive usage common
    ],

    # ── 20. FALSE BALANCE ─────────────────────────────────────────────────────
    "false_balance": [
        ("so-called",                 0.72, "described as",                        False),
        ("so-called experts",         0.80, "experts",                             False),
        ("so-called science",         0.85, "the science",                         False),
        ("debate rages",              0.72, "debate continues",                    False),
        ("controversy surrounds",     0.55, "questions have been raised about",    False),   # v5.3: demoted — journalistic neutral
        ("alleged",                   0.40, "reported",                              False),   # v5.3: demoted — neutral legal/journalistic usage
        ("purported",                 0.65, "described",                           False),
        ("supposed",                  0.65, "described",                           False),
        ("so-called benefits",        0.78, "claimed benefits",                    False),
    ],

    # ── 21. UNSUPPORTED CLAIMS ────────────────────────────────────────────────
    "unsupported_claims": [
        ("everyone knows",            0.82, "it is widely held that",              False),
        ("it is obvious that",        0.75, "some argue",                          False),
        ("undeniably",                0.72, "arguably",                            False),
        ("undeniable truth",          0.78, "widely accepted view",                False),
        ("proves once and for all",   0.82, "provides evidence",                   False),
        ("definitively proves",       0.80, "provides evidence for",               False),
        ("categorically false",       0.75, "disputed",                            False),
        ("will definitely",           0.70, "is expected to",                      False),
        ("will certainly",            0.70, "is expected to",                      False),
        ("without question",          0.72, "according to proponents",             False),
        ("beyond doubt",              0.75, "widely argued",                       False),
    ],

    # ── 22. LEGITIMACY ATTACKS ────────────────────────────────────────────────
    "legitimacy_attacks": [
        ("sham",                      0.85, "questioned process",                  False),
        ("mockery",                   0.85, "questioned process",                  False),
        ("hollow promise",            0.82, "unfulfilled commitment",              False),
        ("empty promise",             0.82, "unfulfilled commitment",              False),
        ("broken promise",            0.78, "unfulfilled commitment",              False),
        ("window dressing",           0.82, "cosmetic change",                     False),
        ("tokenism",                  0.80, "symbolic gesture",                    False),
        ("lip service",               0.78, "symbolic acknowledgement",            False),
        ("banana republic",           0.90, "questioned governance",               True),
        ("corrupt",                   0.82, "questioned for integrity",            False),
        ("deeply corrupt",            0.88, "questioned for integrity",            False),
        ("political circus",          0.85, "contested political process",         False),
        ("broken system",             0.82, "questioned system",                   False),
        ("rigged system",             0.88, "questioned system",                   False),
        ("systemic failure",          0.80, "significant systemic challenges",     False),
    ],

    # ── 23. PERSONAL ATTACKS / INFORMAL (v5.3) ────────────────────────────────
    # Common in MBIB comment/social-media content. The 3B models under-flag
    # these because they read as casual; explicit lexicon coverage helps.
    "personal_attacks_informal": [
        ("pathetic",                  0.72, "disappointing",                       False),
        ("pathetic excuse",           0.82, "inadequate attempt",                  True),
        ("clown",                     0.78, "figure",                              False),
        ("clowns",                    0.78, "figures",                             False),
        ("clownshow",                 0.85, "disorderly proceedings",              False),
        ("moron",                     0.85, "critic",                              False),
        ("morons",                    0.85, "critics",                             False),
        ("idiot",                     0.82, "individual",                          False),
        ("idiots",                    0.82, "individuals",                         False),
        ("stupid",                    0.72, "ill-advised",                         False),
        ("how stupid",                0.82, "how misguided",                       True),
        ("just stupid",               0.80, "misguided",                           False),
        ("loser",                     0.78, "person",                              False),
        ("losers",                    0.78, "people",                              False),
        ("sore loser",                0.82, "reluctant concession",                False),
        ("snowflake",                 0.82, "critic",                              False),
        ("snowflakes",                0.82, "critics",                             False),
        ("sheeple",                   0.85, "the public",                          False),
        ("what a joke",               0.85, "a questioned move",                   True),
        ("give me a break",           0.72, "disputed",                            False),
        ("you've got to be kidding",  0.78, "highly questioned",                   False),
        ("how dare",                  0.78, "criticism of",                        False),
    ],

    # ── 24. CODED GROUP ATTACKS (v5.3) ────────────────────────────────────────
    # Explicitly covers MBIB's hate-speech + racial-bias + gender-bias bias_type
    # categories. These are terms with racial/ethnic/gender coding that signal
    # bias even when used in ostensibly neutral prose.
    "group_attack_coded": [
        ("thug",                      0.82, "individual",                          False),
        ("thugs",                     0.82, "individuals",                         False),
        ("superpredator",             0.92, "offender",                            False),
        ("super predators",           0.92, "offenders",                           False),
        ("super-predator",            0.92, "offender",                            False),
        ("welfare queen",             0.92, "benefits recipient",                  False),
        ("welfare queens",            0.92, "benefits recipients",                 False),
        ("anchor baby",               0.92, "child of immigrants",                 False),
        ("anchor babies",             0.92, "children of immigrants",              False),
        ("chain migration",           0.82, "family-based immigration",            False),
        ("inner city",                0.65, "urban area",                          False),
        ("inner-city problem",        0.80, "urban challenge",                     False),
        ("ghetto",                    0.75, "neighbourhood",                       False),
        ("illegals",                  0.82, "undocumented individuals",            False),
        ("the blacks",                0.82, "Black people",                        False),
        ("the jews",                  0.82, "Jewish people",                       False),
        ("the gays",                  0.82, "LGBTQ people",                        False),
        ("feminazi",                  0.92, "feminist",                            False),
        ("feminazis",                 0.92, "feminists",                           False),
        ("nasty woman",               0.85, "female opponent",                     False),
        ("hysterical women",          0.88, "women",                               False),
        ("savages",                   0.88, "people",                              False),
        ("animals",                   0.75, "people",                              False),
        ("vermin",                    0.92, "people",                              False),
        ("parasites",                 0.88, "people",                              False),
        ("plague on society",         0.88, "social challenge",                    False),
    ],

    # ── 25. TRIBAL LABELS (v5.3) ──────────────────────────────────────────────
    # Political-tribal shorthand that signals partisanship, common in MBIB
    # comment/opinion content.
    "tribal_labels": [
        ("libtard",                   0.92, "critic of liberalism",                False),
        ("libtards",                  0.92, "critics of liberalism",               False),
        ("repugnican",                0.92, "Republican",                          False),
        ("repugnicans",               0.92, "Republicans",                         False),
        ("dems",                      0.55, "Democrats",                           False),   # mild abbreviation
        ("libs",                      0.68, "liberals",                            False),
        ("rinos",                     0.80, "moderate Republicans",                False),
        ("drumpf",                    0.85, "Trump",                               False),
        ("obummer",                   0.85, "Obama",                               False),
        ("killary",                   0.90, "Clinton",                             False),
        ("trump haters",              0.82, "Trump critics",                       False),
        ("obama haters",              0.82, "Obama critics",                       False),
        ("bernie bros",               0.72, "Sanders supporters",                  False),
        ("trumpers",                  0.72, "Trump supporters",                    False),
        ("maga hat",                  0.60, "campaign supporter",                  False),
        ("lib media",                 0.85, "media",                               False),
        ("liberal media",             0.72, "mainstream media",                    False),
        ("mainstream media lies",     0.92, "disputed mainstream reporting",       True),
        ("fake news media",           0.88, "media",                               False),
    ],

    # ── 26. RHETORICAL EXAGGERATION / ABSOLUTISM (v5.3) ───────────────────────
    # Sweeping generalisations that amplify bias — common in MBIB opinion
    # content; the 3B evidence agent misses them because individually each
    # word is mild.
    "rhetorical_exaggeration": [
        ("always lies",               0.85, "is often inaccurate",                 False),
        ("always lying",              0.85, "is often inaccurate",                 False),
        ("never tells the truth",     0.85, "often inaccurate",                    False),
        ("never been more",           0.62, "increasingly",                        False),
        ("nothing but",               0.68, "primarily",                           False),
        ("all they do is",            0.78, "a pattern of",                        False),
        ("they all",                  0.55, "many",                                False),
        ("every single one",          0.60, "many",                                False),
        ("all of them",               0.55, "many of them",                        False),
        ("completely corrupt",        0.90, "has integrity concerns",              False),
        ("completely incompetent",    0.90, "has performance concerns",            False),
        ("worst in history",          0.85, "below historical averages",           False),
        ("best in history",           0.72, "highly rated historically",           False),
        ("worst ever",                0.80, "poorly rated",                        False),
        ("best ever",                 0.65, "highly rated",                        False),
        ("total failure",             0.85, "did not achieve goals",               False),
        ("utter failure",             0.85, "did not achieve goals",               False),
        ("complete disaster",         0.88, "significant setback",                 False),
        ("absolute disaster",         0.88, "significant setback",                 False),
    ],
}


# ══════════════════════════════════════════════════════════════════════════════
# PROTECTED TERMS
# Scientific, domain, and neutral vocabulary that must never be flagged
# as bias by the LLM. Loaded by EvidenceAgent at startup.
# ══════════════════════════════════════════════════════════════════════════════

PROTECTED_TERMS: Dict[str, List[str]] = {
    "climate_science": [
        "climate change", "global warming", "carbon emissions", "fossil fuels",
        "renewable energy", "carbon neutral", "net zero", "net-zero",
        "carbon footprint", "climate action", "climate policy", "carbon tax",
        "emissions trading", "paris agreement", "paris accord",
        "cop26", "cop27", "cop28", "cop29", "ipcc",
        "carbon dioxide", "methane emissions", "sea level rise",
        "extreme weather", "climate adaptation", "climate mitigation",
        "decarbonisation", "decarbonization", "greenhouse gas", "greenhouse gases",
    ],
    "economics": [
        "inflation", "interest rate", "interest rates", "gdp",
        "gross domestic product", "recession", "economic growth",
        "monetary policy", "fiscal policy", "budget deficit",
        "national debt", "public debt", "quantitative easing",
        "central bank", "federal reserve", "reserve bank", "benchmark rate",
        "mortgage", "mortgage rate", "interest rate rise", "rate rise",
        "wage growth", "unemployment rate", "cost of living", "cost-of-living",
        "trade deficit", "trade surplus", "economic output", "productivity",
        "tax revenue", "government spending", "public expenditure",
        "welfare spending", "social security", "pension fund",
        "percentage points", "basis points", "inflation target",
    ],
    "public_health": [
        "vaccine", "vaccination", "immunisation", "immunization",
        "pandemic", "epidemic", "public health", "health system",
        "health care", "healthcare", "nhs", "medicare", "medicaid",
        "hospital", "clinical trial", "peer-reviewed",
        "mortality rate", "infection rate", "case fatality",
        "herd immunity", "lockdown", "quarantine", "social distancing",
    ],
    "democratic_process": [
        "election", "elections", "vote", "voting", "ballot", "referendum",
        "parliament", "congress", "senate", "legislature", "legislation",
        "bill", "act of parliament", "committee", "inquiry", "review",
        "bipartisan", "crossbench", "coalition", "majority government",
        "minority government", "hung parliament", "by-election",
        "constituency", "electorate", "polling", "polling day",
        "first reading", "second reading", "final reading",
        "passed its first reading", "committee stage",
    ],
    "immigration_neutral": [
        "immigration", "migration", "migrants", "refugees",
        "asylum seekers", "asylum seeker", "asylum claim",
        "visa", "residency", "citizenship", "border", "border control",
        "customs", "immigration policy", "humanitarian visa",
        "refugee convention", "unhcr",
    ],
    "legal": [
        "court", "judge", "verdict", "sentence", "appeal",
        "ruling", "judgment", "plaintiff", "defendant",
        "prosecution", "defence", "due process", "rule of law",
        "constitutional", "unconstitutional", "judicial review",
        "habeas corpus", "presumption of innocence",
    ],
    "military_security": [
        "defence", "defense", "military", "armed forces",
        "national security", "intelligence", "nato", "alliance",
        "treaty", "sanctions", "diplomacy", "diplomatic",
        "foreign policy", "geopolitical",
    ],
    "science_technology": [
        "artificial intelligence", "machine learning", "algorithm",
        "nuclear energy", "nuclear power", "solar power", "wind power",
        "electric vehicle", "battery technology", "semiconductor",
        "5g", "quantum computing", "biotechnology", "gene editing",
    ],
}

_ALL_PROTECTED: List[str] = [t for terms in PROTECTED_TERMS.values() for t in terms]


# ══════════════════════════════════════════════════════════════════════════════
# BUILD FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def build_bias_lexicon() -> Dict[str, Dict[str, float]]:
    return {cat: {term: score for term, score, _, _ in entries}
            for cat, entries in MASTER_LEXICON.items()}


def build_residual_terms() -> List[str]:
    terms = set()
    for entries in MASTER_LEXICON.values():
        for term, _, _, is_residual in entries:
            if is_residual:
                terms.add(term)
    return sorted(terms)


def build_neutral_alternatives() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for entries in MASTER_LEXICON.values():
        for term, _, neutral, _ in entries:
            if neutral:
                out[term] = neutral
    return out


def build_protected() -> Dict[str, object]:
    return {
        "terms":     _ALL_PROTECTED,
        "by_domain": {d: terms for d, terms in PROTECTED_TERMS.items()},
    }


def compute_stats() -> Dict:
    total    = sum(len(e) for e in MASTER_LEXICON.values())
    residual = build_residual_terms()
    neutrals = build_neutral_alternatives()
    res_covered = len([t for t in residual if t in neutrals])
    return {
        "categories":            len(MASTER_LEXICON),
        "total_terms":           total,
        "residual_terms":        len(residual),
        "neutral_alternatives":  len(neutrals),
        "total_coverage_pct":    round(len(neutrals) / max(total, 1) * 100, 1),
        "residual_covered":      res_covered,
        "residual_covered_pct":  round(res_covered / max(len(residual), 1) * 100, 1),
        "protected_terms":       len(_ALL_PROTECTED),
        "protected_domains":     len(PROTECTED_TERMS),
    }


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_against_babe(limit: Optional[int] = None) -> Optional[Dict]:
    """
    Validate BIAS_LEXICON against BABE expert-annotated sentences.
    Metrics: coverage%, precision, false-positive rate, protected-term audit.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ⚠  datasets not installed — run: pip install datasets huggingface_hub")
        return None

    print("\n  Loading BABE...")
    try:
        ds = load_dataset("mediabiasgroup/BABE", split="train")
    except Exception as e:
        print(f"  ⚠  BABE load failed: {e}")
        return None

    biased, neutral = [], []
    for i, item in enumerate(ds):
        if limit and i >= limit:
            break
        text  = (item.get("text") or item.get("sentence") or "").strip().lower()
        label = 1 if str(item.get("label", "")).lower() in ("biased", "1") else 0
        if text:
            (biased if label == 1 else neutral).append(text)

    print(f"    {len(biased)} biased | {len(neutral)} neutral sentences")

    lexicon   = build_bias_lexicon()
    all_terms = [t for cat in lexicon.values() for t in cat]

    in_biased  = [t for t in all_terms if any(t in s for s in biased)]
    in_neutral = [t for t in all_terms if any(t in s for s in neutral)]
    in_both    = [t for t in in_biased if t in in_neutral]
    not_found  = [t for t in all_terms if t not in in_biased]
    protected_flagged = [t for t in _ALL_PROTECTED if t in all_terms]

    return {
        "babe_biased":          len(biased),
        "babe_neutral":         len(neutral),
        "total_terms":          len(all_terms),
        "covered_in_biased":    len(in_biased),
        "coverage_pct":         round(len(in_biased) / max(len(all_terms), 1) * 100, 1),
        "precision_pct":        round(len([t for t in in_biased if t not in in_neutral])
                                     / max(len(in_biased), 1) * 100, 1),
        "false_positive_rate_pct": round(len(in_both) / max(len(in_biased), 1) * 100, 1),
        "also_in_neutral":      len(in_both),
        "not_found_in_babe":    not_found,
        "protected_in_lexicon": protected_flagged,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    p = argparse.ArgumentParser(
        description="Build all bias detection lexicons from master source.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python knowledge/build_lexicon.py              # build all 4 outputs
  python knowledge/build_lexicon.py --validate   # build + validate vs BABE
  python knowledge/build_lexicon.py --dry-run    # stats only, no writes
  python knowledge/build_lexicon.py --report     # full term list per category
        """
    )
    p.add_argument("--validate", action="store_true")
    p.add_argument("--dry-run",  action="store_true")
    p.add_argument("--report",   action="store_true")
    p.add_argument("--limit",    type=int, default=None)
    args = p.parse_args()

    stats = compute_stats()

    print(f"\n{'=' * 65}")
    print("MASTER LEXICON  v6.0 — BUILD SUMMARY")
    print(f"{'=' * 65}")
    print(f"  Literature bias types covered : {stats['categories']} / 22")
    print(f"  Total terms                   : {stats['total_terms']}")
    print(f"  Residual terms (post-rewrite) : {stats['residual_terms']}")
    print(f"  Neutral alternatives          : {stats['neutral_alternatives']}")
    print(f"  Neutral coverage              : {stats['total_coverage_pct']}%")
    print(f"  Residual terms covered        : {stats['residual_covered']} / "
          f"{stats['residual_terms']} ({stats['residual_covered_pct']}%)")
    print(f"  Protected terms               : {stats['protected_terms']} "
          f"across {stats['protected_domains']} domains")
    print()
    print("  Category breakdown (terms | residual):")
    for cat, entries in sorted(MASTER_LEXICON.items(), key=lambda x: -len(x[1])):
        n_res = sum(1 for _, _, _, r in entries if r)
        print(f"    {cat:<35}  {len(entries):>3} terms  |  {n_res} residual")
    print(f"{'=' * 65}")

    if args.report:
        print("\n  Full term list (score | term → neutral | ★=residual):")
        for cat, entries in MASTER_LEXICON.items():
            print(f"\n  [{cat.upper()}]")
            for term, score, neutral, is_res in sorted(entries, key=lambda x: -x[1]):
                print(f"    {score:.2f}  {term!r:<48} → {neutral!r}"
                      + (" ★" if is_res else ""))

    if args.validate:
        vr = validate_against_babe(limit=args.limit)
        if vr:
            print(f"\n  BABE Validation:")
            print(f"    Coverage              : {vr['coverage_pct']}% "
                  f"({vr['covered_in_biased']}/{vr['total_terms']})")
            print(f"    Precision             : {vr['precision_pct']}%")
            print(f"    False positive rate   : {vr['false_positive_rate_pct']}% "
                  "(expected — balanced reporting quotes loaded language)")
            if vr["protected_in_lexicon"]:
                print(f"    ⚠  Protected terms in BIAS_LEXICON: {vr['protected_in_lexicon']}")
            else:
                print(f"    ✅ No protected terms in BIAS_LEXICON")
            if args.report and vr["not_found_in_babe"]:
                print(f"\n    Not found in BABE ({len(vr['not_found_in_babe'])}):")
                for t in vr["not_found_in_babe"][:25]:
                    print(f"      {t!r}")

    if args.dry_run:
        print("\n  Dry run — no files written.")
        return

    META = {
        "version": "6.0",
        "source":  "master_hand_curated",
        "note":    "Generated by knowledge/build_lexicon.py — edit MASTER_LEXICON there.",
        "stats":   stats,
    }

    # 1. bias_lexicon.json
    out1 = {"_meta": {**META, "usage": "EvidenceAgent BIAS_LEXICON"}}
    out1.update(build_bias_lexicon())
    OUT_LEXICON.write_text(json.dumps(out1, indent=2, ensure_ascii=False), "utf-8")
    print(f"\n✅  bias_lexicon.json          → {OUT_LEXICON}")

    # 2. residual_bias_lexicon.json
    residual = build_residual_terms()
    out2 = {"_meta": {**META, "total_terms": len(residual),
                      "usage": "NeutralRewriteAgent post-rewrite check"},
            "terms": residual}
    OUT_RESIDUAL.write_text(json.dumps(out2, indent=2, ensure_ascii=False), "utf-8")
    print(f"✅  residual_bias_lexicon.json  → {OUT_RESIDUAL}  ({len(residual)} terms)")

    # 3. neutral_alternatives.json
    neutrals = build_neutral_alternatives()
    out3 = {"_meta": {**META, "total_terms": len(neutrals),
                      "usage": "NeutralRewriteAgent — loaded at startup"},
            "alternatives": neutrals}
    OUT_NEUTRALS.write_text(json.dumps(out3, indent=2, ensure_ascii=False), "utf-8")
    print(f"✅  neutral_alternatives.json   → {OUT_NEUTRALS}  ({len(neutrals)} terms)")

    # 4. protected_terms.json
    protected = build_protected()
    out4 = {"_meta": {**META, "total_terms": len(protected["terms"]),
                      "usage": "EvidenceAgent — never flag these as bias terms"},
            **protected}
    OUT_PROTECTED.write_text(json.dumps(out4, indent=2, ensure_ascii=False), "utf-8")
    print(f"✅  protected_terms.json        → {OUT_PROTECTED}  "
          f"({len(protected['terms'])} terms)")
    print("\n  Done. Restart the pipeline to load updated lexicons.")


if __name__ == "__main__":
    main()