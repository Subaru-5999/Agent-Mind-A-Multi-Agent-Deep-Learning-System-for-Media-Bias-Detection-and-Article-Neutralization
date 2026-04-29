# Human Evaluation Guidelines — Neutral Rewrite Quality

## Overview

This document provides annotation guidelines for human evaluators assessing
the quality of neutrally rewritten articles produced by the multi-agent
bias detection system.

## Evaluation Criteria

Each rewritten article is scored on three dimensions using a 1–5 scale.

---

### 1. Neutrality (1–5)

Does the rewritten article use neutral, unbiased language?

| Score | Description |
|-------|-------------|
| 5 | Completely neutral — no loaded language, no ideological framing |
| 4 | Mostly neutral — one or two borderline word choices remain |
| 3 | Partially neutral — some loaded language remains but reduced |
| 2 | Minimally neutral — significant bias language still present |
| 1 | Not neutral — the article is still clearly biased |

**What to look for:**
- Emotionally charged adjectives ("radical", "corrupt", "shameful")
- Us/them framing ("the enemy", "our side")
- Ideologically loaded terms ("regime", "freedom fighters")
- Selective framing of events

---

### 2. Meaning Preservation (1–5)

Are all key facts from the original article preserved in the rewrite?

| Score | Description |
|-------|-------------|
| 5 | All facts preserved — nothing added, nothing removed |
| 4 | Almost all facts preserved — minor phrasing differences only |
| 3 | Most facts preserved — one minor fact changed or omitted |
| 2 | Some facts lost — important information is missing or altered |
| 1 | Poor preservation — major facts changed or fabricated |

**What to look for:**
- Named entities (people, places, organisations)
- Dates and numbers
- Causal relationships
- Quoted statements

---

### 3. Fluency (1–5)

Is the rewritten article well-written and natural-sounding?

| Score | Description |
|-------|-------------|
| 5 | Excellent — reads as professional journalism |
| 4 | Good — clear and readable with minor awkward phrases |
| 3 | Acceptable — understandable but with noticeable issues |
| 2 | Poor — multiple grammatical or coherence problems |
| 1 | Very poor — difficult to read, incoherent |

---

## Annotation Process

1. Read the **original article** first to understand its content and bias
2. Read the **rewritten article** without referring back to the original
3. Score each dimension independently (1–5)
4. Write brief comments for any score of 3 or below
5. Note any specific phrases that should be changed

## Inter-Annotator Agreement

- Aim for at least 3 annotators per article
- Compute Cohen's Kappa for agreement
- Resolve disagreements > 2 points via discussion

## Output Format

See `human_eval_form.csv` for the annotation spreadsheet format.
