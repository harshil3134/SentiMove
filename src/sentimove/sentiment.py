"""Score headlines: VADER (general English) and Loughran-McDonald (finance word lists), plus
simple flags for what kind of headline it is."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

WORD = re.compile(r"[A-Za-z]+")

# What the headline is about. Checked case-insensitively.
HEADLINE_TYPES = {
    "earnings": r"\bq[1-4]\b|earnings|\beps\b|quarter(?:ly)? results|reports? (?:first|second|third|fourth)|revenue|sales of \$",
    "guidance": r"guidance|outlook|forecast|sees (?:fy|q[1-4])|expects (?:fy|q[1-4])",
    "analyst": r"upgrades?|downgrades?|price target|initiates?|maintains|reiterates|overweight|underweight|outperform|underperform",
    "merger": r"acqui|merger|takeover|buyout|to buy\b|stake in|\bdeal\b",
    "legal": r"lawsuit|\bsues?\b|sued|settle|antitrust|\bprobe\b|investigat|\bfine[ds]?\b|court|\bsec\b|\bftc\b|\bdoj\b|recall",
    "product": r"launch|unveil|introduc|announces? new|releases?|\bfda\b|approval|partnership|contract",
    "options": r"option alert|whale|unusual options|\bcalls?\b.*\bsweep|\bputs?\b.*\bsweep",
    # Written after the price already moved ("shares are trading higher after ...").
    "reactive": r"shares (?:are |were )?(?:trading|moving|up|down|rise|fall|jump|drop|spike|surge|plunge|slide|gain|tumbl)|"
                r"why .* (?:stock|shares)|what's going on|stock (?:is|are) (?:trading|moving|rising|falling|soaring|sliding)",
    "says_up": r"\bupgrades?\b|\braises?\b|\bbeats?\b|\bhigher\b|\bsurges?\b|\bjumps?\b|\brall(?:y|ies)\b|\bsoars?\b|record high",
    "says_down": r"\bdowngrades?\b|\blowers?\b|\bcuts?\b|\bmiss(?:es)?\b|\blower\b|\bfalls?\b|\bdrops?\b|\bplunges?\b|\bslides?\b|\bslumps?\b",
}


def load_lm_words(path: Path) -> dict[str, set[str]]:
    """Loughran-McDonald word lists. A word belongs to a list when its column holds a year, not 0."""
    table = pd.read_csv(path, usecols=["Word", "Negative", "Positive", "Uncertainty"], keep_default_na=False)
    return {name.lower(): set(table.loc[table[name] != 0, "Word"].str.upper()) for name in ["Negative", "Positive", "Uncertainty"]}


def score_headlines(headlines: pd.Series, lm_words: dict[str, set[str]]) -> pd.DataFrame:
    """One row of scores per headline, same index as `headlines`."""
    text = headlines.fillna("").astype(str)
    vader = SentimentIntensityAnalyzer()
    out = pd.DataFrame(index=headlines.index)
    out["vader"] = [vader.polarity_scores(t)["compound"] for t in text]
    tokens = [[w.upper() for w in WORD.findall(t)] for t in text]
    pos = pd.Series([sum(w in lm_words["positive"] for w in ws) for ws in tokens], index=headlines.index)
    neg = pd.Series([sum(w in lm_words["negative"] for w in ws) for ws in tokens], index=headlines.index)
    out["lm_tone"] = (pos - neg) / (pos + neg + 1)
    out["lm_pos"] = pos
    out["lm_neg"] = neg
    out["lm_uncertain"] = [sum(w in lm_words["uncertainty"] for w in ws) for ws in tokens]
    out["n_words"] = [len(ws) for ws in tokens]
    for name, pattern in HEADLINE_TYPES.items():
        out[f"is_{name}"] = text.str.contains(pattern, case=False, regex=True).astype(float)
    return out
