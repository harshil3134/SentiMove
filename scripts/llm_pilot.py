"""Pilot: score 500 headlines with two LLMs on Groq and compare them with FinBERT, VADER and
Loughran-McDonald. Run with `python scripts/llm_pilot.py` (settings below; nothing on the command line).

The sample mixes random headlines with tricky ones where the word-based scorers and FinBERT struggle
(a downgrade with a raised price target, recalls, "beats EPS, misses sales", ...). Development years
only (before 2024). Every batch is saved as it arrives, so a stopped run resumes where it left off.

Output (outputs/llm_pilot/): sample.csv, raw_<model>.jsonl, scores.csv (all scorers side by side),
summary tables printed at the end, and handcheck.csv (50 tricky headlines with an empty column for
your own label).
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from groq import Groq, RateLimitError

import config
from sentimove import explore as ex

# ------------------------------------------------------------------ settings
# "groq:<model>" runs on Groq (key `groq_key` in .env); "ollama:<model>" runs locally (start it with `ollama serve`).
# Models already fully scored are not asked again.
MODELS = ["groq:openai/gpt-oss-20b", "groq:openai/gpt-oss-120b", "ollama:gemma3:4b"]
REASONING_EFFORT = "low"                                     # gpt-oss thinks first; low keeps it cheap and fast
BATCH = {"groq": 20, "ollama": 1}                            # headlines per request; small local models mix up ids in batches
OLLAMA_URL = "http://localhost:11434/api/chat"
N_TOTAL = 500
TRICKY = {                                                   # category: (pattern, how many, expected tone sign or None)
    "downgrade_raises_pt": (r"downgrade.*rais|rais.*downgrade", 40, -1),
    "upgrade_lowers_pt": (r"upgrade.*lower|lower.*upgrade", 30, +1),
    "recall": (r"\brecall", 25, -1),
    "beats_and_misses": (r"(beat.*miss|miss.*beat)", 40, None),
    "reactive_move": (r"shares (are |were )?(trading|moving) (higher|lower)", 25, None),
}
N_DISAGREE = 40                                              # VADER and FinBERT strongly disagree
HANDCHECK = 50
SEED = 7
OUT = config.OUTPUT_DIR / "llm_pilot"

SYSTEM = """You rate financial news headlines for one company. Judge only what the headline says, at the moment it is published. Do not use any knowledge of what happened afterwards."""

INSTRUCTIONS = """For each headline below (format: id | ticker | headline), rate the news for that ticker's shareholders.

Return JSON: {"items": [{"id": <id>, "tone": <number>, "importance": <number>, "new_info": <true/false>, "mixed": <true/false>}, ...]} with one item per headline.
- tone: -1 (very bad for the company's shareholders) to +1 (very good); 0 = neutral or no clear direction.
- importance: 0 (noise, list, recap, opinion piece) to 1 (major event that could move the stock a lot).
- new_info: false if the headline reports a price move that already happened, recaps old news, or is a preview or list; true if it reports a new fact or decision.
- mixed: true if the headline contains both good and bad elements.

Headlines:
"""


# ------------------------------------------------------------------ sample
def pick_sample() -> pd.DataFrame:
    path = OUT / "sample.csv"
    if path.exists():
        return pd.read_csv(path)
    articles = ex.load_articles().drop_duplicates("id")
    scored = ex.scored_headlines(articles).dropna(subset=["fb_tone"])   # articles that belong to an event
    rng = np.random.default_rng(SEED)
    picked, used = [], set()

    def take(pool, n, category):
        pool = pool[~pool["id"].isin(used)]
        part = pool.iloc[rng.permutation(len(pool))[:n]].assign(category=category)
        used.update(part["id"])
        picked.append(part)

    for name, (pattern, n, _) in TRICKY.items():
        take(scored[scored["headline"].str.contains(pattern.replace("(", "(?:"), case=False, regex=True)], n, name)
    disagree = scored[(scored["vader"] * scored["fb_tone"] < 0) & ((scored["vader"] - scored["fb_tone"]).abs() > 1)]
    take(disagree, N_DISAGREE, "vader_vs_finbert")
    take(scored, N_TOTAL - sum(len(p) for p in picked), "random")
    sample = pd.concat(picked, ignore_index=True)

    # The event each article belongs to, with what the stock did next (vs the market, in %).
    events = pd.read_parquet(config.FEATURES_PATH, columns=["ticker", "is_control", "article_ids", "session", "excess_60", "excess_to_open"])
    events = events[~events["is_control"]].explode("article_ids").dropna(subset=["article_ids"])
    events = events.assign(id=events["article_ids"].astype("int64")).drop_duplicates(["ticker", "id"])
    sample = sample.merge(events[["ticker", "id", "session", "excess_60", "excess_to_open"]], on=["ticker", "id"], how="left")
    sample.insert(0, "row", range(len(sample)))
    OUT.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False)
    return sample


# ------------------------------------------------------------------ scoring
def raw_path(model: str) -> Path:
    return OUT / f"raw_{model.split(':', 1)[1].replace('/', '_').replace(':', '_')}.jsonl"


def ask(model: str, messages: list[dict]) -> str:
    """One request; returns the reply text (JSON)."""
    backend, name = model.split(":", 1)
    if backend == "groq":
        reply = groq_client().chat.completions.create(model=name, reasoning_effort=REASONING_EFFORT,
                                                      response_format={"type": "json_object"}, messages=messages)
        return reply.choices[0].message.content
    request = urllib.request.Request(OLLAMA_URL, headers={"Content-Type": "application/json"}, data=json.dumps(
        {"model": name, "messages": messages, "format": "json", "stream": False, "options": {"temperature": 0}}).encode())
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())["message"]["content"]


_GROQ = None


def groq_client() -> Groq:
    global _GROQ
    if _GROQ is None:
        _GROQ = Groq(api_key=dotenv_values(ROOT / ".env")["groq_key"])
    return _GROQ


def parse(reply: str, part: pd.DataFrame) -> list[dict]:
    """The items whose id is one of this batch's rows. With one headline per request the id is
    taken from the request, since small models often renumber."""
    data = json.loads(reply)
    items = data.get("items", [data]) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise TypeError("no list of items")
    if len(part) == 1 and len(items) == 1 and isinstance(items[0], dict):
        items = [{**items[0], "id": int(part["row"].iloc[0])}]
    rows = set(part["row"])
    out = []
    for item in items:
        try:
            item["id"] = int(item["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if item["id"] in rows and "tone" in item:
            out.append(item)
    if not out:
        raise KeyError("no usable items")
    return out


def score_model(model: str, sample: pd.DataFrame) -> None:
    raw = raw_path(model)
    batch = BATCH[model.split(":", 1)[0]]
    done = set()
    if raw.exists():
        done = {item["id"] for line in raw.read_text().splitlines() for item in json.loads(line)["items"]}
    # Random order: batches of near-identical headlines make a model stamp one score on all of them.
    todo = sample[~sample["row"].isin(done)].sample(frac=1, random_state=SEED)
    for start in range(0, len(todo), batch):
        part = todo.iloc[start:start + batch]
        lines = "\n".join(f"{r.row} | {r.ticker} | {r.headline}" for r in part.itertuples())
        for attempt in range(8):
            try:
                reply = ask(model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTRUCTIONS + lines}])
                items = parse(reply, part)
                break
            except RateLimitError:
                time.sleep(15 * (attempt + 1))
            except OSError as error:                       # local server not running or timed out
                print(f"  {model}: {error}, retrying")
                time.sleep(10)
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
                print(f"  {model}: bad reply ({error}), retrying")
                time.sleep(2)
        else:
            raise RuntimeError(f"{model}: gave up on rows {part['row'].min()}-{part['row'].max()}")
        with raw.open("a") as f:
            f.write(json.dumps({"items": items}) + "\n")
        print(f"  {model}: {min(start + batch, len(todo))}/{len(todo)} scored ({len(items)}/{len(part)} in this batch)")


def load_scores(model: str) -> pd.DataFrame:
    raw = raw_path(model)
    columns = ["tone", "importance", "new_info", "mixed"]
    items = [item for line in raw.read_text().splitlines() for item in json.loads(line)["items"]] if raw.exists() else []
    table = pd.DataFrame(items, columns=["id", *columns]).drop_duplicates("id").set_index("id")
    for c in ("tone", "importance"):
        table[c] = pd.to_numeric(table[c], errors="coerce")
    return table[columns].add_prefix(f"{short_name(model)}_")


def short_name(model: str) -> str:
    return model.split(":", 1)[1].split("/")[-1].replace("gpt-oss-", "oss").replace(":", "_").replace(".", "")


# ------------------------------------------------------------------ comparison
def auroc(score: pd.Series, up: pd.Series) -> float:
    from sklearn.metrics import roc_auc_score
    ok = score.notna() & up.notna()
    return roc_auc_score(up[ok], score[ok]) if ok.sum() > 20 and up[ok].nunique() == 2 else np.nan


def compare(sample: pd.DataFrame) -> pd.DataFrame:
    table = sample.set_index("row")
    for model in MODELS:
        table = table.join(load_scores(model))
    table.to_csv(OUT / "scores.csv")
    llm = [f"{short_name(m)}_tone" for m in MODELS]
    print("\nScored by each model:", {c: int(table[c].notna().sum()) for c in llm})
    tones = ["vader", "lm_tone", "fb_tone"] + llm
    names = {c: c.replace("_tone", "") for c in tones}

    print("\n1. How similar are the scorers? (rank correlation of tone, all 500)")
    print(table[tones].rename(columns=names).corr(method="spearman").round(2).to_string())

    print("\n2. Tricky categories where the right sign is clear: share of headlines scored with that sign")
    rows = []
    for name, (_, _, sign) in TRICKY.items():
        if sign is None:
            continue
        part = table[table["category"] == name]
        rows.append({"category": f"{name} (should be {'negative' if sign < 0 else 'positive'})", "n": len(part),
                     **{names[c]: round(float((np.sign(part[c].dropna()) == sign).mean()), 2) for c in tones}})
    print(pd.DataFrame(rows).set_index("category").to_string())

    print("\n3. Does the tone line up with what the stock did next? (AUROC, 0.5 = no link; small sample, noisy)")
    rows = []
    for target, label in [("excess_60", "next 60 min (trading-hours news)"), ("excess_to_open", "to next open (off-hours news)")]:
        up = (table[target] > 0).astype(float).where(table[target].notna())
        rows.append({"target": label, "n": int(up.notna().sum()), **{names[c]: round(auroc(table[c], up), 3) for c in tones}})
    print(pd.DataFrame(rows).set_index("target").to_string())

    print("\n4. Does the LLM's importance line up with the size of the next move? (rank correlation)")
    for c in [c for c in table.columns if c.endswith("_importance")]:
        print(f"  {c}: next 60 min {table[c].corr(table['excess_60'].abs(), method='spearman'):+.3f}, "
              f"to next open {table[c].corr(table['excess_to_open'].abs(), method='spearman'):+.3f}")

    labels = OUT / "handcheck_claude_labels.csv"
    if labels.exists():
        lab = pd.read_csv(labels).set_index("row")["claude_label"]
        both = table.join(lab, how="inner")
        clear, neutral = both[both["claude_label"] != 0], both[both["claude_label"] == 0]
        print(f"\n5. Against hand labels: right sign on {len(clear)} clear headlines; near 0 (|tone| <= 0.2) on {len(neutral)} mixed ones")
        print(pd.DataFrame({"clear: right sign": np.sign(clear[tones]).eq(clear["claude_label"], axis=0).mean(),
                            "mixed: near 0": (neutral[tones].abs() <= 0.2).mean()}).rename(index=names).round(2).to_string())

    tricky = table[table["category"] != "random"]
    check = tricky.sample(min(HANDCHECK, len(tricky)), random_state=SEED)
    check = check[["category", "ticker", "headline", *tones]].assign(your_tone="")
    check.to_csv(OUT / "handcheck.csv")
    print(f"\nWrote {OUT / 'scores.csv'} and {OUT / 'handcheck.csv'}")
    return table


def main():
    sample = pick_sample()
    print(sample["category"].value_counts().to_string())
    threads = [threading.Thread(target=score_model, args=(m, sample)) for m in MODELS]   # separate rate limit per model
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for model in MODELS:                       # a reply can skip headlines: ask again for the missing ones
        for _ in range(3):
            if len(load_scores(model)) >= len(sample):
                break
            score_model(model, sample)
    compare(sample)


if __name__ == "__main__":
    main()
