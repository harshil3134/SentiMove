"""Score every headline of a few stocks with LLMs on Groq (same prompt as scripts/llm_pilot.py).
Run with `python scripts/llm_score.py`; settings below. Resumable: each batch is saved as it arrives.

Output: data/processed/llm/<model>.jsonl, one JSON line per batch, items keyed by article id.
Only articles that belong to a news event before the holdout (2024) are scored.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd
from dotenv import dotenv_values
from groq import Groq, RateLimitError

import config
import llm_pilot as pilot

# ------------------------------------------------------------------ settings
TICKERS = ["QCOM", "JNJ", "XOM", "JPM", "KO"]           # one per sector: chips, healthcare, energy, banks, staples
MODELS = ["groq:openai/gpt-oss-20b"]                       # 20b only (120b dropped: slower quota, weaker on tricky headlines)
BATCH = 20
OUT = config.DATA_DIR / "processed" / "llm"


def headlines() -> pd.DataFrame:
    """One row per (ticker, article) for this study's stocks, in random order."""
    events = pd.read_parquet(config.FEATURES_PATH, columns=["ticker", "clock_start", "is_control", "article_ids"])
    events = events[~events["is_control"] & events["ticker"].isin(TICKERS)
                    & (events["clock_start"] < pd.Timestamp(config.HOLDOUT_START, tz="UTC"))]
    pairs = events.explode("article_ids").dropna(subset=["article_ids"])
    pairs = pairs.assign(id=pairs["article_ids"].astype("int64"))[["ticker", "id"]].drop_duplicates()
    news = pd.concat([pd.read_parquet(config.NEWS_DIR / f"{t}.parquet", columns=["id", "headline"]).assign(ticker=t) for t in TICKERS])
    table = pairs.merge(news.drop_duplicates(["ticker", "id"]), on=["ticker", "id"], how="left")
    return table.sample(frac=1, random_state=pilot.SEED).reset_index(drop=True)


KEY_NAMES = ["groq_key", "groq_key_2", "groq_key_3", "groq_key_4", "groq_key_old"]   # names in .env, tried in order
_key = {"at": 0, "tried": 0}


def next_key() -> bool:
    """Switch to the next Groq key after a daily limit. False once every key has hit its limit
    this round (the caller then waits, and the round starts again)."""
    keys = [k for k in KEY_NAMES if dotenv_values(ROOT / ".env").get(k)]
    _key["tried"] += 1
    if _key["tried"] >= len(keys):
        _key["tried"] = 0
        return False
    _key["at"] = (_key["at"] + 1) % len(keys)
    pilot._GROQ = Groq(api_key=dotenv_values(ROOT / ".env")[keys[_key["at"]]])
    print(f"  daily limit: switching to {keys[_key['at']]}", flush=True)
    return True


def path_for(model: str) -> Path:
    return OUT / f"{model.split(':', 1)[1].replace('/', '_').replace(':', '_')}.jsonl"


def done_keys(model: str) -> set:
    path = path_for(model)
    if not path.exists():
        return set()
    return {(i["ticker"], i["article_id"]) for line in path.read_text().splitlines() for i in json.loads(line)["items"]}


def score(model: str, table: pd.DataFrame) -> None:
    done = done_keys(model)
    todo = table[[(t, i) not in done for t, i in zip(table["ticker"], table["id"])]].reset_index(drop=True)
    todo["row"] = todo.index                                   # short ids for the prompt
    started, wait = time.time(), 15
    for start in range(0, len(todo), BATCH):
        part = todo.iloc[start:start + BATCH]
        lines = "\n".join(f"{r.row} | {r.ticker} | {r.headline}" for r in part.itertuples())
        while True:
            try:
                reply = pilot.ask(model, [{"role": "system", "content": pilot.SYSTEM},
                                          {"role": "user", "content": pilot.INSTRUCTIONS + lines}])
                items = pilot.parse(reply, part)
                wait, _key["tried"] = 15, 0
                break
            except RateLimitError as error:                      # daily limit: next key; else wait as Groq says
                told = error.response.headers.get("retry-after") if error.response is not None else None
                delay = float(told) + 1 if told else wait
                kind = "per day" if "per day" in str(error) else "per minute" if "per minute" in str(error) else "?"
                if kind == "per day" and next_key():
                    continue
                print(f"  {model}: rate limit ({kind}), waiting {delay:.0f}s", flush=True)
                time.sleep(delay)
                wait = min(wait * 2, 900)
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
                print(f"  {model}: bad reply ({error}), retrying", flush=True)
                time.sleep(2)
        by_row = part.set_index("row")
        for item in items:
            item["ticker"], item["article_id"] = by_row.loc[item["id"], "ticker"], int(by_row.loc[item["id"], "id"])
            del item["id"]
        with path_for(model).open("a") as f:
            f.write(json.dumps({"items": items}) + "\n")
        n = min(start + BATCH, len(todo))
        if n % 500 < BATCH or n == len(todo):
            rate = n / max(time.time() - started, 1) * 60
            print(f"  {model}: {n:,}/{len(todo):,} ({rate:.0f} per minute)", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = headlines()
    print(f"{len(table):,} headlines for {', '.join(TICKERS)}", flush=True)
    for _ in range(3):                                         # a reply can skip headlines: go round again for those
        threads = [threading.Thread(target=score, args=(m, table)) for m in MODELS]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        missing = {m: len(table) - len(done_keys(m)) for m in MODELS}
        print("still missing:", missing, flush=True)
        if not any(missing.values()):
            break


if __name__ == "__main__":
    main()
