"""Replication of He (2023), "Application of Sentiment Analysis in Stock Market Prediction" (Wilfrid
Laurier MSc thesis), on the five stocks of scripts/llm_score.py. Run with `python scripts/thesis_replication.py`.

What the thesis did (Apple, Reuters headlines, 2012-2019), and what is kept here:
  - one row per trading day with headlines; features = words and two-word phrases of that day's headlines
    (kept if in >= 5 training headlines, tagged by first / second half of the headline) + daily VADER
    pos / neg / neu / compound; compressed with PCA at 80/85/90/95% of variance
  - target = daily log return, cut at the 5th / 30th / 70th / 95th percentiles of training returns
  - one-stage models (positive vs rest, negative vs rest), a two-stage model (neutral vs not, then
    positive vs negative), and strong one-stage models (top 5% / bottom 5%)
  - logistic regression, LASSO (L1 logistic) and SVM (RBF)
  - a trading test: long on predicted positive, short on predicted negative
What is changed, and why:
  - timing: the thesis's "unrealistic" setup used a day's headlines to predict that same day's return.
    Both are run here: SAME DAY (headlines between yesterday's close and today's close -> today's
    return; the headlines can describe the move) and NEXT DAY (same headlines -> tomorrow's return,
    which you could actually trade at today's close)
  - testing: walk-forward by year (2020-2023), settings chosen on the last 15% of training dates,
    instead of shuffled 10-fold cross-validation. The 2024-2025 holdout is not used.
  - baselines: a price-only model (recent returns, volatility, volume) on the same days, and
    price + text, so the question is "do headlines add anything to prices?"
  - trading with stock positions (no options), 5 bp cost each way; buy-and-hold for comparison
  - text cleaning as in the thesis: lower-case, punctuation and stop words removed, WordNet lemmas
    (NLTK), the company's own names merged into COMPANY and its brands into PRODUCT (the thesis did
    this for Apple products); numbers become NUM. Phrases are made inside each headline, never across
    two headlines of the same day. Not copied: the thesis's own list of "irrelevant expressions".
Output: outputs/thesis_replication/auroc.csv, trading.csv, and printed tables.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

import nltk
import numpy as np
import pandas as pd
from nltk.stem import WordNetLemmatizer
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config
from llm_score import TICKERS
from sentimove.market_calendar import build_calendar, to_ns
from sentimove.targets import regular_bars

# ------------------------------------------------------------------ settings
ALIGNMENTS = ["same day", "next day"]
MODELS = ["logistic", "lasso", "svm"]
FEATURE_SETS = ["text", "price", "price+text"]
PCA_LEVELS = [0.80, 0.85, 0.90, 0.95]
C_GRID = [0.01, 0.1, 1.0]
MIN_DF = 5                       # a word or phrase must appear in at least this many training headlines
CUTS = [5, 30, 70, 95]           # percentiles of training returns
COST_BPS = 5                     # per trade, each way
BOOTSTRAP = 1000
OUT = config.OUTPUT_DIR / "thesis_replication"
TASKS = {                        # name: (rows used, label)
    "positive": lambda c: (np.ones(len(c), bool), c >= 3),          # above the 70th percentile
    "negative": lambda c: (np.ones(len(c), bool), c <= 1),          # below the 30th
    "strong positive": lambda c: (np.ones(len(c), bool), c == 4),   # above the 95th
    "strong negative": lambda c: (np.ones(len(c), bool), c == 0),   # below the 5th
    "stage 1: moves": lambda c: (np.ones(len(c), bool), c != 2),    # outside 30th-70th
    "stage 2: up": lambda c: (c != 2, c >= 3),                      # among the movers: up or down
}


# ------------------------------------------------------------------ data
def daily_prices(ticker: str, calendar: pd.DataFrame) -> pd.DataFrame:
    """Close and volume of each trading day (regular hours), with the log return."""
    bars = regular_bars(pd.read_parquet(config.BARS_DIR / f"{ticker}.parquet"), calendar)
    day = np.searchsorted(to_ns(calendar["open"]), to_ns(bars["t"]), side="right") - 1
    daily = bars.assign(day=day).groupby("day").agg(close=("c", "last"), volume=("v", "sum"))
    daily = daily.reindex(range(len(calendar)))
    daily["date"] = pd.to_datetime(calendar["date"]).to_numpy()
    daily["r"] = np.log(daily["close"]).diff()
    return daily


def price_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Known at a day's close."""
    r = daily["r"]
    return pd.DataFrame({"ret_1d": r, "ret_5d": r.rolling(5).sum(), "ret_20d": r.rolling(20).sum(),
                         "vol_20d": r.rolling(20).std(), "abs_ret_1d": r.abs(),
                         "rel_volume": daily["volume"] / daily["volume"].rolling(20).mean()})


NLTK_DATA = config.DATA_DIR / "external" / "nltk_data"     # WordNet, downloaded once by nltk.download
# The company's own names -> COMPANY, its brands -> PRODUCT (case-insensitive, whole words; longest first).
NAMES = {
    "QCOM": {"COMPANY": ["qualcomm", "qcom"], "PRODUCT": ["snapdragon"]},
    "JNJ": {"COMPANY": ["johnson & johnson", "johnson and johnson", "j&j", "jnj", "janssen"],
            "PRODUCT": ["tylenol", "band-aid", "neutrogena", "listerine", "stelara", "darzalex", "imbruvica",
                        "xarelto", "remicade", "tremfya", "erleada", "spravato", "carvykti", "invokana", "zytiga"]},
    "XOM": {"COMPANY": ["exxon mobil", "exxonmobil", "exxon", "mobil", "xom"], "PRODUCT": []},
    "JPM": {"COMPANY": ["jpmorgan chase", "jp morgan chase", "jpmorgan", "jp morgan", "j.p. morgan", "chase", "jpm"], "PRODUCT": []},
    "KO": {"COMPANY": ["the coca-cola company", "coca-cola", "coca cola", "coke", "ko"],
           "PRODUCT": ["sprite", "fanta", "dasani", "minute maid", "powerade", "smartwater", "topo chico", "costa coffee",
                       "vitaminwater", "fairlife", "bodyarmor", "body armor"]},
}
SEPARATOR = " || "                                         # between headlines of one day
_LEMMA = None


def lemma(word: str) -> str:
    global _LEMMA
    if _LEMMA is None:
        nltk.data.path.insert(0, str(NLTK_DATA))
        _LEMMA = WordNetLemmatizer()
    noun = _LEMMA.lemmatize(word, "n")                              # "targets" -> "target"; "rating" stays
    if noun.endswith(("ed", "es")) or (noun == word and word.endswith("s")):
        return _LEMMA.lemmatize(noun, "v")                          # "upgraded" -> "upgrade", "unveils" -> "unveil"
    return noun


def clean(text: str, ticker: str) -> str:
    """One headline -> its cleaned words, each tagged with the half of the headline it is in."""
    text = text.lower()
    for tag, names in NAMES[ticker].items():
        for name in sorted(names, key=len, reverse=True):
            text = re.sub(rf"(?<![a-z]){re.escape(name)}(?![a-z])", f" {tag} ", text)
    text = re.sub(r"\d+([.,]\d+)?", " NUM ", text)
    words = [w if w.isupper() else lemma(w) for w in re.findall(r"[a-z]+|NUM|COMPANY|PRODUCT", text)]
    words = [w for w in words if w not in ENGLISH_STOP_WORDS and (len(w) > 2 or w.isupper())]   # drops "s", "ll" of contractions
    half = (len(words) + 1) // 2
    return " ".join([f"h1{w}" for w in words[:half]] + [f"h2{w}" for w in words[half:]])  # first / second half


def headline_terms(day_text: str) -> list[str]:
    """Words and two-word phrases of each headline of a day; phrases never span two headlines."""
    terms = []
    for headline in day_text.split(SEPARATOR):
        words = headline.split()
        terms += words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    return terms


def stock_rows(ticker: str, calendar: pd.DataFrame, alignment: str) -> pd.DataFrame:
    """One row per trading day with headlines: that day's headlines, the target return, price features."""
    daily = daily_prices(ticker, calendar)
    prices = price_features(daily)
    news = pd.read_parquet(config.NEWS_DIR / f"{ticker}.parquet", columns=["created_at", "headline"])
    news = news[news["created_at"] < pd.Timestamp(config.HOLDOUT_START, tz="UTC")].dropna()
    # headline day k: published after the close of day k-1 and before the close of day k
    k = np.searchsorted(to_ns(calendar["close"]), to_ns(news["created_at"]), side="right")
    news = news.assign(k=k)[k < len(calendar)]
    vader = SentimentIntensityAnalyzer()
    scores = pd.DataFrame([vader.polarity_scores(h) for h in news["headline"]], index=news.index)
    news = news.join(scores)
    days = news.groupby("k").agg(text=("headline", lambda h: SEPARATOR.join(clean(x, ticker) for x in h)), n_headlines=("headline", "size"),
                                 v_pos=("pos", "mean"), v_neg=("neg", "mean"), v_neu=("neu", "mean"), v_compound=("compound", "mean"))
    target = days.index.to_numpy() + (1 if alignment == "next day" else 0)         # day whose return is predicted
    keep = target < len(calendar)
    days, target = days[keep], target[keep]
    out = days.reset_index(drop=True)
    out["ticker"], out["date"] = ticker, daily["date"].to_numpy()[target]
    out["r"] = daily["r"].to_numpy()[target]
    out = out.join(prices.iloc[target - 1].reset_index(drop=True))                  # prices known before the target day
    out = out[out["date"] < pd.Timestamp(config.HOLDOUT_START)]
    return out.dropna(subset=["r", *prices.columns]).reset_index(drop=True)


# ------------------------------------------------------------------ models
def make(model: str, c: float):
    if model == "logistic":
        return LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
    if model == "lasso":
        return LogisticRegression(C=c, l1_ratio=1.0, solver="liblinear", class_weight="balanced")   # L1 = LASSO
    return SVC(C=c * 10, kernel="rbf", gamma="scale", class_weight="balanced")


def score(fitted, x):
    return fitted.decision_function(x)


class Features:
    """Text -> binary word counts -> standardise -> PCA; price -> standardise. Fitted on training rows."""

    def __init__(self, train: pd.DataFrame, feature_set: str, level: float):
        self.feature_set, self.level = feature_set, level
        if "text" in feature_set:
            self.words = CountVectorizer(analyzer=headline_terms, min_df=MIN_DF, binary=True).fit(train["text"])
            self.text_scale = StandardScaler().fit(self._text(train))
            self.pca = PCA(n_components=level, svd_solver="full", random_state=config.SEED).fit(self.text_scale.transform(self._text(train)))
        if "price" in feature_set:
            self.price_scale = StandardScaler().fit(train[PRICE])

    def _text(self, rows):
        words = self.words.transform(rows["text"])
        return sparse.hstack([words, sparse.csr_matrix(rows[VADER].to_numpy())]).toarray()

    def __call__(self, rows):
        parts = []
        if "text" in self.feature_set:
            parts.append(self.pca.transform(self.text_scale.transform(self._text(rows))))
        if "price" in self.feature_set:
            parts.append(self.price_scale.transform(rows[PRICE]))
        return np.hstack(parts)


PRICE = ["ret_1d", "ret_5d", "ret_20d", "vol_20d", "abs_ret_1d", "rel_volume"]
VADER = ["v_pos", "v_neg", "v_neu", "v_compound"]


def fit_task(train, valid, full, model, feature_set):
    """Choose PCA level and C on the validation dates (AUROC), refit on all training rows."""
    best, best_auc = None, -1
    levels = PCA_LEVELS if "text" in feature_set else [None]
    for level in levels:
        feats = Features(train, feature_set, level)
        xt, xv = feats(train), feats(valid)
        yt, yv = train["_y"].to_numpy(), valid["_y"].to_numpy()
        for c in C_GRID:
            if len(np.unique(yt)) < 2 or len(np.unique(yv)) < 2:
                continue
            auc = roc_auc_score(yv, score(make(model, c).fit(xt, yt), xv))
            if auc > best_auc:
                best, best_auc = (level, c), auc
    level, c = best if best else (levels[0], C_GRID[1])
    feats = Features(full, feature_set, level)
    return feats, make(model, c).fit(feats(full), full["_y"].to_numpy())


def run_stock(rows: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward predictions for one stock and one alignment: a score and a label per task."""
    out = []
    for year in config.TEST_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        train, test = rows[rows["date"] < start], rows[(rows["date"] >= start) & (rows["date"] < start + pd.DateOffset(years=1))]
        if len(test) == 0:
            continue
        cuts = np.percentile(train["r"], CUTS)
        cls = lambda r: np.searchsorted(cuts, r, side="right")                     # 0..4
        cut_date = train["date"].quantile(1 - config.TUNE_FRACTION)
        for name, task in TASKS.items():
            used, label = task(cls(train["r"].to_numpy()))
            part = train[used].assign(_y=label[used].astype(int))
            fit_rows, valid = part[part["date"] < cut_date], part[part["date"] >= cut_date]
            t_used, t_label = task(cls(test["r"].to_numpy()))
            for model in MODELS:
                for feature_set in FEATURE_SETS:
                    feats, fitted = fit_task(fit_rows, valid, part, model, feature_set)
                    x = feats(test)
                    out.append(pd.DataFrame({"ticker": test["ticker"].to_numpy(), "date": test["date"].to_numpy(), "year": year,
                                             "r": test["r"].to_numpy(), "task": name, "model": model, "features": feature_set,
                                             "in_task": t_used, "y": t_label.astype(int),
                                             "score": score(fitted, x), "label": fitted.predict(x)}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ evaluation
def bootstrap_auc(part: pd.DataFrame, rng) -> tuple[float, float]:
    days, codes = np.unique(part["date"].to_numpy(), return_inverse=True)
    by_day = [np.flatnonzero(codes == i) for i in range(len(days))]
    y, s = part["y"].to_numpy(), part["score"].to_numpy()
    values = []
    for _ in range(BOOTSTRAP):
        idx = np.concatenate([by_day[i] for i in rng.integers(0, len(days), len(days))])
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], s[idx]))
    return tuple(np.percentile(values, [2.5, 97.5]))


def auroc_table(preds: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    rows = []
    for (alignment, task, model, features), part in preds[preds["in_task"]].groupby(["alignment", "task", "model", "features"]):
        low, high = bootstrap_auc(part, rng)
        rows.append({"alignment": alignment, "task": task, "model": model, "features": features, "n": len(part),
                     "auroc": roc_auc_score(part["y"], part["score"]), "low": low, "high": high,
                     **{t: roc_auc_score(p["y"], p["score"]) for t, p in part.groupby("ticker")}})
    return pd.DataFrame(rows)


def trading_table(preds: pd.DataFrame, all_days: dict) -> pd.DataFrame:
    """Per stock and year: long on predicted positive, short on predicted negative, flat otherwise."""
    cost = 2 * COST_BPS / 10_000
    rows = []
    for (alignment, model, features), part in preds.groupby(["alignment", "model", "features"]):
        wide = part.pivot_table(index=["ticker", "date", "year", "r"], columns="task", values="label").reset_index()
        stage = np.where(wide["stage 1: moves"] == 1, np.where(wide["stage 2: up"] == 1, 1, -1), 0)
        strategies = {"two-stage": stage, "negative one-stage": -wide["negative"].to_numpy(),
                      "positive one-stage": wide["positive"].to_numpy(),
                      "strong negative": -wide["strong negative"].to_numpy()}
        simple = np.expm1(wide["r"].to_numpy())
        for name, pos in strategies.items():
            daily = pos * simple - cost * (pos != 0)
            frame = wide[["ticker", "year"]].assign(ret=daily, traded=pos != 0)
            for (ticker, year), g in frame.groupby(["ticker", "year"]):
                rows.append({"alignment": alignment, "model": model, "features": features, "strategy": name,
                             "ticker": ticker, "year": year, "return": np.prod(1 + g["ret"]) - 1, "days_traded": int(g["traded"].sum())})
    out = pd.DataFrame(rows)
    hold = [{"ticker": t, "year": y, "buy_and_hold": np.expm1(g["r"].sum())} for t, d in all_days.items()
            for y, g in d[d["date"].dt.year.isin(config.TEST_YEARS)].groupby(d["date"].dt.year)]
    return out.merge(pd.DataFrame(hold), on=["ticker", "year"])


def main():
    calendar = build_calendar(pd.read_parquet(config.BARS_DIR / f"{config.MARKET_SYMBOL}.parquet"))
    calendar = calendar[pd.to_datetime(calendar["date"]) < pd.Timestamp(config.HOLDOUT_START)].reset_index(drop=True)
    preds = []
    for alignment in ALIGNMENTS:
        for ticker in TICKERS:
            rows = stock_rows(ticker, calendar, alignment)
            print(f"{alignment:8s} {ticker}: {len(rows):,} days with headlines", flush=True)
            preds.append(run_stock(rows).assign(alignment=alignment))
    preds = pd.concat(preds, ignore_index=True)
    all_days = {t: daily_prices(t, calendar).dropna(subset=["r"]) for t in TICKERS}

    OUT.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT / "predictions.parquet")
    auroc = auroc_table(preds)
    auroc.to_csv(OUT / "auroc.csv", index=False)
    trading = trading_table(preds, all_days)
    trading.to_csv(OUT / "trading.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nAUROC, 5 stocks pooled, test years 2020-2023 (0.50 = no skill; [95% range, resampling days])")
    auroc["auroc"] = auroc.apply(lambda r: f"{r.auroc:.3f} [{r.low:.2f}-{r.high:.2f}]", axis=1)
    for alignment in ALIGNMENTS:
        print(f"\n--- {alignment}")
        print(auroc[auroc["alignment"] == alignment].pivot_table(index=["task", "model"], columns="features", values="auroc", aggfunc="first").to_string())
    print("\nTrading: average yearly return across the 5 stocks, 2020-2023 (after costs)")
    summary = trading.groupby(["alignment", "strategy", "model", "features"])[["return", "buy_and_hold"]].mean().unstack("features")
    print((100 * summary["return"]).round(1).to_string())
    print(f"\nbuy and hold, same stocks and years: {100 * trading.drop_duplicates(['ticker', 'year'])['buy_and_hold'].mean():.1f}% a year")


if __name__ == "__main__":
    main()
