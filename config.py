"""Shared settings for the whole project. No command-line arguments: edit the values here.

Each entry point (build_data.py, run_intraday.py, run_overnight.py, run_news_value.py, build_2026.py)
keeps its few run choices (which steps, which test) at its own top; everything else lives here.

Sections: 1 folders and files · 2 stocks and dates · 3 Alpaca download · 4 news events ·
5 features · 6 testing (shared by all studies) · 7 studies 1 and 2 · 8 study 3 (news value) · 10 all-news design
"""

from pathlib import Path

# ================================================================ 1. folders and files
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"                                       # not in git
OUTPUT_DIR = ROOT / "outputs"                                  # result CSVs are in git
CACHE_DIR = DATA_DIR / "alpaca"                                # every API answer, one parquet per request
NEWS_DIR = DATA_DIR / "news"                                   # one parquet per ticker
BARS_DIR = DATA_DIR / "bars"                                   # one parquet per ticker
EVENTS_PATH = DATA_DIR / "processed" / "events.parquet"        # one row per news event or control time
FINBERT_PATH = DATA_DIR / "processed" / "finbert.parquet"      # FinBERT scores, one row per article id
FEATURES_PATH = DATA_DIR / "processed" / "features.parquet"    # events + everything known at publication
EMBEDDINGS_DIR = DATA_DIR / "processed" / "finbert_emb"        # chunk_XXXX.npz: article ids + 768 numbers
LM_DICTIONARY = DATA_DIR / "external" / "Loughran-McDonald_MasterDictionary_1993-2025.csv"
UNIVERSE_RANKING = DATA_DIR / "external" / "fnspid_universe.csv"   # tickers ranked by average daily dollar volume

# ================================================================ 2. stocks and dates
STUDY_START = "2016-01-01"
STUDY_END = "2025-12-31"                 # the 2026 test extends this (data/final_2026.py)
N_TICKERS = 100                          # the most heavily traded stocks (thin intraday prices are unreliable)
MARKET_SYMBOL = "SPY"                    # the market every move is measured against
INCLUDE_TICKERS = ["AMZN", "META", "NFLX", "BAC", "UNH", "HD"]   # heavily traded but missing from the ranking
EXCLUDE_TICKERS = ["RSP", "AI", "PXD", "HES"]                    # an ETF, a name change, two acquired before 2025
FORMER_SYMBOLS = {"META": ["FB"], "BKNG": ["PCLN"]}              # news under the old symbol is fetched too

# ================================================================ 3. Alpaca download
ALPACA_DATA_URL = "https://data.alpaca.markets"
CALLS_PER_MINUTE = 180                   # free plan allows 200; stay a little under
BAR_TIMEFRAME = "5Min"
BAR_ADJUSTMENT = "split"                 # so a stock split is not read as a crash
BAR_FEED = "sip"                         # "sip" = all exchanges, "iex" = one exchange only
# go / no-go check before the big download (data/test_pull.py)
TEST_TICKERS = ["AAPL", "TSLA", "NKE", "MU", "SPY"]
TEST_MONTHS = [("2018-03-01", "2018-03-31"), ("2024-03-01", "2024-03-31")]
TEST_FEEDS = ["sip", "iex"]

# ================================================================ 4. news events (events/build.py)
EVENT_MERGE_MINUTES = 30                 # articles on one stock this close together are one event
ROUNDUP_MAX_SYMBOLS = 5                  # articles tagging more stocks than this are dropped (round-ups)
MAIN_WINDOW_MINUTES = 60                 # study 1 measures the move over this window

# ================================================================ 5. features (features/)
FINBERT_MODEL = "ProsusAI/finbert"       # finance-tuned BERT: positive / negative / neutral
FINBERT_BATCH = 64
FINBERT_CHUNK = 10_000                   # articles scored between saves
EMBED_CHUNK = 5000                       # headlines embedded between saves
EMBED_BATCH = 128
EMBED_MAX_TOKENS = 64

# ================================================================ 6. testing, shared by all studies
TEST_YEARS = [2020, 2021, 2022, 2023]    # walk-forward: train on all earlier years, test on this one
HOLDOUT_START = "2024-01-01"             # 2024-2025: the one-time holdout (already used)
TUNE_FRACTION = 0.15                     # most recent share of training dates used to choose settings
BOOTSTRAP_SAMPLES = 2000                 # day-block resamples behind every confidence range
SEED = 7

# ================================================================ 7. studies 1 and 2 (studies/train.py)
MODELS = ["ridge", "elastic_net", "lightgbm", "random_forest", "mlp", "gru"]   # one file each in models/
FEATURE_SETS = ["context", "context+content", "context+reaction", "all"]     # study 1; study 2: see train.STUDIES
RETRAIN_ALL = False                      # False = keep models already trained and train only new ones
TRAIN_TICKERS = []                       # empty = all stocks; list a few for a quick smoke run

# ================================================================ 8. study 3: news value (studies/news_value.py)
NV_MODELS = ["ridge", "lightgbm"]
NV_PCA = 32                              # embeddings squeezed to this many numbers (PCA on training years)
NV_LARGE_PCT = 90                        # "large move" = above this percentile of training moves
NV_RANK_SHARE = 0.2                      # nightly ranking: long the top 20%, short the bottom 20%
NV_MIN_PER_NIGHT = 10                    # nights with fewer events are skipped by the ranking
NV_COST_PCT = 0.10                       # trading cost per leg, round trip, in % (5 bp in + 5 bp out)

# ================================================================ 10. all-news design (features/articles.py, studies/all_news.py)
ALL_NEWS_DIR = DATA_DIR / "final_2026" / "all_news"   # article table and the two study tables
SNAPSHOT_TIME = "09:00"                  # overnight: one forecast per stock per morning, from all news since the close
BETA_DAYS = 250                          # trailing trading days used to estimate each stock's beta to SPY
