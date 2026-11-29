"""All settings live here. Edit the values, then run `python main.py` (no command-line arguments)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "alpaca"          # downloaded news and bars, one parquet per request
OUTPUT_DIR = ROOT / "outputs"

# Which stages main.py runs, in order. Stages are added here as they are built.
STAGES = ["report"] # available: test_pull, download, events, finbert, features, embed, baselines, train, compare, report, holdout (runs once)

# ---------------------------------------------------------------- Alpaca
ALPACA_DATA_URL = "https://data.alpaca.markets"
CALLS_PER_MINUTE = 180                   # free plan allows 200; stay a little under
BAR_TIMEFRAME = "5Min"
BAR_ADJUSTMENT = "split"                 # so a stock split is not read as a crash
BAR_FEED = "sip"                         # "sip" = all exchanges, "iex" = one exchange (free without a subscription)

# ---------------------------------------------------------------- test pull (go / no-go check)
TEST_TICKERS = ["AAPL", "TSLA", "NKE", "MU", "SPY"]
TEST_MONTHS = [("2018-03-01", "2018-03-31"), ("2024-03-01", "2024-03-31")]
TEST_FEEDS = ["sip", "iex"]

# ---------------------------------------------------------------- study design (used by later stages)
STUDY_START = "2016-01-01"
STUDY_END = "2025-12-31"
HOLDOUT_START = "2024-01-01"             # never looked at until the design is frozen
N_TICKERS = 100
MARKET_SYMBOL = "SPY"
UNIVERSE_RANKING = DATA_DIR / "external" / "fnspid_universe.csv"   # tickers ranked by average daily dollar volume
# Heavily traded names missing from that ranking; they are taken first.
INCLUDE_TICKERS = ["AMZN", "META", "NFLX", "BAC", "UNH", "HD"]
# RSP is an ETF; AI changed company; PXD and HES were acquired before the study ends.
EXCLUDE_TICKERS = ["RSP", "AI", "PXD", "HES"]
# Stocks that traded under another symbol for part of the study; news under the old symbol is fetched too.
FORMER_SYMBOLS = {"META": ["FB"], "BKNG": ["PCLN"]}
NEWS_DIR = DATA_DIR / "news"             # one parquet per ticker
BARS_DIR = DATA_DIR / "bars"             # one parquet per ticker
EVENT_MERGE_MINUTES = 30                 # articles on one stock this close together are one event
ROUNDUP_MAX_SYMBOLS = 5                  # articles tagging more stocks than this are dropped
MAIN_WINDOW_MINUTES = 60
EVENTS_PATH = DATA_DIR / "processed" / "events.parquet"   # one row per news event or control
SEED = 7
FEATURES_PATH = DATA_DIR / "processed" / "features.parquet"   # events plus everything known at the clock start
LM_DICTIONARY = DATA_DIR / "external" / "Loughran-McDonald_MasterDictionary_1993-2025.csv"
FINBERT_MODEL = "ProsusAI/finbert"        # finance-tuned BERT: positive / negative / neutral
FINBERT_BATCH = 64
FINBERT_CHUNK = 10_000                   # articles scored between saves
FINBERT_PATH = DATA_DIR / "processed" / "finbert.parquet"   # one row per article id
TEST_YEARS = [2020, 2021, 2022, 2023]    # walk-forward: train on all earlier years, test on this one

# ---------------------------------------------------------------- models
# Which question train / compare / holdout work on:
#   "intraday"  = the 60 minutes after the clock start, all news         -> outputs/models
#   "overnight" = news outside trading hours, publication -> next open   -> outputs/overnight
STUDY = "intraday"
MODELS = ["ridge", "elastic_net", "lightgbm", "random_forest", "mlp", "gru"]      # one file each in src/sentimove/models/
FEATURE_SETS = ["context", "context+content", "context+reaction", "all"]
TUNE_FRACTION = 0.15                     # most recent share of training dates used to choose settings
RETRAIN_ALL = False                      # False = keep models already in outputs/models and train only new ones
TRAIN_TICKERS = []                       # empty = all stocks; list a few for a quick smoke run
BOOTSTRAP_SAMPLES = 2000                 # day-block resamples behind every confidence range

# ---------------------------------------------------------------- FinBERT embeddings (features/embeddings.py)
EMBEDDINGS_DIR = DATA_DIR / "processed" / "finbert_emb"   # chunk_XXXX.npz: article ids + 768 numbers each
EMBED_CHUNK = 5000                       # headlines embedded between saves
EMBED_BATCH = 128
EMBED_MAX_TOKENS = 64

# ---------------------------------------------------------------- Study 3: news value (studies/news_value.py)
NV_MODELS = ["ridge", "lightgbm"]
NV_PCA = 32                              # embeddings squeezed to this many numbers (PCA on training years)
NV_LARGE_PCT = 90                        # "large move" = above this percentile of training moves
NV_RANK_SHARE = 0.2                      # nightly ranking: long the top 20%, short the bottom 20%
NV_MIN_PER_NIGHT = 10                    # nights with fewer events are skipped by the ranking
NV_COST_PCT = 0.10                       # trading cost per leg, round trip, in % (5 bp in + 5 bp out)
