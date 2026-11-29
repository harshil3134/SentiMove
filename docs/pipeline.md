# Pipeline

How data flows from the raw download to the three studies. Folder names are under `src/sentimove/`.

```mermaid
flowchart TD
    A["Alpaca API<br/>news with exact times + 5-minute bars<br/>100 stocks + SPY, 2016–2026"] -->|data/download.py| B["data/news, data/bars<br/>one file per stock"]
    B -->|"events/build.py<br/>merge articles, drop round-ups,<br/>clock-start rule, control times"| C["events<br/>one row per news event"]
    C -->|events/targets.py| D["targets<br/>60-min move · move to next open · peak · fade"]
    B -->|"features/sentiment.py · finbert.py"| E["news content scores<br/>VADER · Loughran-McDonald · FinBERT"]
    C --> F
    E --> F["features/build.py<br/>everything known at publication time P"]
    D --> F
    B -->|features/market.py| G["daily market features<br/>momentum · RSI · moving averages · earnings timing"]
    B -->|features/embeddings.py| H["FinBERT embeddings<br/>768 numbers per headline"]

    F --> S1["Study 1 · intraday<br/>studies/train.py, intraday<br/>6 models"]
    F --> S2["Study 2 · overnight<br/>studies/train.py, overnight<br/>6 models"]
    F --> S3["Study 3 · news value<br/>studies/news_value.py<br/>ridge + LightGBM"]
    G --> S3
    H --> S3

    S1 --> T["evaluation/<br/>walk-forward 2020–2023 · holdout 2024–2025 · 2026 test<br/>day-block bootstrap + Holm"]
    S2 --> T
    S3 --> T
    T --> R["report/ → outputs/report/<br/>notebooks/results.ipynb"]
```

## The timing rule

| News published (US Eastern) | Clock starts | Why |
|---|---|---|
| During trading, 9:30–16:00 | the next 5-minute bar | you could not act before reading it |
| After the close, overnight, weekend | the next trading day's open | the first moment the market can respond |
| Before the open, 4:00–9:30 | that day's open | same reason |

Features use only prices from bars that had closed, and articles that had been published, by the prediction time.
