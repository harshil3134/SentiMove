"""Part B, the timing analysis: WHEN do prices react to news during trading hours? Run with `python run_timing.py`
(after build_data.py, build_2026.py and run_all_news.py, whose relevant-article table it reuses).

This is explanation, not prediction: it looks at prices on both sides of each article. Results go to
outputs/timing/ and the separate report outputs/report/timing.md.

Steps:
  edgar        SEC 8-K / 6-K filings with acceptance times to the second (data/edgar.py). Needs
               SEC_CONTACT_EMAIL in .env (the SEC requires a contact email in automated requests). Cached.
  minute_bars  1-minute bars, 100 stocks + SPY, 2016 to Nov 2026 (data/minute_bars.py; about 1 hour, 3 GB,
               resumable)
  window       the move from 30 min before to 30 min after each news burst, with models, for 2020-2023,
               2024-2025 and 2026 (studies/all_news.build_window, run_window)
  analyses     tone vs the move by window (5-minute and 1-minute bars), the average minute-by-minute path,
               Benzinga's delay against SEC filings and against the price jump, and whether the move continues
               after an article (studies/timing.py)
  report       write outputs/report/timing.md (report/timing.py)
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

import pandas as pd  # noqa: E402

import config  # noqa: E402
from sentimove.data import edgar, minute_bars  # noqa: E402
from sentimove.report import timing as timing_report  # noqa: E402
from sentimove.studies import all_news, timing  # noqa: E402

# ------------------------------------------------------------------ settings
STEPS = ["edgar", "minute_bars", "window", "analyses", "report"]

if __name__ == "__main__":
    for step in STEPS:
        print(f"=== {step} ===", flush=True)
        if step == "edgar":
            edgar.run()
        elif step == "minute_bars":
            minute_bars.download()
            minute_bars.combine()
        elif step == "window":
            all_news.build_window()
            all_news.build_window("_noreact")
            for mode in ("dev", "holdout", "final_2026"):
                all_news.run_window(mode)
        elif step == "analyses":
            all_news.timing_check()
            timing.run()
            timing.reaction_paths()
            timing.edgar_lag()
            timing.jump_timing()
            timing.continuation()
            articles = pd.read_parquet(config.ALL_NEWS_DIR / "articles.parquet", columns=["ticker", "created_at"])
            edgar.benzinga_lag(articles)
        elif step == "report":
            print(timing_report.write(), flush=True)
