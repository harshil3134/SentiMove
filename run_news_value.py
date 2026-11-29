"""Study 3, the main result: what does the news add beyond prices? Run with `python run_news_value.py`.

Needs the data built by `python build_data.py` (including the 'embed' stage); the 2026 test also
needs `python build_2026.py`. Code: src/sentimove/studies/news_value.py. Other settings: the
"Study 3" section of config.py.
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]

from sentimove.studies import news_value  # noqa: E402

# ------------------------------------------------------------------ settings
# "dev"        walk-forward 2020-2023                         -> outputs/news_value/
# "holdout"    train before 2024, test 2024-2025 (done)        -> outputs/news_value_holdout/
# "final_2026" train 2016-2025, test Jan-Nov 2026 (done)       -> outputs/news_value_2026/
MODE = "dev"

if __name__ == "__main__":
    news_value.run(MODE)
