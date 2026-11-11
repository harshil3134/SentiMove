"""Run the pipeline: `python main.py`. Which stages run is set by STAGES in config.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from sentimove import baselines, download, events, features, finbert, test_pull  # noqa: E402

STAGE_FUNCTIONS = {
    "test_pull": test_pull.run,
    "download": download.run,
    "events": events.run,
    "finbert": finbert.run,
    "features": features.run,
    "baselines": baselines.run,
}


def main() -> None:
    for stage in config.STAGES:
        if stage not in STAGE_FUNCTIONS:
            raise SystemExit(f"Unknown stage '{stage}'. Available: {sorted(STAGE_FUNCTIONS)}")
        print(f"=== {stage} ===")
        STAGE_FUNCTIONS[stage]()


if __name__ == "__main__":
    main()
