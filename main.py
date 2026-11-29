"""Run the pipeline: `python main.py`. Which stages run is set by STAGES in config.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config  # noqa: E402
from sentimove.data import download, test_pull  # noqa: E402
from sentimove.evaluation import baselines, compare  # noqa: E402
from sentimove.events import build as events  # noqa: E402
from sentimove.features import build as features, embeddings, finbert  # noqa: E402
from sentimove.report import build as report  # noqa: E402
from sentimove.studies import holdout, train  # noqa: E402

STAGE_FUNCTIONS = {
    "test_pull": test_pull.run,
    "download": download.run,
    "events": events.run,
    "finbert": finbert.run,
    "features": features.run,
    "embed": embeddings.run,
    "baselines": baselines.run,
    "train": train.run,
    "compare": compare.run,
    "report": report.run,
    "holdout": holdout.run,
}


def main() -> None:
    for stage in config.STAGES:
        if stage not in STAGE_FUNCTIONS:
            raise SystemExit(f"Unknown stage '{stage}'. Available: {sorted(STAGE_FUNCTIONS)}")
        print(f"=== {stage} ===")
        STAGE_FUNCTIONS[stage]()


if __name__ == "__main__":
    main()
