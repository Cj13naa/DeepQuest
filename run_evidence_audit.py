from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ad_deepquest.api import audit_evidence

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_run", type=Path)
    parser.add_argument("--corpus-id")
    args = parser.parse_args()
    result = asyncio.run(audit_evidence(
        CONFIG_PATH, args.experiment_run, args.corpus_id,
    ))
    print(f"Evidence audit saved: {result}")


if __name__ == "__main__":
    main()
