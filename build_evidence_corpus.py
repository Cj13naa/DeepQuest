from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ad_deepquest.api import build_evidence
from ad_deepquest.config import load_config
from ad_deepquest.logging_utils import setup_logging
from ad_deepquest.storage import new_id

CONFIG_PATH = Path(__file__).with_name("config.yaml")
logger = logging.getLogger("ad_deepquest.build_evidence_corpus")


async def main() -> None:
    config = load_config(CONFIG_PATH)
    corpus_id = new_id("evidence_corpus_")
    output_dir = config.paths.evidence_corpus_dir / corpus_id
    log_path = setup_logging(output_dir, "build.log")
    logger.info("Starting Evidence Corpus Build")
    logger.info("Evidence corpus ID: %s", corpus_id)
    logger.info("Finding papers: %s", config.paths.finding_papers_dir)
    logger.info("Evidence output: %s", output_dir)
    result = await build_evidence(CONFIG_PATH, corpus_id)
    logger.info("Evidence Corpus completed: %s", result)
    logger.info("Log file: %s", log_path)


if __name__ == "__main__":
    asyncio.run(main())
