from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ad_deepquest.api import build_research
from ad_deepquest.config import load_config
from ad_deepquest.logging_utils import setup_logging
from ad_deepquest.storage import new_id

CONFIG_PATH = Path(__file__).with_name("config.yaml")
logger = logging.getLogger("ad_deepquest.build_research")


async def main() -> None:
    config = load_config(CONFIG_PATH)
    build_id = new_id("build_")
    log_dir = config.paths.research_builds_dir / build_id
    log_path = setup_logging(log_dir, "build.log")
    logger.info("Starting Research Build: %s", build_id)
    logger.info("Source reviews: %s", config.paths.source_reviews_dir)
    logger.info("OASIS-3 tables: %s", config.paths.oasis_tables_dir)
    repository = await build_research(CONFIG_PATH, build_id)
    logger.info("Research Build completed: %s", repository.build_id)
    logger.info("Log file: %s", log_path)


if __name__ == "__main__":
    asyncio.run(main())
