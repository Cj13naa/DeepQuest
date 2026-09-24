from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ad_deepquest.api import run_deepquest
from ad_deepquest.config import load_config
from ad_deepquest.logging_utils import setup_logging
from ad_deepquest.storage import new_id

CONFIG_PATH = Path(__file__).with_name("config.yaml")
logger = logging.getLogger("ad_deepquest.run_deepquest")


async def main() -> None:
    config = load_config(CONFIG_PATH)
    run_id = new_id()
    log_path = setup_logging(config.paths.runs_dir / run_id, "run.log")
    logger.info("Starting AD DeepQuest Run: %s", run_id)
    logger.info("Research Build: %s", config.workflow.research_build_id or "auto-create")
    result = await run_deepquest(CONFIG_PATH, run_id)
    logger.info("AD DeepQuest completed: %s", result)
    logger.info("Log file: %s", log_path)


if __name__ == "__main__":
    asyncio.run(main())
