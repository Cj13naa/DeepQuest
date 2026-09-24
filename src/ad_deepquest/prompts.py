from __future__ import annotations

from pathlib import Path
from string import Template

from .config import AppConfig

PROMPTS_ROOT = Path(__file__).parent / "prompts"


class PromptRepository:
    def __init__(self, root: Path) -> None:
        self.root = root

    def render(self, name: str, **values: str) -> str:
        return Template(self.read(name)).safe_substitute(values)

    def read(self, name: str) -> str:
        return (self.root / f"{name}.md").read_text(encoding="utf-8")


def create_prompt_repository(config: AppConfig) -> PromptRepository:
    return PromptRepository(PROMPTS_ROOT / config.prompts.language)
