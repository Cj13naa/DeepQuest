from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

from ..agents import run_structured_task
from ..config import AppConfig
from ..interface_log import InterfaceRecorder
from ..models import (
    GroupwiseRankingJudgment,
    HypothesisRanking,
    HypothesisRankingRecord,
    LimitationHypothesisPackage,
)
from ..prompts import PromptRepository
from ..storage import write_json

logger = logging.getLogger(__name__)

RANKING_GROUP_SIZE = 5
INITIAL_ELO = 1200.0
ELO_SCALE = 400.0
ALIASES = ("A", "B", "C", "D", "E")


class HypothesisRanker:
    """Rank data-supported hypotheses with groupwise Elo."""

    def __init__(self, config: AppConfig, prompts: PromptRepository) -> None:
        self.config = config
        self.prompts = prompts

    async def rank(
        self,
        packages: list[LimitationHypothesisPackage],
        recorder: InterfaceRecorder,
        output_dir: Path | None = None,
    ) -> HypothesisRanking:
        if len(packages) < RANKING_GROUP_SIZE:
            raise ValueError(
                "Groupwise Elo ranking requires at least five candidates",
            )
        if any(len(item.hypotheses) != 1 for item in packages):
            raise ValueError(
                "Hypothesis ranking requires one hypothesis per candidate",
            )

        package_by_id = {
            item.hypotheses[0].hypothesis_id: item
            for item in packages
        }
        schedule, appearances = self._build_schedule(list(package_by_id))
        self._save_run_metadata(output_dir, packages, appearances)

        pair_coverage = {
            tuple(sorted(pair))
            for group in schedule
            for pair in combinations(group["candidate_ids"], 2)
        }
        logger.info(
            "Hypothesis ranking schedule ready: candidates=%s "
            "comparisons=%s concurrency=%s k_factor=%s "
            "appearance_min=%s appearance_max=%s pair_coverage=%s/%s",
            len(packages),
            len(schedule),
            self.config.workflow.ranking_concurrency,
            self.config.workflow.ranking_k_factor,
            min(appearances.values()),
            max(appearances.values()),
            len(pair_coverage),
            math.comb(len(packages), 2),
        )

        judged_groups = await self._judge_schedule(
            schedule,
            package_by_id,
            recorder,
        )
        logger.info(
            "All hypothesis ranking judgments completed; replaying Elo",
        )
        ranking, elo_history = self._replay_elo(
            judged_groups,
            list(package_by_id),
            appearances,
            package_by_id,
        )
        usage_summary = self._summarize_usage(judged_groups)
        if output_dir is not None:
            self._write_jsonl(
                output_dir / "tournament_groups.jsonl",
                judged_groups,
            )
            self._write_jsonl(
                output_dir / "elo_history.jsonl",
                elo_history,
            )
            write_json(
                output_dir / "usage.json",
                usage_summary,
            )

        logger.info(
            "Ranking token summary: completed=%s input_tokens=%s "
            "input_reported=%s cached_input_tokens=%s "
            "cached_input_reported=%s output_tokens=%s "
            "output_reported=%s",
            usage_summary["judge_calls"],
            usage_summary["input_tokens"],
            usage_summary["input_tokens_reported_calls"],
            usage_summary["cached_input_tokens"],
            usage_summary["cached_input_tokens_reported_calls"],
            usage_summary["output_tokens"],
            usage_summary["output_tokens_reported_calls"],
        )

        for record in ranking.records:
            logger.info(
                "Hypothesis ranking result: rank=%s hypothesis_id=%s elo=%.2f "
                "appearances=%s top_k=%s",
                record.rank,
                record.hypothesis_id,
                record.elo,
                record.appearances,
                record.is_top_k,
            )
        return ranking

    def _build_schedule(
        self,
        candidate_ids: list[str],
    ) -> tuple[list[dict], Counter[str]]:
        rng = random.Random(self.config.workflow.ranking_seed)
        appearances: Counter[str] = Counter({item: 0 for item in candidate_ids})
        schedule: list[dict] = []

        for round_index in range(1, self.config.workflow.ranking_rounds + 1):
            random_order = list(candidate_ids)
            rng.shuffle(random_order)
            selected = sorted(
                random_order,
                key=lambda item: appearances[item],
            )[:RANKING_GROUP_SIZE]
            rng.shuffle(selected)
            alias_mapping = dict(zip(ALIASES, selected, strict=True))
            schedule.append({
                "round": round_index,
                "candidate_ids": selected,
                "alias_mapping": alias_mapping,
            })
            appearances.update(selected)
        return schedule, appearances

    async def _judge_schedule(
        self,
        schedule: list[dict],
        package_by_id: dict[str, LimitationHypothesisPackage],
        recorder: InterfaceRecorder,
    ) -> list[dict]:
        semaphore = asyncio.Semaphore(
            self.config.workflow.ranking_concurrency,
        )

        async def judge(group: dict) -> tuple[dict, dict, float]:
            async with semaphore:
                started = time.perf_counter()
                input_value, judgment, usage = await self._judge_group(
                    group,
                    package_by_id,
                )
                return group, {
                    **input_value,
                    "judge_ranking": judgment.ranking,
                    "usage": usage,
                }, time.perf_counter() - started

        tasks = [asyncio.create_task(judge(group)) for group in schedule]
        judged_by_round: dict[int, dict] = {}
        completed = 0
        try:
            for task in asyncio.as_completed(tasks):
                group, result, elapsed = await task
                completed += 1
                judged = {
                    **group,
                    "judge_ranking": result["judge_ranking"],
                    "elapsed_seconds": elapsed,
                    "usage": result["usage"],
                }
                judged_by_round[group["round"]] = judged
                recorder.record(
                    "hypothesis_ranking_judgment",
                    {
                        "round": group["round"],
                        "candidates": result["candidates"],
                    },
                    {
                        "ranking": result["judge_ranking"],
                        "usage": result["usage"],
                        "elapsed_seconds": elapsed,
                    },
                )
                logger.info(
                    "Hypothesis ranking judgment completed: %s/%s round=%s "
                    "elapsed_seconds=%.2f input_tokens=%s "
                    "cached_input_tokens=%s output_tokens=%s",
                    completed,
                    len(schedule),
                    group["round"],
                    elapsed,
                    result["usage"].get("input_tokens", "unknown"),
                    result["usage"].get("cached_input_tokens", "unknown"),
                    result["usage"].get("output_tokens", "unknown"),
                )
        except Exception:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.exception(
                "Hypothesis ranking judgment failed: completed=%s total=%s",
                completed,
                len(schedule),
            )
            raise

        return [judged_by_round[index] for index in range(1, len(schedule) + 1)]

    async def _judge_group(
        self,
        group: dict,
        package_by_id: dict[str, LimitationHypothesisPackage],
    ) -> tuple[dict, GroupwiseRankingJudgment, dict[str, int]]:
        candidates = []
        for alias in ALIASES:
            package = package_by_id[group["alias_mapping"][alias]]
            hypothesis = package.hypotheses[0]
            candidates.append({
                "alias": alias,
                "limitation": {
                    "name": package.limitation.name,
                    "established_knowledge": (
                        package.limitation.established_knowledge
                    ),
                    "unresolved_phenomenon": (
                        package.limitation.unresolved_phenomenon
                    ),
                },
                "hypothesis": hypothesis.hypothesis,
            })

        input_value = {"candidates": candidates}
        usage: dict[str, int] = {}
        judgment = await run_structured_task(
            "hypothesis_ranking",
            self.prompts.read("hypothesis_ranking_system"),
            self.prompts.render(
                "hypothesis_ranking",
                hypothesis_candidates=json.dumps(
                    candidates,
                    ensure_ascii=False,
                    indent=2,
                ),
            ),
            GroupwiseRankingJudgment,
            self.config.models.hypothesis_ranking,
            self.config,
            usage,
        )
        self._validate_judgment(judgment)
        return input_value, judgment, usage

    @staticmethod
    def _validate_judgment(judgment: GroupwiseRankingJudgment) -> None:
        if set(judgment.ranking) != set(ALIASES):
            raise ValueError(
                "Ranking judgment must contain A-E exactly once",
            )

    @staticmethod
    def _summarize_usage(judged_groups: list[dict]) -> dict[str, int]:
        summary: dict[str, int] = {"judge_calls": len(judged_groups)}
        for name in (
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
        ):
            values = [
                group.get("usage", {}).get(name)
                for group in judged_groups
            ]
            reported = [value for value in values if isinstance(value, int)]
            summary[name] = sum(reported)
            summary[f"{name}_reported_calls"] = len(reported)
        return summary

    def _replay_elo(
        self,
        judged_groups: list[dict],
        candidate_ids: list[str],
        appearances: Counter[str],
        package_by_id: dict[str, LimitationHypothesisPackage],
    ) -> tuple[HypothesisRanking, list[dict]]:
        ratings = {item: INITIAL_ELO for item in candidate_ids}
        history: list[dict] = []

        for group in judged_groups:
            ordered_ids = [
                group["alias_mapping"][alias]
                for alias in group["judge_ranking"]
            ]
            pre_elo = {
                item: ratings[item]
                for item in group["candidate_ids"]
            }
            actual_score = {
                item: (RANKING_GROUP_SIZE - rank) / (RANKING_GROUP_SIZE - 1)
                for rank, item in enumerate(ordered_ids, 1)
            }
            expected_score = {
                item: sum(
                    1.0 / (
                        1.0 + 10.0 ** (
                            (pre_elo[opponent] - pre_elo[item]) / ELO_SCALE
                        )
                    )
                    for opponent in group["candidate_ids"]
                    if opponent != item
                ) / (RANKING_GROUP_SIZE - 1)
                for item in group["candidate_ids"]
            }
            post_elo = {
                item: pre_elo[item] + self.config.workflow.ranking_k_factor * (
                    actual_score[item] - expected_score[item]
                )
                for item in group["candidate_ids"]
            }
            ratings.update(post_elo)
            history.append({
                "round": group["round"],
                "pre_elo": pre_elo,
                "actual_score": actual_score,
                "expected_score": expected_score,
                "post_elo": post_elo,
            })

        ranked_ids = sorted(candidate_ids, key=lambda item: (-ratings[item], item))
        top_k_ids = ranked_ids[: self.config.workflow.top_k]
        top_k_set = set(top_k_ids)
        return HypothesisRanking(
            records=[
                HypothesisRankingRecord(
                    hypothesis_id=hypothesis_id,
                    limitation_id=(
                        package_by_id[hypothesis_id]
                        .limitation.limitation_id
                    ),
                    rank=rank,
                    elo=ratings[hypothesis_id],
                    appearances=appearances[hypothesis_id],
                    is_top_k=hypothesis_id in top_k_set,
                )
                for rank, hypothesis_id in enumerate(ranked_ids, 1)
            ],
            top_k_hypothesis_ids=top_k_ids,
        ), history

    def _save_run_metadata(
        self,
        output_dir: Path | None,
        packages: list[LimitationHypothesisPackage],
        appearances: Counter[str],
    ) -> None:
        if output_dir is None:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        profile = self.config.models.hypothesis_ranking
        write_json(output_dir / "run_config.json", {
            "method": "deepquest_hypothesis_groupwise_elo",
            "candidate_unit": "hypothesis",
            "rounds": self.config.workflow.ranking_rounds,
            "group_size": RANKING_GROUP_SIZE,
            "initial_elo": INITIAL_ELO,
            "k_factor": self.config.workflow.ranking_k_factor,
            "random_seed": self.config.workflow.ranking_seed,
            "concurrency": self.config.workflow.ranking_concurrency,
            "judge_model": profile.model,
            "reasoning_effort": profile.reasoning_effort,
            "prompt_language": self.config.prompts.language,
            "prompt_files": [
                "hypothesis_ranking_system.md",
                "hypothesis_ranking.md",
            ],
            "candidate_count": len(packages),
            "hypothesis_count": len(packages),
            "appearance_min": min(appearances.values()),
            "appearance_max": max(appearances.values()),
        })
        prompt_dir = output_dir / "prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        for name in ("hypothesis_ranking_system", "hypothesis_ranking"):
            (prompt_dir / f"{name}.md").write_text(
                self.prompts.read(name),
                encoding="utf-8",
            )

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n"
                    for row in rows
                ),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except Exception:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            raise
