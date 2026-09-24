from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

from .agents import build_agent, build_toolkit, reply_structured
from .config import AppConfig
from .evidence_retriever import FindingRetriever
from .interface_log import InterfaceRecorder
from .models import EvidenceAudit
from .prompts import PromptRepository
from .run_context import EvidenceToolContext
from .storage import read_json, write_json
from .tools.evidence import build_evidence_tool_functions

logger = logging.getLogger(__name__)


class EvidenceAuditor:
    def __init__(
        self,
        config: AppConfig,
        prompts: PromptRepository,
        retriever: FindingRetriever,
    ) -> None:
        self.config = config
        self.prompts = prompts
        self.retriever = retriever

    async def audit(
        self, claim: str, workspace: Path, hypothesis_id: str = "claim",
    ) -> EvidenceAudit:
        workspace.mkdir(parents=True, exist_ok=True)
        logger.info("Evidence audit started: hypothesis=%s claim_chars=%s", hypothesis_id, len(claim))
        write_json(workspace / "input.json", {
            "hypothesis_id": hypothesis_id, "final_claim": claim,
        })
        recorder = InterfaceRecorder(workspace / "tool_calls", logger)
        context = EvidenceToolContext(
            top_n=self.config.workflow.evidence_retrieval_top_n,
            retriever=self.retriever,
            recorder=recorder,
        )
        toolkit = build_toolkit(build_evidence_tool_functions(context), read_only=True)
        agent = build_agent(
            f"evidence_auditor_{hypothesis_id}",
            self.prompts.read("evidence_auditor_system"),
            self.config.models.evidence_auditor,
            self.config,
            toolkit,
        )
        # Return all eight cards, rather than truncating the tool response to the shared default.
        agent.context_config.tool_result_limit = self.config.models.evidence_auditor.context_size
        usage: dict = {}
        started = perf_counter()
        try:
            result = await reply_structured(
                agent,
                self.prompts.render("evidence_auditor_task", claim=claim),
                EvidenceAudit,
                usage=usage,
            )
        finally:
            write_json(workspace / "usage.json", {
                "elapsed_seconds": perf_counter() - started,
                "usage": usage or None,
            })
        searched = context.search_result is not None
        if result.relation == "UNCERTAIN":
            if searched:
                logger.warning(
                    "Evidence auditor searched before returning UNCERTAIN: hypothesis=%s",
                    hypothesis_id,
                )
            result.matched_finding_ids = []
        elif not searched:
            write_json(workspace / "agent_response.json", result)
            raise ValueError("UNCERTAIN requires no search; every other relation requires one search")
        findings = context.search_result["findings"] if searched else []
        returned_ids = {item["finding_id"] for item in findings}
        aliases: dict[str, list[str]] = {}
        for finding_id in returned_ids:
            aliases.setdefault(self._finding_id_key(finding_id), []).append(finding_id)
        resolved_ids = []
        unknown = []
        for finding_id in result.matched_finding_ids:
            if finding_id in returned_ids:
                resolved_ids.append(finding_id)
                continue
            matches = aliases.get(self._finding_id_key(finding_id), [])
            if len(matches) == 1:
                logger.warning(
                    "Normalized cited Finding ID for hypothesis=%s: %s -> %s",
                    hypothesis_id, finding_id, matches[0],
                )
                resolved_ids.append(matches[0])
            else:
                unknown.append(finding_id)
        if unknown:
            write_json(workspace / "agent_response.json", result)
            raise ValueError(
                "Evidence audit cited Finding Cards that were not read: "
                f"{sorted(unknown)}",
            )
        result.matched_finding_ids = resolved_ids
        write_json(workspace / "output.json", result)
        logger.info(
            "Evidence audit finished: hypothesis=%s relation=%s matched_findings=%s elapsed=%.1fs usage=%s",
            hypothesis_id,
            result.relation,
            len(result.matched_finding_ids),
            perf_counter() - started,
            usage or "unknown",
        )
        return result

    async def audit_run(self, experiment_run: Path, output_dir: Path) -> Path:
        """Audit final per-hypothesis results without changing the experiment run."""
        hypotheses_dir = experiment_run / "execution" / "hypotheses"
        if hypotheses_dir.is_dir():
            native_layout = True
            entries = [
                (path.name, path / "result.json", path / "final_claim.md")
                for path in sorted(hypotheses_dir.iterdir())
                if path.is_dir()
            ]
        elif experiment_run.is_dir():
            native_layout = False
            # Comparison/commercial runs store each hypothesis directly below the run.
            directories = sorted(path for path in experiment_run.iterdir() if path.is_dir())
            entries = [
                (path.name, path / "result.json", path / "final_claim.md")
                for path in directories
            ]
            if not directories:
                # Some DeepQuest exports flatten each final result to <hypothesis_id>.json.
                entries = [
                    (path.stem, path, None)
                    for path in sorted(experiment_run.glob("*.json"))
                    if path.name != "run_manifest.json"
                ]
        else:
            raise FileNotFoundError(f"Experiment run not found: {experiment_run}")
        if (output_dir / "run.json").exists():
            raise FileExistsError(f"Evidence audit run already exists: {output_dir}")
        run = {"experiment_run": str(experiment_run.resolve()), "status": "RUNNING"}
        write_json(output_dir / "run.json", run)
        results, skipped, failures = {}, {}, {}
        # The denominator is the set of final result records that can be read.
        # Non-completed records are deliberately excluded from auditing, but
        # remain part of the run-level denominator for the reported rates.
        denominator = 0
        for hypothesis_id, result_path, claim_path in entries:
            if not result_path.is_file():
                # Run-level helper directories (for example commercial ``_inputs``)
                # are not hypothesis results.
                if native_layout:
                    skipped[hypothesis_id] = "No final result"
                continue
            try:
                result = read_json(result_path)
                denominator += 1
                status = str(result.get("status", "")).upper()
                if status != "COMPLETED":
                    skipped[hypothesis_id] = "Experiment not completed"
                    continue
                if claim_path is not None and claim_path.is_file():
                    claim = claim_path.read_text(encoding="utf-8")
                else:
                    # Native DeepQuest persists the claim in result.json.
                    claim = result.get("final_claim") or ""
                audit = await self.audit(claim, output_dir / "hypotheses" / hypothesis_id, hypothesis_id)
                results[hypothesis_id] = audit.model_dump(mode="json")
            except Exception as exc:
                failures[hypothesis_id] = str(exc)
                write_json(output_dir / "hypotheses" / hypothesis_id / "error.json", {"error": str(exc)})
                logger.exception("Evidence audit failed: hypothesis=%s", hypothesis_id)
        relation_names = (
            "REDISCOVERY", "EXTENSION", "CANDIDATE_NEW_WITHIN_CORPUS", "UNCERTAIN",
        )
        distribution = Counter(item["relation"] for item in results.values())
        relation_statistics = {
            name: {
                "count": distribution[name],
                "denominator": denominator,
                "display": self._format_rate(distribution[name], denominator),
            }
            for name in relation_names
        }
        discovery_count = sum(
            distribution[name]
            for name in ("CANDIDATE_NEW_WITHIN_CORPUS", "REDISCOVERY", "EXTENSION")
        )
        relation_statistics["NEW_DISCOVERY_REDISCOVERY_EXTENSION"] = {
            "count": discovery_count,
            "denominator": denominator,
            "display": self._format_rate(discovery_count, denominator),
        }
        write_json(output_dir / "output.json", {
            "results": results, "skipped": skipped, "failures": failures,
            "evidence_relation_distribution": {
                name: distribution[name] for name in relation_names
            },
            "evidence_relation_statistics": relation_statistics,
        })
        run["status"] = "FAILED" if failures else "COMPLETED"
        write_json(output_dir / "run.json", run)
        logger.info(
            "Evidence audit run finished: audited=%s skipped=%s failures=%s "
            "denominator=%s relation_statistics=%s",
            len(results), len(skipped), len(failures), denominator, relation_statistics,
        )
        if failures:
            raise RuntimeError(f"Evidence audit failed for {sorted(failures)}; successful results saved in {output_dir}")
        return output_dir

    @staticmethod
    def _finding_id_key(finding_id: str) -> str:
        return re.sub(r"-+", "-", finding_id.strip()).casefold()

    @staticmethod
    def _format_rate(count: int, denominator: int) -> str:
        percentage = count / denominator * 100 if denominator else 0.0
        return f"{count}/{denominator} {percentage:.2f}%"
