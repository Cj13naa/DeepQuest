from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

from .models import (
    CanonicalLimitation,
    DataSummary,
    DatasetAsset,
    HypothesisDefinition,
    LimitationDataGate,
    LimitationHypothesisPackage,
    HypothesisRanking,
)

T = TypeVar("T", bound=BaseModel)


class ResearchBuildLog(BaseModel):
    build_id: str
    status: Literal["RUNNING", "COMPLETED", "FAILED"] = "RUNNING"


class RunLog(BaseModel):
    run_id: str
    research_build_id: str
    status: Literal["RUNNING", "COMPLETED", "FAILED"] = "RUNNING"
    stage: str = "INITIALIZED"
    hypothesis_ids: list[str] = Field(default_factory=list)
    top_k_hypothesis_ids: list[str] = Field(default_factory=list)


def write_json(path: Path, value: BaseModel | list[BaseModel] | Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json")
    elif isinstance(value, list):
        payload = [item.model_dump(mode="json") if isinstance(item, BaseModel) else item
                   for item in value]
    else:
        payload = value
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(
            payload, ensure_ascii=False, indent=2,
            default=lambda item: item.model_dump(mode="json") if isinstance(item, BaseModel) else str(item),
        ) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_model(path: Path, schema: type[T]) -> T:
    return schema.model_validate(read_json(path))


def new_id(prefix: str = "") -> str:
    return prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f")


class ResearchBuildRepository:
    def __init__(self, builds_dir: Path, build_dir: Path) -> None:
        self.builds_dir = builds_dir.resolve()
        self.root = build_dir.resolve()
        self.build_path = self.root / "build.json"

    @classmethod
    def create(
        cls,
        builds_dir: Path,
        build_id: str | None = None,
    ) -> "ResearchBuildRepository":
        builds_dir = builds_dir.resolve()
        build_id = build_id or new_id("build_")
        repository = cls(builds_dir, builds_dir / build_id)
        if repository.build_path.exists():
            raise FileExistsError(f"Research build already exists: {repository.root}")
        repository.root.mkdir(parents=True, exist_ok=True)
        write_json(repository.build_path, ResearchBuildLog(build_id=build_id))
        return repository

    @classmethod
    def open(cls, builds_dir: Path, build_id: str) -> "ResearchBuildRepository":
        repository = cls(builds_dir, builds_dir / build_id)
        if not repository.build_path.is_file():
            raise FileNotFoundError(f"Research build does not exist: {repository.root}")
        state = read_model(repository.build_path, ResearchBuildLog)
        if state.status != "COMPLETED":
            raise ValueError(
                "Research build is not completed: "
                f"build_id={build_id} status={state.status}",
            )
        return repository

    @property
    def build_id(self) -> str:
        return self.root.name

    @property
    def data_summary_path(self) -> Path:
        return self.root / "data_summary.json"

    @property
    def data_summary_workspace(self) -> Path:
        return self.root / "workspaces" / "data_summary"

    def save_data_summary(self, summary: DataSummary) -> None:
        write_json(self.data_summary_path, summary)

    def limitation_dir(self, limitation_id: str) -> Path:
        return self.root / "limitations" / "items" / limitation_id

    def save_limitation(self, limitation: CanonicalLimitation) -> None:
        write_json(
            self.limitation_dir(limitation.limitation_id) / "limitation.json",
            limitation,
        )

    def load_limitation(self, limitation_id: str) -> CanonicalLimitation:
        return read_model(
            self.limitation_dir(limitation_id) / "limitation.json",
            CanonicalLimitation,
        )

    def save_package(self, package: LimitationHypothesisPackage) -> None:
        self.save_limitation(package.limitation)
        write_json(
            self.limitation_dir(package.limitation.limitation_id)
            / "hypotheses" / "output.json",
            package.hypotheses,
        )

    def load_package(self, limitation_id: str) -> LimitationHypothesisPackage:
        limitation = self.load_limitation(limitation_id)
        hypotheses = [
            HypothesisDefinition.model_validate(item)
            for item in read_json(
                self.limitation_dir(limitation_id)
                / "hypotheses" / "output.json",
            )
        ]
        return LimitationHypothesisPackage(
            limitation=limitation,
            hypotheses=hypotheses,
        )

    def save_gate(self, gate: LimitationDataGate) -> None:
        write_json(
            self.limitation_dir(gate.limitation_id)
            / "data_gate" / "output.json",
            gate,
        )

    def load_gate(self, limitation_id: str) -> LimitationDataGate:
        return read_model(
            self.limitation_dir(limitation_id) / "data_gate" / "output.json",
            LimitationDataGate,
        )

    def save_research_assets(
        self,
        limitation_id: str,
        hypothesis_id: str,
        assets: list[DatasetAsset],
    ) -> None:
        write_json(
            self.limitation_dir(limitation_id)
            / "data_preparation" / hypothesis_id / "output.json",
            assets,
        )

    def load_research_assets(
        self,
        limitation_id: str,
        hypothesis_id: str,
    ) -> list[DatasetAsset]:
        assets: list[DatasetAsset] = []
        for item in read_json(
            self.limitation_dir(limitation_id)
            / "data_preparation" / hypothesis_id / "output.json",
        ):
            asset = DatasetAsset.model_validate(item)
            if asset.csv_path:
                csv_path = Path(asset.csv_path)
                if not csv_path.is_absolute():
                    asset = asset.model_copy(update={
                        "csv_path": str((self.root / csv_path).resolve()),
                    })
            assets.append(asset)
        return assets

    def load_ranked_hypothesis_packages(
        self,
    ) -> list[LimitationHypothesisPackage]:
        ranking = self.load_ranking()
        packages: list[LimitationHypothesisPackage] = []
        for record in ranking.records:
            package = self.load_package(record.limitation_id)
            gate = self.load_gate(record.limitation_id)
            if record.hypothesis_id not in gate.available_hypothesis_ids:
                continue
            hypothesis = next(
                (
                    item for item in package.hypotheses
                    if item.hypothesis_id == record.hypothesis_id
                ),
                None,
            )
            if hypothesis is not None:
                packages.append(package.model_copy(update={
                    "hypotheses": [hypothesis],
                }))
        return packages

    def save_ranking(self, ranking: HypothesisRanking) -> None:
        write_json(self.root / "ranking" / "output.json", ranking)

    def load_ranking(self) -> HypothesisRanking:
        return read_model(
            self.root / "ranking" / "output.json",
            HypothesisRanking,
        )

    def finish(self, status: str = "COMPLETED") -> None:
        state = read_model(self.build_path, ResearchBuildLog)
        state.status = status
        write_json(self.build_path, state)


class RunRepository:
    def __init__(self, runs_dir: Path, run_dir: Path) -> None:
        self.runs_dir = runs_dir.resolve()
        self.root = run_dir.resolve()
        self.run_path = self.root / "run.json"

    @classmethod
    def create(
        cls,
        runs_dir: Path,
        build_id: str,
        run_id: str | None = None,
    ) -> "RunRepository":
        runs_dir = runs_dir.resolve()
        run_id = run_id or new_id()
        repository = cls(runs_dir, runs_dir / run_id)
        if repository.run_path.exists():
            raise FileExistsError(f"Run already exists: {repository.root}")
        repository.root.mkdir(parents=True, exist_ok=True)
        write_json(
            repository.run_path,
            RunLog(
                run_id=run_id,
                research_build_id=build_id,
            ),
        )
        return repository

    @property
    def relative_run_path(self) -> str:
        return self.root.relative_to(self.runs_dir).as_posix()

    def update(self, **values: Any) -> None:
        state = read_model(self.run_path, RunLog)
        state = state.model_copy(update=values)
        write_json(self.run_path, state)

    def hypothesis_dir(self, hypothesis_id: str) -> Path:
        return self.root / "execution" / "hypotheses" / hypothesis_id

    def materialize_build(self, build: ResearchBuildRepository) -> None:
        write_json(self.root / "inputs" / "research_build.json", {
            "research_build_id": build.build_id,
            "research_build_path": str(build.root),
        })

    def materialize_hypothesis(
        self,
        limitation: CanonicalLimitation,
        hypothesis: HypothesisDefinition,
        assets: list[DatasetAsset],
        is_top_k: bool,
    ) -> dict[str, Path]:
        root = self.root / "inputs" / "hypotheses" / hypothesis.hypothesis_id
        limitation_path = root / "limitation.json"
        hypothesis_path = root / "hypothesis.json"
        manifest_path = root / "dataset_assets.json"
        write_json(limitation_path, limitation)
        write_json(hypothesis_path, hypothesis)
        manifest = []
        for asset in assets:
            description_path = (
                root / "datasets" / asset.dataset_asset_id / "description.md"
            )
            description_path.parent.mkdir(parents=True, exist_ok=True)
            description_path.write_text(asset.description + "\n", encoding="utf-8")
            manifest.append({
                "dataset_asset_id": asset.dataset_asset_id,
                "csv_path": asset.csv_path,
                "description_path": str(description_path.resolve()),
            })
        write_json(manifest_path, {
            "is_top_k": is_top_k,
            "dataset_assets": manifest,
        })
        self.update_hypothesis_manifest(
            hypothesis.hypothesis_id,
            limitation_id=hypothesis.limitation_id,
            is_top_k=is_top_k,
            status="PENDING",
            stage="MATERIALIZED",
            inputs={
                "limitation_path": str(limitation_path.resolve()),
                "hypothesis_path": str(hypothesis_path.resolve()),
                "dataset_manifest_path": str(manifest_path.resolve()),
            },
            outcome=None,
            result=None,
            error=None,
        )
        return {
            "limitation_path": limitation_path.resolve(),
            "hypothesis_path": hypothesis_path.resolve(),
            "dataset_manifest_path": manifest_path.resolve(),
        }

    def update_hypothesis_manifest(
        self,
        hypothesis_id: str,
        **values: Any,
    ) -> None:
        path = self.hypothesis_dir(hypothesis_id) / "manifest.json"
        manifest = read_json(path) if path.is_file() else {
            "hypothesis_id": hypothesis_id,
        }
        manifest.update(values)
        write_json(path, manifest)

    def set_hypothesis_status(self, hypothesis_id: str, status: str) -> None:
        self.update_hypothesis_manifest(hypothesis_id, status=status)


class DatasetResume:
    def __init__(self, root: Path, create: bool = True) -> None:
        self.root = root.resolve()
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        elif not self.root.is_dir():
            raise FileNotFoundError(f"Dataset Resume does not exist: {self.root}")

    def load(self) -> list[DatasetAsset]:
        assets: list[DatasetAsset] = []
        for path in sorted(self.root.glob("*/description.json")):
            payload = read_json(path)
            csv_path = payload.get("csv_path")
            if csv_path:
                payload["csv_path"] = str((path.parent / csv_path).resolve())
            assets.append(DatasetAsset.model_validate(payload))
        return assets

    def register(self, asset: DatasetAsset) -> None:
        source = Path(asset.csv_path) if asset.csv_path else None
        self.register_many([(asset, source)])

    def register_many(
        self,
        entries: list[tuple[DatasetAsset, Path | None]],
    ) -> list[DatasetAsset]:
        existing = {item.dataset_asset_id for item in self.load()}
        new_ids = [item.dataset_asset_id for item, _ in entries]
        if len(new_ids) != len(set(new_ids)):
            raise ValueError("Duplicate dataset asset in Resume batch")
        for asset, source in entries:
            if asset.dataset_asset_id in existing:
                raise ValueError(f"Duplicate dataset asset: {asset.dataset_asset_id}")
            if asset.status == "AVAILABLE" and (
                source is None or not source.is_file()
            ):
                raise ValueError(
                    f"Dataset CSV does not exist: {source}",
                )

        created: list[Path] = []
        try:
            for asset, source in entries:
                target = self.root / asset.dataset_asset_id
                target.mkdir()
                created.append(target)
                payload = asset.model_dump(mode="json")
                if asset.status == "AVAILABLE":
                    shutil.copy2(source, target / "dataset.csv")
                    payload["csv_path"] = "dataset.csv"
                write_json(target / "description.json", payload)
        except Exception:
            for path in reversed(created):
                shutil.rmtree(path, ignore_errors=True)
            raise
        by_id = {item.dataset_asset_id: item for item in self.load()}
        return [by_id[value] for value in new_ids]
