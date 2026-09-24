from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..agents import run_structured_task
from ..models import DatasetAsset, DatasetCandidate, DatasetSearchResult
from ..run_context import DataToolContext


def _inspect_dataset_asset(asset: DatasetAsset) -> DatasetCandidate:
    if asset.status == "UNAVAILABLE":
        return DatasetCandidate(
            dataset_asset_id=asset.dataset_asset_id,
            description=asset.description,
            status="UNAVAILABLE",
        )
    path = Path(asset.csv_path or "")
    if not path.is_file():
        return DatasetCandidate(
            dataset_asset_id=asset.dataset_asset_id,
            description=asset.description,
            csv_path=asset.csv_path,
        )
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        columns = reader.fieldnames or []
    subject_column = next((name for name in columns if "subject" in name.lower()), None)
    return DatasetCandidate(
        dataset_asset_id=asset.dataset_asset_id,
        description=asset.description,
        csv_path=asset.csv_path,
        columns=columns,
        row_count=len(rows),
        subject_count=(
            len({row.get(subject_column, "") for row in rows})
            if subject_column
            else None
        ),
        has_raw_image_path="raw_image_path" in columns,
        has_preprocess_image_path=(
            "preprocess_image_path" in columns
            and any(row.get("preprocess_image_path") for row in rows)
        ),
    )


def build_data_tool_functions(context: DataToolContext) -> list[Any]:
    async def search_dataset_assets(data_requirement: str) -> str:
        """Search all asset descriptions and return candidates with CSV metadata."""
        payload = {
            "data_requirement": data_requirement,
            "dataset_assets": [
                {
                    "dataset_asset_id": item.dataset_asset_id,
                    "description": item.description,
                    "status": item.status,
                }
                for item in context.assets
            ],
        }
        if not context.assets:
            output = {"candidates": []}
        else:
            selected = await run_structured_task(
                "dataset_asset_selector",
                context.prompts.read("dataset_asset_selector_system"),
                context.prompts.render(
                    "dataset_asset_selector_task",
                    payload=json.dumps(payload, ensure_ascii=False, indent=2),
                ),
                DatasetSearchResult,
                context.config.models.data_curator,
                context.config,
            )
            by_id = {item.dataset_asset_id: item for item in context.assets}
            candidates = [
                _inspect_dataset_asset(by_id[asset_id])
                for asset_id in selected.candidate_dataset_asset_ids
                if asset_id in by_id
            ]
            output = {
                "candidates": [
                    item.model_dump(mode="json")
                    for item in candidates
                ],
            }
        context.recorder.record("search_dataset_assets", payload, output)
        return json.dumps(output, ensure_ascii=False, indent=2)

    async def build_dataset_asset(data_requirement: str) -> str:
        """Build one subject-visit CSV for the frozen hypothesis with Codex."""
        input_value = {
            "hypothesis": context.hypothesis.model_dump(mode="json"),
            "data_requirement": data_requirement,
        }
        try:
            path = await context.codex.create_dataset(
                context.hypothesis,
                context.config.paths.oasis_tables_dir,
                context.config.paths.image_root,
                context.workspace / "dataset_workspace",
            )
            output = {"status": "AVAILABLE", "csv_path": str(path)}
            context.recorder.record("build_dataset_asset", input_value, output)
        except Exception as exc:
            output = {"status": "FAILED", "error": str(exc)}
            context.recorder.record(
                "build_dataset_asset",
                input_value,
                output,
                "FAILED",
                str(exc),
            )
        return json.dumps(output, ensure_ascii=False, indent=2)

    def preprocess_single_mri(csv_path: str) -> str:
        """Run the registered single-MRI preprocessing workflow for a dataset CSV."""
        output_path = context.preprocessing.run("preprocess_single_mri", Path(csv_path))
        output = {"csv_path": str(output_path)}
        context.recorder.record("preprocess_single_mri", {"csv_path": csv_path}, output)
        return json.dumps(output, ensure_ascii=False)

    def preprocess_mri_pet_pair(csv_path: str) -> str:
        """Run the registered paired MRI-PET preprocessing workflow for a dataset CSV."""
        output_path = context.preprocessing.run("preprocess_mri_pet_pair", Path(csv_path))
        output = {"csv_path": str(output_path)}
        context.recorder.record("preprocess_mri_pet_pair", {"csv_path": csv_path}, output)
        return json.dumps(output, ensure_ascii=False)

    functions = [search_dataset_assets, build_dataset_asset]
    if context.preprocessing.has("preprocess_single_mri"):
        functions.append(preprocess_single_mri)
    if context.preprocessing.has("preprocess_mri_pet_pair"):
        functions.append(preprocess_mri_pet_pair)
    return functions
