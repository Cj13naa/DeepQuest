from __future__ import annotations

import csv
import logging
import multiprocessing as mp
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from tqdm import tqdm

from .codex import CodexProcess
from .config import AppConfig
from .models import (
    AvailableHypothesisDataAssignmentDraft,
    AvailableHypothesisDataGate,
    DataSummary,
    DatasetAsset,
    DatasetAssetReference,
    HypothesisDataAssignmentDraft,
    LimitationDataGate,
    LimitationDataGateDraft,
    LimitationHypothesisPackage,
    NewAvailableDatasetAssetDraft,
    NewUnavailableDatasetAssetDraft,
    ResumeDatasetAssetDraft,
    UnavailableHypothesisDataAssignmentDraft,
    UnavailableHypothesisDataGate,
)
from .preprocessing import (
    ImagePathGroup,
    PreprocessedImageGroup,
    extract_image_paths,
)
from .storage import DatasetResume, new_id, write_json

logger = logging.getLogger(__name__)
_GATE_REPAIR_LIMIT = 2
_IMAGE_DAY_PATTERN = re.compile(
    r"_(?:MR|AV45|PIB|FDG)_d(\d{4})(?:/|$)",
    re.IGNORECASE,
)


def _preprocess_image_job(
    modality: str,
    path: str,
    preferred_mri: str | None,
    mri_root: str,
    pet_root: str,
    work_root: str,
) -> tuple[str, str, float]:
    """Run one image job in an isolated process."""
    started_at = perf_counter()
    source = Path(path)
    if modality == "MRI":
        from .tools.single_mri import preprocess_single_mri

        target = Path(mri_root) / source.name
        work_dir = (
            Path(work_root) / "mri" / source.name.removesuffix(".nii.gz")
        )
        result = preprocess_single_mri(source, work_dir)
    else:
        from .tools.single_mri_pet import preprocess_mri_pet_pair
        from .tools.single_pet import preprocess_single_pet

        target = Path(pet_root) / source.name
        work_dir = (
            Path(work_root) / "pet" / source.name.removesuffix(".nii.gz")
        )
        if preferred_mri:
            mri_source = Path(preferred_mri)
            mri_work_dir = (
                Path(work_root) / "mri"
                / mri_source.name.removesuffix(".nii.gz")
            )
            _, result = preprocess_mri_pet_pair(
                mri_source,
                source,
                mri_work_dir,
                work_dir,
            )
        else:
            result = preprocess_single_pet(source, work_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(result, target)
    return path, str(target), perf_counter() - started_at


class DataCurator:
    """Deterministic boundary around one Codex Data Curator per limitation."""

    def __init__(
        self,
        config: AppConfig,
        codex: CodexProcess | None = None,
    ) -> None:
        self.config = config
        self.codex = codex
        self.resume = DatasetResume(config.paths.data_resume_dir)
        self._preferred_mri_by_pet: dict[str, str] = {}
        self._image_groups_by_csv: dict[Path, list[ImagePathGroup]] = {}
        self._preprocessed_by_csv: dict[Path, list[PreprocessedImageGroup]] = {}
        self._image_geometry_by_path: dict[str, bool] = {}

    def plan_image_preprocessing(self, assets: list[DatasetAsset]) -> None:
        """Choose one deterministic MRI partner for every reusable PET image."""
        candidates: dict[str, set[str]] = {}
        image_paths: dict[tuple[str, str], str] = {}
        unique_assets = {
            item.dataset_asset_id: item
            for item in assets
        }.values()
        for asset in unique_assets:
            if asset.status != "AVAILABLE" or not asset.csv_path:
                continue
            csv_path = Path(asset.csv_path).resolve()
            groups = self._image_groups_by_csv.get(csv_path)
            if groups is None:
                groups = extract_image_paths(
                    csv_path,
                    self.config.paths.image_root,
                )
                self._image_groups_by_csv[csv_path] = groups
            for group in groups:
                for modality, paths in (
                    ("mri", group.mri_paths),
                    ("pet", group.pet_paths),
                ):
                    for path in paths:
                        key = (modality, Path(path).name)
                        previous = image_paths.setdefault(key, path)
                        if previous != path:
                            raise ValueError(
                                "Different raw images share one output filename: "
                                f"{previous} and {path}",
                            )
                pairs = self._pair_image_paths(
                    group.mri_paths,
                    group.pet_paths,
                )
                for mri_path, pet_path in pairs:
                    candidates.setdefault(pet_path, set()).add(mri_path)
        self._preferred_mri_by_pet = {
            pet_path: min(
                mri_paths,
                key=lambda mri_path: (
                    abs(self._image_day(mri_path) - self._image_day(pet_path)),
                    mri_path,
                ),
            )
            for pet_path, mri_paths in candidates.items()
        }
        logger.info(
            "Image preprocessing plan ready: assets=%s paired_pet=%s "
            "ambiguous_pet=%s",
            len({item.dataset_asset_id for item in assets}),
            len(candidates),
            sum(len(items) > 1 for items in candidates.values()),
        )

    @staticmethod
    def _image_day(path: str) -> int:
        match = _IMAGE_DAY_PATTERN.search(path.replace("\\", "/"))
        if not match:
            raise ValueError(f"Image path does not contain a session day: {path}")
        return int(match.group(1))

    async def summarize_data(self, workspace: Path) -> DataSummary:
        if self.codex is None:
            raise RuntimeError("Data Summary requires a Codex process")
        return await self.codex.create_data_summary(
            self.config.paths.oasis_tables_dir,
            self.config.paths.image_root,
            workspace,
        )

    def _has_valid_image_geometry(self, path: str, modality: str) -> bool:
        cached = self._image_geometry_by_path.get(path)
        if cached is not None:
            return cached
        import SimpleITK as sitk

        try:
            reader = sitk.ImageFileReader()
            reader.SetFileName(path)
            reader.ReadImageInformation()
            size = reader.GetSize()
            spacing = reader.GetSpacing()
            dimension = reader.GetDimension()
            spatial_size = size[:3]
            valid = (
                (dimension == 3 or (modality.upper() == "PET" and dimension == 4))
                and len(spatial_size) == 3
                and all(value > 1 for value in spatial_size)
                and all(value > 0 for value in spacing[:3])
                and (dimension != 4 or size[3] > 0)
            )
        except Exception as exc:
            logger.warning(
                "Image preprocessing skipped: modality=%s path=%s "
                "reason=unreadable error=%s",
                modality,
                path,
                exc,
            )
            valid = False
        else:
            if not valid:
                logger.warning(
                    "Image preprocessing skipped: modality=%s path=%s "
                    "reason=invalid_geometry size=%s spacing=%s",
                    modality,
                    path,
                    size,
                    spacing,
                )
        self._image_geometry_by_path[path] = valid
        return valid

    def preprocess_data(self, csv_path: Path) -> list[PreprocessedImageGroup]:
        """Preprocess image paths in one gated dataset asset with Python tools."""
        csv_path = csv_path.resolve()
        cached = self._preprocessed_by_csv.get(csv_path)
        if cached is not None:
            return cached
        groups = self._image_groups_by_csv.get(csv_path)
        if groups is None:
            groups = extract_image_paths(csv_path, self.config.paths.image_root)
            self._image_groups_by_csv[csv_path] = groups
        if not groups:
            logger.info("No image paths found for preprocessing: csv=%s", csv_path)
            self._preprocessed_by_csv[csv_path] = []
            return []

        from .tools.single_mri import prepare_hdbet_batch

        output_root = self.config.paths.preprocessed_image_root.resolve()
        mri_root = output_root / "mri"
        pet_root = output_root / "pet"
        work_root = output_root / ".work"
        mri_root.mkdir(parents=True, exist_ok=True)
        pet_root.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Image preprocessing started: csv=%s groups=%s mri_output=%s "
            "pet_output=%s workers=%s",
            csv_path,
            len(groups),
            mri_root,
            pet_root,
            self.config.workflow.preprocessing_concurrency,
        )
        mri_paths = set(
            path
            for group in groups
            for path in group.mri_paths
        )
        pet_paths = set(
            path
            for group in groups
            for path in group.pet_paths
        )
        mri_paths.update(
            self._preferred_mri_by_pet[path]
            for path in pet_paths
            if path in self._preferred_mri_by_pet
        )
        valid_mri_paths = {
            path
            for path in tqdm(
                sorted(mri_paths),
                desc="MRI geometry",
                unit="image",
                dynamic_ncols=True,
            )
            if self._has_valid_image_geometry(path, "MRI")
        }
        valid_pet_paths = {
            path
            for path in tqdm(
                sorted(pet_paths),
                desc="PET geometry",
                unit="image",
                dynamic_ncols=True,
            )
            if self._has_valid_image_geometry(path, "PET")
        }
        logger.info(
            "Image geometry check finished: mri_valid=%s mri_skipped=%s "
            "pet_valid=%s pet_skipped=%s",
            len(valid_mri_paths),
            len(mri_paths - valid_mri_paths),
            len(valid_pet_paths),
            len(pet_paths - valid_pet_paths),
        )
        processed_mri = {
            path: str(mri_root / Path(path).name)
            for path in valid_mri_paths
            if (mri_root / Path(path).name).is_file()
        }
        processed_pet = {
            path: str(pet_root / Path(path).name)
            for path in valid_pet_paths
            if (pet_root / Path(path).name).is_file()
        }
        pending_mri = sorted(valid_mri_paths - processed_mri.keys())
        pending_pet = sorted(valid_pet_paths - processed_pet.keys())
        logger.info(
            "Image preprocessing queue: csv=%s mri_pending=%s "
            "mri_cached=%s pet_pending=%s pet_cached=%s",
            csv_path,
            len(pending_mri),
            len(processed_mri),
            len(pending_pet),
            len(processed_pet),
        )
        if pending_mri:
            prepare_hdbet_batch(
                [Path(path) for path in pending_mri],
                work_root / "mri",
            )

        def run_jobs(
            paths: list[str],
            modality: str,
        ) -> dict[str, str]:
            if not paths:
                return {}
            completed: dict[str, str] = {}
            jobs = [
                (
                    modality,
                    path,
                    (
                        self._preferred_mri_by_pet.get(path)
                        if modality == "PET"
                        and self._preferred_mri_by_pet.get(path)
                        in valid_mri_paths
                        else None
                    ),
                    str(mri_root),
                    str(pet_root),
                    str(work_root),
                )
                for path in paths
            ]
            with ProcessPoolExecutor(
                max_workers=self.config.workflow.preprocessing_concurrency,
                mp_context=mp.get_context("spawn"),
            ) as executor:
                futures = [
                    executor.submit(_preprocess_image_job, *job)
                    for job in jobs
                ]
                with tqdm(
                    total=len(paths),
                    desc=f"{modality} pending",
                    unit="image",
                    dynamic_ncols=True,
                ) as progress:
                    for future in as_completed(futures):
                        path, target, elapsed = future.result()
                        completed[path] = target
                        logger.info(
                            "%s preprocessing finished: elapsed_seconds=%.2f "
                            "source=%s output=%s",
                            modality,
                            elapsed,
                            path,
                            target,
                            extra={"terminal": False},
                        )
                        progress.set_postfix(
                            last=f"{elapsed:.1f}s",
                            refresh=False,
                        )
                        progress.update()
            return completed

        processed_mri.update(run_jobs(pending_mri, "MRI"))
        processed_pet.update(run_jobs(pending_pet, "PET"))

        results: list[PreprocessedImageGroup] = []
        for group in groups:
            results.append(PreprocessedImageGroup(
                row_number=group.row_number,
                raw_mri_paths=group.mri_paths,
                raw_pet_paths=group.pet_paths,
                processed_mri_paths=tuple(
                    processed_mri.get(path, "")
                    for path in group.mri_paths
                ),
                processed_pet_paths=tuple(
                    processed_pet.get(path, "")
                    for path in group.pet_paths
                ),
                mri_source_paths=group.mri_source_paths,
                pet_source_paths=group.pet_source_paths,
            ))
        self._preprocessed_by_csv[csv_path] = results
        return results

    def prepare_research_assets(
        self,
        assets: list[DatasetAsset],
        workspace: Path,
    ) -> list[DatasetAsset]:
        """Create the final CSV asset bundle passed to one Research Agent."""
        workspace = workspace.resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        prepared: list[DatasetAsset] = []
        manifest: list[dict[str, object]] = []
        for asset in assets:
            if asset.status != "AVAILABLE" or not asset.csv_path:
                raise ValueError(
                    "Research asset preparation requires available CSV assets",
                )
            source = Path(asset.csv_path).resolve()
            if not source.is_file():
                raise FileNotFoundError(f"Dataset CSV does not exist: {source}")
            target_dir = workspace / asset.dataset_asset_id
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / "dataset.csv"
            image_results = self.preprocess_data(source)
            replacements = self._image_path_replacements(image_results)
            if replacements:
                self._write_research_csv(source, target, replacements)
            else:
                shutil.copy2(source, target)
            research_asset = DatasetAsset(
                dataset_asset_id=f"research_{asset.dataset_asset_id}",
                description=asset.description,
                csv_path=str(target),
            )
            prepared.append(research_asset)
            manifest.append({
                "source_dataset_asset_id": asset.dataset_asset_id,
                "research_dataset_asset": research_asset.model_dump(mode="json"),
                "image_preprocessing": [
                    {
                        "row_number": item.row_number,
                        "preprocess_type": item.preprocess_type,
                        "raw_mri_paths": list(item.raw_mri_paths),
                        "raw_pet_paths": list(item.raw_pet_paths),
                        "processed_mri_paths": list(item.processed_mri_paths),
                        "processed_pet_paths": list(item.processed_pet_paths),
                        "mri_source_paths": list(item.mri_source_paths),
                        "pet_source_paths": list(item.pet_source_paths),
                    }
                    for item in image_results
                ],
            })
            logger.info(
                "Research asset prepared: source_id=%s research_id=%s "
                "images=%s csv=%s",
                asset.dataset_asset_id,
                research_asset.dataset_asset_id,
                len(replacements),
                target,
            )
        write_json(workspace / "manifest.json", {"assets": manifest})
        return prepared

    @staticmethod
    def _image_path_replacements(
        results: list[PreprocessedImageGroup],
    ) -> dict[str, str]:
        source_outputs: dict[str, list[str]] = {}
        for result in results:
            source_pairs = [
                *zip(
                    result.mri_source_paths,
                    result.processed_mri_paths,
                    strict=True,
                ),
                *zip(
                    result.pet_source_paths,
                    result.processed_pet_paths,
                    strict=True,
                ),
            ]
            for source_path, processed_path in source_pairs:
                source_outputs.setdefault(source_path, []).append(processed_path)
        return {
            source_path: ";".join(dict.fromkeys(
                path for path in processed_paths if path
            ))
            for source_path, processed_paths in source_outputs.items()
        }

    @staticmethod
    def _write_research_csv(
        source: Path,
        target: Path,
        replacements: dict[str, str],
    ) -> None:
        with source.open("r", encoding="utf-8-sig", newline="") as input_stream:
            reader = csv.DictReader(input_stream)
            columns = reader.fieldnames
            if not columns:
                raise ValueError(f"Dataset CSV has no header: {source}")
            rows = list(reader)
        for row in rows:
            for column, value in row.items():
                if not value:
                    continue
                paths = value.split(";")
                updated = [
                    replacements.get(path.strip(), path)
                    for path in paths
                ]
                if updated != paths:
                    row[column] = ";".join(updated)
        with target.open("w", encoding="utf-8", newline="") as output_stream:
            writer = csv.DictWriter(output_stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _pair_image_paths(
        mri_paths: tuple[str, ...],
        pet_paths: tuple[str, ...],
    ) -> list[tuple[str, str]]:
        if not mri_paths or not pet_paths:
            return []
        if len(mri_paths) != len(pet_paths):
            raise ValueError(
                "Paired CSV row requires the same number of MRI and PET "
                f"images: mri={len(mri_paths)} pet={len(pet_paths)}",
            )
        return list(zip(mri_paths, pet_paths, strict=True))

    async def gate_limitation(
        self,
        package: LimitationHypothesisPackage,
        data_summary_path: Path,
        workspace: Path,
    ) -> LimitationDataGate:
        if self.codex is None:
            raise RuntimeError("Data Gate requires a Codex process")
        workspace.mkdir(parents=True, exist_ok=True)
        draft = await self.codex.curate_limitation(
            package,
            data_summary_path,
            self.config.paths.oasis_tables_dir,
            self.config.paths.image_root,
            self.resume.root,
            workspace,
        )
        for repair_index in range(_GATE_REPAIR_LIMIT + 1):
            try:
                return self._finalize_gate(package, draft, workspace)
            except ValueError as exc:
                if repair_index >= _GATE_REPAIR_LIMIT:
                    raise
                logger.warning(
                    "Data gate host validation failed; requesting same-thread "
                    "repair: limitation_id=%s retry=%s limit=%s error=%s",
                    package.limitation.limitation_id,
                    repair_index + 1,
                    _GATE_REPAIR_LIMIT,
                    exc,
                )
                draft = await self.codex.repair_limitation_gate(
                    str(exc),
                    workspace,
                )
        raise RuntimeError("Data gate repair loop ended unexpectedly")

    def _finalize_gate(
        self,
        package: LimitationHypothesisPackage,
        draft: LimitationDataGateDraft,
        workspace: Path,
    ) -> LimitationDataGate:
        expected = {item.hypothesis_id for item in package.hypotheses}
        assignments: dict[str, HypothesisDataAssignmentDraft] = {}
        for assignment in draft.assignments:
            hypothesis_id = assignment.hypothesis_id
            if hypothesis_id not in expected:
                raise ValueError(
                    "Dataset assignment references unknown hypothesis",
                )
            if hypothesis_id in assignments:
                raise ValueError(
                    "Data gate contains multiple assignments for hypothesis: "
                    f"{hypothesis_id}",
                )
            assignments[hypothesis_id] = assignment
        if set(assignments) != expected:
            raise ValueError(
                "Data gate requires exactly one assignment per hypothesis",
            )

        existing = {
            item.dataset_asset_id: item
            for item in self.resume.load()
        }
        pending: list[tuple[DatasetAsset, Path | None]] = []
        new_available_assets: dict[Path, DatasetAsset] = {}
        new_unavailable_assets: dict[str, DatasetAsset] = {}
        results: list[
            AvailableHypothesisDataGate | UnavailableHypothesisDataGate
        ] = []
        output_root = (workspace / "output").resolve()

        for hypothesis in package.hypotheses:
            assignment = assignments[hypothesis.hypothesis_id]
            if isinstance(
                assignment,
                AvailableHypothesisDataAssignmentDraft,
            ):
                references: list[DatasetAssetReference] = []
                for asset_input in assignment.assets:
                    if isinstance(asset_input, ResumeDatasetAssetDraft):
                        asset = existing.get(asset_input.dataset_asset_id)
                        if asset is None:
                            raise ValueError(
                                "Unknown reused dataset asset: "
                                f"{asset_input.dataset_asset_id}",
                            )
                        if asset.status != "AVAILABLE":
                            raise ValueError(
                                "Available hypothesis cannot reuse an "
                                "unavailable dataset asset",
                            )
                        references.append(DatasetAssetReference(
                            dataset_asset_id=asset.dataset_asset_id,
                            reused=True,
                        ))
                        continue

                    if not isinstance(
                        asset_input,
                        NewAvailableDatasetAssetDraft,
                    ):
                        raise ValueError("Unknown available dataset asset")
                    source = Path(asset_input.csv_new_path)
                    if not source.is_absolute():
                        source = workspace / source
                    source = source.resolve()
                    if not source.is_relative_to(output_root):
                        raise ValueError(
                            "Codex dataset CSV must be inside workspace/output",
                        )
                    self._check_csv(source)
                    asset = new_available_assets.get(source)
                    if asset is None:
                        asset = DatasetAsset(
                            dataset_asset_id=new_id("dataset_"),
                            description=asset_input.description,
                            csv_path=str(source),
                        )
                        new_available_assets[source] = asset
                        pending.append((asset, source))
                    elif asset.description != asset_input.description:
                        raise ValueError(
                            "Shared new dataset CSV has conflicting descriptions",
                        )
                    references.append(DatasetAssetReference(
                        dataset_asset_id=asset.dataset_asset_id,
                        reused=False,
                    ))
                if len({item.dataset_asset_id for item in references}) != len(
                    references,
                ):
                    raise ValueError(
                        "Available hypothesis references a dataset asset twice",
                    )
                results.append(AvailableHypothesisDataGate(
                    hypothesis_id=hypothesis.hypothesis_id,
                    availability="AVAILABLE",
                    assets=references,
                ))
                continue

            if not isinstance(
                assignment,
                UnavailableHypothesisDataAssignmentDraft,
            ):
                raise ValueError("Unknown hypothesis data assignment")
            failure = assignment.failure
            if isinstance(failure, ResumeDatasetAssetDraft):
                asset = existing.get(failure.dataset_asset_id)
                if asset is None:
                    raise ValueError(
                        "Unknown reused unavailable dataset asset: "
                        f"{failure.dataset_asset_id}",
                    )
                if asset.status != "UNAVAILABLE":
                    raise ValueError(
                        "Unavailable hypothesis cannot reuse an available "
                        "dataset asset",
                    )
                asset_id = asset.dataset_asset_id
                reused = True
            elif isinstance(failure, NewUnavailableDatasetAssetDraft):
                description = failure.description
                asset = new_unavailable_assets.get(description)
                if asset is None:
                    asset = DatasetAsset(
                        dataset_asset_id=new_id("dataset_unavailable_"),
                        description=description,
                        status="UNAVAILABLE",
                    )
                    new_unavailable_assets[description] = asset
                    pending.append((asset, None))
                asset_id = asset.dataset_asset_id
                reused = False
            else:
                raise ValueError("Unknown unavailable dataset asset")
            results.append(UnavailableHypothesisDataGate(
                hypothesis_id=hypothesis.hypothesis_id,
                availability="UNAVAILABLE",
                unavailable_asset_id=asset_id,
                reused=reused,
            ))

        self.resume.register_many(pending)
        supported = sum(
            item.availability == "AVAILABLE" for item in results
        )
        logger.info(
            "Data gate finalized: limitation_id=%s supported=%s "
            "unsupported=%s new_assets=%s",
            package.limitation.limitation_id,
            supported,
            len(results) - supported,
            len(pending),
        )
        return LimitationDataGate(
            limitation_id=package.limitation.limitation_id,
            hypothesis_results=results,
        )

    def _check_csv(self, path: Path) -> None:
        if not path.is_file():
            raise ValueError(f"Dataset CSV does not exist: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = set(reader.fieldnames or [])
            identifier_terms = (
                "subject",
                "session",
                "filename",
                "case",
            )
            normalized_columns = [
                (column.lower(), column.lower().replace("_", ""))
                for column in columns
            ]
            has_identifier = any(
                any(term in compact for term in identifier_terms)
                or compact == "id"
                or compact.endswith("id")
                or "id" in original.split("_")
                for original, compact in normalized_columns
            )
            if not has_identifier:
                raise ValueError(
                    "Dataset CSV requires a common entity identifier",
                )
            if next(reader, None) is None:
                raise ValueError("Dataset CSV contains no data rows")
