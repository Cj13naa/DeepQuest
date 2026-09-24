from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


_IMAGE_DIRECTORY_PATTERN = re.compile(
    r"^OAS\d{5}_(MR|AV45|PIB|FDG)_d\d{4}$",
    re.IGNORECASE,
)


def classify_image_session(path: str) -> str | None:
    """Return MRI or PET from a supported image session directory name."""
    normalized = path.replace("\\", "/")
    for part in normalized.split("/"):
        match = _IMAGE_DIRECTORY_PATTERN.fullmatch(part)
        if match:
            return "MRI" if match.group(1).upper() == "MR" else "PET"
    return None


@dataclass(frozen=True)
class ImagePathGroup:
    row_number: int
    mri_paths: tuple[str, ...]
    pet_paths: tuple[str, ...]
    mri_source_paths: tuple[str, ...]
    pet_source_paths: tuple[str, ...]

    @property
    def preprocess_type(self) -> str:
        if self.mri_paths and self.pet_paths:
            return "MRI_PET"
        if self.mri_paths:
            return "MRI"
        return "PET"


@dataclass(frozen=True)
class PreprocessedImageGroup:
    row_number: int
    raw_mri_paths: tuple[str, ...]
    raw_pet_paths: tuple[str, ...]
    processed_mri_paths: tuple[str, ...]
    processed_pet_paths: tuple[str, ...]
    mri_source_paths: tuple[str, ...] = ()
    pet_source_paths: tuple[str, ...] = ()

    @property
    def preprocess_type(self) -> str:
        if self.raw_mri_paths and self.raw_pet_paths:
            return "MRI_PET"
        if self.raw_mri_paths:
            return "MRI"
        return "PET"


def extract_image_paths(
    csv_path: Path,
    image_root: Path | str,
) -> list[ImagePathGroup]:
    """Locate NIfTI path columns under image_root and classify each CSV row."""
    normalized_root = str(image_root).replace("\\", "/").rstrip("/").lower()
    root_prefix = f"{normalized_root}/"
    resolved_paths: dict[str, tuple[str, ...]] = {}
    groups: list[ImagePathGroup] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        path_columns = [
            column
            for column in (reader.fieldnames or [])
            if any(
                any(
                    candidate.strip().replace("\\", "/").lower().startswith(
                        root_prefix,
                    )
                    for candidate in (row.get(column) or "").split(";")
                )
                for row in rows
            )
        ]
        for row_number, row in enumerate(rows, start=2):
            mri_items: list[tuple[str, str]] = []
            pet_items: list[tuple[str, str]] = []
            for column in path_columns:
                value = row.get(column)
                for candidate in (value or "").split(";"):
                    path = candidate.strip()
                    normalized = path.replace("\\", "/").lower()
                    if not normalized.startswith(root_prefix):
                        continue
                    relative_path = normalized.removeprefix(root_prefix)
                    modality = classify_image_session(relative_path)
                    if not modality:
                        continue
                    actual_paths = resolved_paths.get(path)
                    if actual_paths is None:
                        candidate_path = Path(path)
                        if (
                            candidate_path.is_file()
                            and candidate_path.name.lower().endswith(".nii.gz")
                        ):
                            actual_paths = (str(candidate_path),)
                        elif candidate_path.is_dir():
                            actual_paths = tuple(
                                str(item)
                                for item in sorted(candidate_path.rglob("*.nii.gz"))
                                if item.is_file()
                            )
                        else:
                            actual_paths = ()
                        resolved_paths[path] = actual_paths
                    if modality == "MRI":
                        mri_items.extend((path, item) for item in actual_paths)
                    else:
                        pet_items.extend((path, item) for item in actual_paths)
            mri_items = list(dict.fromkeys(mri_items))
            pet_items = list(dict.fromkeys(pet_items))
            if mri_items or pet_items:
                groups.append(ImagePathGroup(
                    row_number=row_number,
                    mri_paths=tuple(item[1] for item in mri_items),
                    pet_paths=tuple(item[1] for item in pet_items),
                    mri_source_paths=tuple(item[0] for item in mri_items),
                    pet_source_paths=tuple(item[0] for item in pet_items),
                ))
    return groups
