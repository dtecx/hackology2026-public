from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def discover_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_image_id_mapping(input_dir: Path, repo_root: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for json_path in _candidate_metadata_files(input_dir=input_dir, repo_root=repo_root):
        _merge_mapping(mapping, _read_coco_image_mapping(json_path), source=json_path)
    return mapping


def resolve_image_id(image_path: Path, input_dir: Path, mapping: dict[str, int]) -> int:
    if image_path.stem.isdigit():
        return int(image_path.stem)

    keys = []
    try:
        keys.append(_normalize_file_name(image_path.relative_to(input_dir).as_posix()))
    except ValueError:
        pass
    keys.extend(
        [
            _normalize_file_name(image_path.as_posix()),
            image_path.name,
        ]
    )

    for key in keys:
        if key in mapping:
            return mapping[key]

    raise KeyError(
        f"Cannot resolve image_id for {image_path.name}. Tried keys: {keys}. Provide numeric filenames "
        "or COCO metadata with images[].file_name/images[].id in the input directory, its parent, "
        "or image_metadata.json."
    )


def _candidate_metadata_files(input_dir: Path, repo_root: Path) -> list[Path]:
    env_metadata = [Path(os.environ["SHELFSIGHT_IMAGE_METADATA"])] if os.environ.get("SHELFSIGHT_IMAGE_METADATA") else []
    candidates = [
        *env_metadata,
        *sorted(input_dir.glob("*.json")),
        *sorted(input_dir.parent.glob("*.json")),
        repo_root / "image_metadata.json",
        repo_root / "examples" / "sample_images.json",
        repo_root / "data" / "image_metadata.json",
    ]

    seen: set[Path] = set()
    unique: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not candidate.exists():
            continue
        seen.add(resolved)
        unique.append(candidate)
    return unique


def _read_coco_image_mapping(json_path: Path) -> dict[str, int]:
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}

    images = _extract_images(raw)
    mapping: dict[str, int] = {}
    basename_to_ids: dict[str, set[int]] = {}
    for image in images:
        file_name = image.get("file_name")
        image_id = image.get("id")
        if not isinstance(file_name, str) or not isinstance(image_id, int):
            continue
        normalized_file_name = _normalize_file_name(file_name)
        _add_mapping_key(mapping, normalized_file_name, image_id, source=json_path)
        basename_to_ids.setdefault(Path(normalized_file_name).name, set()).add(image_id)

    for image in images:
        file_name = image.get("file_name")
        image_id = image.get("id")
        if not isinstance(file_name, str) or not isinstance(image_id, int):
            continue
        basename = Path(_normalize_file_name(file_name)).name
        if len(basename_to_ids.get(basename, set())) == 1:
            _add_mapping_key(mapping, basename, image_id, source=json_path)
    return mapping


def _extract_images(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict) and isinstance(raw.get("images"), list):
        return [image for image in raw["images"] if isinstance(image, dict)]
    if isinstance(raw, list):
        return [image for image in raw if isinstance(image, dict) and "file_name" in image]
    return []


def _merge_mapping(target: dict[str, int], source_mapping: dict[str, int], source: Path) -> None:
    for key, image_id in source_mapping.items():
        _add_mapping_key(target, key, image_id, source=source)


def _add_mapping_key(mapping: dict[str, int], key: str, image_id: int, source: Path) -> None:
    existing = mapping.get(key)
    if existing is not None and existing != image_id:
        raise ValueError(
            f"Conflicting image_id mapping for {key!r} in {source}: existing {existing}, new {image_id}"
        )
    mapping[key] = image_id


def _normalize_file_name(file_name: str) -> str:
    normalized = file_name.replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized
