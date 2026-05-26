from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CategoryMapper:
    idx_to_category_id: dict[int, int]
    name_to_category_id: dict[str, int]

    @classmethod
    def from_taxonomy(cls, taxonomy_path: Path) -> "CategoryMapper":
        if not taxonomy_path.exists():
            raise FileNotFoundError(f"Missing taxonomy file: {taxonomy_path}")

        raw = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        categories = raw.get("categories")
        if not isinstance(categories, list) or not categories:
            raise ValueError(f"taxonomy.json must contain a non-empty categories list: {taxonomy_path}")

        idx_to_category_id: dict[int, int] = {}
        name_to_category_id: dict[str, int] = {}
        for idx, category in enumerate(categories):
            category_id = _required_int(category, "id")
            name = _required_str(category, "name")
            idx_to_category_id[idx] = category_id
            name_to_category_id[name] = category_id

        return cls(idx_to_category_id=idx_to_category_id, name_to_category_id=name_to_category_id)

    @property
    def valid_category_ids(self) -> set[int]:
        return set(self.idx_to_category_id.values())

    def category_id_for_model_class(self, class_index: int, class_name: str | None = None) -> int | None:
        if class_name and class_name in self.name_to_category_id:
            return self.name_to_category_id[class_name]
        return self.idx_to_category_id.get(class_index)


def _required_int(data: dict[str, Any], key: str) -> int:
    value = data.get(key)
    if not isinstance(value, int):
        raise ValueError(f"Expected integer field {key!r} in taxonomy category: {data}")
    return value


def _required_str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected non-empty string field {key!r} in taxonomy category: {data}")
    return value
