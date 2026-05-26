from __future__ import annotations

import json

from shelfsight.inference.category_mapping import CategoryMapper


def test_category_mapping_uses_taxonomy_order(tmp_path) -> None:
    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 17, "name": "sku_a"},
                    {"id": 23, "name": "sku_b"},
                ]
            }
        ),
        encoding="utf-8",
    )

    mapper = CategoryMapper.from_taxonomy(taxonomy)

    assert mapper.category_id_for_model_class(0) == 17
    assert mapper.category_id_for_model_class(1) == 23
    assert mapper.category_id_for_model_class(99) is None


def test_category_mapping_prefers_matching_model_class_name(tmp_path) -> None:
    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 17, "name": "sku_a"},
                    {"id": 23, "name": "sku_b"},
                ]
            }
        ),
        encoding="utf-8",
    )

    mapper = CategoryMapper.from_taxonomy(taxonomy)

    assert mapper.category_id_for_model_class(0, class_name="sku_b") == 23
