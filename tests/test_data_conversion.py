from __future__ import annotations

import json

from PIL import Image

from shelfsight.data.coco_to_yolo import convert_coco_to_yolo
from shelfsight.data.prepare_datasets import prepare_training_datasets
from shelfsight.data.make_splits import split_image_ids


def test_split_keeps_single_image_category_in_train(tmp_path) -> None:
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100, "source_dataset": "REAL"},
                    {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100, "source_dataset": "REAL"},
                    {"id": 3, "file_name": "c.jpg", "width": 100, "height": 100, "source_dataset": "REAL"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 10, "bbox": [0, 0, 10, 10]},
                    {"id": 2, "image_id": 2, "category_id": 20, "bbox": [0, 0, 10, 10]},
                    {"id": 3, "image_id": 3, "category_id": 20, "bbox": [0, 0, 10, 10]},
                ],
                "categories": [{"id": 10, "name": "rare"}, {"id": 20, "name": "common"}],
            }
        ),
        encoding="utf-8",
    )

    train_ids, val_ids, metadata = split_image_ids(annotations, val_fraction=0.34, seed=1)

    assert 1 in train_ids
    assert len(val_ids) == 1
    assert metadata["train_category_count"] == 2


def test_split_source_modes_filter_real_and_synthetic(tmp_path) -> None:
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100, "source_dataset": "REAL"},
                    {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100, "source_dataset": "REAL"},
                    {"id": 3, "file_name": "c.jpg", "width": 100, "height": 100, "source_dataset": "SYNTH_TRAIN"},
                    {"id": 4, "file_name": "d.jpg", "width": 100, "height": 100, "source_dataset": "SYNTH_EXTRA"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 10, "bbox": [0, 0, 10, 10]},
                    {"id": 2, "image_id": 2, "category_id": 10, "bbox": [0, 0, 10, 10]},
                    {"id": 3, "image_id": 3, "category_id": 10, "bbox": [0, 0, 10, 10]},
                    {"id": 4, "image_id": 4, "category_id": 10, "bbox": [0, 0, 10, 10]},
                ],
                "categories": [{"id": 10, "name": "sku"}],
            }
        ),
        encoding="utf-8",
    )

    real_train, real_val, real_metadata = split_image_ids(annotations, val_fraction=0.5, seed=1)
    synth_train, synth_val, synth_metadata = split_image_ids(
        annotations,
        val_fraction=0.5,
        seed=1,
        source_mode="synthetic",
    )

    assert set(real_train + real_val) == {1, 2}
    assert set(synth_train + synth_val) == {3, 4}
    assert real_metadata["source_mode"] == "real"
    assert synth_metadata["source_mode"] == "synthetic"


def test_convert_coco_to_yolo_writes_labels_and_mapping(tmp_path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (100, 50), color="white").save(images_dir / "a.jpg")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 50, "source_dataset": "REAL"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 20, "bbox": [10, 5, 40, 20]}],
                "categories": [{"id": 20, "name": "sku"}],
            }
        ),
        encoding="utf-8",
    )
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_image_ids": [1], "val_image_ids": []}), encoding="utf-8")

    stats = convert_coco_to_yolo(
        annotation_path=annotations,
        images_dir=images_dir,
        output_dir=tmp_path / "yolo",
        split_path=split,
    )

    assert stats["train_images"] == 1
    assert stats["labels"] == 1
    assert (tmp_path / "yolo" / "labels" / "train" / "a.txt").read_text(encoding="utf-8").strip() == (
        "0 0.30000000 0.30000000 0.40000000 0.40000000"
    )
    mapping = json.loads((tmp_path / "yolo" / "mapping" / "category_mapping.json").read_text(encoding="utf-8"))
    assert mapping["yolo_idx_to_category_id"] == {"0": 20}


def test_prepare_training_datasets_writes_curriculum_variants(tmp_path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for file_name in ["real1.jpg", "real2.jpg", "synth1.jpg", "synth2.jpg"]:
        Image.new("RGB", (100, 50), color="white").save(images_dir / file_name)

    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "real1.jpg", "width": 100, "height": 50, "source_dataset": "REAL"},
                    {"id": 2, "file_name": "real2.jpg", "width": 100, "height": 50, "source_dataset": "REAL"},
                    {"id": 3, "file_name": "synth1.jpg", "width": 100, "height": 50, "source_dataset": "SYNTH_TRAIN"},
                    {"id": 4, "file_name": "synth2.jpg", "width": 100, "height": 50, "source_dataset": "SYNTH_EXTRA"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 20, "bbox": [10, 5, 40, 20]},
                    {"id": 2, "image_id": 2, "category_id": 20, "bbox": [10, 5, 40, 20]},
                    {"id": 3, "image_id": 3, "category_id": 30, "bbox": [10, 5, 40, 20]},
                    {"id": 4, "image_id": 4, "category_id": 30, "bbox": [10, 5, 40, 20]},
                ],
                "categories": [{"id": 20, "name": "real_sku"}, {"id": 30, "name": "rare_sku"}],
            }
        ),
        encoding="utf-8",
    )

    summary = prepare_training_datasets(
        annotation_path=annotations,
        images_dir=images_dir,
        output_root=tmp_path / "data",
        splits_dir=tmp_path / "splits",
        val_fraction=0.5,
        seed=1,
        rare_threshold=20,
        max_synth_images_per_rare_class=1,
    )

    assert summary["splits"]["real_80_20"]["train_images"] == 1
    assert summary["splits"]["synth_train_real_val"]["train_images"] == 2
    assert summary["splits"]["real_rare_synth_train_real_val"]["train_images"] == 2
    assert (tmp_path / "data" / "yolo_real" / "data.yaml").exists()
    assert (tmp_path / "data" / "yolo_synth" / "labels" / "train" / "synth1.txt").exists()
