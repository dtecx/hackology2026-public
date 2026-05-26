from __future__ import annotations

import json

import pytest

from shelfsight.inference.image_ids import load_image_id_mapping, resolve_image_id


def test_resolve_image_id_from_numeric_stem(tmp_path) -> None:
    image_path = tmp_path / "000123.jpg"
    image_path.touch()

    assert resolve_image_id(image_path=image_path, input_dir=tmp_path, mapping={}) == 123


def test_resolve_image_id_from_coco_metadata(tmp_path) -> None:
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    image_path = input_dir / "abc.jpg"
    image_path.touch()
    (tmp_path / "image_metadata.json").write_text(
        json.dumps({"images": [{"id": 42, "file_name": "abc.jpg"}]}),
        encoding="utf-8",
    )

    mapping = load_image_id_mapping(input_dir=input_dir, repo_root=tmp_path)

    assert resolve_image_id(image_path=image_path, input_dir=input_dir, mapping=mapping) == 42


def test_resolve_image_id_from_nested_coco_metadata_path(tmp_path) -> None:
    input_dir = tmp_path / "images"
    nested_dir = input_dir / "nested"
    nested_dir.mkdir(parents=True)
    image_path = nested_dir / "abc.jpg"
    image_path.touch()
    (tmp_path / "image_metadata.json").write_text(
        json.dumps({"images": [{"id": 42, "file_name": "nested/abc.jpg"}]}),
        encoding="utf-8",
    )

    mapping = load_image_id_mapping(input_dir=input_dir, repo_root=tmp_path)

    assert resolve_image_id(image_path=image_path, input_dir=input_dir, mapping=mapping) == 42


def test_resolve_image_id_normalizes_windows_metadata_path(tmp_path) -> None:
    input_dir = tmp_path / "images"
    nested_dir = input_dir / "nested"
    nested_dir.mkdir(parents=True)
    image_path = nested_dir / "abc.jpg"
    image_path.touch()
    (tmp_path / "image_metadata.json").write_text(
        json.dumps({"images": [{"id": 42, "file_name": "nested\\abc.jpg"}]}),
        encoding="utf-8",
    )

    mapping = load_image_id_mapping(input_dir=input_dir, repo_root=tmp_path)

    assert resolve_image_id(image_path=image_path, input_dir=input_dir, mapping=mapping) == 42


def test_resolve_image_id_from_env_metadata(tmp_path, monkeypatch) -> None:
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    image_path = input_dir / "abc.jpg"
    image_path.touch()
    metadata_path = tmp_path / "custom_private_images.json"
    metadata_path.write_text(
        json.dumps({"images": [{"id": 77, "file_name": "abc.jpg"}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SHELFSIGHT_IMAGE_METADATA", str(metadata_path))

    mapping = load_image_id_mapping(input_dir=input_dir, repo_root=tmp_path / "repo")

    assert resolve_image_id(image_path=image_path, input_dir=input_dir, mapping=mapping) == 77


def test_ambiguous_basename_does_not_resolve_wrong_image_id(tmp_path) -> None:
    input_dir = tmp_path / "images"
    (input_dir / "a").mkdir(parents=True)
    (input_dir / "b").mkdir()
    first_image = input_dir / "a" / "same.jpg"
    second_image = input_dir / "b" / "same.jpg"
    first_image.touch()
    second_image.touch()
    (tmp_path / "image_metadata.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "a/same.jpg"},
                    {"id": 2, "file_name": "b/same.jpg"},
                ]
            }
        ),
        encoding="utf-8",
    )

    mapping = load_image_id_mapping(input_dir=input_dir, repo_root=tmp_path)

    assert "same.jpg" not in mapping
    assert resolve_image_id(image_path=first_image, input_dir=input_dir, mapping=mapping) == 1
    assert resolve_image_id(image_path=second_image, input_dir=input_dir, mapping=mapping) == 2


def test_conflicting_exact_metadata_key_fails_fast(tmp_path) -> None:
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    (tmp_path / "image_metadata.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "same.jpg"},
                    {"id": 2, "file_name": "same.jpg"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Conflicting image_id mapping"):
        load_image_id_mapping(input_dir=input_dir, repo_root=tmp_path)
