from __future__ import annotations

import hashlib
import json

import pytest

from shelfsight.inference.detector import _resolve_override_model_reference, resolve_model_reference


def test_resolve_model_reference_uses_cached_url_weight(tmp_path) -> None:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    weight_path = weights_dir / "model.pt"
    weight_path.write_bytes(b"cached model")
    digest = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    (weights_dir / "manifest.json").write_text(
        json.dumps(
            {
                "main_model": {
                    "filename": "model.pt",
                    "host": "url",
                    "url": "https://example.invalid/model.pt",
                    "sha256": digest,
                }
            }
        ),
        encoding="utf-8",
    )

    assert resolve_model_reference(repo_root=tmp_path) == weight_path


def test_override_model_reference_resolves_repo_relative_path(tmp_path) -> None:
    weight_path = tmp_path / "weights" / "best.pt"
    weight_path.parent.mkdir()
    weight_path.write_bytes(b"model")

    assert _resolve_override_model_reference("weights/best.pt", repo_root=tmp_path) == weight_path


def test_override_model_reference_fails_clearly_for_missing_path(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="SHELFSIGHT_MODEL"):
        _resolve_override_model_reference("weights/missing.pt", repo_root=tmp_path)


def test_override_model_reference_keeps_ultralytics_model_names(tmp_path) -> None:
    assert _resolve_override_model_reference("yolo11n.pt", repo_root=tmp_path) == "yolo11n.pt"
