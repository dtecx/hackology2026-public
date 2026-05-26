from __future__ import annotations

import json
from pathlib import Path


def test_weights_manifest_has_supported_main_model_entry() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "weights" / "manifest.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    main_model = manifest.get("main_model")

    assert isinstance(main_model, dict)
    assert isinstance(main_model.get("filename"), str)
    assert main_model["filename"]
    assert main_model.get("host") in {"local", "ultralytics", "huggingface", "url"}

    if main_model["host"] == "huggingface":
        assert isinstance(main_model.get("repo_id"), str)
        assert isinstance(main_model.get("revision"), str)
        assert main_model["repo_id"]
        assert main_model["revision"]

    if main_model["host"] == "url":
        assert isinstance(main_model.get("url"), str)
        assert main_model["url"]

    sha256 = main_model.get("sha256")
    assert sha256 is None or (isinstance(sha256, str) and len(sha256) == 64)
