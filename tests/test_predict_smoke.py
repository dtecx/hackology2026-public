from __future__ import annotations

import json
import sys

from PIL import Image

from predict import main


def test_predict_smoke_writes_empty_valid_array(tmp_path, monkeypatch) -> None:
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    Image.new("RGB", (16, 16), color="white").save(input_dir / "000123.jpg")
    output_path = tmp_path / "predictions.json"

    monkeypatch.setenv("SHELFSIGHT_SKIP_MODEL", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        ["predict.py", "--input", str(input_dir), "--output", str(output_path)],
    )

    main()

    assert json.loads(output_path.read_text(encoding="utf-8")) == []
