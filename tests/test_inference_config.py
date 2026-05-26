from __future__ import annotations

from shelfsight.inference.config import config_to_env, load_inference_config, parse_bool, parse_optional_bool


def test_load_inference_config_parses_simple_yaml_scalars(tmp_path) -> None:
    config_path = tmp_path / "inference.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model: weights/best.pt",
                "imgsz: 1024",
                "conf: 0.005",
                "half: true",
                "enable_tiling: false",
            ]
        ),
        encoding="utf-8",
    )

    config = load_inference_config(config_path)

    assert config == {
        "model": "weights/best.pt",
        "imgsz": 1024,
        "conf": 0.005,
        "half": True,
        "enable_tiling": False,
    }
    assert "SHELFSIGHT_MODEL" not in config_to_env(config)
    assert config_to_env(config)["SHELFSIGHT_CONF"] == "0.005"


def test_parse_bool_variants() -> None:
    assert parse_bool("true")
    assert parse_bool("1")
    assert not parse_bool("false")
    assert not parse_bool("0")
    assert parse_optional_bool("") is None
