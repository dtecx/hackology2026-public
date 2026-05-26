from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any


CONFIG_ENV_VARS = {
    "imgsz": "SHELFSIGHT_IMGSZ",
    "conf": "SHELFSIGHT_CONF",
    "iou": "SHELFSIGHT_IOU",
    "max_det": "SHELFSIGHT_MAX_DET",
    "half": "SHELFSIGHT_HALF",
    "enable_tiling": "SHELFSIGHT_ENABLE_TILING",
    "tile_size": "SHELFSIGHT_TILE_SIZE",
    "tile_overlap": "SHELFSIGHT_TILE_OVERLAP",
    "merge_iou": "SHELFSIGHT_MERGE_IOU",
}


def load_inference_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Missing inference config: {config_path}")

    config: dict[str, Any] = {}
    for line_number, raw_line in enumerate(config_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Invalid config line {line_number} in {config_path}: {raw_line!r}")
        key, raw_value = line.split(":", 1)
        config[key.strip()] = _parse_scalar(raw_value.strip())
    return config


def config_to_env(config: dict[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {}
    for key, env_name in CONFIG_ENV_VARS.items():
        if key in config and config[key] is not None:
            env[env_name] = _format_env_value(config[key])
    return env


def parse_bool(value: str | bool | int | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Expected boolean value, got {value!r}")


def parse_optional_bool(value: str | bool | int | None) -> bool | None:
    if value is None or value == "":
        return None
    return parse_bool(value)


def _parse_scalar(raw_value: str) -> Any:
    if raw_value == "":
        return None
    if (raw_value.startswith('"') and raw_value.endswith('"')) or (
        raw_value.startswith("'") and raw_value.endswith("'")
    ):
        return raw_value[1:-1]

    normalized = raw_value.lower()
    if normalized in {"true", "false"}:
        return normalized == "true"
    if normalized in {"null", "none"}:
        return None

    try:
        return int(raw_value)
    except ValueError:
        pass
    try:
        return float(raw_value)
    except ValueError:
        return raw_value


def _format_env_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Emit shell exports for ShelfSight inference config.")
    parser.add_argument("--config", type=Path, required=True, help="Inference config path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name, value in config_to_env(load_inference_config(args.config)).items():
        print(f"if [ -z \"${{{name}+x}}\" ]; then export {name}={shlex.quote(value)}; fi")


if __name__ == "__main__":
    main()
