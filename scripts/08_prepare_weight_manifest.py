from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare weights/manifest.json for final inference weights.")
    parser.add_argument("--source", type=Path, help="Local best.pt path to copy into weights/ and hash.")
    parser.add_argument("--filename", default="shelfsight_yolo_best.pt", help="Weight filename in weights/ or remote host.")
    parser.add_argument("--host", choices=("local", "huggingface", "url"), default="local")
    parser.add_argument("--repo-id", help="Hugging Face repo_id for host=huggingface.")
    parser.add_argument("--revision", help="Pinned Hugging Face revision for host=huggingface.")
    parser.add_argument("--url", help="Stable direct URL for host=url.")
    parser.add_argument("--description", default="Final ShelfSight detector weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    weights_dir = repo_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    sha256 = None
    if args.source is not None:
        if not args.source.is_file():
            raise FileNotFoundError(f"Weight source does not exist: {args.source}")
        target = weights_dir / args.filename
        if args.source.resolve() != target.resolve():
            shutil.copy2(args.source, target)
        sha256 = _sha256(target)

    manifest = {"main_model": _manifest_entry(args=args, sha256=sha256)}
    manifest_path = weights_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path}")
    if sha256:
        print(f"sha256: {sha256}")


def _manifest_entry(args: argparse.Namespace, sha256: str | None) -> dict[str, Any]:
    if args.host == "local":
        if args.source is None:
            raise ValueError("host=local requires --source so the weight can be copied into weights/")
        return {
            "filename": args.filename,
            "host": "local",
            "description": args.description,
            "sha256": sha256,
        }

    if args.host == "huggingface":
        missing = [name for name, value in (("repo-id", args.repo_id), ("revision", args.revision)) if not value]
        if missing:
            raise ValueError(f"host=huggingface requires: {', '.join(missing)}")
        return {
            "filename": args.filename,
            "host": "huggingface",
            "repo_id": args.repo_id,
            "revision": args.revision,
            "description": args.description,
            "sha256": sha256,
        }

    if args.host == "url":
        if not args.url:
            raise ValueError("host=url requires --url")
        return {
            "filename": args.filename,
            "host": "url",
            "url": args.url,
            "description": args.description,
            "sha256": sha256,
        }

    raise ValueError(f"Unsupported host: {args.host}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
