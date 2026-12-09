"""Optional authenticated Roboflow export. Inference never sends phone images here."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .train_yolo11_seg import _validate_dataset


def download(client, workspace: str, project: str, version: int, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(f"Choose a new directory to protect existing data: {output}")
    if version < 1:
        raise ValueError("Choose a positive Roboflow dataset version.")
    source = client.workspace(workspace).project(project).version(version)
    source.download("yolov11", location=str(output.resolve()), overwrite=False)
    config = output / "data.yaml"
    _validate_dataset(config)
    for split in ("train", "valid", "test"):
        labels = output / split / "labels"
        found = False
        for path in labels.glob("*.txt"):
            for row in path.read_text(encoding="utf-8").splitlines():
                fields = row.split()
                if not fields:
                    continue
                if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 != 1:
                    raise ValueError(f"Expected one-class segmentation polygons in {path}.")
                found = True
        if not found:
            raise ValueError(f"Missing polygon annotations under {labels}.")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="yathish-8yqj0")
    parser.add_argument("--project", default="shrimp-o6rvc-8j1pm-comdo")
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    key = os.getenv("ROBOFLOW_API_KEY")
    if not key:
        parser.error("Set ROBOFLOW_API_KEY in your local shell. Never put it in Flutter.")
    try:
        from roboflow import Roboflow
    except ImportError:
        parser.error("Install the optional roboflow SDK in the export environment.")
    try:
        config = download(Roboflow(api_key=key), args.workspace, args.project, args.version, args.output)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc).replace(key, "[redacted]"))
    except Exception as exc:
        parser.error(f"Roboflow export failed ({type(exc).__name__}). Check access and project version.")
    print(f"Verified one-class segmentation export: {config}")


if __name__ == "__main__":
    main()
