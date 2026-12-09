"""Score the running AquaScan service against local Roboflow polygon labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import requests


def summarize(rows: list[dict]) -> dict:
    # Empty exports can mean missing annotations. Preserve these rows for audit.
    labeled = [row for row in rows if row["polygons"] > 0]
    errors = [row["count"] - row["polygons"] for row in labeled if row["count"] is not None]
    return {
        "images": len(rows),
        "empty_labels_for_review": len(rows) - len(labeled),
        "scored": len(errors),
        "coverage_on_labeled": len(errors) / len(labeled) if labeled else None,
        "mae": mean(map(abs, errors)) if errors else None,
        "rmse": math.sqrt(mean(e * e for e in errors)) if errors else None,
        "mean_signed_error": mean(errors) if errors else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8012")
    parser.add_argument("--data", type=Path, default=Path("data/shrimp_roboflow_v2"))
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split = args.data / args.split
    images = sorted(p for p in (split / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"No images in {split}")
    session = requests.Session()
    status = session.get(f"{args.url}/api/shrimp/status", timeout=15)
    status.raise_for_status()
    info = status.json()
    checkpoint = Path(info["yolo11"]["model"])
    with checkpoint.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    rows = []
    for image in images:
        label = split / "labels" / f"{image.stem}.txt"
        polygons = [line.split() for line in label.read_text().splitlines() if line.strip()]
        if any(len(p) < 7 or len(p) % 2 != 1 or p[0] != "0" for p in polygons):
            raise ValueError(f"Expected single-class polygon labels in {label}")
        with image.open("rb") as upload:
            response = session.post(
                f"{args.url}/api/shrimp/analyze", files={"file": upload}, timeout=240
            )
        response.raise_for_status()
        result = response.json()
        if (result["confidence_threshold"] != info["confidence_threshold"]
                or result["gate"]["mode"] != info["gate_mode"]):
            raise RuntimeError("The serving configuration changed during evaluation.")
        count = result["total_shrimp"]
        if count is not None and count != len(result["detections"]):
            raise ValueError("Count and returned instance masks disagree.")
        rows.append({"image": image.name, "polygons": len(polygons), "count": count,
                     "route": result["gate"]["route"], "seconds": result["processing_time"]})
        print(len(rows), image.name, len(polygons), count, flush=True)
    report = {
        "split": args.split,
        "scope": "Image split only. No independent capture-session claim.",
        "weights_sha256": digest,
        "gate_mode": info["gate_mode"],
        "threshold": info["confidence_threshold"],
        "summary": summarize(rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["summary"])


if __name__ == "__main__":
    main()
