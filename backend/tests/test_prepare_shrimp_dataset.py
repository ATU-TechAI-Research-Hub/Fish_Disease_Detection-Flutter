from __future__ import annotations

import base64
import gzip
import json
from unittest.mock import MagicMock

import pytest

from train.shrimp.download_roboflow import download

from train.shrimp.prepare_public_dataset import _normalise_labels, load_metadata


def test_roboflow_download_validates_polygons_and_protects_existing_data(tmp_path):
    output = tmp_path / "export"
    client = MagicMock()
    version = client.workspace.return_value.project.return_value.version.return_value

    def export(fmt, location, overwrite):
        assert fmt == "yolov11" and not overwrite and location == str(output.resolve())
        output.mkdir()
        (output / "data.yaml").write_text(
            "names: [shrimp]\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        )
        for name in ("train", "valid", "test"):
            labels = output / name / "labels"
            labels.mkdir(parents=True)
            (labels / "photo.txt").write_text("0 0.1 0.1 0.8 0.1 0.7 0.5\n")

    version.download.side_effect = export
    assert download(client, "workspace", "project", 2, output) == output / "data.yaml"
    with pytest.raises(FileExistsError):
        download(client, "workspace", "project", 2, output)
    assert version.download.call_count == 1


def test_load_metadata_accepts_cdp_base64_gzip_wrapper(tmp_path):
    rows = [
        {
            "id": "source-1",
            "owner": "owner-1",
            "split": "train",
            "annotations": {"Shrimp": "4 0.1 0.1 0.2 0.1 0.2 0.2\n"},
        }
    ]
    encoded = base64.b64encode(gzip.compress(json.dumps(rows).encode())).decode()
    wrapper = {"result": {"result": {"type": "string", "value": encoded}}}
    metadata = tmp_path / "cdp.json"
    metadata.write_text(json.dumps(wrapper), encoding="utf-8")

    assert load_metadata(metadata) == rows


def test_normalise_labels_merges_source_classes_to_shrimp():
    labels, count = _normalise_labels(
        {
            "Shrimp": (
                "4 0.1 0.1 0.2 0.1 0.2 0.2\n"
                "2 0.3 0.3 0.4 0.3 0.4 0.4\n"
            )
        }
    )

    assert count == 2
    assert labels.splitlines() == [
        "0 0.1 0.1 0.2 0.1 0.2 0.2",
        "0 0.3 0.3 0.4 0.3 0.4 0.4",
    ]


def test_normalise_labels_skips_malformed_polygons():
    labels, count = _normalise_labels(
        {
            "Shrimp": (
                "0 0.1 0.1 0.2 0.2\n"
                "0 0.1 0.1 2.0 0.2 0.3 0.3\n"
                "0 0.1 0.1 0.2 0.1 0.2 0.2\n"
            )
        }
    )

    assert count == 1
    assert labels == "0 0.1 0.1 0.2 0.1 0.2 0.2\n"
