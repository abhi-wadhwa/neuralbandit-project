"""Official UCI CoverType downloader and checked local cache."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .manifests import array_sha256, file_sha256, write_json_atomic

URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
EXPECTED_ROWS = 581_012


def prepare_covtype(output: str | Path, *, download: bool = True) -> dict:
    """Prepare arrays and verify content on cache reuse. No untrusted ZIP extraction."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    array_path = output / "covtype_raw.npz"
    if manifest_path.exists() and array_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if file_sha256(array_path) != manifest["array_file_sha256"]:
            raise ValueError("CoverType cache checksum mismatch; refusing corrupted input")
        return manifest
    archive_path = output / "covertype.zip"
    if not archive_path.exists():
        if not download:
            raise FileNotFoundError(f"CoverType missing in {output}; run data prepare")
        partial = output / "covertype.zip.part"
        try:
            if shutil.which("curl"):
                subprocess.run(
                    ["curl", "-fL", "--retry", "2", "--max-time", "120", URL, "-o", str(partial)],
                    check=True,
                )
            else:
                with (
                    urllib.request.urlopen(URL, timeout=120) as response,
                    partial.open("wb") as target,
                ):
                    shutil.copyfileobj(response, target)
            partial.replace(archive_path)
        finally:
            if partial.exists():
                partial.unlink()
    with zipfile.ZipFile(archive_path) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == "covtype.data.gz"]
        if len(matches) != 1:
            raise ValueError("UCI archive must contain exactly one covtype.data.gz")
        with archive.open(matches[0]) as compressed, gzip.GzipFile(fileobj=compressed) as raw:
            values = np.loadtxt(raw, delimiter=",", dtype=np.int32)
    if values.shape != (EXPECTED_ROWS, 55):
        raise ValueError(f"Unexpected CoverType shape: {values.shape}")
    x, labels = values[:, :-1], values[:, -1]
    if not np.array_equal(np.unique(labels), np.arange(1, 8)):
        raise ValueError("CoverType labels must span 1..7")
    if not np.isin(x[:, 10:], [0, 1]).all():
        raise ValueError("Invalid CoverType binary features")
    x = x.astype(np.float32)
    y = (labels - 1).astype(np.uint8)
    temporary = output / "covtype_raw.tmp.npz"
    np.savez_compressed(temporary, x=x, y=y)
    temporary.replace(array_path)
    manifest = {
        "schema_version": 1,
        "dataset": "UCI CoverType",
        "source_url": URL,
        "source_page": "https://archive.ics.uci.edu/dataset/31/covertype",
        "prepared_utc": datetime.now(UTC).isoformat(),
        "rows": EXPECTED_ROWS,
        "raw_features": 54,
        "num_actions": 7,
        "label_mapping": {str(i): i - 1 for i in range(1, 8)},
        "archive_sha256": file_sha256(archive_path),
        "array_file_sha256": file_sha256(array_path),
        "features_sha256": array_sha256(x),
        "labels_sha256": array_sha256(y),
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def load_covtype(output: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    output = Path(output)
    manifest = prepare_covtype(output, download=False)
    with np.load(output / "covtype_raw.npz", allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    if x.shape != (EXPECTED_ROWS, 54) or y.shape != (EXPECTED_ROWS,):
        raise ValueError("Invalid cached array dimensions")
    return x, y, manifest
