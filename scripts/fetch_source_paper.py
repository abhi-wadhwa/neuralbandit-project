"""Download the exact public source paper recorded in the reproduction contract."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "artifacts/sources/manifest.json").read_text())
    output = root / "artifacts/sources/neuralbandit_1409.8191.pdf"
    if output.exists():
        content = output.read_bytes()
    else:
        request = urllib.request.Request(
            manifest["paper_url"], headers={"User-Agent": "NeuralBandit-reproduction/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
    actual = hashlib.sha256(content).hexdigest()
    if actual != manifest["sha256"]:
        raise ValueError("Source PDF differs from the recorded version; no file was replaced")
    if not output.exists():
        output.write_bytes(content)
    print(json.dumps({"status": "verified", "path": str(output), "sha256": actual}))


if __name__ == "__main__":
    main()
