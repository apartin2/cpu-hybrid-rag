"""Download sample documents listed in samples/manifest.json into data/samples (git-ignored)."""

import hashlib
import json
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
manifest = json.loads((root / "samples" / "manifest.json").read_text())
out = root / "data" / "samples"
out.mkdir(parents=True, exist_ok=True)

for f in manifest["files"]:
    dest = out / f["name"]
    if dest.exists():
        continue
    req = urllib.request.Request(f["url"], headers={"User-Agent": "cpu-hybrid-rag-samples"})
    data = urllib.request.urlopen(req, timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if f.get("sha256") and f["sha256"] != digest:
        raise SystemExit(f"checksum mismatch for {f['name']}")
    dest.write_bytes(data)
    print(f"{f['name']}  sha256={digest}  license={f['license']}")
