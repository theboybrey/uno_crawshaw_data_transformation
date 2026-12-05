#!/usr/bin/env python3
"""Inventory photos/ before any change: path, size, EXIF capture time, device, size, sha256 -> reports/photos_manifest.csv.

Uses macOS `sips` (no extra packages). Files that are not images (e.g. empty Photos placeholders) get
kind=not_image and empty EXIF fields.
"""
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "photos")
OUT = ROOT / "reports" / "photos_manifest.csv"


def sips(p):
    r = subprocess.run(["sips", "-g", "creation", "-g", "pixelWidth", "-g", "pixelHeight", "-g", "make", "-g", "model",
                        "-g", "orientation", "-g", "format", str(p)], capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines()[1:]:
        if ":" in line:
            k, v = line.strip().split(":", 1)
            out[k.strip()] = v.strip()
    return out


rows = []
for p in sorted(x for x in SRC.rglob("*") if x.is_file() and not x.name.startswith(".")):
    data = p.read_bytes()
    is_img = data[4:12] in (b"ftypheic", b"ftypmif1", b"ftypheix", b"ftyphevc") or data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"
    e = sips(p) if is_img else {}
    rows.append({"path": str(p.relative_to(ROOT)), "size_bytes": len(data), "kind": "image" if is_img else "not_image",
                 "capture_time": e.get("creation", ""), "device": f"{e.get('make', '')} {e.get('model', '')}".strip(),
                 "width": e.get("pixelWidth", ""), "height": e.get("pixelHeight", ""), "orientation": e.get("orientation", ""),
                 "format": e.get("format", ""), "sha256": hashlib.sha256(data).hexdigest()})
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} files -> {OUT}")
