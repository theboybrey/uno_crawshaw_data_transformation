#!/usr/bin/env python3
"""
Check the phone page (webapp/) offline: the patched WebAssembly model and the JS colour detector.

  python tools/webapp_check.py <colour_classify host binary>

- Model: validation images of uno_maestro (319 card samples + 35 no_card), letterboxed to 128x128 like the page,
  classified by webapp/edge-impulse-standalone.js in Node with eval disabled; compared with the labels
  (six/nine -> six_nine). Edge Impulse's own int8 figure for run 7 is 94.1% (its resize is lanczos3, the page's
  is the browser's; small differences are expected).
- Colour: the coloured-card validation photos at the page's working size (long side 320), JS detector vs the C
  detector in firmware/colour_classify.h (must agree on every image) and vs the recorded card colour.
Writes reports/webapp_check.json.
"""
import csv
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MERGE = {"six": "six_nine", "nine": "six_nine"}


def letterbox128(bgr):
    h, w = bgr.shape[:2]
    s = 128 / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((128, 128, 3), np.uint8)
    y0, x0 = (128 - nh) // 2, (128 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def work320(bgr):
    h, w = bgr.shape[:2]
    s = min(1.0, 320 / max(h, w))
    small = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def rec(kind, rgb):
    return struct.pack("<iii", kind, rgb.shape[1], rgb.shape[0]) + np.ascontiguousarray(rgb).tobytes()


def main():
    part = {r["sample_id"]: r["partition"] for r in csv.DictReader(open(ROOT / "reports" / "maestro_split_proposal.csv"))}
    rows = json.loads((ROOT / "reports" / "maestro_manifest.json").read_text())["rows"]
    val = [r for r in rows if part.get(str(r["sample_id"])) == "validation"]
    items = [(r["path"], MERGE.get(r["label"], r["label"]), r["meta"].get("colour", "")) for r in val]
    items += [(r["file"], "no_card", "") for r in csv.DictReader(open(ROOT / "reports" / "maestro_nocard.csv"))
              if r["keep"] == "1" and r["split"] == "validation"]
    blob, colour_items, colour_rgb = b"", [], []
    for p, lab, col in items:
        bgr = cv2.imread(str(ROOT / p))
        blob += rec(0, letterbox128(bgr))
        if col in ("red", "yellow", "green", "blue") and "nano_cam" not in p:
            c = work320(bgr)
            blob += rec(1, c)
            colour_items.append(col)
            colour_rgb.append(c)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(blob)
    res = subprocess.run(["node", "--disallow-code-generation-from-strings", str(ROOT / "tools" / "webapp_check.js"),
                          f.name], capture_output=True, text=True)
    if res.returncode:
        sys.exit(res.stderr[-2000:])
    out = json.loads(res.stdout)
    model = [r for r in out["results"] if r["kind"] == "model"]
    js_col = [r["colour"] for r in out["results"] if r["kind"] == "colour"]
    # C detector on the same buffers (host build reading [int32 w][int32 h][RGB] and printing a colour per frame)
    cblob = b"".join(struct.pack("<ii", c.shape[1], c.shape[0]) + np.ascontiguousarray(c).tobytes() for c in colour_rgb)
    c_col = subprocess.run([sys.argv[1]], input=cblob, capture_output=True, check=True).stdout.decode().split()
    labels = [lab for _, lab, _ in items]
    card = [i for i, l in enumerate(labels) if l != "no_card"]
    summary = {
        "eval_blocked_in_check": out["evalBlocked"],
        "model_deploy_version": out["project"].get("deploy_version"),
        "model_all": f"{sum(model[i]['label'] == labels[i] for i in range(len(labels)))}/{len(labels)}",
        "model_cards": f"{sum(model[i]['label'] == labels[i] for i in card)}/{len(card)}",
        "model_no_card": f"{sum(model[i]['label'] == 'no_card' for i in range(len(labels)) if labels[i] == 'no_card')}"
                         f"/{labels.count('no_card')}",
        "colour_js_vs_c_agree": f"{sum(a == b for a, b in zip(js_col, c_col))}/{len(js_col)}",
        "colour_js_vs_truth": f"{sum(a == b for a, b in zip(js_col, colour_items))}/{len(js_col)}",
        "colour_errors": {f"{t}->{p}": sum(1 for a, b in zip(colour_items, js_col) if a == t and b == p)
                          for t, p in sorted({(a, b) for a, b in zip(colour_items, js_col) if a != b})},
    }
    (ROOT / "reports" / "webapp_check.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
