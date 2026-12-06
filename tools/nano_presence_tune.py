#!/usr/bin/env python3
"""
Card-presence gate of the Nano firmware (nano_colour::card_present in firmware/uno_maestro_nano/nano_colour.h):
evaluate the C implementation on card frames and background images, at the board's 128x96 RGB565 format.

  python tools/nano_presence_tune.py <host_binary>

<host_binary>: host build of nano_colour.h that reads [int32 w][int32 h][w*h RGB] frames and prints
"<colour> <adjacency 1e-4> <edges 1e-4> <present>" per frame.
Positives: the 79 Nano camera card frames (160x120, resized to 128x96) and 20 phone photos per class (another
camera, indicative only). Negatives: the no_card images (board frames, photo background crops, DTD textures)
and 20 more board frames of the same wall kept for gate tuning only (nocard/board_gate, not uploaded).
The gate parameters were chosen on these same images (the positives must all pass, then reject as many
backgrounds as possible), so the pass rates are optimistic; the board frames are one session of one wall.
Writes reports/nano_presence_check.json.
"""
import csv
import json
import random
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import nano_colour_calib as C  # noqa: E402


def board(rgb):
    if rgb.shape[:2] != (96, 128):
        rgb = cv2.resize(rgb, (128, 96), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb & np.array([0xF8, 0xFC, 0xF8], np.uint8))


def run(binary, ims):
    blob = b"".join(struct.pack("<ii", 128, 96) + im.tobytes() for im in ims)
    out = subprocess.run([binary], input=blob, capture_output=True, check=True).stdout.decode().splitlines()
    return [(c, int(a), int(b), p == "1") for c, a, b, p in (line.split() for line in out)]


def main():
    groups = defaultdict(list)
    for _, _, im in C.frames():
        groups["nano_card_frames"].append(board(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
    for r in csv.DictReader(open(ROOT / "reports" / "maestro_nocard.csv")):
        if r["keep"] == "1":
            groups[r["source"]].append(board(cv2.cvtColor(cv2.imread(str(ROOT / r["file"])), cv2.COLOR_BGR2RGB)))
    for f in sorted((ROOT / "nocard" / "board_gate").glob("*.npy")):
        groups["board_gate_frames"].append(np.ascontiguousarray(np.load(f)))
    rows = json.loads((ROOT / "reports" / "maestro_manifest.json").read_text())["rows"]
    by = defaultdict(list)
    for r in rows:
        if r["meta"]["source"] in ("unogo_photos", "own_standard_photos"):
            by[r["label"]].append(r)
    rnd = random.Random(1)
    phone = {}
    for lab in sorted(by):
        ims = [board(cv2.cvtColor(cv2.imread(str(ROOT / r["path"])), cv2.COLOR_BGR2RGB))
               for r in rnd.sample(by[lab], min(20, len(by[lab])))]
        res = run(sys.argv[1], ims)
        phone[lab] = round(float(np.mean([r[3] for r in res])), 3)
    out = {"thresholds_1e4": {"adjacency": 100, "edges": 260}, "groups": {},
           "phone_photos_pass_rate_per_class": phone}
    for g, ims in groups.items():
        res = run(sys.argv[1], ims)
        a = np.array([r[1] for r in res])
        b = np.array([r[2] for r in res])
        out["groups"][g] = {"n": len(ims), "pass_rate": round(float(np.mean([r[3] for r in res])), 3),
                            "adjacency_min_max": [int(a.min()), int(a.max())],
                            "edges_min_max": [int(b.min()), int(b.max())]}
    (ROOT / "reports" / "nano_presence_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
