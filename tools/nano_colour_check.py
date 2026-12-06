#!/usr/bin/env python3
"""
Check the firmware colour detector (firmware/uno_maestro_nano/nano_colour.h) against the Python prototype
(tools/nano_colour_calib.py, best setting) and the true colours of the 79 Nano frames.

  python tools/nano_colour_check.py <host_binary>

<host_binary> is a host build of nano_colour.h that reads [int32 w][int32 h][w*h RGB bytes] frames on stdin and
prints one colour per frame. Frames are run twice: as decoded (8-bit) and quantised to RGB565 as on the camera.
"""
import json
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import nano_colour_calib as C  # noqa: E402

BEST = json.loads((ROOT / "reports" / "nano_colour_calib.json").read_text())["best_all"]


def run_host(binary, rgbs):
    blob = b"".join(struct.pack("<ii", im.shape[1], im.shape[0]) + im.tobytes() for im in rgbs)
    return subprocess.run([binary], input=blob, capture_output=True, check=True).stdout.decode().split()


def main():
    data = C.frames()
    truth = [t for _, t, _ in data]
    py = [C.classify(C.features(im), BEST) for _, _, im in data]
    rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for _, _, im in data]
    q565 = [(im & np.array([0xF8, 0xFC, 0xF8], np.uint8)) for im in rgb]
    out = {"frames": len(data), "python_best_setting": BEST}
    for name, ims in (("c_8bit", rgb), ("c_rgb565", q565)):
        c = run_host(sys.argv[1], ims)
        out[name] = {"accuracy_vs_truth": float(np.mean([a == b for a, b in zip(c, truth)])),
                     "agreement_with_python": float(np.mean([a == b for a, b in zip(c, py)])),
                     "errors": dict(Counter(f"{t}->{p}" for t, p in zip(truth, c) if t != p))}
    out["python_accuracy_vs_truth"] = float(np.mean([a == b for a, b in zip(py, truth)]))
    (ROOT / "reports" / "nano_colour_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
