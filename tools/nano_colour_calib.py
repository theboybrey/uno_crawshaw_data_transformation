#!/usr/bin/env python3
"""
Nano camera colour calibration prototype (local only).

Pipeline per frame: white balance (gains from the brightest low-saturation pixels: card border / white
background) -> HSV of the central region -> coloured pixels vote by hue -> blue/green decided by the
pixels' median value (V) and saturation (S) because on the Nano camera blue and green share hue ~60.
Evaluated with leave-one-card-out over the 16 Nano cards: parameters are chosen on 15 cards and the
held-out card's frames are scored, so no card is tuned on itself.
"""
import itertools
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = ("red", "yellow", "green", "blue", "black")


def frames():
    rows = json.loads((ROOT / "reports" / "maestro_manifest.json").read_text())["rows"]
    return [(r["meta"]["card"], r["meta"]["colour"], cv2.imread(str(ROOT / r["path"])))
            for r in rows if r["meta"]["source"] == "nano_cam"]


def features(im, center=0.5):
    f = im.astype(np.float32)
    v = f.max(2)
    s = (v - f.min(2)) / (v + 1)
    neutral = s < 0.25
    thr = np.percentile(v[neutral], 80) if neutral.sum() > 50 else np.percentile(v, 90)
    ref = f[neutral & (v >= thr)].mean(0)
    w = np.clip(f * (ref.mean() / ref), 0, 255).astype(np.uint8)
    h, wd = w.shape[:2]
    y0, x0 = int(h * (1 - center) / 2), int(wd * (1 - center) / 2)
    hsv = cv2.cvtColor(w[y0:h - y0, x0:wd - x0], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    return hsv


def classify(hsv, p):
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    col = (S >= p["min_sat"]) & (V >= p["min_val"])
    if col.mean() < p["min_col"]:
        return "black"
    h = H[col]
    votes = {"red": ((h <= p["red_hi"]) | (h > 150)).sum(), "yellow": ((h > p["red_hi"]) & (h <= p["yel_hi"])).sum(),
             "gb": ((h > p["yel_hi"]) & (h <= 150)).sum()}
    win = max(votes, key=votes.get)
    if votes[win] < p["min_win"] * col.sum():
        return "black"
    if win != "gb":
        return win
    m = col.copy()
    m[col] = (h > p["yel_hi"]) & (h <= 150)
    vmed, smed = np.median(V[m]), np.median(S[m])
    return "blue" if (vmed < p["blue_v"] and smed >= p["blue_s"]) or np.median(H[m]) >= p["blue_h"] else "green"


GRID = {"min_sat": [60, 80, 100], "min_val": [30, 40], "min_col": [0.03, 0.06], "red_hi": [11, 14],
        "yel_hi": [35, 40], "min_win": [0.5, 0.6], "blue_v": [60, 65, 70, 75], "blue_s": [0, 140, 160],
        "blue_h": [95, 105, 180]}


def main():
    data = [(c, t, features(im)) for c, t, im in frames()]
    cards = sorted({c for c, _, _ in data})
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    preds = {}
    # precompute predictions of every combo on every frame
    P = np.array([[classify(f, p) == t for (_, t, f) in data] for p in combos])
    card_idx = np.array([cards.index(c) for c, _, _ in data])
    loco = []
    for k, c in enumerate(cards):
        tr = card_idx != k
        best = int(np.argmax(P[:, tr].mean(1)))
        te = ~tr
        loco += list(zip([c] * te.sum(), P[best, te]))
        preds[c] = combos[best]
    acc = np.mean([ok for _, ok in loco])
    allbest = int(np.argmax(P.mean(1)))
    print(f"leave-one-card-out accuracy: {acc:.1%} ({sum(ok for _, ok in loco)}/{len(loco)})")
    by = Counter()
    for c, ok in loco:
        by[c] += ok
    print("per held-out card:", {c: f"{by[c]}/{sum(1 for x, _ in loco if x == c)}" for c in cards})
    print(f"best single setting on all 79 (optimistic, tuned on itself): {P[allbest].mean():.1%}", combos[allbest])
    errs = Counter((t, classify(f, combos[allbest])) for (_, t, f) in data if classify(f, combos[allbest]) != t)
    print("errors of that setting:", errs.most_common())
    (ROOT / "reports" / "nano_colour_calib.json").write_text(json.dumps(
        {"loco_accuracy": float(acc), "per_card": {c: int(by[c]) for c in cards}, "best_all": combos[allbest],
         "best_all_accuracy": float(P[allbest].mean()), "grid": GRID}, indent=1))


if __name__ == "__main__":
    main()
