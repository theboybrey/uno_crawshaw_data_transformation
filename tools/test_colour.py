#!/usr/bin/env python3
"""
Test firmware/colour_classify.h on my own labelled photos.

Compiles the header (via a tiny extern "C" wrapper) into a shared library and calls the
real C++ code through ctypes, so the numbers are for the firmware logic itself.

Ground truth: colour prefix of each own photo's label (red/yellow/green/blue);
plus_four, wild_pick and shuffle_hands are BLACK. Labels come from
review/labels_proposed.csv (SKIP rows dropped) and review/prelabelled/labels.csv.
Images are read from review/unlabeled/ and review/prelabelled/; missing ones, and the
train/test category of each photo, are fetched read-only from Edge Impulse project
1182818 (cached in review/own_samples.json).

  python tools/test_colour.py                    # default firmware config
  python tools/test_colour.py --config crawshaw  # DATA_REPORT section 4 values, whole frame
  python tools/test_colour.py --set center_pct=40 --set yellow_hi=30
  python tools/test_colour.py --hues             # hue/value stats of the central region
"""
import argparse
import csv
import ctypes
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "firmware" / "colour_classify.h"
NAMES = ["RED", "YELLOW", "GREEN", "BLUE", "BLACK"]
FIELDS = ["center_pct", "step", "min_sat", "min_sat_blue", "min_val", "red_hi", "yellow_hi", "green_hi",
          "blue_hi", "olive_max_val", "min_coloured_pct", "min_winner_pct"]
SHIM = r'''
#include "colour_classify.h"
extern "C" {
int cc_classify(const uint8_t *rgb, int w, int h, const uint8_t *p) {
    ColourConfig c = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]};
    return (int)classify_colour(rgb, w, h, &c);
}
int cc_classify_default(const uint8_t *rgb, int w, int h) { return (int)classify_colour(rgb, w, h); }
void cc_hsv(uint8_t r, uint8_t g, uint8_t b, uint8_t *out) { colour_rgb_to_hsv(r, g, b, out, out + 1, out + 2); }
void cc_cfg(int which, uint8_t *out) {
    const ColourConfig *c = which ? &COLOUR_CFG_CRAWSHAW : &COLOUR_CFG_DEFAULT;
    const uint8_t v[12] = {c->center_pct, c->step, c->min_sat, c->min_sat_blue, c->min_val, c->red_hi, c->yellow_hi,
                           c->green_hi, c->blue_hi, c->olive_max_val, c->min_coloured_pct, c->min_winner_pct};
    for (int i = 0; i < 12; i++) out[i] = v[i];
}
}
'''


def build():
    tmp = Path(tempfile.mkdtemp(prefix="colour_"))
    (tmp / "shim.cpp").write_text(SHIM)
    lib = tmp / "libcolour.so"
    subprocess.run(["c++", "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    "-I", str(HEADER.parent), str(tmp / "shim.cpp"), "-o", str(lib)], check=True)
    L = ctypes.CDLL(str(lib))
    L.cc_classify.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    L.cc_classify_default.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    L.cc_hsv.argtypes = [ctypes.c_uint8] * 3 + [ctypes.c_void_p]
    L.cc_cfg.argtypes = [ctypes.c_int, ctypes.c_void_p]
    return L


def config(L, which):
    out = (ctypes.c_uint8 * 12)()
    L.cc_cfg(1 if which == "crawshaw" else 0, out)
    return dict(zip(FIELDS, list(out)))


def check_hsv(L, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    px = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    ref = cv2.cvtColor(px[None, :, ::-1].copy(), cv2.COLOR_BGR2HSV)[0].astype(int)
    out = (ctypes.c_uint8 * 3)()
    mine = np.array([(L.cc_hsv(int(r), int(g), int(b), out), list(out))[1] for r, g, b in px])
    dh = np.abs(mine[:, 0] - ref[:, 0]); dh = np.minimum(dh, 180 - dh)
    return dh.max(), np.abs(mine[:, 1] - ref[:, 1]).max(), np.abs(mine[:, 2] - ref[:, 2]).max()


def truth(label):
    c = label.split("_")[0]
    return {"red": 0, "yellow": 1, "green": 2, "blue": 3}.get(c, 4)


def load_samples():
    rows = []
    for r in csv.DictReader(open(ROOT / "review" / "labels_proposed.csv")):
        if r["proposed_label"] != "SKIP":
            rows.append((int(r["sample_id"]), r["proposed_label"], ROOT / "review" / "unlabeled"))
    pre = ROOT / "review" / "prelabelled" / "labels.csv"
    if pre.exists():
        for r in csv.DictReader(open(pre)):
            rows.append((int(r["sample_id"]), r["label"], pre.parent))
    cache = ROOT / "review" / "own_samples.json"
    if cache.exists():
        cats = {int(k): v for k, v in json.loads(cache.read_text()).items()}
    else:
        sys.path.insert(0, str(ROOT))
        import ei_dataset as E                       # read-only listing of project 1182818
        cats = {s["id"]: c for c, ss in E.all_samples().items() for s in ss}
        cache.write_text(json.dumps({str(i): cats[i] for i, _, _ in rows if i in cats}))
    out = []
    for sid, label, d in rows:
        p = d / f"{sid}.jpg"
        if not p.exists():
            sys.path.insert(0, str(ROOT))
            import ei_dataset as E
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(E.request("GET", f"/raw-data/{sid}/image", raw=True))
        out.append({"id": sid, "label": label, "truth": truth(label), "path": p,
                    "category": cats.get(sid, "?")})
    return out


def run(L, samples, cfg):
    params = (ctypes.c_uint8 * 12)(*[cfg[f] for f in FIELDS])
    for s in samples:
        if "rgb" not in s:
            s["rgb"] = np.ascontiguousarray(cv2.cvtColor(cv2.imread(str(s["path"])), cv2.COLOR_BGR2RGB))
        a = s["rgb"]
        s["pred"] = L.cc_classify(a.ctypes.data, a.shape[1], a.shape[0], params)
    return samples


def report(samples, title):
    print(f"\n== {title}")
    for cat in ("training", "testing", "all"):
        ss = [s for s in samples if cat == "all" or s["category"] == cat]
        if ss:
            acc = sum(s["pred"] == s["truth"] for s in ss) / len(ss)
            print(f"  {cat:<9} accuracy {acc:6.1%}  ({sum(s['pred'] == s['truth'] for s in ss)}/{len(ss)})")
    m = np.zeros((5, 5), int)
    for s in samples:
        m[s["truth"], s["pred"]] += 1
    print("  confusion (rows = true, cols = predicted), all photos:")
    print("  " + " " * 8 + "".join(f"{n:>8}" for n in NAMES))
    for i, n in enumerate(NAMES):
        print(f"  {n:<8}" + "".join(f"{v:>8}" for v in m[i]))
    wrong = [s for s in samples if s["pred"] != s["truth"]]
    if wrong:
        print("  wrong:", ", ".join(f"{s['id']}({s['label']}->{NAMES[s['pred']]})" for s in wrong[:40]),
              "..." if len(wrong) > 40 else "")
    return m


def hue_stats(samples, cfg):
    print("\n== central-region pixel stats per true colour "
          f"(center {cfg['center_pct']}%, S>={cfg['min_sat']}, V>={cfg['min_val']})")
    for t, n in enumerate(NAMES):
        hs, vs, ss = [], [], []
        for s in samples:
            if s["truth"] != t:
                continue
            a = s["rgb"]
            H, W = a.shape[:2]
            cw, ch = W * cfg["center_pct"] // 100, H * cfg["center_pct"] // 100
            roi = a[(H - ch) // 2:(H - ch) // 2 + ch, (W - cw) // 2:(W - cw) // 2 + cw]
            hsv = cv2.cvtColor(roi[..., ::-1].copy(), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            m = (hsv[:, 1] >= cfg["min_sat"]) & (hsv[:, 2] >= cfg["min_val"])
            hs.append(hsv[m, 0]); vs.append(hsv[m, 2]); ss.append(m.mean())
        if not hs:
            continue
        h = np.concatenate(hs); v = np.concatenate(vs)
        print(f"  {n:<7} photos {len(ss):>3}  coloured frac median {np.median(ss):.2f}  "
              f"hue p5/50/95 {np.percentile(h, [5, 50, 95]).astype(int).tolist()}  "
              f"V p5/50/95 {np.percentile(v, [5, 50, 95]).astype(int).tolist()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=["default", "crawshaw"], default="default")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. center_pct=40")
    ap.add_argument("--hues", action="store_true")
    args = ap.parse_args()
    L = build()
    dh, ds, dv = check_hsv(L)
    print(f"HSV check vs OpenCV on 20000 random pixels: max |dH| {dh}, |dS| {ds}, |dV| {dv}")
    cfg = config(L, args.config)
    for kv in args.set:
        k, v = kv.split("=")
        cfg[k] = int(v)
    samples = load_samples()
    print(f"{len(samples)} labelled own photos "
          f"({dict(Counter(s['category'] for s in samples))}); truth {dict(Counter(NAMES[s['truth']] for s in samples))}")
    print("config:", cfg)
    run(L, samples, cfg)
    report(samples, f"config {args.config} {args.set or ''}")
    if args.hues:
        hue_stats(samples, cfg)


if __name__ == "__main__":
    main()
