#!/usr/bin/env python3
"""
Turn the "UNO Card Recognition Software" Roboflow export (author PDE3821, CC BY 4.0;
54 colour+symbol classes, one card per image, 4-point polygon labels) into SYMBOL-only
crops for the Edge Impulse symbol model.

  python prepare_pde.py preview --data test_set --out preview/pde
  python prepare_pde.py crops   --data test_set --out crops_pde --per-symbol 100

Each crop is the polygon's axis-aligned bounding rectangle, padded by PAD per side,
kept at native size and only downscaled if the long side exceeds MAX_SIZE.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

SYMBOLS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
           "plus_two", "reverse", "skip", "plus_four", "wild_pick", "shuffle_hands")
SPECIAL = {"drawTwo": "plus_two", "wild_drawFour": "plus_four", "wild": "wild_pick"}
COLOURS = ("red", "yellow", "green", "blue")
PAD = 0.05
MAX_SIZE = 128
SOURCE = "pde3821"


def map_class(name):
    """'blue_drawTwo' -> ('blue', 'plus_two'); 'wild' -> (None, 'wild_pick'); else (None, None)."""
    if name in SPECIAL:
        return None, SPECIAL[name]
    colour, _, sym = name.partition("_")
    sym = SPECIAL.get(sym, sym)
    if colour in COLOURS and sym in SYMBOLS:
        return colour, sym
    return None, None


def iter_items(data_dir):
    """Yield (img_path, split, class_name, polygon Nx2 normalised) for every label line."""
    names = yaml.safe_load((data_dir / "data.yaml").read_text())["names"]
    for split in ("train", "valid", "test"):
        for img_path in sorted((data_dir / split / "images").glob("*.jpg")):
            lbl = data_dir / split / "labels" / (img_path.stem + ".txt")
            if not lbl.exists():
                continue
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                vals = list(map(float, p[1:]))
                if len(p) == 5:                       # plain box: xc yc w h -> 4 corners
                    xc, yc, w, h = vals
                    poly = np.array([[xc - w / 2, yc - h / 2], [xc + w / 2, yc + h / 2]])
                else:
                    poly = np.array(vals[: len(vals) // 2 * 2]).reshape(-1, 2)
                yield img_path, split, names[int(p[0])], poly


def crop_poly(img, poly, pad=PAD, max_size=MAX_SIZE):
    H, W = img.shape[:2]
    x1, y1 = poly.min(0) * [W, H]
    x2, y2 = poly.max(0) * [W, H]
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(int(round(x1 - pw)), 0), max(int(round(y1 - ph)), 0)
    x2, y2 = min(int(round(x2 + pw)), W), min(int(round(y2 + ph)), H)
    crop = img[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    if max(h, w) > max_size:
        s = max_size / max(h, w)
        crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))),
                          interpolation=cv2.INTER_AREA)
    return crop, (x1, y1, x2, y2)


def cmd_preview(args):
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_sym = defaultdict(lambda: defaultdict(list))
    unmapped = set()
    items = list(iter_items(data))
    random.Random(args.seed).shuffle(items)
    for img_path, split, name, poly in items:
        colour, sym = map_class(name)
        if sym is None:
            unmapped.add(name)
            continue
        if len(by_sym[sym][name]) < 4:
            crop, _ = crop_poly(cv2.imread(str(img_path)), poly)
            by_sym[sym][name].append(crop)
    for sym in SYMBOLS:
        if sym not in by_sym:
            print(f"{sym:<14} (no source class)")
            continue
        rows = []
        for name, crops in sorted(by_sym[sym].items()):
            tiles = [cv2.resize(c, (128, 128)) for c in crops]
            bar = np.full((128, 150, 3), 255, np.uint8)
            cv2.putText(bar, name, (4, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            rows.append(np.hstack([bar] + tiles))
        cv2.imwrite(str(out / f"{sym}.jpg"), np.vstack(rows))
        print(f"{sym:<14} <- {', '.join(sorted(by_sym[sym]))}")
    print("UNMAPPED:", sorted(unmapped) or "none")


def safe(s):
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)


def cmd_crops(args):
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(lambda: defaultdict(list))     # sym -> colour/None -> items
    skipped = defaultdict(int)
    for img_path, split, name, poly in iter_items(data):
        colour, sym = map_class(name)
        if sym is None:
            skipped[f"unmapped:{name}"] += 1
            continue
        groups[sym][colour or "black"].append((img_path, split, name, poly))
    rng = random.Random(args.seed)
    info, counts = [], {}
    for sym in SYMBOLS:
        if sym not in groups:
            continue
        # Spread across colours: round-robin over shuffled per-colour lists.
        pools = {c: rng.sample(v, len(v)) for c, v in sorted(groups[sym].items())}
        picked = []
        while len(picked) < args.per_symbol and any(pools.values()):
            for c in sorted(pools):
                if pools[c] and len(picked) < args.per_symbol:
                    picked.append(pools[c].pop())
        n = 0
        for img_path, split, name, poly in picked:
            img = cv2.imread(str(img_path))
            crop, (x1, y1, x2, y2) = crop_poly(img, poly, args.pad, args.max_size)
            if min(crop.shape[:2]) < args.min_size:
                skipped["too_small"] += 1
                continue
            fname = f"{sym}.pde_{n:04d}_{safe(img_path.stem)[:40]}.jpg"
            cv2.imwrite(str(out / fname), crop)
            info.append({"path": fname, "name": Path(fname).stem, "category": args.category,
                         "label": {"type": "label", "label": sym},
                         "metadata": {"source": SOURCE, "pde_class": name, "pde_split": split,
                                      "pde_image": img_path.name}})
            n += 1
        avail = sum(len(v) for v in groups[sym].values())
        counts[sym] = {"available": avail, "saved": n,
                       "by_colour": dict(sorted(defaultdict(int, {c: sum(1 for p in picked if map_class(p[2])[0] == (None if c == "black" else c)) for c in groups[sym]}).items()))}
        print(f"{sym:<14} available {avail:>4}  saved {n:>4}  {counts[sym]['by_colour']}")
    (out / "info.labels").write_text(json.dumps({"version": 1, "files": info}, indent=1))
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats).write_text(json.dumps({"counts": counts, "skipped": skipped,
                                            "pad": args.pad, "max_size": args.max_size,
                                            "per_symbol": args.per_symbol, "seed": args.seed},
                                           indent=1))
    print(f"saved {len(info)} crops; skipped {dict(skipped)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preview")
    p.add_argument("--data", default="test_set")
    p.add_argument("--out", default="preview/pde")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_preview)
    c = sub.add_parser("crops")
    c.add_argument("--data", default="test_set")
    c.add_argument("--out", default="crops_pde")
    c.add_argument("--per-symbol", type=int, default=100)
    c.add_argument("--pad", type=float, default=PAD)
    c.add_argument("--max-size", type=int, default=MAX_SIZE)
    c.add_argument("--min-size", type=int, default=16)
    c.add_argument("--category", default="training")
    c.add_argument("--stats", default="reports/pde_stats.json")
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(func=cmd_crops)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
