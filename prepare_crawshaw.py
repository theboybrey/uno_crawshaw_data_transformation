#!/usr/bin/env python3
"""
Turn the Crawshaw UNO dataset (Roboflow, YOLO export) into labeled crops for an
Edge Impulse image-classification project, adding a colour label to each crop.

Output file names follow Edge Impulse's "label.anything.jpg" convention, so the
uploader reads the label from the file name.

STEP 0  Export your Roboflow fork as "YOLOv8" (or YOLOv5/v11; same layout) and unzip it:
            data/crawshaw/
              data.yaml
              train/images/*.jpg   train/labels/*.txt
              valid/...            test/...

STEP 1  Check what each class ID really is (IDs are just numbers in this dataset):
            python prepare_crawshaw.py preview --data data/crawshaw --out preview
        Open preview/class_<id>.jpg and fill in ID_TO_SYMBOL below.

STEP 2  Pick the crop padding and colour thresholds:
            python prepare_crawshaw.py padcheck --data data/crawshaw --pads 0.10 0.25 0.40
            python prepare_crawshaw.py huehist  --data data/crawshaw --n 500
        Set PAD and HUE_RANGES below from what they show.

STEP 3  Crop, colour-label and rename:
            python prepare_crawshaw.py crops --data data/crawshaw --out crops --per-class 80
        Crops whose colour the script is unsure of go to crops/_review/ for you to check.

STEP 4  Upload to Edge Impulse (npm install -g edge-impulse-cli):
            edge-impulse-uploader --api-key ei_XXXX --category split crops/*.jpg

Requires: pip install -r requirements.txt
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

# ---------------------------------------------------------------------------
# 1. CLASS-ID -> SYMBOL MAP.
#    Values must match the symbol part of YOUR Edge Impulse labels.
#    Verified by eye from preview/class_<id>.jpg (2026-12-03).
#    The label-file IDs are indices into data.yaml `names`, which Roboflow sorted
#    as strings: ['0','1','10','11','12','13','14','2',...,'9']. So ID 2 is the
#    original Crawshaw class "10" (+4), and the digits 2-9 sit at IDs 7-14.
#    Set an ID to None to skip that class.
# ---------------------------------------------------------------------------
ID_TO_SYMBOL = {
    0: "zero",         # yaml "0"
    1: "one",          # yaml "1"
    2: "plus_four",    # yaml "10"  black card, "+4"
    3: "plus_two",     # yaml "11"  coloured, "+2"
    4: "reverse",      # yaml "12"  two arrows
    5: "skip",         # yaml "13"  circle with slash
    6: "wild",         # yaml "14"  black card, 4-colour oval
    7: "two",          # yaml "2"
    8: "three",        # yaml "3"
    9: "four",         # yaml "4"
    10: "five",        # yaml "5"
    11: "six",         # yaml "6"   underlined
    12: "seven",       # yaml "7"
    13: "eight",       # yaml "8"
    14: "nine",        # yaml "9"   underlined
}

# Symbols that are black (no colour). Map them straight to your EI label names.
WILD_LABELS = {
    "plus_four": "plus_four",
    "wild": "wild_pick",
}

# ---------------------------------------------------------------------------
# 2. COLOUR DETECTION (OpenCV HSV: H 0-179, S/V 0-255).
#    Set HUE_RANGES from the valleys `huehist` reports (reports/hue_histogram.png).
#    The ranges should tile the whole hue circle, so every coloured pixel votes.
# ---------------------------------------------------------------------------
#    From `huehist --n 500 --seed 42` at PAD 0.10, MIN_SAT 60 (2026-12-03):
#      peaks   red 2, yellow 20, green 40, blue 116
#      valleys 11 (red|yellow), 29 (yellow|green), 77 (green|blue), 147 (blue|red)
#    Each valley hue goes to the colour above it. 77 and 147 are the middles of
#    empty stretches of the histogram, so their exact position barely matters.
HUE_RANGES = {
    "red":    [(0, 10), (147, 179)],
    "yellow": [(11, 28)],
    "green":  [(29, 76)],
    "blue":   [(77, 146)],
}
MIN_SAT, MIN_VAL = 60, 70      # "coloured" pixel; 90 dropped 65% of the pale blue (median S 80)
MIN_COLOURED_FRAC = 0.05       # below this, no colour can be read (-> review). Was 0.15, which
                               # sent pale-blue skip cards (mostly white circle) to review.
MIN_WINNER_SHARE = 0.60        # winning colour must own 60% of coloured pixels

# Olive-green / orange-yellow tie-break. Some green 2s and 3s are a dark olive whose
# hue (21-34) straddles the yellow|green valley, but they are far darker than any
# yellow card. If yellow+green pixels together win and their median V is below this,
# the crop is green. Set from the crop-level V valley `huehist` prints (2nd panel).
OLIVE_MAX_VAL = 137             # huehist panel 2 valley, 6463 yellow-side crops

PAD = 0.10                     # per-side padding; 0.25+ pulls in neighbouring corners (padcheck, 2026-12-03)
MAX_OVERLAP = 0.10             # drop a box if another box in the image covers >10% of its padded crop
MAX_SIZE = 64                  # crops are saved at native size, downscaled only if larger
IMG_EXTS = (".jpg", ".jpeg", ".png")


def detect_colour(bgr):
    """Return (colour, confidence). colour is red/yellow/green/blue/black."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    coloured = (s >= MIN_SAT) & (v >= MIN_VAL)
    frac = coloured.mean()
    if frac < MIN_COLOURED_FRAC:
        return "black", 1.0 - frac
    hues, vals = h[coloured], v[coloured]
    masks = {c: hue_mask(hues, c) for c in HUE_RANGES}
    counts = {c: int(m.sum()) for c, m in masks.items()}
    total = max(sum(counts.values()), 1)
    best = max(counts, key=counts.get)
    if best in ("yellow", "green"):
        yg = masks["yellow"] | masks["green"]
        if np.median(vals[yg]) < OLIVE_MAX_VAL:
            return "green", yg.sum() / total
    return best, counts[best] / total


def hue_mask(hues, colour):
    m = np.zeros(hues.shape, bool)
    for lo, hi in HUE_RANGES[colour]:
        m |= (hues >= lo) & (hues <= hi)
    return m


def iter_labels(data_dir):
    """Yield (image_path, split, [(class_id, (xc, yc, w, h)), ...]) per image.
    Reads label files only; images are loaded by the caller when needed."""
    for split in ("train", "valid", "test"):
        img_dir = data_dir / split / "images"
        lbl_dir = data_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                continue
            boxes = []
            for line in lbl_path.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                boxes.append((int(float(parts[0])), tuple(map(float, parts[1:5]))))
            if boxes:
                yield img_path, split, boxes


def box_rect(box, W, H, pad):
    """YOLO-normalised box -> padded pixel rect (x1, y1, x2, y2), clipped to the image."""
    xc, yc, bw, bh = box
    bw, bh = bw * (1 + 2 * pad), bh * (1 + 2 * pad)
    x1 = max(int(round((xc - bw / 2) * W)), 0)
    y1 = max(int(round((yc - bh / 2) * H)), 0)
    x2 = min(int(round((xc + bw / 2) * W)), W)
    y2 = min(int(round((yc + bh / 2) * H)), H)
    return x1, y1, x2, y2


def limit_size(crop, max_size=MAX_SIZE):
    """Keep native resolution; only shrink (INTER_AREA) if the long side exceeds max_size."""
    h, w = crop.shape[:2]
    if max(h, w) <= max_size:
        return crop
    s = max_size / max(h, w)
    return cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def max_overlap(rects, i):
    """Largest fraction of rects[i]'s padded area covered by any other (unpadded) box."""
    x1, y1, x2, y2 = rects[i][0]
    area = max((x2 - x1) * (y2 - y1), 1)
    best = 0.0
    for j, (_, (u1, v1, u2, v2)) in enumerate(rects):
        if j != i:
            ov = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
            best = max(best, ov / area)
    return best


def iter_crops(data_dir, pad, items=None, with_overlap=False):
    """Yield (crop, img_path, split, cid, rect), plus the box's max overlap with the other
    boxes in its image if with_overlap. `items` optionally restricts to a list of
    (img_path, split, boxes) from iter_labels."""
    for img_path, split, boxes in (items if items is not None else iter_labels(data_dir)):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        rects = [(box_rect(b, W, H, pad), box_rect(b, W, H, 0.0)) for _, b in boxes]
        for i, (cid, box) in enumerate(boxes):
            x1, y1, x2, y2 = rects[i][0]
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            res = (img[y1:y2, x1:x2], img_path, split, cid, (x1, y1, x2, y2))
            yield res + (max_overlap(rects, i),) if with_overlap else res


def contact_sheet(crops, cols=4, cell=96, caption=None):
    """Tile crops into a grid for viewing. Enlargement here is for display only."""
    tiles = [cv2.resize(c, (cell, cell), interpolation=cv2.INTER_NEAREST) for c in crops]
    while len(tiles) % cols or not tiles:
        tiles.append(np.zeros((cell, cell, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    if caption:
        bar = np.full((24, sheet.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, caption, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        sheet = np.vstack([bar, sheet])
    return sheet


def class_names(data_dir):
    y = data_dir / "data.yaml"
    if y.exists():
        names = yaml.safe_load(y.read_text()).get("names", [])
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {i: str(n) for i, n in enumerate(names)}
    return {}


def cmd_preview(args):
    """Save one contact sheet of 16 crops per class ID, to verify ID_TO_SYMBOL."""
    data_dir, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = class_names(data_dir)
    samples = defaultdict(list)
    for crop, _, _, cid, _ in iter_crops(data_dir, args.pad):
        if len(samples[cid]) < 16:
            samples[cid].append(crop)
        if len(samples) >= 15 and all(len(v) >= 16 for v in samples.values()):
            break
    for cid, crops in sorted(samples.items()):
        cv2.imwrite(str(out / f"class_{cid}.jpg"), contact_sheet(crops))
        print(f"class_{cid}.jpg  (yaml name: {names.get(cid, '?')}, "
              f"currently mapped to: {ID_TO_SYMBOL.get(cid)})")
    print(f"\nOpen the sheets in {out}/ and fix ID_TO_SYMBOL if any mapping is wrong.")


def cmd_padcheck(args):
    """Same boxes cropped at several PAD values, one sheet per value, plus overlays."""
    data_dir, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = list(iter_labels(data_dir))
    rng = random.Random(args.seed)
    chosen = rng.sample(items, args.images)
    for pad in args.pads:
        crops = [c for c, *_ in iter_crops(data_dir, pad, chosen)]
        sizes = [max(c.shape[:2]) for c in crops]
        name = out / f"pad_{pad:.2f}.jpg"
        cv2.imwrite(str(name), contact_sheet(crops, cols=6, cell=96,
                                             caption=f"PAD={pad:.2f}  native {min(sizes)}-{max(sizes)} px"))
        print(f"{name}  ({len(crops)} crops, native long side {min(sizes)}-{max(sizes)} px, "
              f"median {int(np.median(sizes))})")
    # Full images with every PAD's rectangle drawn, to see how close neighbours are.
    colours = [(0, 255, 0), (0, 200, 255), (0, 0, 255), (255, 0, 255)]
    overlays = []
    for img_path, _, boxes in chosen[:6]:
        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]
        for i, pad in enumerate(args.pads):
            for _, box in boxes:
                x1, y1, x2, y2 = box_rect(box, W, H, pad)
                cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), colours[i % 4], 1)
        overlays.append(cv2.resize(img, (312, 312)))
    rows = [np.hstack(overlays[i:i + 3]) for i in range(0, len(overlays), 3)]
    cv2.imwrite(str(out / "pad_overlay.jpg"), np.vstack(rows))
    print(f"{out / 'pad_overlay.jpg'}  (green/orange/red = pads {args.pads})")


def circular_smooth(hist, sigma):
    k = np.arange(-3 * sigma, 3 * sigma + 1)
    kern = np.exp(-k ** 2 / (2 * sigma ** 2))
    kern /= kern.sum()
    padded = np.concatenate([hist[-len(k):], hist, hist[:len(k)]])
    return np.convolve(padded, kern, mode="same")[len(k):-len(k)]


def cmd_huehist(args):
    """Histogram of coloured-pixel hues over N random coloured-card crops; find the
    4 peaks and the valleys between them, and suggest HUE_RANGES."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_dir, out = Path(args.data), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    black_ids = {cid for cid, s in ID_TO_SYMBOL.items() if s in WILD_LABELS or s is None}
    pool = [(p, sp, cid, box) for p, sp, boxes in iter_labels(data_dir)
            for cid, box in boxes if cid not in black_ids]
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    picked = pool[:max(args.n, args.n_val)] if args.n_val > 0 else pool
    hue_set = {(str(p), box) for p, _, _, box in picked[:args.n]}
    by_img = defaultdict(list)
    for p, sp, cid, box in picked:
        by_img[(p, sp)].append((cid, box))
    hues, sats, crop_hv = [], [], []
    for p, sp, boxes in [(p, sp, b) for (p, sp), b in by_img.items()]:
        for (cid, box), (crop, *_) in zip(boxes, iter_crops(data_dir, args.pad, [(p, sp, boxes)])):
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            m = (hsv[:, 1] >= MIN_SAT) & (hsv[:, 2] >= MIN_VAL)
            if (str(p), box) in hue_set:
                sats.append(hsv[hsv[:, 2] >= MIN_VAL, 1])
                hues.append(hsv[m, 0])
            # crop-level: median hue and V of its yellow+green pixels
            yg = m & (hsv[:, 0] >= HUE_RANGES["yellow"][0][0]) & (hsv[:, 0] <= HUE_RANGES["green"][0][1])
            if yg.sum() >= 20 and yg.sum() >= 0.6 * m.sum():
                crop_hv.append((np.median(hsv[yg, 0]), np.median(hsv[yg, 2])))
    hues = np.concatenate(hues)
    hist = np.bincount(hues, minlength=180)[:180].astype(float)
    sm = circular_smooth(hist, args.sigma)

    # The 4 highest local maxima at least 15 hue steps apart (circular).
    is_max = [i for i in range(180) if sm[i] >= sm[i - 1] and sm[i] >= sm[(i + 1) % 180]]
    peaks = []
    for i in sorted(is_max, key=lambda i: -sm[i]):
        if all(min(abs(i - p), 180 - abs(i - p)) >= 15 for p in peaks):
            peaks.append(i)
        if len(peaks) == 4:
            break
    peaks.sort()
    # Valley = minimum of the smoothed histogram on the arc between consecutive peaks.
    # If the minimum is a flat plateau (an empty stretch), take the plateau's middle.
    def valley(a, b):
        arc = list(range(a, b + 1))
        lo = min(sm[i % 180] for i in arc)
        flat = [i for i in arc if sm[i % 180] <= lo + 1e-3 * sm.max()]
        return flat[len(flat) // 2] % 180
    valleys = [valley(a, b) for a, b in zip(peaks, peaks[1:] + [peaks[0] + 180])]

    # Panel 2: among crops the hue valley calls yellow (median yellow+green hue below
    # the yellow|green valley), crop brightness is bimodal: dark olive green vs yellow.
    yg_valley = valleys[1] if len(valleys) > 1 else 29
    crop_hv = np.array(crop_hv)
    yv = crop_hv[crop_hv[:, 0] < yg_valley, 1]
    vbins = np.arange(0, 261, 5)
    vhist, _ = np.histogram(yv, bins=vbins)
    k = np.exp(-np.arange(-6, 7) ** 2 / (2 * 2 ** 2)); k /= k.sum()
    vsm = np.convolve(vhist.astype(float), k, mode="same")
    centres = vbins[:-1] + 2.5
    win = (centres >= 90) & (centres <= 200)
    v_valley = int(centres[win][np.argmin(vsm[win])])

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 7.5))
    bar_colours = [matplotlib.colors.hsv_to_rgb((i / 180, 0.8, 0.9)) for i in range(180)]
    ax.bar(range(180), hist, width=1.0, color=bar_colours, alpha=0.6, label="raw")
    ax.plot(range(180), sm, "k-", lw=1.2, label=f"smoothed (sigma={args.sigma})")
    for p in peaks:
        ax.axvline(p, color="k", ls=":", lw=0.8)
        ax.text(p, sm.max() * 1.02, f"peak {p}", ha="center", fontsize=8)
    for v in valleys:
        ax.axvline(v, color="r", ls="--", lw=1)
        ax.text(v, sm.max() * 0.9, f"valley {v}", ha="center", fontsize=8, color="r",
                bbox=dict(fc="white", ec="none", alpha=0.8))
    ax.set_xlim(0, 179)
    ax.set_xlabel("OpenCV hue (0-179)")
    ax.set_ylabel("pixel count")
    ax.set_title(f"Hue of coloured pixels (S>={MIN_SAT}, V>={MIN_VAL}) in {args.n} "
                 f"random coloured-card crops, PAD={args.pad}")
    ax.legend(loc="upper right")
    ax2.bar(centres, vhist, width=5, color="#b8a032", alpha=0.7, label="crops")
    ax2.plot(centres, vsm, "k-", lw=1.2, label="smoothed")
    ax2.axvline(v_valley, color="r", ls="--", lw=1)
    ax2.text(v_valley, vsm.max() * 0.9, f"valley {v_valley}", ha="center", fontsize=8, color="r",
             bbox=dict(fc="white", ec="none", alpha=0.8))
    ax2.set_yscale("symlog", linthresh=10)
    ax2.set_xlim(60, 260)
    ax2.set_xlabel("median V of the crop's yellow+green pixels")
    ax2.set_ylabel("crops (symlog)")
    ax2.set_title(f"Olive-green vs yellow: {len(yv)} of {len(crop_hv)} yellow/green-dominated crops with "
                  f"median hue < {yg_valley}")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=120)

    print(f"{args.n} crops, {len(hues)} coloured pixels -> {out}")
    print("peaks  :", peaks)
    print("valleys:", valleys)
    for a, b in zip(peaks, peaks[1:] + [peaks[0] + 180]):
        v = valley(a, b)
        print(f"  {a:>3} -> {b % 180:>3}: valley at {v}, depth {sm[v] / min(sm[a], sm[b % 180]):.3f} "
              f"of the lower peak")
    allsat = np.concatenate(sats)
    print("saturation (V>=MIN_VAL) percentiles 10/25/50/75/90:",
          np.percentile(allsat, [10, 25, 50, 75, 90]).astype(int).tolist())
    print(f"olive/yellow brightness valley (crop median V, {len(yv)} crops): {v_valley}  "
          f"-> crops below: {(yv < v_valley).sum()}, above: {(yv >= v_valley).sum()}")


def safe(s):
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)


def cmd_crops(args):
    data_dir, out = Path(args.data), Path(args.out)
    review = out / "_review"
    out.mkdir(parents=True, exist_ok=True)
    review.mkdir(exist_ok=True)

    # Label every box, then split into kept / occluded before sampling.
    buckets = defaultdict(list)             # label -> [(crop, tag)] after the occlusion filter
    before = defaultdict(int)               # label -> boxes before the occlusion filter
    unsure, n_boxes, n_images, n_occluded, n_unsure_occluded = [], 0, set(), 0, 0
    for crop, img_path, split, cid, (x1, y1, x2, y2), ov in iter_crops(
            data_dir, args.pad, with_overlap=True):
        n_boxes += 1
        n_images.add(img_path)
        symbol = ID_TO_SYMBOL.get(cid)
        if symbol is None:
            continue
        crop = limit_size(crop, args.max_size)
        tag = f"{safe(img_path.stem)}_{x1}_{y1}"
        meta = {"source": "crawshaw", "crawshaw_split": split, "crawshaw_image": img_path.name,
                "crawshaw_class_id": str(cid)}
        if symbol in WILD_LABELS:
            label = WILD_LABELS[symbol]
        else:
            colour, conf = detect_colour(crop)
            label = None if colour == "black" or conf < MIN_WINNER_SHARE else f"{colour}_{symbol}"
        occluded = ov > args.max_overlap
        if label is None:
            if occluded:
                n_unsure_occluded += 1
            else:
                unsure.append((crop, f"{symbol}_guess-{colour}_{conf:.2f}_{tag}"))
            continue
        before[label] += 1
        if occluded:
            n_occluded += 1
            continue
        meta["colour_rule"] = "fixed" if symbol in WILD_LABELS else "hsv"
        buckets[label].append((crop, tag, meta))

    rng = random.Random(args.seed)
    total, rows, info = 0, [], []
    print(f"{'label':<20} {'boxes':>6} {'after filter':>13} {'saved':>6}")
    for label in sorted(before):
        items = buckets.get(label, [])
        rng.shuffle(items)
        keep = items[: args.per_class] if args.per_class > 0 else items
        for i, (crop, tag, meta) in enumerate(keep):
            fname = f"{label}.crawshaw_{i:04d}_{tag}.jpg"
            cv2.imwrite(str(out / fname), crop)
            info.append({"path": fname, "name": Path(fname).stem, "category": args.category,
                         "label": {"type": "label", "label": label}, "metadata": meta})
        total += len(keep)
        rows.append({"label": label, "boxes": before[label], "after_filter": len(items),
                     "saved": len(keep)})
        print(f"{label:<20} {before[label]:>6} {len(items):>13} {len(keep):>6}")

    # Edge Impulse info file: explicit category, sample name and metadata per crop.
    (out / "info.labels").write_text(json.dumps({"version": 1, "files": info}, indent=1))

    rng.shuffle(unsure)
    n_review = len(unsure) if args.max_review <= 0 else min(len(unsure), args.max_review)
    for crop, name in unsure[:n_review]:
        cv2.imwrite(str(review / f"{name}.jpg"), crop)

    stats = {"images": len(n_images), "boxes": n_boxes, "pad": args.pad,
             "max_overlap": args.max_overlap, "per_class": args.per_class,
             "occluded_dropped": n_occluded + n_unsure_occluded,
             "occluded_dropped_unclear_colour": n_unsure_occluded,
             "unclear_colour_unoccluded": len(unsure), "written_to_review": n_review,
             "saved": total, "labels": rows}
    if args.stats:
        Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stats).write_text(json.dumps(stats, indent=1))
    print(f"\n{len(n_images)} images, {n_boxes} boxes. Occlusion filter (>{args.max_overlap:.0%}) "
          f"dropped {stats['occluded_dropped']}.")
    print(f"Saved {total} crops in {out}/")
    print(f"{len(unsure)} unoccluded crops had an unclear colour; {n_review} written to {review}/ "
          f"(not uploaded).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preview", help="contact sheet per class ID")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="preview")
    p.add_argument("--pad", type=float, default=PAD)
    p.set_defaults(func=cmd_preview)

    k = sub.add_parser("padcheck", help="compare crop padding values on the same boxes")
    k.add_argument("--data", required=True)
    k.add_argument("--out", default="preview/padcheck")
    k.add_argument("--pads", type=float, nargs="+", default=[0.10, 0.25, 0.40])
    k.add_argument("--images", type=int, default=8, help="random images to sample (3 boxes each)")
    k.add_argument("--seed", type=int, default=7)
    k.set_defaults(func=cmd_padcheck)

    h = sub.add_parser("huehist", help="hue histogram of coloured pixels, suggests HUE_RANGES")
    h.add_argument("--data", required=True)
    h.add_argument("--out", default="reports/hue_histogram.png")
    h.add_argument("--n", type=int, default=500, help="random coloured-card crops to sample")
    h.add_argument("--n-val", type=int, default=0,
                   help="crops for the olive/yellow V panel (0 = every coloured box)")
    h.add_argument("--pad", type=float, default=PAD)
    h.add_argument("--sigma", type=int, default=2, help="smoothing (hue steps) before peak finding")
    h.add_argument("--seed", type=int, default=42)
    h.set_defaults(func=cmd_huehist)

    c = sub.add_parser("crops", help="crop, colour-label, rename")
    c.add_argument("--data", required=True)
    c.add_argument("--out", default="crops")
    c.add_argument("--per-class", type=int, default=80, help="max crops per label (0 = all)")
    c.add_argument("--pad", type=float, default=PAD)
    c.add_argument("--max-size", type=int, default=MAX_SIZE, help="downscale crops larger than this")
    c.add_argument("--max-overlap", type=float, default=MAX_OVERLAP,
                   help="drop boxes overlapped by another box by more than this fraction")
    c.add_argument("--max-review", type=int, default=0, help="cap on _review crops (0 = all)")
    c.add_argument("--stats", default="reports/crops_stats.json", help="write run counts here")
    c.add_argument("--category", default="training",
                   help="Edge Impulse category written to info.labels (training/testing/split)")
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(func=cmd_crops)

    for sp in (h, c):
        sp.add_argument("--min-sat", type=int, default=None, help="override MIN_SAT")
    args = ap.parse_args()
    if getattr(args, "min_sat", None) is not None:
        globals()["MIN_SAT"] = args.min_sat
    args.func(args)


if __name__ == "__main__":
    main()
