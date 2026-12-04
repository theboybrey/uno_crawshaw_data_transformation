#!/usr/bin/env python3
"""
Four public Roboflow UNO datasets in ext_real/ -> SYMBOL crops for the uno-symbol model.

  python tools/prepare_ext_real.py inspect            # identity, sizes, grayscale, file names, near-duplicates
  python tools/prepare_ext_real.py samples            # preview/ext_real/<ds>_samples.jpg (12 images with boxes)
  python tools/prepare_ext_real.py symbols            # preview/ext_real/<ds>/<symbol>.jpg (mapping check)
  python tools/prepare_ext_real.py crops [--only allal,whatsapp]   # crops_real/<ds>/ + info.labels

Crops: each mapped box (polygons -> bounding rectangle), PAD 0.05 per side, long side <= 320 px,
boxes < 24 px skipped, boxes overlapping another symbol box by > 10 % of their own area skipped,
at most 100 per symbol per dataset (seed 42). Uploaded as training with metadata source: <dataset>.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "ext_real"
DATASETS = ("allal", "hof", "visual_interface", "whatsapp")
SYMBOLS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
           "plus_two", "reverse", "skip", "plus_four", "wild_pick", "shuffle_hands")
DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
PAD, MAX_SIZE, MIN_SIZE, MAX_OVERLAP, CAP = 0.05, 320, 24, 0.10, 100
# Folder names do not match the sources; metadata `source` carries the true dataset.
SOURCE_TAG = {"whatsapp": "hof_university", "hof": "testing_autolabeling", "allal": "allal",
              "visual_interface": "visual_interfaces"}
CAPS = {"allal": 30}                                      # per symbol; default CAP
# Phone photos only (web/stock/product images, screenshots and renders dropped).
PHOTO_ONLY = {"visual_interface": ("IMG_",), "allal": ("IMG_", "PXL_")}
SYMBOLS_ONLY = {"visual_interface": ("plus_two", "reverse", "skip", "plus_four", "wild_pick")}
BORDER_MAX = {"hof": 0.03}           # drop boxes whose perimeter touches the image border more than this
FACE_CHECK = {"whatsapp"}            # drop crops in which OpenCV's face detector finds a face
MASK_OUTSIDE = {"whatsapp"}          # grey out pixels outside the card polygon
DROP_FILE = ROOT / "reports" / "ext_real_drop.json"   # crops dropped after visual review
_FACE = None


def has_face(crop_bgr, min_score=0.6):
    """OpenCV YuNet face detector (models_ext/face_detection_yunet_2023mar.onnx, from opencv_zoo).

    Also run on a 2x upscale so small partial faces at the crop edge are caught."""
    global _FACE
    if _FACE is None:
        _FACE = cv2.FaceDetectorYN.create(str(ROOT / "models_ext" / "face_detection_yunet_2023mar.onnx"),
                                          "", (320, 320), min_score, 0.3, 50)
    for f in (1, 2):
        im = cv2.resize(crop_bgr, None, fx=f, fy=f) if f != 1 else crop_bgr
        _FACE.setInputSize((im.shape[1], im.shape[0]))
        _, faces = _FACE.detect(im)
        if faces is not None and len(faces):
            return True
    return False


def border_touch(box, W, H, tol=2):
    """Fraction of the box perimeter lying on the image border."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    on = (w if y1 <= tol else 0) + (w if y2 >= H - tol else 0) + (h if x1 <= tol else 0) + (h if x2 >= W - tol else 0)
    return on / (2 * (w + h))


def map_class(ds, name):
    """Source class -> symbol, or None (colour-only / ambiguous / not a card symbol)."""
    n = name.strip().lower()
    if ds == "allal":
        m = re.fullmatch(r"num_(\d)", n)
        if m:
            return DIGITS[int(m.group(1))]
        return {"-2": "plus_two", "reverse": "reverse", "skip": "skip",
                "wild": "wild_pick", "wild-4": "plus_four"}.get(n)
    if ds == "hof":
        m = re.fullmatch(r"card_(\d)", n)
        if m:
            return DIGITS[int(m.group(1))]
        return {"2_plus_card": "plus_two", "4_plus_card": "plus_four", "reverse_card": "reverse",
                "skip_card": "skip", "wild_card": "wild_pick"}.get(n)
    if ds == "whatsapp":
        m = re.fullmatch(r"numbered-(\d)", n)
        if m:
            return DIGITS[int(m.group(1))]
        return {"draw 2 cards": "plus_two", "draw 4 cards": "plus_four", "reverse card": "reverse",
                "skip card": "skip", "wild color card": "wild_pick"}.get(n)
    if ds == "visual_interface":
        if "draw four wild -4 and wild-" in n:           # mixes +4 and wild in one class: ambiguous
            return None
        if "draw two" in n or "draw_2" in n:
            return "plus_two"
        if "reverse" in n:
            return "reverse"
        if "skip" in n:
            return "skip"
        if n == "draw_four":
            return "plus_four"
        if n in ("wild-card", "wild_card"):
            return "wild_pick"
        return None
    raise ValueError(ds)


def names(ds):
    return yaml.safe_load((EXT / ds / "data.yaml").read_text())["names"]


def boxes(ds):
    """Yield (img_path, split, [(class_name, x1, y1, x2, y2 normalised), ...]) per image."""
    nm = names(ds)
    for split in ("train", "valid", "test"):
        for img in sorted((EXT / ds / split / "images").glob("*")):
            lbl = EXT / ds / split / "labels" / (img.stem + ".txt")
            out = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if len(p) < 5:
                        continue
                    v = list(map(float, p[1:]))
                    if len(p) == 5:
                        xc, yc, w, h = v
                        out.append((nm[int(p[0])], xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2, None))
                    else:
                        a = np.array(v[: len(v) // 2 * 2]).reshape(-1, 2)
                        out.append((nm[int(p[0])], *a.min(0), *a.max(0), a))
            yield img, split, out


def dhash(img, n=8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).flatten()), 2)


def cmd_inspect(args):
    rng = random.Random(0)
    ref = {}
    for name, d in (("crawshaw", ROOT / "data" / "crawshaw"), ("pde3821", ROOT / "test_set")):
        files = [f for s in ("train", "valid", "test") for f in (d / s / "images").glob("*.jpg")]
        for f in rng.sample(files, min(600, len(files))):
            im = cv2.imread(str(f))
            if im is not None:
                ref[dhash(im)] = name
    print(f"reference hashes: {len(ref)} (sampled Crawshaw + PDE3821 images)")
    for ds in DATASETS:
        rf = (EXT / ds / "data.yaml").read_text()
        url = re.search(r"url:\s*(\S+)", rf)
        lic = re.search(r"license:\s*(.+)", rf)
        imgs = list(boxes(ds))
        sizes, gray, near = Counter(), 0, Counter()
        for img, _, _ in imgs[:: max(1, len(imgs) // 60)]:
            im = cv2.imread(str(img))
            sizes[f"{im.shape[1]}x{im.shape[0]}"] += 1
            b, g, r = (im[..., i].astype(int) for i in range(3))
            gray += int(np.abs(b - g).mean() < 1 and np.abs(g - r).mean() < 1)
            h = dhash(im)
            for rh, rn in ref.items():
                if bin(h ^ rh).count("1") <= 4:
                    near[rn] += 1
                    break
        prefixes = Counter(re.sub(r"[-_]?[0-9a-f]{6,}.*|_jpg\.rf\..*|\d+.*", "", i.name) or "(digits)"
                           for i, _, _ in imgs)
        cls = Counter(c for _, _, bb in imgs for c, *_ in bb)
        mapped = Counter(map_class(ds, c) for c in cls.elements())
        print(f"\n== {ds}: {len(imgs)} images, {sum(cls.values())} boxes; url {url.group(1) if url else '?'}; "
              f"licence {lic.group(1).strip() if lic else '?'}")
        print(f"   sizes (sample) {sizes.most_common(5)}; grayscale {gray}; near-dup of Crawshaw/PDE {dict(near)}")
        print(f"   file-name prefixes {prefixes.most_common(6)}")
        print(f"   unmapped classes {sorted(c for c in cls if map_class(ds, c) is None)}")
        print(f"   boxes per symbol {dict((k, v) for k, v in sorted(mapped.items(), key=lambda kv: str(kv[0])) if k)}")


def draw(img, bb, ds):
    H, W = img.shape[:2]
    out = img.copy()
    t = max(2, W // 300)
    for c, x1, y1, x2, y2, *_ in bb:
        sym = map_class(ds, c)
        col = (0, 200, 0) if sym else (0, 0, 255)
        cv2.rectangle(out, (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H)), col, t)
        cv2.putText(out, f"{c}", (int(x1 * W), max(int(y1 * H) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    W / 900, col, t)
    return out


def cmd_samples(args):
    out = ROOT / "preview" / "ext_real"
    out.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        imgs = list(boxes(ds))
        pick = random.Random(42).sample(imgs, min(12, len(imgs)))
        tiles = []
        for img, split, bb in pick:
            im = draw(cv2.imread(str(img)), bb, ds)
            im = cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA)
            cv2.putText(im, img.name[:34], (3, 296), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            tiles.append(im)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"{ds}_samples.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
        print(f"wrote preview/ext_real/{ds}_samples.jpg")


def candidates(ds):
    """All usable boxes: (symbol, class, img, split, (x1,y1,x2,y2) px, W, H) + skip counts."""
    out, skipped = [], Counter()
    for img, split, bb in boxes(ds):
        mapped = [b for b in bb if map_class(ds, b[0])]
        if not mapped:
            continue
        if ds in PHOTO_ONLY and not img.name.startswith(PHOTO_ONLY[ds]):
            skipped["not_phone_photo"] += len(mapped)
            continue
        W, H = imagesize(img)
        px = [(b[0], b[1] * W, b[2] * H, b[3] * W, b[4] * H) for b in mapped]
        polys = [None if b[5] is None else b[5] * [W, H] for b in mapped]
        for i, (c, x1, y1, x2, y2) in enumerate(px):
            w, h = x2 - x1, y2 - y1
            if min(w, h) < MIN_SIZE:
                skipped["too_small"] += 1
                continue
            area = w * h
            ov = 0.0
            for j, (_, a1, b1, a2, b2) in enumerate(px):
                if j != i:
                    iw, ih = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
                    if iw > 0 and ih > 0:
                        ov = max(ov, iw * ih / area)
            if ov > MAX_OVERLAP:
                skipped["overlap"] += 1
                continue
            if ds in BORDER_MAX and border_touch((x1, y1, x2, y2), W, H) > BORDER_MAX[ds]:
                skipped["cut_off_at_border"] += 1
                continue
            if ds in SYMBOLS_ONLY and map_class(ds, c) not in SYMBOLS_ONLY[ds]:
                skipped["symbol_not_used"] += 1
                continue
            out.append((map_class(ds, c), c, img, split, (x1, y1, x2, y2), W, H, polys[i]))
    return out, skipped


_SIZE = {}


def imagesize(p):
    if p not in _SIZE:
        im = cv2.imread(str(p))
        _SIZE[p] = (im.shape[1], im.shape[0])
    return _SIZE[p]


def crop(img, box, W, H, poly=None):
    """Padded box crop. With `poly` (card outline, px) everything outside the card is set to grey,
    so nothing behind the card (e.g. a face) stays in the crop."""
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * PAD, (y2 - y1) * PAD
    x1, y1 = max(int(round(x1 - pw)), 0), max(int(round(y1 - ph)), 0)
    x2, y2 = min(int(round(x2 + pw)), W), min(int(round(y2 + ph)), H)
    c = img[y1:y2, x1:x2].copy()
    if poly is not None:
        m = np.zeros(c.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(poly - [x1, y1]).astype(np.int32)], 255)
        c[m == 0] = 128
    h, w = c.shape[:2]
    if max(h, w) > MAX_SIZE:
        s = MAX_SIZE / max(h, w)
        c = cv2.resize(c, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return c


def pick(ds):
    cand, skipped = candidates(ds)
    by = defaultdict(list)
    for c in cand:
        by[c[0]].append(c)
    rng = random.Random(42)
    chosen = {}
    for sym in SYMBOLS:
        if sym in by:
            chosen[sym] = rng.sample(by[sym], min(CAPS.get(ds, CAP), len(by[sym])))
    return chosen, {s: len(v) for s, v in by.items()}, skipped


def cmd_symbols(args):
    for ds in DATASETS:
        out = ROOT / "preview" / "ext_real" / ds
        out.mkdir(parents=True, exist_ok=True)
        chosen, avail, skipped = pick(ds)
        for sym, items in chosen.items():
            tiles = []
            for s, c, img, split, box, W, H, poly in items[:24]:
                cr = crop(cv2.imread(str(img)), box, W, H, poly if ds in MASK_OUTSIDE else None)
                t = cv2.resize(cr, (110, 150))
                tiles.append(t)
            while len(tiles) % 8:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out / f"{sym}.jpg"), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
        # one overview sheet: 6 crops per symbol, one row per symbol
        rows = []
        for sym in SYMBOLS:
            items = chosen.get(sym, [])[:8]
            t = [cv2.resize(crop(cv2.imread(str(i[2])), i[4], i[5], i[6], i[7] if ds in MASK_OUTSIDE else None),
                            (80, 110)) for i in items]
            t += [np.zeros((110, 80, 3), np.uint8)] * (8 - len(t))
            bar = np.full((110, 110, 3), 255, np.uint8)
            cv2.putText(bar, sym, (3, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            rows.append(np.hstack([bar] + t))
        cv2.imwrite(str(ROOT / "preview" / "ext_real" / f"{ds}_symbols.jpg"), np.vstack(rows))
        print(f"{ds}: usable boxes per symbol {avail}; skipped {dict(skipped)}")


def cmd_crops(args):
    only = args.only.split(",") if args.only else DATASETS
    stats = {}
    for ds in only:
        out = ROOT / "crops_real" / ds
        out.mkdir(parents=True, exist_ok=True)
        chosen, avail, skipped = pick(ds)
        drop = set(json.loads(DROP_FILE.read_text()).get(ds, [])) if DROP_FILE.exists() else set()
        for f in out.glob("*.jpg"):
            f.unlink()                                   # generated files only; rebuilt below
        info, n = [], Counter()
        for sym, items in chosen.items():
            for k, (s, c, img, split, box, W, H, poly) in enumerate(items):
                fn = f"{sym}.{ds}_{k:03d}_{re.sub(r'[^A-Za-z0-9_-]', '_', img.stem)[:40]}.jpg"
                if fn in drop:
                    skipped["dropped_after_review"] += 1
                    continue
                cr = crop(cv2.imread(str(img)), box, W, H, poly if ds in MASK_OUTSIDE else None)
                if ds in FACE_CHECK and has_face(cr):
                    skipped["face_in_crop"] += 1
                    continue
                cv2.imwrite(str(out / fn), cr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                info.append({"path": fn, "name": fn[:-4], "category": "training",
                             "label": {"type": "label", "label": sym},
                             "metadata": {"source": SOURCE_TAG[ds], "src_folder": f"ext_real/{ds}", "src_class": c,
                                          "src_split": split, "src_image": img.name}})
                n[sym] += 1
        (out / "info.labels").write_text(json.dumps({"version": 1, "files": info}, indent=1))
        stats[ds] = {"saved": dict(n), "available": avail, "skipped": dict(skipped)}
        print(f"{ds}: saved {sum(n.values())} {dict(n)}; skipped {dict(skipped)}")
        tiles = []
        for i, e in enumerate(info):
            t = cv2.resize(cv2.imread(str(out / e["path"])), (90, 120))
            cv2.putText(t, str(i), (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
            cv2.putText(t, str(i), (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            cv2.putText(t, e["label"]["label"][:9], (2, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 2)
            cv2.putText(t, e["label"]["label"][:9], (2, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
            tiles.append(t)
        sheet_dir = ROOT / "preview" / "ext_real" / "crops"
        sheet_dir.mkdir(parents=True, exist_ok=True)
        for pg in range(0, len(tiles), 120):
            page = tiles[pg:pg + 120]
            while len(page) % 12:
                page.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(sheet_dir / f"{ds}_{pg // 120:02d}.jpg"),
                        np.vstack([np.hstack(page[i:i + 12]) for i in range(0, len(page), 12)]))
    (ROOT / "reports" / "ext_real_stats.json").write_text(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect").set_defaults(func=cmd_inspect)
    sub.add_parser("samples").set_defaults(func=cmd_samples)
    sub.add_parser("symbols").set_defaults(func=cmd_symbols)
    c = sub.add_parser("crops")
    c.add_argument("--only", default="")
    c.set_defaults(func=cmd_crops)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
