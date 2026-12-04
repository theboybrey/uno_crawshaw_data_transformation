#!/usr/bin/env python3
"""
Copy-paste synthesis from my own TRAINING photos (never DEV or test) for the uno-symbol model.

  python tools/synth_own.py cutout              # synth/cutouts/<id>.png (RGBA) + synth/cutouts.json
  python tools/synth_own.py sheet --n 30        # synth/cutout_sheet.jpg: photo | mask | cutout
  python tools/synth_own.py textures            # download DTD into textures/ (once)
  python tools/synth_own.py compose --per-symbol 150   # synth/composites/ + info.labels

Sources: aug/own_train_orig/ (the 233 non-DEV own training photos, see tools/make_aug.py) with
labels from aug/rot180/info.labels. Cutout: largest bright, card-shaped region (Otsu on
brightness, closing, convex hull), GrabCut seeded from that region when the contour check fails.
"""
import argparse
import json
import math
import random
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ORIG = ROOT / "aug" / "own_train_orig"
SYNTH = ROOT / "synth"
CUT = SYNTH / "cutouts"
TEX = ROOT / "textures"
DTD_URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"


def sources():
    files = json.loads((ROOT / "aug" / "rot180" / "info.labels").read_text())["files"]
    return [(e["metadata"]["orig_id"], e["label"]["label"]) for e in files]


# ---------------------------------------------------------------- cutout
def card_quality(mask):
    """Return (ok, reason, stats) for a candidate card mask."""
    H, W = mask.shape
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False, "empty", {}
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c) / (H * W)
    hull = cv2.convexHull(c)
    solidity = cv2.contourArea(c) / max(cv2.contourArea(hull), 1)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    aspect = max(rw, rh) / max(min(rw, rh), 1)
    st = {"area": round(area, 3), "solidity": round(solidity, 3), "aspect": round(aspect, 2)}
    if not 0.08 <= area <= 0.92:
        return False, "area", st
    if solidity < 0.90:
        return False, "solidity", st
    if not 1.15 <= aspect <= 2.2:
        return False, "aspect", st
    return True, "ok", st


def hull_mask(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    if cnts:
        cv2.fillPoly(out, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 255)
    return out


def contour_cut(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = cv2.GaussianBlur(hsv[..., 2], (5, 5), 0)
    _, m = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros_like(m)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return hull_mask(((lab == big) * 255).astype(np.uint8))


def grabcut(img, seed):
    H, W = img.shape[:2]
    gc = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    if seed.any():
        ys, xs = np.nonzero(seed)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        gc[y1:y2 + 1, x1:x2 + 1] = cv2.GC_PR_FGD
        inner = cv2.erode(seed, np.ones((25, 25), np.uint8))
        gc[inner > 0] = cv2.GC_FGD
    else:
        gc[H // 8:H * 7 // 8, W // 8:W * 7 // 8] = cv2.GC_PR_FGD
    gc[:4, :] = gc[-4:, :] = cv2.GC_BGD
    gc[:, :4] = gc[:, -4:] = cv2.GC_BGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bg, fg, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.zeros((H, W), np.uint8)
    m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return hull_mask(m)


def cmd_cutout(args):
    CUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for sid, lab in sources():
        img = cv2.imread(str(ORIG / f"{sid}.jpg"))
        m = contour_cut(img)
        ok, why, st = card_quality(m)
        method = "contour"
        if not ok:
            m2 = grabcut(img, m)
            ok2, why2, st2 = card_quality(m2)
            if ok2 or why2 != "empty":
                m, ok, why, st, method = m2, ok2, why2, st2, "grabcut"
        m = cv2.GaussianBlur(m, (3, 3), 0)                       # soft 1-px edge
        ys, xs = np.nonzero(m)
        if len(xs):
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            rgba = np.dstack([img, m])[y1:y2, x1:x2]
            cv2.imwrite(str(CUT / f"{sid}.png"), rgba)
            cv2.imwrite(str(CUT / f"{sid}_mask.png"), m)
        meta[sid] = {"label": lab, "method": method, "ok": ok, "reason": why, **st}
    (SYNTH / "cutouts.json").write_text(json.dumps(meta, indent=1))
    c = Counter((v["method"], v["ok"]) for v in meta.values())
    print(f"{len(meta)} photos: {dict(c)}")
    print("auto-check failures:", {k: v["reason"] for k, v in meta.items() if not v["ok"]})


def cmd_sheet(args):
    meta = json.loads((SYNTH / "cutouts.json").read_text())
    ids = sorted(meta)
    rng = random.Random(args.seed)
    pick = rng.sample(ids, min(args.n, len(ids))) if not args.ids else args.ids.split(",")
    tiles = []
    for sid in pick:
        img = cv2.imread(str(ORIG / f"{sid}.jpg"))
        m = cv2.imread(str(CUT / f"{sid}_mask.png"), 0)
        if m is None:
            m = np.zeros(img.shape[:2], np.uint8)
        over = img.copy()
        cnts, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cnts, -1, (0, 255, 0), 4)
        cut = (img * (m[..., None] / 255.0) + 255 * (1 - m[..., None] / 255.0)).astype(np.uint8)
        row = [cv2.resize(x, (170, 170)) for x in (over, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), cut)]
        t = np.hstack(row)
        info = meta[sid]
        txt = f"{len(tiles)+1}:{sid[-4:]} {info['label']} {info['method'][:4]}{'' if info['ok'] else ' FAIL'}"
        cv2.rectangle(t, (0, 0), (510, 18), (255, 255, 255), -1)
        cv2.putText(t, txt, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200) if not info["ok"] else (0, 0, 0), 1)
        tiles.append(cv2.copyMakeBorder(t, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(90, 90, 90)))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {out} ({len(pick)} cutouts)")


# ---------------------------------------------------------------- backgrounds
def cmd_textures(args):
    TEX.mkdir(parents=True, exist_ok=True)
    tgz = TEX / "dtd.tar.gz"
    if not (TEX / "dtd").exists():
        if not tgz.exists():
            print("downloading DTD (~600 MB) ...")
            urllib.request.urlretrieve(DTD_URL, tgz)
        with tarfile.open(tgz) as t:
            members = [m for m in t.getmembers() if m.name.startswith("dtd/images/") and m.isfile()
                       and m.name.endswith(".jpg") and ".." not in m.name]
            t.extractall(TEX, members=members)
    n = len(list((TEX / "dtd" / "images").rglob("*.jpg")))
    print(f"DTD images: {n}")


def plain_background(rng, size):
    """Generated table / wood / cloth-like background."""
    H = W = size
    kind = rng.choice(["plain", "wood", "cloth"])
    base = np.array(rng.choice([(40, 50, 70), (60, 90, 130), (30, 30, 30), (200, 200, 205), (120, 60, 40),
                                (35, 80, 40), (90, 90, 90), (150, 170, 190), (20, 40, 90), (230, 225, 215)]),
                    np.float32)
    base = base * rng.uniform(0.7, 1.3)
    img = np.ones((H, W, 3), np.float32) * base
    nr = np.random.default_rng(rng.randrange(1 << 30))
    if kind == "wood":
        y = np.arange(H)[:, None] + 8 * np.sin(np.arange(W)[None, :] / rng.uniform(20, 60))
        grain = np.sin(y / rng.uniform(3, 9)) * rng.uniform(8, 25)
        img += grain[..., None]
    elif kind == "cloth":
        noise = nr.normal(0, rng.uniform(6, 18), (H // 4, W // 4, 1)).astype(np.float32)
        img += cv2.resize(noise, (W, H))[..., None]
        img += nr.normal(0, 4, (H, W, 1)).astype(np.float32)
    else:
        g = np.linspace(-1, 1, W)[None, :, None] * rng.uniform(0, 20)
        img += g
    return np.clip(img, 0, 255).astype(np.uint8)


def texture_background(rng, files, size):
    img = cv2.imread(str(rng.choice(files)))
    if img is None:
        return plain_background(rng, size)
    H, W = img.shape[:2]
    s = min(H, W)
    y, x = rng.randrange(0, H - s + 1), rng.randrange(0, W - s + 1)
    return cv2.resize(img[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- compose
def warp_card(rgba, rng, target_long):
    h, w = rgba.shape[:2]
    s = target_long / max(h, w)
    rgba = cv2.resize(rgba, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    h, w = rgba.shape[:2]
    # mild perspective: move corners by up to 8 % of the size
    d = 0.08
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[rng.uniform(-d, d) * w, rng.uniform(-d, d) * h] for _ in range(4)])
    dst -= dst.min(0)
    P = cv2.getPerspectiveTransform(src, dst)
    W2, H2 = int(math.ceil(dst[:, 0].max())), int(math.ceil(dst[:, 1].max()))
    rgba = cv2.warpPerspective(rgba, P, (W2, H2), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    # rotation 0-360 with expanded canvas
    ang = rng.uniform(0, 360)
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    c, sn = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sn + w * c), int(h * c + w * sn)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    rgba = cv2.warpAffine(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    return rgba, ang


def colour_shift(img, rng):
    f = img.astype(np.float32)
    t = rng.uniform(-1, 1)                       # colour temperature: warm (+) / cool (-)
    f[..., 2] *= 1 + 0.12 * t
    f[..., 0] *= 1 - 0.12 * t
    f *= rng.uniform(0.65, 1.3)                   # brightness
    f = (f - 128) * rng.uniform(0.85, 1.15) + 128  # contrast
    return np.clip(f, 0, 255).astype(np.uint8)


def compose_one(rgba, bg, rng, size):
    scale = rng.uniform(0.40, 0.90)
    card, ang = warp_card(rgba, rng, scale * size)
    h, w = card.shape[:2]
    if max(h, w) > size:                          # rotated diagonal may exceed the frame
        f = size / max(h, w)
        card = cv2.resize(card, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        h, w = card.shape[:2]
    x = rng.randrange(0, size - w + 1)
    y = rng.randrange(0, size - h + 1)
    a = card[..., 3:4].astype(np.float32) / 255
    out = bg.astype(np.float32)
    # soft shadow
    if rng.random() < 0.6:
        sh = cv2.GaussianBlur(card[..., 3], (0, 0), 6).astype(np.float32) / 255 * rng.uniform(0.25, 0.5)
        dx, dy = rng.randint(-8, 8), rng.randint(2, 12)
        xs, ys = max(0, x + dx), max(0, y + dy)
        xe, ye = min(size, x + dx + w), min(size, y + dy + h)
        if xe > xs and ye > ys:
            out[ys:ye, xs:xe] *= 1 - sh[ys - (y + dy):ye - (y + dy), xs - (x + dx):xe - (x + dx)][..., None]
    roi = out[y:y + h, x:x + w]
    out[y:y + h, x:x + w] = roi * (1 - a) + card[..., :3].astype(np.float32) * a
    img = np.clip(out, 0, 255).astype(np.uint8)
    extras = []
    if rng.random() < 0.2:                        # glare spot
        gl = np.zeros((size, size), np.float32)
        cx, cy = x + rng.uniform(0.2, 0.8) * w, y + rng.uniform(0.2, 0.8) * h
        cv2.ellipse(gl, (int(cx), int(cy)), (int(rng.uniform(0.05, 0.15) * size), int(rng.uniform(0.03, 0.1) * size)),
                    rng.uniform(0, 180), 0, 360, 1.0, -1)
        gl = cv2.GaussianBlur(gl, (0, 0), size * 0.03) * rng.uniform(0.4, 0.8)
        img = np.clip(img.astype(np.float32) + gl[..., None] * 255, 0, 255).astype(np.uint8)
        extras.append("glare")
    if rng.random() < 0.15:                       # partial occluder from an edge, max ~20 % of the card
        col = tuple(int(c) for c in rng.choice([(40, 60, 120), (180, 190, 200), (30, 30, 30), (120, 150, 200)]))
        side = rng.choice(["l", "r", "t", "b"])
        depth = rng.uniform(0.08, 0.2)
        x1, y1, x2, y2 = x, y, x + w, y + h
        if side == "l":
            x2 = int(x + depth * w)
        elif side == "r":
            x1 = int(x + w - depth * w)
        elif side == "t":
            y2 = int(y + depth * h)
        else:
            y1 = int(y + h - depth * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
        extras.append("occluder")
    img = colour_shift(img, rng)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.3))
        extras.append("blur")
    if rng.random() < 0.5:
        nz = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 7), img.shape)
        img = np.clip(img.astype(np.float32) + nz, 0, 255).astype(np.uint8)
        extras.append("noise")
    return img, {"scale": f"{scale:.2f}", "rot_deg": f"{ang:.0f}", "extras": "+".join(extras) or "none"}


def cmd_compose(args):
    meta = json.loads((SYNTH / "cutouts.json").read_text())
    excluded = set(args.exclude.split(",")) if args.exclude else set()
    by = defaultdict(list)
    for sid, m in sorted(meta.items()):
        if sid not in excluded and (CUT / f"{sid}.png").exists():
            by[m["label"]].append(sid)
    tex = sorted((TEX / "dtd" / "images").rglob("*.jpg")) if (TEX / "dtd").exists() else []
    print(f"textures: {len(tex)}")
    out = SYNTH / "composites"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    info, counts = [], Counter()
    for lab in sorted(by):
        ids = by[lab]
        n_target = args.per_symbol
        for k in range(n_target):
            sid = ids[k % len(ids)]
            rgba = cv2.imread(str(CUT / f"{sid}.png"), cv2.IMREAD_UNCHANGED)
            bg_kind = "dtd" if tex and rng.random() < 0.6 else "generated"
            bg = texture_background(rng, tex, args.size) if bg_kind == "dtd" else plain_background(rng, args.size)
            img, m = compose_one(rgba, bg, rng, args.size)
            fn = f"{lab}.own_synth_{sid}_{k:03d}.jpg"
            cv2.imwrite(str(out / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            info.append({"path": fn, "name": fn[:-4], "category": "training",
                         "label": {"type": "label", "label": lab},
                         "metadata": {"source": "own_synth", "parent": sid, "background": bg_kind, **m}})
            counts[lab] += 1
    (out / "info.labels").write_text(json.dumps({"version": 1, "files": info}, indent=1))
    print("cutouts per symbol:", {k: len(v) for k, v in sorted(by.items())})
    print("composites per symbol:", dict(sorted(counts.items())), "total", len(info))
    # preview
    pv = [cv2.resize(cv2.imread(str(out / i["path"])), (160, 160)) for i in rng.sample(info, 40)]
    cv2.imwrite(str(SYNTH / "composite_sheet.jpg"), np.vstack([np.hstack(pv[i:i + 8]) for i in range(0, 40, 8)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cutout").set_defaults(func=cmd_cutout)
    s = sub.add_parser("sheet")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--ids", default="")
    s.add_argument("--out", default=str(SYNTH / "cutout_sheet.jpg"))
    s.set_defaults(func=cmd_sheet)
    sub.add_parser("textures").set_defaults(func=cmd_textures)
    c = sub.add_parser("compose")
    c.add_argument("--per-symbol", type=int, default=150)
    c.add_argument("--size", type=int, default=320)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--exclude", default="", help="comma-separated cutout ids to skip")
    c.set_defaults(func=cmd_compose)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
