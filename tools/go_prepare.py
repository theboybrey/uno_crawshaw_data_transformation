#!/usr/bin/env python3
"""
Local preparation of the clean UNO Go! Edge Impulse project (campaign 5). No Edge Impulse key needed.

  python tools/go_prepare.py base         # go/unogo/info.labels: 1,819 training + 313 DEV UNO Go! photos
  python tools/go_prepare.py composites   # go/composites/: ~100 copy-paste composites per symbol (run U2)
  python tools/go_prepare.py extra        # go/extra/: standard-deck + public photos in the 15 classes (run U3)
  python tools/go_prepare.py stdtest      # go/stdtest/: the old 68 standard-deck test photos (test_v1_standard)

Classes (15): zero..nine, reverse, skip, plus_one, wild_pick, wild_plus_two.

val_group (grouped train/validation split):
  UNO Go! photo      `go_r<run>_c<k>`: 10 consecutive shots of one card inside a shooting run (sample ID =
                     shot order). Wild and Wild Draw Two are a single run each, so whole runs as groups
                     could drop a class from training; the only leak left is the neighbouring frame at a
                     chunk boundary.
  composite          the val_group of the UNO Go! photo its card was cut from.
  standard / public  their campaign-4 val_group (reports/val_groups_plan.json), prefixed `std:`.
DEV photos (split: dev_unogo) get no val_group and are uploaded disabled after upload.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from synth_own import (contour_cut, card_quality, compose_one, plain_background,  # noqa: E402
                       texture_background, TEX)

GO = ROOT / "go"
CLASSES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
           "reverse", "skip", "plus_one", "wild_pick", "wild_plus_two"]
CHUNK = 10


def meta():
    return json.loads((GO / "unogo_meta.json").read_text())


def go_groups(rows):
    by_run = defaultdict(list)
    for r in rows:
        if r.get("split") != "dev_unogo":
            by_run[r["run"]].append(r)
    g = {}
    for run, rs in by_run.items():
        rs.sort(key=lambda r: int(r["id"]))
        for k, r in enumerate(rs):
            g[r["id"]] = f"go_r{int(run):02d}_c{k // CHUNK:02d}"
    return g


def write_info(folder, info):
    (folder / "info.labels").write_text(json.dumps({"version": 1, "files": info}, indent=1))


def cmd_base(a):
    rows = meta()
    g = go_groups(rows)
    info = []
    for r in rows:
        md = {k: v for k, v in r.items() if k not in ("id", "label")}
        md.update(parent_project="1182926", parent_id=str(r["id"]))
        if r.get("split") != "dev_unogo":
            md["val_group"] = g[r["id"]]
        info.append({"path": f"{r['id']}.jpg", "category": "training", "label": {"type": "label", "label": r["label"]},
                     "metadata": md})
    write_info(GO / "unogo", info)
    print(f"{len(info)} files; training groups: {len(set(g.values()))}; "
          f"DEV: {sum(1 for r in rows if r.get('split') == 'dev_unogo')}")
    lab = {r["id"]: r["label"] for r in rows}
    per = defaultdict(set)
    for i, grp in g.items():
        per[lab[i]].add(grp)
    print("training groups per class:", {k: len(v) for k, v in sorted(per.items())})


def dhash(img):
    gimg = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return (gimg[:, 1:] > gimg[:, :-1]).flatten()


def farthest(H, k):
    H = np.stack(H).astype(np.int16)
    chosen = [int(np.argmax(np.abs(H - H.mean(0)).sum(1)))]
    dmin = (H != H[chosen[0]]).sum(1)
    while len(chosen) < min(k, len(H)):
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dmin = np.minimum(dmin, (H != H[nxt]).sum(1))
    return chosen


def cut_go(img):
    """UNO Go! card mask on a wooden table: the white card border (low saturation, bright), filled.

    Accepts the largest filled border shape only if it is card-like: area 4-80 % of the image, solidity
    >= 0.95, it fills >= 88 % of its rotated bounding rectangle, aspect 1.3-1.75, and its inside is not
    mostly white (a sunlit table patch is white all over). Returns None otherwise.
    """
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 60) & (hsv[..., 2] > 150)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if not 0.04 <= area / (H * W) <= 0.80:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(hull)
        if rw * rh == 0 or area / (rw * rh) < 0.88 or not 1.3 <= max(rw, rh) / min(rw, rh) <= 1.75:
            continue
        if cv2.contourArea(c) / area < 0.20:            # the border ring alone is thin; must be a closed shape
            pass
        m = np.zeros((H, W), np.uint8)
        cv2.drawContours(m, [hull], -1, 255, -1)
        inner = cv2.erode(m, np.ones((15, 15), np.uint8)) > 0
        if inner.sum() == 0 or (white[inner] > 0).mean() > 0.6:   # inside mostly white: table glare, not a card
            continue
        return m
    return None


def cmd_composites(a, per_symbol=100, cut_per_symbol=25, size=320, seed=11):
    rows = [r for r in meta() if r.get("split") != "dev_unogo"]
    g = go_groups(meta())
    out = GO / "composites"
    (out / "cut").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    tex = sorted((TEX / "dtd" / "images").rglob("*.jpg")) if (TEX / "dtd").exists() else []
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    info, stats = [], {}
    for lab in CLASSES:
        cands = []
        for r in by[lab]:
            img = cv2.imread(str(GO / "unogo" / f"{r['id']}.jpg"))
            m = cut_go(img)
            if m is not None:
                cands.append((r, img, m))
        pick = [cands[i] for i in farthest([dhash(c[1]) for c in cands], cut_per_symbol)] if cands else []
        stats[lab] = {"photos": len(by[lab]), "cut_ok": len(cands), "cutouts_used": len(pick)}
        cuts = []
        for r, img, m in pick:
            m = cv2.GaussianBlur(m, (3, 3), 0)
            ys, xs = np.nonzero(m)
            rgba = np.dstack([img, m])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            cv2.imwrite(str(out / "cut" / f"{r['id']}.png"), rgba)
            cuts.append((r, rgba))
        for k in range(per_symbol if cuts else 0):
            r, rgba = cuts[k % len(cuts)]
            kind = "dtd" if tex and rng.random() < 0.6 else "generated"
            bg = texture_background(rng, tex, size) if kind == "dtd" else plain_background(rng, size)
            img, mm = compose_one(rgba, bg, rng, size)
            fn = f"{lab}.go_synth_{r['id']}_{k:03d}.jpg"
            cv2.imwrite(str(out / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            info.append({"path": fn, "category": "training", "label": {"type": "label", "label": lab},
                         "metadata": {"source": "go_synth", "parent_id": str(r["id"]), "background": kind,
                                      "val_group": g[r["id"]], **{k2: str(v) for k2, v in mm.items()}}})
    write_info(out, info)
    print(json.dumps(stats))
    print(f"{len(info)} composites")
    pv = [cv2.resize(cv2.imread(str(out / i["path"])), (150, 150)) for i in rng.sample(info, 40)]
    (ROOT / "review").mkdir(exist_ok=True)
    cv2.imwrite(str(ROOT / "review" / "go_composites_sheet.jpg"), np.vstack([np.hstack(pv[i:i + 8]) for i in range(0, 40, 8)]))


def cmd_extra(a):
    """Standard-deck own photos (+ their copies) and public real crops, only the 13 shared classes + wild_pick."""
    rows = json.loads((ROOT / "crop" / "set.json").read_text())
    vg = json.loads((ROOT / "reports" / "val_groups_plan.json").read_text())["assign"]
    out = GO / "extra"
    out.mkdir(parents=True, exist_ok=True)
    info, skipped = [], Counter()
    for r in rows:
        if r["role"] != "train":
            continue
        if r["label"] not in CLASSES:
            skipped[r["label"]] += 1
            continue
        src = r["source"] if r["source"] != "own" else ("std_own_aug" if r["metadata"].get("aug") else "std_own")
        p = out / f"{r['id']}.jpg"
        if not p.exists():
            p.write_bytes((ROOT / "crop" / "orig" / f"{r['id']}.jpg").read_bytes())
        md = {k: str(v) for k, v in r["metadata"].items() if k not in ("val_group",)}
        md.update(source=src, deck="standard" if src.startswith("std_own") else "public", parent_project="1182926",
                  parent_id=str(r["id"]), val_group="std:" + vg[str(r["id"])])
        info.append({"path": p.name, "category": "training", "label": {"type": "label", "label": r["label"]},
                     "metadata": md})
    write_info(out, info)
    print(f"{len(info)} extra files", dict(Counter(i["metadata"]["source"] for i in info)), "skipped:", dict(skipped))


def cmd_stdtest(a):
    rows = [r for r in json.loads((ROOT / "crop" / "set.json").read_text()) if r["role"] == "test"]
    out = GO / "stdtest"
    out.mkdir(parents=True, exist_ok=True)
    info = []
    for r in rows:
        (out / f"{r['id']}.jpg").write_bytes((ROOT / "crop" / "orig" / f"{r['id']}.jpg").read_bytes())
        info.append({"path": f"{r['id']}.jpg", "category": "training", "label": {"type": "label", "label": r["label"]},
                     "metadata": {"source": "own_standard_test", "split": "test_v1_standard", "deck": "standard",
                                  "parent_project": "1182926", "parent_id": str(r["id"])}})
    write_info(out, info)
    print(f"{len(info)} test_v1_standard files (to upload disabled, never enabled)")


def cmd_rot(a):
    """90/180/270 degree copies of the training photos in go/<folder> -> go/<folder>_rot (source aug_rot).

    Same label and val_group as the original, so a photo and its rotations stay on one side of the
    train/validation split. DEV and test photos (split set) are never copied.
    """
    folder = sys.argv[2]
    src = json.loads((GO / folder / "info.labels").read_text())["files"]
    tr = [f for f in src if not f["metadata"].get("split")]
    out = GO / ("aug_rot" if folder == "unogo" else f"{folder}_rot")
    out.mkdir(exist_ok=True)
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    info = []
    for f in tr:
        im = cv2.imread(str(GO / folder / f["path"]))
        for ang, code in rot.items():
            fn = f"{Path(f['path']).stem}_rot{ang}.jpg"
            if not (out / fn).exists():
                cv2.imwrite(str(out / fn), cv2.rotate(im, code), [cv2.IMWRITE_JPEG_QUALITY, 95])
            info.append({"path": fn, "category": "training", "label": f["label"], "metadata": {
                "source": "aug_rot", "rot": str(ang), "parent_source": f["metadata"].get("source", ""),
                "parent_file": f["path"], "parent_id": f["metadata"].get("parent_id", ""),
                "val_group": f["metadata"]["val_group"], "deck": f["metadata"].get("deck", "unogo")}})
    write_info(out, info)
    print(f"{len(info)} rotated copies of {len(tr)} photos -> {out}")


if __name__ == "__main__":
    {"base": cmd_base, "composites": cmd_composites, "extra": cmd_extra, "stdtest": cmd_stdtest,
     "rot": cmd_rot}[sys.argv[1]](None)
