#!/usr/bin/env python3
"""
Card-crop experiment (label-blind preprocessing).

  python tools/card_crop.py download      # enabled training + 58 DEV + 68 test -> crop/orig/<id>.jpg
  python tools/card_crop.py errors        # classify DEV (int8), review/dev_errors.jpg, size analysis
  python tools/card_crop.py crop          # detect card, crop -> crop/card/<id>.jpg, crop/crops.json
  python tools/card_crop.py sheet         # review/crop_sheet.jpg (40 random) + review/crop_fallbacks.jpg
  python tools/card_crop.py upload        # crop/card/info.labels -> Edge Impulse (new samples)
  python tools/card_crop.py switch        # disable uncropped originals, swap the test set (reports/crop_moves.json)
  python tools/card_crop.py undo          # reverse `switch` from reports/crop_moves.json

Detection is the Part A detector (tools/synth_own.py): Otsu on V + convex hull, GrabCut fallback,
checked by card_quality. One change: an area above 0.92 is accepted when solidity and aspect pass,
because the public crops already fill the frame. If detection fails: centre crop of 70 %.
Crop = card bounding box + 5 % margin, aspect kept, padded to square with the image's border
colour (median of the outer 3 px), saved at most 320x320.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import ei_dataset as E  # noqa: E402
from synth_own import contour_cut, grabcut, card_quality  # noqa: E402

CROP = ROOT / "crop"
ORIG = CROP / "orig"
CARD = CROP / "card"
REV = ROOT / "review"
SET = CROP / "set.json"
META = CROP / "crops.json"
MOVES = ROOT / "reports" / "crop_moves.json"
MARGIN, FALLBACK, OUT = 0.05, 0.70, 320


def src(s):
    return (s.get("metadata") or {}).get("source") or "own"


def role(s, cat):
    if cat == "testing":
        return "test"
    return "dev" if (s.get("metadata") or {}).get("split") == "dev" else "train"


def cmd_download(a):
    d = E.all_samples()
    rows = []
    for s in d["training"]:
        if (s.get("metadata") or {}).get("crop"):
            continue
        r = role(s, "training")
        if r == "dev" or not s["isDisabled"]:
            rows.append({"id": s["id"], "label": s["label"], "role": r, "source": src(s),
                         "metadata": s.get("metadata") or {}})
    rows += [{"id": s["id"], "label": s["label"], "role": "test", "source": src(s), "metadata": s.get("metadata") or {}}
             for s in d["testing"] if not (s.get("metadata") or {}).get("crop")]
    ORIG.mkdir(parents=True, exist_ok=True)

    def get(r):
        p = ORIG / f"{r['id']}.jpg"
        if not p.exists():
            p.write_bytes(E.request("GET", f"/raw-data/{r['id']}/image", raw=True))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, rows))
    SET.write_text(json.dumps(rows, indent=1))
    print(len(rows), Counter((r["role"], r["source"]) for r in rows))


def detect(img):
    """Return (x1, y1, x2, y2, method, area_fraction) or None."""
    m = contour_cut(img)
    ok, why, st = card_quality(m)
    method = "contour"
    if not ok and why == "area" and st.get("area", 0) > 0.92 and st["solidity"] >= 0.90 and 1.15 <= st["aspect"] <= 2.2:
        ok = True
    if not ok:
        m2 = grabcut(img, m)
        ok2, why2, st2 = card_quality(m2)
        if not ok2 and why2 == "area" and st2.get("area", 0) > 0.92 and st2["solidity"] >= 0.90 and 1.15 <= st2["aspect"] <= 2.2:
            ok2 = True
        if ok2:
            m, ok, st, method = m2, True, st2, "grabcut"
    if not ok:
        return None
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, method, st["area"], m


def border_colour(img):
    b = np.concatenate([img[:3].reshape(-1, 3), img[-3:].reshape(-1, 3), img[:, :3].reshape(-1, 3), img[:, -3:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(b, 0))


def crop_one(img):
    H, W = img.shape[:2]
    det = detect(img)
    if det is None:
        w, h = int(W * FALLBACK), int(H * FALLBACK)
        x1, y1 = (W - w) // 2, (H - h) // 2
        x2, y2, method, area = x1 + w, y1 + h, "fallback", None
    else:
        x1, y1, x2, y2, method, area, _ = det
        mx, my = int(round((x2 - x1) * MARGIN)), int(round((y2 - y1) * MARGIN))
        x1, y1, x2, y2 = max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)
    c = img[y1:y2, x1:x2]
    h, w = c.shape[:2]
    side = max(h, w)
    col = border_colour(img)
    top, left = (side - h) // 2, (side - w) // 2
    sq = cv2.copyMakeBorder(c, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=col)
    if side > OUT:
        sq = cv2.resize(sq, (OUT, OUT), interpolation=cv2.INTER_AREA)
    return sq, {"method": method, "area": area, "box": [int(x1), int(y1), int(x2), int(y2)]}


def cmd_crop(a):
    rows = json.loads(SET.read_text())
    CARD.mkdir(parents=True, exist_ok=True)

    def one(r):
        img = cv2.imread(str(ORIG / f"{r['id']}.jpg"))
        sq, info = crop_one(img)
        cv2.imwrite(str(CARD / f"{r['id']}.jpg"), sq, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return r["id"], info
    with ThreadPoolExecutor(8) as ex:
        res = dict(ex.map(one, rows))
    META.write_text(json.dumps(res, indent=1))
    by = defaultdict(Counter)
    for r in rows:
        by[(r["role"], r["source"])][res[str(r["id"])]["method"]] += 1
    print(f"{'role/source':<28}{'n':>6}{'contour':>9}{'grabcut':>9}{'fallback':>9}{'success':>9}")
    for k in sorted(by):
        c = by[k]
        n = sum(c.values())
        print(f"{k[0] + '/' + k[1]:<28}{n:>6}{c['contour']:>9}{c['grabcut']:>9}{c['fallback']:>9}{(n - c['fallback']) / n:>9.1%}")
    tot = Counter(v["method"] for v in res.values())
    print("total", dict(tot), f"success {(len(res) - tot['fallback']) / len(res):.1%}")


def tile(img, size, caption=None):
    t = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if caption:
        cv2.rectangle(t, (0, size - 18), (size, size), (0, 0, 0), -1)
        cv2.putText(t, caption, (3, size - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def grid(tiles, cols, size):
    while len(tiles) % cols:
        tiles.append(np.full((size, size, 3), 255, np.uint8))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def cmd_sheet(a):
    rows = json.loads(SET.read_text())
    res = json.loads(META.read_text())
    rng = random.Random(7)
    pool = [r for r in rows if r["role"] in ("train", "dev")]
    pick = rng.sample(pool, 40)
    tiles = []
    for r in pick:
        o = cv2.imread(str(ORIG / f"{r['id']}.jpg"))
        x1, y1, x2, y2 = res[str(r["id"])]["box"]
        cv2.rectangle(o, (x1, y1), (x2, y2), (0, 255, 0), max(2, o.shape[1] // 100))
        tiles += [tile(o, 160, f"{r['role']} {r['source'][:10]}"),
                  tile(cv2.imread(str(CARD / f"{r['id']}.jpg")), 160, f"{r['label']} {res[str(r["id"])]["method"]}")]
    REV.mkdir(exist_ok=True)
    cv2.imwrite(str(REV / "crop_sheet.jpg"), grid(tiles, 10, 160), [cv2.IMWRITE_JPEG_QUALITY, 85])
    fb = [r for r in rows if res[str(r["id"])]["method"] == "fallback"]
    tiles = []
    for r in fb:
        tiles += [tile(cv2.imread(str(ORIG / f"{r['id']}.jpg")), 140, f"{r['role']} {r['source'][:10]}"),
                  tile(cv2.imread(str(CARD / f"{r['id']}.jpg")), 140, f"{r['id']} {r['label']}")]
    if tiles:
        cv2.imwrite(str(REV / "crop_fallbacks.jpg"), grid(tiles, 12, 140), [cv2.IMWRITE_JPEG_QUALITY, 85])
    Path(REV / "crop_fallbacks.json").write_text(json.dumps([{k: r[k] for k in ("id", "label", "role", "source")} for r in fb], indent=1))
    print(f"sheet: 40 crops; fallbacks: {len(fb)} -> review/crop_fallbacks.jpg")


def cmd_upload(a):
    rows = json.loads(SET.read_text())
    res = json.loads(META.read_text())
    info = []
    for r in rows:
        md = {k: str(v) for k, v in r["metadata"].items()}
        md.update({"crop": "card", "parent": str(r["id"]), "source": r["source"], "crop_method": res[str(r["id"])]["method"]})
        if r["role"] == "test":
            md["split"] = "test"
        info.append({"path": f"{r['id']}.jpg", "category": "testing" if r["role"] == "test" else "training",
                     "label": {"type": "label", "label": r["label"]}, "metadata": md})
    (CARD / "info.labels").write_text(json.dumps({"version": 1, "files": info}, indent=1))
    print(f"info.labels: {len(info)} files")
    E.cmd_upload(type("A", (), {"info": str(CARD / "info.labels")}))


def _post(ids, action, body=None):
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: E.request("POST", f"/raw-data/{i}/{action}", body=body), ids))


def cmd_switch(a):
    d = E.all_samples()
    rows = json.loads(SET.read_text())
    crops = {(s.get("metadata") or {}).get("parent"): s for c in ("training", "testing") for s in d[c]
             if (s.get("metadata") or {}).get("crop") == "card"}
    missing = [r["id"] for r in rows if str(r["id"]) not in crops]
    if missing:
        raise SystemExit(f"{len(missing)} crops not uploaded yet, e.g. {missing[:5]}")
    dev_crops = [crops[str(r["id"])]["id"] for r in rows if r["role"] == "dev"]
    train_orig = [r["id"] for r in rows if r["role"] == "train"]
    test_orig = [r["id"] for r in rows if r["role"] == "test"]
    _post(dev_crops, "disable")                       # cropped DEV stays out of training
    _post(train_orig, "disable")                      # uncropped training originals
    _post(test_orig, "disable")
    for i in test_orig:
        E.request("POST", f"/raw-data/{i}/metadata", body={"metadata": {"split": "test_uncropped"}})
        E.request("POST", f"/raw-data/{i}/move", body={"newCategory": "training"})
    MOVES.write_text(json.dumps({"disabled_train_originals": train_orig, "disabled_dev_crops": dev_crops,
                                 "test_uncropped_moved_to_training": test_orig,
                                 "test_crops_in_testing": [crops[str(i)]["id"] for i in test_orig],
                                 "crop_ids": {k: v["id"] for k, v in crops.items()}}, indent=1))
    d = E.all_samples()
    print(f"testing now holds {len(d['testing'])} samples "
          f"({sum(1 for s in d['testing'] if (s.get('metadata') or {}).get('crop') == 'card')} cropped)")


def cmd_undo(a):
    m = json.loads(MOVES.read_text())
    for i in m["test_uncropped_moved_to_training"]:
        E.request("POST", f"/raw-data/{i}/move", body={"newCategory": "testing"})
        E.request("POST", f"/raw-data/{i}/metadata", body={"metadata": {}})
        E.request("POST", f"/raw-data/{i}/enable")            # switch disabled them before the move
    for i in m["test_crops_in_testing"]:
        E.request("POST", f"/raw-data/{i}/disable")
        E.request("POST", f"/raw-data/{i}/move", body={"newCategory": "training"})
    _post(m["disabled_train_originals"], "enable")
    _post([v for k, v in m["crop_ids"].items() if v not in m["test_crops_in_testing"]], "disable")
    print("undone: originals back, crops disabled (test crops parked in training, disabled)")


# ---- section 1: error view -------------------------------------------------------------------

def fit_long(img, size=96):
    """Edge Impulse 'fit-long': scale the longest side to `size`, letterbox the rest (black)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 3), np.uint8)
    y, x = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def digit_ratio(img, mask):
    """Centre-symbol height / card long side, measured on the upright card (None if not found)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect).astype(np.float32)
    (w, h) = rect[1]
    # order corners so the long side is vertical
    s = box.sum(1)
    d = np.diff(box, axis=1).ravel()
    tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
    W, H = 200, 300
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    up = cv2.warpPerspective(img, M, (W, H))
    if (np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl)):     # landscape: rotate to portrait
        up = cv2.rotate(cv2.warpPerspective(img, cv2.getPerspectiveTransform(
            np.float32([tl, tr, br, bl]), np.float32([[0, 0], [H, 0], [H, W], [0, W]])), (H, W)), cv2.ROTATE_90_CLOCKWISE)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 70) & (hsv[..., 2] > 160)).astype(np.uint8)
    roi = np.zeros_like(white)
    roi[60:240, 40:160] = 1                              # inside the centre oval
    white &= roi
    n, lab, st, cen = cv2.connectedComponentsWithStats(white)
    if n <= 1:
        return None
    # the centre symbol: the biggest white component whose centre is near the card centre
    cand = [(st[i, cv2.CC_STAT_AREA], i) for i in range(1, n)
            if abs(cen[i][0] - 100) < 45 and abs(cen[i][1] - 150) < 60 and st[i, cv2.CC_STAT_AREA] > 150]
    if not cand:
        return None
    i = max(cand)[1]
    return st[i, cv2.CC_STAT_HEIGHT] / H


def cmd_errors(a):
    import ei_train as T
    d = E.all_samples()
    dev = T.dev_samples(d)
    ORIG.mkdir(parents=True, exist_ok=True)

    def one(s):
        p = ORIG / f"{s['id']}.jpg"
        if not p.exists():
            p.write_bytes(E.request("GET", f"/raw-data/{s['id']}/image", raw=True))
        pred, scores = T.classify(s["id"], "int8")
        return {"id": s["id"], "true": s["label"], "pred": pred, "score": scores[pred]}
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(one, dev))
    # card size + digit height
    for r in rows:
        img = cv2.imread(str(ORIG / f"{r['id']}.jpg"))
        det = detect(img)
        H, W = img.shape[:2]
        if det is None:
            r.update(card_area=None, digit_px96=None)
            continue
        x1, y1, x2, y2, method, area, m = det
        r["card_area"] = float(m.astype(bool).mean())
        long_side = max(cv2.minAreaRect(max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                                            key=cv2.contourArea))[1])
        ratio = digit_ratio(img, m)
        r["card_long_px96"] = long_side * 96 / max(H, W)
        r["digit_px96"] = None if ratio is None else ratio * r["card_long_px96"]
    ok = sum(r["true"] == r["pred"] for r in rows)
    print(f"DEV int8: {ok}/{len(rows)} = {ok / len(rows):.1%}")
    sized = [r for r in rows if r["card_area"] is not None]
    med = float(np.median([r["card_area"] for r in sized]))
    small = [r for r in sized if r["card_area"] < med]
    large = [r for r in sized if r["card_area"] >= med]
    acc = lambda L: f"{sum(r['true'] == r['pred'] for r in L)}/{len(L)} = {sum(r['true'] == r['pred'] for r in L) / max(len(L), 1):.1%}"
    print(f"card detected on {len(sized)}/{len(rows)} DEV photos; median card area {med:.1%} of the image")
    print(f"  below median: {acc(small)}   at/above median: {acc(large)}")
    dg = [r["digit_px96"] for r in rows if r.get("digit_px96")]
    cl = [r["card_long_px96"] for r in sized]
    print(f"median card long side at 96x96: {np.median(cl):.1f} px; median centre-symbol height at 96x96: "
          f"{np.median(dg):.1f} px (measured on {len(dg)} photos)")
    wrong = [r for r in rows if r["true"] != r["pred"]]
    tiles = []
    for r in sorted(wrong, key=lambda r: (r["true"], r["pred"])):
        img = cv2.imread(str(ORIG / f"{r['id']}.jpg"))
        cap = f"{r['true']} -> {r['pred']} ({r['score']:.2f})"
        seen = cv2.resize(fit_long(img), (192, 192), interpolation=cv2.INTER_NEAREST)
        tiles += [tile(seen, 192, "96x96 as seen"), tile(img, 192, cap)]
    REV.mkdir(exist_ok=True)
    cv2.imwrite(str(REV / "dev_errors.jpg"), grid(tiles, 8, 192), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (ROOT / "reports" / "dev_errors_run20.json").write_text(json.dumps(
        {"acc": ok / len(rows), "median_card_area": med, "below_median": acc(small), "above_median": acc(large),
         "median_digit_px96": float(np.median(dg)) if dg else None, "median_card_long_px96": float(np.median(cl)),
         "rows": rows}, indent=1, default=float))
    print(f"review/dev_errors.jpg: {len(wrong)} wrong DEV photos")


def main():
    cmds = {"download": cmd_download, "crop": cmd_crop, "sheet": cmd_sheet, "upload": cmd_upload,
            "switch": cmd_switch, "undo": cmd_undo, "errors": cmd_errors}
    cmds[sys.argv[1]](None)


if __name__ == "__main__":
    main()
