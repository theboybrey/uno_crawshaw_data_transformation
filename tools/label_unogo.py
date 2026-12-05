#!/usr/bin/env python3
"""
Group and label the UNO Go! photos (second deck) in review/unogo/.

  python tools/label_unogo.py group                  # review/unogo_groups.json (+ consistency stats)
  python tools/label_unogo.py strips --from 0 --to 40   # review/unogo_strips/: each group as a strip of frames
  python tools/label_unogo.py sheets                 # review/unogo_sheets/: one tile per group, label + confidence
  python tools/label_unogo.py csv                    # review/unogo_labels.csv (one row per photo) + counts

Order: Edge Impulse sample ID = upload order = shot order (the 512x512 uploads have no capture
time). A new group starts where the card changes: the card is cut out (largest bright region),
warped to 48x64 and compared with the previous photo (grayscale + hue histogram), and also with
a perceptual hash (dHash) of the card.
Labels: review/unogo_group_labels.json, {group_index: {"symbol", "colour", "conf", "note"}},
written by hand after looking at the strips.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "review"
IMG = REV / "unogo"
SAMPLES = REV / "unogo_samples.json"
GROUPS = REV / "unogo_groups.json"
LABELS = REV / "unogo_group_labels.json"
GROUPS_FINAL = REV / "unogo_groups_final.json"
sys.path.insert(0, str(ROOT / "tools"))
from synth_own import contour_cut  # noqa: E402

SYMBOLS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
           "plus_two", "reverse", "skip", "plus_four", "wild_pick", "shuffle_hands",
           "plus_one", "wild_plus_two", "UNKNOWN")
COLOURS = ("red", "yellow", "green", "blue", "black")


def card_patch(img):
    m = contour_cut(img)
    ys, xs = np.nonzero(m)
    if len(xs) < 500:
        crop = img
    else:
        crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    p = cv2.resize(crop, (48, 64), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1] > 80
    hh = np.bincount(hsv[..., 0][sat] // 10, minlength=18).astype(np.float32)
    hh /= hh.sum() + 1e-6
    sm = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    dh = (sm[:, 1:] > sm[:, :-1]).flatten()
    return g, hh, dh, p


def cmd_group(a):
    S = json.loads(SAMPLES.read_text())
    feats = []
    for s in S:
        g, hh, dh, _ = card_patch(cv2.imread(str(IMG / f"{s['id']}.jpg")))
        feats.append((g, hh, dh))
    d_prev = [0.0]
    for i in range(1, len(S)):
        g0, h0, d0 = feats[i - 1]
        g1, h1, d1 = feats[i]
        dg = float(np.mean((g0 - g1) ** 2))
        dhue = float(np.abs(h0 - h1).sum())
        dham = int((d0 != d1).sum())
        d_prev.append(dg + 2 * dhue + dham / 16)
    d = np.array(d_prev)
    thr = a.threshold
    groups, cur = [], [0]
    for i in range(1, len(S)):
        if d[i] > thr:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    out = []
    for gi, idx in enumerate(groups):
        # within-group spread: max distance of each member to the group's medoid-ish mean patch
        G = np.stack([feats[i][0] for i in idx])
        H = np.stack([feats[i][1] for i in idx])
        mg, mh = G.mean(0), H.mean(0)
        spread = max(float(np.mean((G[k] - mg) ** 2) + 2 * np.abs(H[k] - mh).sum()) for k in range(len(idx)))
        out.append({"group": gi, "ids": [S[i]["id"] for i in idx], "n": len(idx), "spread": round(spread, 3),
                    "boundary_score": round(float(d[idx[0]]), 3)})
    GROUPS.write_text(json.dumps(out, indent=1))
    sizes = Counter(min(g["n"], 40) // 5 * 5 for g in out)
    print(f"{len(S)} photos -> {len(out)} groups (threshold {thr}); size histogram {dict(sorted(sizes.items()))}")
    print("distance percentiles 50/90/95/98/99:", np.percentile(d[1:], [50, 90, 95, 98, 99]).round(2).tolist())
    print("largest spread:", sorted(((g["spread"], g["group"]) for g in out), reverse=True)[:8])


def tile(img, size, text, colour=(0, 0, 0), border=None):
    t = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if border is not None:
        cv2.rectangle(t, (0, 0), (size - 1, size - 1), border, 6)
    cv2.rectangle(t, (0, size - 18), (size, size), (255, 255, 255), -1)
    cv2.putText(t, text, (3, size - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1)
    return t


def card_tile(img, text):
    """Zoomed card crop (cut-out bounding box + margin) so small details (6/9 underline, +1) are visible."""
    m = contour_cut(img)
    ys, xs = np.nonzero(m)
    if len(xs) > 500:
        H, W = img.shape[:2]
        mx, my = int(0.08 * (xs.max() - xs.min())), int(0.08 * (ys.max() - ys.min()))
        img = img[max(0, ys.min() - my):min(H, ys.max() + my), max(0, xs.min() - mx):min(W, xs.max() + mx)]
    t = cv2.resize(img, (100, 130), interpolation=cv2.INTER_AREA)
    cv2.putText(t, text, (2, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 2)
    cv2.putText(t, text, (2, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    return t


def cmd_strips(a):
    G = json.loads(GROUPS.read_text())
    out = REV / "unogo_strips"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in G[a.frm:a.to]:
        ids = g["ids"]
        pick = [ids[int(round(k))] for k in np.linspace(0, len(ids) - 1, min(a.per, len(ids)))]
        t = [card_tile(cv2.imread(str(IMG / f"{i}.jpg")), str(i)[-4:]) for i in pick]
        t += [np.zeros((130, 100, 3), np.uint8)] * (a.per - len(t))
        bar = np.full((130, 90, 3), 255, np.uint8)
        cv2.putText(bar, f"g{g['group']}", (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(bar, f"n={g['n']}", (3, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(bar, f"s={g['spread']:.1f}", (3, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        rows.append(np.hstack([bar] + t))
    p = out / f"strips_{a.frm:03d}_{a.to:03d}.jpg"
    cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(p)


def cmd_pages(a):
    """Every photo in shot order as a zoomed card tile: index (0..N-1) + group id. Group starts in red."""
    S = json.loads(SAMPLES.read_text())
    G = json.loads(GROUPS.read_text())
    gid, start = {}, set()
    for g in G:
        for k, i in enumerate(g["ids"]):
            gid[i] = g["group"]
        start.add(g["ids"][0])
    out = REV / "unogo_pages"
    out.mkdir(parents=True, exist_ok=True)
    per, cols = a.per, 12
    for pg in range(0, len(S), per):
        tiles = []
        for k, s in enumerate(S[pg:pg + per]):
            t = card_tile(cv2.imread(str(IMG / f"{s['id']}.jpg")), "")
            col = (0, 0, 255) if s["id"] in start else (255, 255, 255)
            cv2.rectangle(t, (0, 0), (99, 14), col, -1)
            cv2.putText(t, f"{pg + k} g{gid[s['id']]}", (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 255, 255) if s["id"] in start else (0, 0, 0), 1)
            tiles.append(t)
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"page_{pg // per:02d}.jpg"),
                    np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(S)} photos -> {(len(S) + per - 1) // per} pages in {out}")


RANGES = REV / "unogo_ranges.json"            # verified [first, last, symbol, colour] index ranges
CONF_OVERRIDES = {                            # per-photo index -> (confidence, note)
    484: (0.6, "partial card at frame edge"),
    1107: (0.6, "partial card at frame edge"),
    **{i: (0.8, "motion blur") for i in range(489, 497)},
}
SIX_NINE_NOTE = "6/9 checked on the upright corner index (underline below)"


def card_distances(S):
    feats = [card_patch(cv2.imread(str(IMG / f"{s['id']}.jpg")))[:3] for s in S]
    d = [0.0]
    for i in range(1, len(S)):
        (g0, h0, d0), (g1, h1, d1) = feats[i - 1], feats[i]
        d.append(float(np.mean((g0 - g1) ** 2)) + 2 * float(np.abs(h0 - h1).sum()) + int((d0 != d1).sum()) / 16)
    return d


def cmd_finalize(a):
    """Final groups = verified label runs, split where the shot changes a lot (distance > threshold);
    pieces smaller than --min-size are merged into the previous piece of the same run."""
    S = json.loads(SAMPLES.read_text())
    R = json.loads(RANGES.read_text())
    d = card_distances(S)
    groups = []
    for run_no, (lo, hi, sym, col) in enumerate(R):
        pieces = [[lo]]
        for i in range(lo + 1, hi + 1):
            if d[i] > a.threshold:
                pieces.append([])
            pieces[-1].append(i)
        merged = []
        for p in pieces:
            if merged and len(p) < a.min_size:
                merged[-1] += p
            else:
                merged.append(p)
        if len(merged) > 1 and len(merged[0]) < a.min_size:
            merged[1] = merged[0] + merged[1]
            merged = merged[1:]
        for p in merged:
            confs = [CONF_OVERRIDES.get(i, (0.9 if sym in ("six", "nine") else 0.95, ""))[0] for i in p]
            notes = sorted({CONF_OVERRIDES[i][1] for i in p if i in CONF_OVERRIDES})
            if sym in ("six", "nine"):
                notes.append(SIX_NINE_NOTE)
            groups.append({"group": len(groups), "run": run_no, "first": p[0], "last": p[-1], "n": len(p),
                           "ids": [S[i]["id"] for i in p], "symbol": sym, "colour": col,
                           "conf": min(confs), "note": "; ".join(notes)})
    GROUPS_FINAL.write_text(json.dumps(groups, indent=1))
    print(f"{len(R)} runs -> {len(groups)} groups (threshold {a.threshold}, min size {a.min_size}); "
          f"sizes min {min(g['n'] for g in groups)} median {int(np.median([g['n'] for g in groups]))} "
          f"max {max(g['n'] for g in groups)}")


def cmd_sheets(a):
    G = json.loads(GROUPS_FINAL.read_text())
    L = {g["group"]: g for g in G}
    out = REV / "unogo_sheets"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for g in G:
        lab = L.get(g["group"], {"symbol": "?", "colour": "?", "conf": 0})
        mid = g["ids"][len(g["ids"]) // 2]
        low = lab["conf"] < 0.8
        tiles.append(tile(card_tile(cv2.imread(str(IMG / f"{mid}.jpg")), ""), 170,
                          f"g{g['group']} {lab['colour'][:3]} {lab['symbol'][:11]} {lab['conf']:.2f} n{g['n']}",
                          border=(0, 0, 255) if low else None))
    per = 48
    for pg in range(0, len(tiles), per):
        page = tiles[pg:pg + per]
        while len(page) % 8:
            page.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"sheet_{pg // per:02d}.jpg"),
                    np.vstack([np.hstack(page[i:i + 8]) for i in range(0, len(page), 8)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(tiles)} groups -> {(len(tiles) + per - 1) // per} sheets in {out}")


def cmd_csv(a):
    G = json.loads(GROUPS_FINAL.read_text())
    L = {g["group"]: g for g in G}
    rows, counts, photos = [], Counter(), Counter()
    for g in G:
        lab = L[g["group"]]
        for i in g["ids"]:
            rows.append({"sample_id": i, "group": g["group"], "symbol": lab["symbol"], "colour": lab["colour"],
                         "confidence": lab["conf"], "note": lab.get("note", "")})
        counts[(lab["symbol"], lab["colour"])] += 1
        photos[(lab["symbol"], lab["colour"])] += g["n"]
    with open(REV / "unogo_labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} photos in {len(G)} groups -> review/unogo_labels.csv")
    print(f"\n{'symbol':<14}" + "".join(f"{c:>12}" for c in COLOURS) + f"{'total':>10}")
    for s in SYMBOLS:
        if any(photos[(s, c)] for c in COLOURS):
            print(f"{s:<14}" + "".join(f"{(str(photos[(s, c)]) + '/' + str(counts[(s, c)]) + 'g') if photos[(s, c)] else '-':>12}"
                                       for c in COLOURS) + f"{sum(photos[(s, c)] for c in COLOURS):>10}")
    print("(photos/groups)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("group")
    g.add_argument("--threshold", type=float, default=1.0)
    g.set_defaults(func=cmd_group)
    s = sub.add_parser("strips")
    s.add_argument("--from", dest="frm", type=int, default=0)
    s.add_argument("--to", type=int, default=20)
    s.add_argument("--per", type=int, default=8)
    s.set_defaults(func=cmd_strips)
    sub.add_parser("sheets").set_defaults(func=cmd_sheets)
    pg = sub.add_parser("pages")
    pg.add_argument("--per", type=int, default=120)
    pg.set_defaults(func=cmd_pages)
    sub.add_parser("csv").set_defaults(func=cmd_csv)
    f = sub.add_parser("finalize")
    f.add_argument("--threshold", type=float, default=5.0)
    f.add_argument("--min-size", type=int, default=5)
    f.set_defaults(func=cmd_finalize)
    a = ap.parse_args()
    a.func(a)




def pick_dev(G, seed=7):
    """One group per coloured symbol: the group whose (symbol, colour) keeps the most photos in
    training after removing it; ties broken at random (seed 7). Wild cards are never held out."""
    import random
    rng = random.Random(seed)
    tot = Counter()
    for g in G:
        tot[(g["symbol"], g["colour"])] += g["n"]
    dev = []
    for sym in ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "reverse", "skip", "plus_one"):
        cand = [g for g in G if g["symbol"] == sym]
        if not cand:
            continue
        best = max(tot[(g["symbol"], g["colour"])] - g["n"] for g in cand)
        ties = sorted([g for g in cand if tot[(g["symbol"], g["colour"])] - g["n"] == best], key=lambda g: g["group"])
        dev.append(rng.choice(ties))
    return dev


def cmd_apply(a):
    """Label every photo through the API (symbol label + metadata), tag and disable the UNO Go! DEV groups."""
    sys.path.insert(0, str(ROOT))
    import ei_dataset as E
    from concurrent.futures import ThreadPoolExecutor
    G = json.loads(GROUPS_FINAL.read_text())
    dev = pick_dev(G)
    dev_groups = {g["group"] for g in dev}
    print("UNO Go! DEV groups:")
    for g in dev:
        print(f"  g{g['group']:<3} {g['symbol']:<9} {g['colour']:<7} {g['n']:>3} photos "
              f"(photos of this symbol/colour left in training: "
              f"{sum(x['n'] for x in G if x['symbol'] == g['symbol'] and x['colour'] == g['colour']) - g['n']})")
    print(f"  total {sum(g['n'] for g in dev)} photos in {len(dev)} groups")
    if not a.apply:
        print("dry run; pass --apply to write")
        return
    jobs = []
    for g in G:
        is_dev = g["group"] in dev_groups
        for sid in g["ids"]:
            meta = {"source": "unogo_photos", "deck": "uno_go", "colour": g["colour"], "group": str(g["group"]),
                    "run": str(g["run"]), "label_conf": f"{g['conf']:.2f}"}
            if is_dev:
                meta["split"] = "dev_unogo"
            jobs.append((sid, g["symbol"], meta, is_dev))

    def one(job):
        sid, sym, meta, is_dev = job
        E.request("POST", f"/raw-data/{sid}/edit-label", body={"label": sym})
        E.request("POST", f"/raw-data/{sid}/metadata", body={"metadata": meta})
        if is_dev:
            E.request("POST", f"/raw-data/{sid}/disable")
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))
    (REV / "unogo_dev_groups.json").write_text(json.dumps([{k: g[k] for k in ("group", "symbol", "colour", "n", "ids")}
                                                           for g in dev], indent=1))
    print(f"applied {len(jobs)} labels; disabled {sum(j[3] for j in jobs)} DEV photos")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "apply":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--apply", action="store_true")
    cmd_apply(ap.parse_args())
    sys.exit(0)


if __name__ == "__main__":
    main()
