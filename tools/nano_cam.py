#!/usr/bin/env python3
"""
Nano 33 BLE Sense camera captures (160x120) added in Studio to uno-go.

  python tools/nano_cam.py prepare   # manifest, label fix (strip spaces), metadata, disable until checked
  python tools/nano_cam.py sheet     # review/nano_cards.jpg (one per card) + review/nano_cards_all.jpg
  python tools/nano_cam.py cards     # re-apply reports/nano_cam_cards.csv to metadata (after corrections)
  python tools/nano_cam.py split     # hold out ~25% of cards per symbol (seed 11) as split nano_test
  python tools/nano_cam.py undo      # restore labels, metadata and enabled state from the manifest

Card assignment (frame order by capture time -> colour) is in reports/nano_cam_cards.csv; it is a
proposal until the user's label check. A "card" is colour_symbol (one physical card per colour/symbol).
"""
import csv
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import ei_dataset as E  # noqa: E402
import go_project as G  # noqa: E402

MANIFEST = ROOT / "reports" / "nano_cam_manifest.json"
CARDS = ROOT / "reports" / "nano_cam_cards.csv"
IMG = ROOT / "go" / "nano_cam"
REVIEW = ROOT / "review"


def pmap(f, xs):
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(f, xs))


def md(s):
    return s.get("metadata") or {}


def nano_samples(d=None):
    d = d or E.all_samples()
    return sorted([s for c in d for s in d[c] if md(s).get("source") == "nano_cam"
                   or (not md(s).get("source") and (s.get("imageDimensions") or {}).get("width") == 160)],
                  key=lambda s: s["added"])


def read_cards():
    return {int(r["id"]): r for r in csv.DictReader(open(CARDS))}


def meta_for(r, extra=None):
    m = {"source": "nano_cam", "deck": "uno_go", "device": "nano33ble_cam", "colour": r["colour"],
         "card": f"{r['colour']}_{r['symbol']}", "frame": r["frame"], "captured": r["added"].replace("T", " ")[:19] + " UTC",
         "label_check": r.get("label_check", "pending")}
    if r.get("note"):
        m["note"] = r["note"]
    return {**m, **(extra or {})}


def cmd_prepare():
    """First run: all nano samples. Later runs: only samples not yet in the manifest (new captures)."""
    G.check()
    old = json.loads(MANIFEST.read_text())["samples"] if MANIFEST.exists() else {}
    ss = [s for s in nano_samples() if str(s["id"]) not in old]
    if not ss:
        raise SystemExit("no new nano samples")
    cards = read_cards()
    missing = [s["id"] for s in ss if s["id"] not in cards]
    if missing:
        raise SystemExit(f"{len(missing)} new samples have no row in {CARDS.name}, e.g. {missing[:5]}")
    for s in ss:
        if cards[s["id"]]["symbol"] != s["label"].strip():
            raise SystemExit(f"{s['id']}: label {s['label']!r} vs card symbol {cards[s['id']]['symbol']}")
    old.update({str(s["id"]): {
        "category": s["category"], "disabled": s["isDisabled"], "label": s["label"], "metadata": md(s),
        "added": s["added"], "filename": s["filename"], "size": s.get("imageDimensions")} for s in ss})
    MANIFEST.write_text(json.dumps({"samples": old}, indent=1))
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/disable"), ss)
    G.log("disable", [s["id"] for s in ss], "nano_cam: disabled until label check and nano_test split")
    test = [s for s in ss if s["category"] != "training"]
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/move", body={"newCategory": "training"}), test)
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/edit-label", body={"label": s["label"].strip()}),
         [s for s in ss if s["label"] != s["label"].strip()])
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/metadata",
                             body={"metadata": meta_for(cards[s["id"]])}), ss)
    print(f"prepared {len(ss)} new (moved {len(test)} from testing)")
    cmd_state()


def cmd_cards():
    G.check()
    cards = read_cards()
    ss = nano_samples()
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/metadata",
                             body={"metadata": {**{k: str(v) for k, v in md(s).items()},
                                                **meta_for(cards[s["id"]])}}), ss)
    cmd_state()


def cmd_split():
    G.check()
    cards = read_cards()
    if any(r.get("label_check") != "ok" for r in cards.values()):
        raise SystemExit("label check not recorded as ok in the cards csv")
    by_sym = defaultdict(set)
    for r in cards.values():
        by_sym[r["symbol"]].add(f"{r['colour']}_{r['symbol']}")
    rng = random.Random(11)
    held = set()
    for sym in sorted(by_sym):
        cs = sorted(by_sym[sym])
        held |= set(rng.sample(cs, max(1, round(0.25 * len(cs)))))
    ss = nano_samples()
    if any(md(s).get("label_check") != "ok" for s in ss):
        raise SystemExit("some nano_cam samples are not label_check ok; run cards first")
    test = [s for s in ss if md(s)["card"] in held]
    train = [s for s in ss if md(s)["card"] not in held]
    base = lambda s: {k: str(v) for k, v in md(s).items() if k not in ("split", "val_group")}  # noqa: E731
    # redoable: earlier split/val_group are dropped; held-out cards are disabled, the rest enabled
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/metadata", body={"metadata": {
        **base(s), "split": "nano_test"}}), test)
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/metadata", body={"metadata": {
        **base(s), "val_group": "nano_" + md(s)["card"]}}), train)
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/disable"), [s for s in test if not s["isDisabled"]])
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/enable"), [s for s in train if s["isDisabled"]])
    G.log("nano_split", [s["id"] for s in ss], f"nano_cam split seed 11: held {sorted(held)} -> nano_test "
          f"(disabled), {len(train)} training frames enabled (val_group = card)")
    out = ROOT / "reports" / "nano_split.json"
    hist = json.loads(out.read_text()) if out.exists() else []
    hist.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": 11, "symbols": sorted(by_sym),
                 "cards": sum(len(v) for v in by_sym.values()), "held_cards": sorted(held),
                 "nano_test_ids": sorted(s["id"] for s in test), "train_ids": sorted(s["id"] for s in train)})
    out.write_text(json.dumps(hist, indent=1))
    print("held out:", sorted(held), f"| nano_test {len(test)} frames, training {len(train)} frames")
    cmd_state()


def cmd_undo():
    m = json.loads(MANIFEST.read_text())["samples"]
    pmap(lambda i: E.request("POST", f"/raw-data/{i}/metadata",
                             body={"metadata": {k: str(v) for k, v in m[i]["metadata"].items()}}), list(m))
    pmap(lambda i: E.request("POST", f"/raw-data/{i}/edit-label", body={"label": m[i]["label"]}), list(m))
    pmap(lambda i: E.request("POST", f"/raw-data/{i}/move", body={"newCategory": m[i]["category"]}),
         [i for i in m if m[i]["category"] != "training"])
    pmap(lambda i: E.request("POST", f"/raw-data/{i}/enable"), [i for i in m if not m[i]["disabled"]])
    print(f"restored {len(m)}")


def cmd_state():
    from collections import Counter
    ss = nano_samples()
    print(len(ss), "nano_cam samples;", dict(Counter((s["category"], s["label"], "dis" if s["isDisabled"] else "en",
                                                     md(s).get("split", "-")) for s in ss)))
    print("cards:", dict(Counter(md(s).get("card") for s in ss)))


def cmd_sheet():
    import cv2
    import numpy as np
    cards = read_cards()
    by = defaultdict(list)
    for i, r in sorted(cards.items(), key=lambda kv: int(kv[1]["frame"])):
        by[(r["symbol"], r["colour"])].append((i, r))

    def tile(i, r, w=240, h=180, big=False):
        im = cv2.resize(cv2.imread(str(IMG / f"{i}.jpg")), (w, h), interpolation=cv2.INTER_CUBIC)
        pad = np.full((h + 24, w, 3), 255, np.uint8)
        pad[24:] = im
        txt = f"#{r['frame']} {r['colour']}_{r['symbol']}" if big else f"#{r['frame']}"
        if r.get("note"):
            txt += " *"
        cv2.putText(pad, txt, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return pad

    def sharp(i):
        g = cv2.imread(str(IMG / f"{i}.jpg"), 0)
        return cv2.Laplacian(g, cv2.CV_64F).var()

    order = sorted(by, key=lambda k: (k[0], k[1]))
    reps = [tile(*max(by[k], key=lambda ir: sharp(ir[0]) if not ir[1].get("note") else 0), w=320, h=240, big=True)
            for k in order]
    cols = 4
    while len(reps) % cols:
        reps.append(np.full_like(reps[0], 255))
    cv2.imwrite(str(REVIEW / "nano_cards.jpg"),
                np.vstack([np.hstack(reps[r:r + cols]) for r in range(0, len(reps), cols)]))
    rows = []
    for k in order:
        ts = [tile(i, r) for i, r in by[k]]
        lab = np.full((204, 150, 3), 255, np.uint8)
        cv2.putText(lab, k[1], (5, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(lab, k[0], (5, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        row = np.hstack([lab] + ts)
        rows.append(row)
    w = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    for p in range(0, len(rows), 8):
        cv2.imwrite(str(REVIEW / f"nano_cards_all_{p // 8}.jpg"), np.vstack(rows[p:p + 8]))
    print("written review/nano_cards.jpg and review/nano_cards_all_*.jpg")


if __name__ == "__main__":
    {"prepare": cmd_prepare, "cards": cmd_cards, "split": cmd_split, "undo": cmd_undo,
     "state": cmd_state, "sheet": cmd_sheet}[sys.argv[1]]()
