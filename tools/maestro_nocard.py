#!/usr/bin/env python3
"""
no_card class for uno_maestro (1184383): background images so the model can say "no card".

  python tools/maestro_nocard.py build    # write nocard/*.jpg + reports/maestro_nocard.csv (local only)
  python tools/maestro_nocard.py sheet    # contact sheets review/nocard_*.jpg for a visual check
  python tools/maestro_nocard.py reject <id> ...   # mark crops that show part of a card (not uploaded)
  python tools/maestro_nocard.py upload   # upload the kept images, label no_card, to training / validation
  python tools/maestro_nocard.py undo     # disable every uploaded no_card sample (reversible)

Sources (metadata `source`):
  nocard_photo_crop  corner crops (35% of the side) of personally collected UNO Go! and standard-deck photos
                     (training- and validation-split photos only, never test), kept only if the crop has almost
                     no card pixels (white border or saturated card colour), then checked by eye;
  nocard_dtd         Describable Textures Dataset (textures/dtd, already local), 2-3 per category;
  nocard_board       frames from the Nano camera (nocard/board/*.npy, from tools/nano_grab_frame.py).
Split: a photo crop follows its source photo's split; DTD and board frames are split by seed (board frames: training
only, the frames of one session are near-duplicates). Nothing goes to the test set.
"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "nocard"
CSV = ROOT / "reports" / "maestro_nocard.csv"
UPLOADED = ROOT / "reports" / "maestro_nocard_uploaded.json"
SEED = 11
N_PHOTO = {"train": 150, "validation": 20}
N_DTD = {"train": 100, "validation": 15}


def card_pixel_fraction(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    white = (s < 45) & (v > 190)                       # card border / face
    # saturated card colours: red, yellow, green, blue bodies (wood is orange-brown with V mostly < 170)
    colour = (s > 120) & (v > 110) & ~((h >= 8) & (h <= 22) & (v < 190))
    return float(white.mean()), float(colour.mean())


def photo_crops(rows, part, rnd):
    out = []
    for split, n in N_PHOTO.items():
        cand = [r for r in rows if r["meta"]["source"] in ("unogo_photos", "own_standard_photos")
                and part.get(str(r["sample_id"])) == split]
        rnd.shuffle(cand)
        for r in cand:
            if sum(1 for o in out if o["split"] == split) >= n:
                break
            im = cv2.imread(str(ROOT / r["path"]))
            H, W = im.shape[:2]
            c = int(min(H, W) * 0.35)
            corners = [(0, 0), (0, W - c), (H - c, 0), (H - c, W - c)]
            rnd.shuffle(corners)
            for y, x in corners:
                crop = im[y:y + c, x:x + c]
                wf, cf = card_pixel_fraction(crop)
                if wf < 0.004 and cf < 0.01:
                    out.append({"img": cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA),
                                "source": "nocard_photo_crop", "split": split,
                                "origin": f"{r['path']}@{x},{y},{c}", "from_sample": str(r["sample_id"]),
                                "white_frac": round(wf, 4), "colour_frac": round(cf, 4)})
                    break
    return out


def dtd_images(rnd):
    cats = sorted(p for p in (ROOT / "textures" / "dtd" / "images").iterdir() if p.is_dir())
    pool = []
    for c in cats:
        files = sorted(c.glob("*.jpg"))
        rnd.shuffle(files)
        pool.append(files)
    picks, i = [], 0
    while len(picks) < sum(N_DTD.values()):
        files = pool[i % len(pool)]
        if files:
            picks.append(files.pop())
        i += 1
    rnd.shuffle(picks)
    out = []
    for k, f in enumerate(picks):
        im = cv2.imread(str(f))
        H, W = im.shape[:2]
        c = min(H, W)
        im = im[(H - c) // 2:(H - c) // 2 + c, (W - c) // 2:(W - c) // 2 + c]
        out.append({"img": cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA), "source": "nocard_dtd",
                    "split": "validation" if k < N_DTD["validation"] else "train",
                    "origin": str(f.relative_to(ROOT)), "from_sample": "", "white_frac": "", "colour_frac": ""})
    return out


def board_frames():
    out = []
    for f in sorted((OUT / "board").glob("*.npy")):
        rgb = np.load(f)
        out.append({"img": cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "source": "nocard_board", "split": "train",
                    "origin": str(f.relative_to(ROOT)), "from_sample": "", "white_frac": "", "colour_frac": ""})
    return out


def cmd_build():
    rows = json.loads((ROOT / "reports" / "maestro_manifest.json").read_text())["rows"]
    part = {r["sample_id"]: r["partition"] for r in csv.DictReader(open(ROOT / "reports" / "maestro_split_proposal.csv"))}
    rnd = random.Random(SEED)
    items = photo_crops(rows, part, rnd) + dtd_images(rnd) + board_frames()
    OUT.mkdir(exist_ok=True)
    recs = []
    for k, it in enumerate(items):
        name = f"nocard_{k:03d}.jpg"
        ok, enc = cv2.imencode(".jpg", it["img"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        (OUT / name).write_bytes(enc.tobytes())
        recs.append({"id": f"{k:03d}", "file": f"nocard/{name}", "source": it["source"], "split": it["split"],
                     "origin": it["origin"], "from_sample": it["from_sample"], "white_frac": it["white_frac"],
                     "colour_frac": it["colour_frac"], "sha256": hashlib.sha256(enc.tobytes()).hexdigest(),
                     "keep": "1"})
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    from collections import Counter
    print("built", len(recs), dict(Counter((r["source"], r["split"]) for r in recs)))


def load():
    return list(csv.DictReader(open(CSV)))


def cmd_sheet():
    recs = load()
    (ROOT / "review").mkdir(exist_ok=True)
    per = 60
    for s in range(0, len(recs), per):
        tiles = []
        for r in recs[s:s + per]:
            im = cv2.resize(cv2.imread(str(ROOT / r["file"])), (128, 128))
            cv2.putText(im, r["id"], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            tiles.append(im)
        while len(tiles) % 10:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
        p = ROOT / "review" / f"nocard_{s // per}.jpg"
        cv2.imwrite(str(p), sheet)
        print(p)


def cmd_reject(ids):
    recs = load()
    for r in recs:
        if r["id"] in ids:
            r["keep"] = "0"
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    print("rejected", sorted(ids), "kept", sum(r["keep"] == "1" for r in recs))


def cmd_upload():
    import maestro_upload as M
    if UPLOADED.exists():
        sys.exit("refusing: already uploaded (see reports/maestro_nocard_uploaded.json)")
    M.verify_project()
    recs = [r for r in load() if r["keep"] == "1"]
    done = []
    for r in recs:
        meta = {"source": r["source"], "origin": r["origin"], "nocard_id": r["id"], "sha256": r["sha256"]}
        if r["from_sample"]:
            meta["from_sample"] = r["from_sample"]
        body, ct = M.multipart(f"nocard_{r['id']}.jpg", (ROOT / r["file"]).read_bytes())
        res = M.http("POST", M.INGEST, body, {"Content-Type": ct, "x-label": "no_card", "x-metadata": json.dumps(meta),
                                             "x-disallow-duplicates": "1"}, retries=1)
        f = (res.get("files") or [{}])[0]
        if not res.get("success") or not f.get("success") or not f.get("sampleId"):
            raise RuntimeError(f"ingestion refused {r['id']}: {json.dumps(res)[:300]}")
        sid = f["sampleId"]
        if r["split"] == "validation":
            M.api("POST", f"/raw-data/{sid}/move", {"newCategory": "validation"})
        done.append({"id": r["id"], "sample_id": sid, "split": r["split"], "source": r["source"]})
        UPLOADED.write_text(json.dumps(done, indent=1))
    from collections import Counter
    print("uploaded", len(done), dict(Counter((d["source"], d["split"]) for d in done)))


def cmd_undo():
    import maestro_upload as M
    M.verify_project()
    done = json.loads(UPLOADED.read_text())
    for d in done:
        M.api("POST", f"/raw-data/{d['sample_id']}/disable")
    print("disabled", len(done))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "reject":
        cmd_reject(set(sys.argv[2:]))
    else:
        {"build": cmd_build, "sheet": cmd_sheet, "upload": cmd_upload, "undo": cmd_undo}[cmd]()
