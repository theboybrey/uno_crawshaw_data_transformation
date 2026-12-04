#!/usr/bin/env python3
"""
Training-only augmented copies of my own photos for the uno-symbol project (DATA_REPORT section 11).

Source: own photos in the training category that are not DEV (metadata split: dev) and not
disabled; the 68 test photos are never read. Originals are downloaded to aug/own_train_orig/.

  python tools/make_aug.py rot180   # aug/rot180/   one 180-degree copy per photo   (aug: rot180)
  python tools/make_aug.py aug3     # aug/own_aug3/ three copies per photo, seed 7 (aug: rot_bright_zoom)
                                    #   rotation U(-15, 15) deg, brightness x U(0.7, 1.3), zoom 1/U(0.85, 1.0)
  python ei_dataset.py upload aug/rot180/info.labels
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import ei_dataset as E  # noqa: E402
import ei_train as T  # noqa: E402

AUG = ROOT / "aug"
ORIG = AUG / "own_train_orig"


def sources():
    data = E.all_samples()
    src = [s for s in T.own_training(data)
           if (s.get("metadata") or {}).get("split") != "dev" and not s.get("isDisabled")]
    test_ids = {s["id"] for s in data["testing"]}
    assert not any(s["id"] in test_ids for s in src)
    ORIG.mkdir(parents=True, exist_ok=True)

    def dl(s):
        p = ORIG / f"{s['id']}.jpg"
        if not p.exists():
            p.write_bytes(E.request("GET", f"/raw-data/{s['id']}/image", raw=True))
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(dl, src))
    return [(str(s["id"]), s["label"]) for s in src]


def entry(fn, lab, meta):
    return {"path": fn, "name": fn[:-4], "category": "training", "label": {"type": "label", "label": lab},
            "metadata": {"source": "own", **meta}}


def rot180(src):
    out = AUG / "rot180"
    out.mkdir(parents=True, exist_ok=True)
    info = []
    for sid, lab in src:
        img = cv2.rotate(cv2.imread(str(ORIG / f"{sid}.jpg")), cv2.ROTATE_180)
        fn = f"{lab}.own_rot180_{sid}.jpg"
        cv2.imwrite(str(out / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        info.append(entry(fn, lab, {"aug": "rot180", "orig_id": sid}))
    return out, info


def aug3(src, seed=7):
    out = AUG / "own_aug3"
    out.mkdir(parents=True, exist_ok=True)
    rng, info = random.Random(seed), []
    for sid, lab in src:
        img = cv2.imread(str(ORIG / f"{sid}.jpg"))
        H, W = img.shape[:2]
        for k in range(3):
            ang, br, z = rng.uniform(-15, 15), rng.uniform(0.7, 1.3), rng.uniform(0.85, 1.0)
            a = cv2.warpAffine(img, cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1 / z), (W, H),
                               borderMode=cv2.BORDER_REFLECT)
            a = np.clip(a.astype(np.float32) * br, 0, 255).astype(np.uint8)
            fn = f"{lab}.own_aug{k}_{sid}.jpg"
            cv2.imwrite(str(out / fn), a, [cv2.IMWRITE_JPEG_QUALITY, 95])
            info.append(entry(fn, lab, {"aug": "rot_bright_zoom", "orig_id": sid, "rot_deg": f"{ang:.1f}",
                                        "brightness": f"{br:.2f}", "zoom": f"{1 / z:.2f}"}))
    return out, info


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("rot180", "aug3"):
        raise SystemExit(__doc__)
    src = sources()
    if sys.argv[1] == "aug3":
        # Same photo order as the rot180 list the campaign used.
        rot = AUG / "rot180" / "info.labels"
        if rot.exists():
            src = [(e["metadata"]["orig_id"], e["label"]["label"]) for e in json.loads(rot.read_text())["files"]]
    out, info = (rot180 if sys.argv[1] == "rot180" else aug3)(src)
    (out / "info.labels").write_text(json.dumps({"version": 1, "files": info}, indent=1))
    print(f"{len(src)} own training photos -> {len(info)} copies in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
