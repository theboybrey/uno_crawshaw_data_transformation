"""Write the 6 and 9 photos of the training and validation splits as the 240x320 RGBA view the web app reads
(centre 3:4 crop of the photo), for tools/sixnine_check.js. Test samples are never read.

  python tools/sixnine_dump.py OUT_DIR
"""
import csv, json, sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
part = {r["sample_id"]: r["partition"] for r in csv.DictReader(open(ROOT / "reports/maestro_split_proposal.csv"))}
index = []
for r in json.load(open(ROOT / "reports/maestro_manifest.json"))["rows"]:
    p = part.get(str(r["sample_id"]))
    if r["label"] not in ("six", "nine") or p not in ("train", "validation"):
        continue
    im = Image.open(ROOT / r["path"]).convert("RGB")
    w, h = im.size
    cw, ch = (h * 3 // 4, h) if w / h > 3 / 4 else (w, w * 4 // 3)
    im = im.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch)).resize((240, 320), Image.BILINEAR)
    name = f"{r['sample_id']}.rgba"
    (out / name).write_bytes(im.convert("RGBA").tobytes())
    index.append({"file": name, "label": r["label"], "partition": p, "deck": r["meta"]["deck"], "colour": r["meta"].get("colour"),
                  "src": r["path"]})
json.dump(index, open(out / "index.json", "w"), indent=0)
print(len(index), "images;", {k: sum(1 for i in index if i["partition"] == k) for k in ("train", "validation")})
