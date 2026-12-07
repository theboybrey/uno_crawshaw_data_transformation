"""6/9 check on the Nano (firmware/uno_maestro_nano/sixnine.h), via a host build (tools/sixnine_host.cpp).

  python tools/sixnine_nano.py parity HOST SN_DIR   # C++ == webapp/sixnine.js on the phone photos (tools/sixnine_dump.py)
  python tools/sixnine_nano.py tune HOST            # choose Nano settings on the Nano TRAINING frames of 6 and 9
  python tools/sixnine_nano.py validate HOST        # score the chosen settings once on the Nano VALIDATION frames

Nano frames are the 160x120 camera frames in go/nano_cam, resized to the board's 128x96 and quantised to RGB565
as the camera delivers them. Test frames are never read. Results go to reports/sixnine_nano.json.
"""
import csv, itertools, json, struct, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "sixnine_nano.json"
# The settings used on the board (chosen by `tune`, fixed before `validate`); also in sixnine.h nano_params().
NANO = dict(x0=0.15, x1=0.85, y0=0.05, y1=0.95, max_sat=120, min_val=60, val_frac=0.6, min_digit_pct=1.0,
            min_hole_pct=2.5, bar_min_w=0.45, bar_max_h=0.45, bar_min_aspect=2.2, bar_max_gap=0.7, wb=1, open=0)
ORDER = ["x0", "x1", "y0", "y1", "max_sat", "min_val", "val_frac", "min_digit_pct", "min_hole_pct", "bar_min_w",
         "bar_max_h", "bar_min_aspect", "bar_max_gap", "wb", "open"]


def run(host, frames, params=None):
    blob = b"".join(struct.pack("<ii", f.shape[1], f.shape[0]) + f.tobytes() for f in frames)
    args = [host] + ([str(params[k]) for k in ORDER] if params else [])
    out = subprocess.run(args, input=blob, capture_output=True, check=True).stdout.decode().strip().split("\n")
    return [(l.split(" ", 1)[0], l.split(" ", 1)[1] if " " in l else "") for l in out]


def nano_frames(split):
    part = {r["sample_id"]: r["partition"] for r in csv.DictReader(open(ROOT / "reports/maestro_split_proposal.csv"))}
    rows = [r for r in json.load(open(ROOT / "reports/maestro_manifest.json"))["rows"]
            if "nano_cam" in r["path"] and r["label"] in ("six", "nine") and part.get(str(r["sample_id"])) == split]
    frames = []
    for r in rows:
        im = np.asarray(Image.open(ROOT / r["path"]).convert("RGB").resize((128, 96), Image.BILINEAR))
        frames.append((im & np.array([0xF8, 0xFC, 0xF8], np.uint8)).copy())   # RGB565, as px565() expands it
    return rows, frames


def score(rows, res):
    right = sum(1 for r, (o, _) in zip(rows, res) if o == r["label"])
    wrong = sum(1 for r, (o, _) in zip(rows, res) if o in ("six", "nine") and o != r["label"])
    return right, wrong, len(rows) - right - wrong


def main():
    cmd, host = sys.argv[1], sys.argv[2]
    rep = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    if cmd == "parity":
        d = Path(sys.argv[3])
        idx = [r for r in json.loads((d / "index.json").read_text())]
        frames = [np.frombuffer((d / r["file"]).read_bytes(), np.uint8).reshape(320, 240, 4)[:, :, :3].copy() for r in idx]
        c = run(host, frames)
        js = json.loads(subprocess.run(["node", "-e", """
const fs=require('fs'),SN=require('%s');const d='%s';
const idx=JSON.parse(fs.readFileSync(d+'/index.json'));
console.log(JSON.stringify(idx.map(r=>{const o=SN.sixOrNine(fs.readFileSync(d+'/'+r.file),240,320,4);return o.result||'6/9';})));
""" % (ROOT / "webapp/sixnine.js", d)], capture_output=True, check=True, text=True).stdout)
        same = sum(1 for a, (b, _) in zip(js, c) if a == b)
        print(f"parity: C++ and JS agree on {same}/{len(js)} phone photos")
        rep["parity_phone_photos"] = {"agree": same, "total": len(js)}
    elif cmd == "tune":
        rows, frames = nano_frames("train")
        results = []
        grid = dict(x0=[0.15, 0.2, 0.25], y0=[0.05, 0.1], max_sat=[90, 120, 150], min_val=[40, 60, 90],
                    val_frac=[0.5, 0.6, 0.7], wb=[0, 1], open=[0, 1])
        for vals in itertools.product(*grid.values()):
            p = dict(NANO, **dict(zip(grid, vals)))
            p["x1"], p["y1"] = round(1 - p["x0"], 2), round(1 - p["y0"], 2)
            r, w, u = score(rows, run(host, frames, p))
            results.append((r - 3 * w, r, w, u, {k: p[k] for k in grid}))
        results.sort(key=lambda t: -t[0])
        for t in results[:10]:
            print(t[1:])
        rep["tune_train"] = {"frames": len(rows), "top": [dict(right=t[1], wrong=t[2], unsure=t[3], **t[4]) for t in results[:10]]}
    elif cmd == "validate":
        out = {}
        for split in ("train", "validation"):
            rows, frames = nano_frames(split)
            res = run(host, frames, NANO)
            r, w, u = score(rows, res)
            out[split] = {"frames": len(rows), "right": r, "wrong": w, "unsure": u,
                          "detail": [f"{x['path']} {x['label']} -> {o} ({why})" for x, (o, why) in zip(rows, res)]}
            print(f"{split}: {len(rows)} frames, right {r}, wrong {w}, unsure {u}")
        rep["nano_settings"] = NANO
        rep["result"] = out
    REPORT.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
