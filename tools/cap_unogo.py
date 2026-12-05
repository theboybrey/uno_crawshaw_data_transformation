#!/usr/bin/env python3
"""
Cap the UNO Go! training photos per group (DEV groups untouched), keeping the most different ones.

  python tools/cap_unogo.py plan --per-group 10 [--symbols plus_one,wild_plus_two]
  python tools/cap_unogo.py apply                # disable the rest of the UNO Go! training photos
  python tools/cap_unogo.py restore              # re-enable everything this script disabled

Selection inside a group: greedy farthest-point sampling on a 256-bit dHash of the card cut-out
(start from the photo farthest from the group's mean hash). Nothing is deleted. The plan and the
disabled IDs are kept in reports/unogo_cap.json. With --symbols, only those symbols are kept
(capped) and every other UNO Go! training photo is disabled.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from synth_own import contour_cut  # noqa: E402

REV = ROOT / "review"
PLAN = ROOT / "reports" / "unogo_cap.json"


def dhash256(path):
    img = cv2.imread(str(path))
    m = contour_cut(img)
    ys, xs = np.nonzero(m)
    if len(xs) > 500:
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def farthest(hashes, k):
    H = np.stack(hashes).astype(np.int16)
    mean = H.mean(0)
    first = int(np.argmax(np.abs(H - mean).sum(1)))
    chosen = [first]
    dmin = (H != H[first]).sum(1)
    while len(chosen) < min(k, len(H)):
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dmin = np.minimum(dmin, (H != H[nxt]).sum(1))
    return chosen


def cmd_plan(a):
    G = json.loads((REV / "unogo_groups_final.json").read_text())
    dev = {g["group"] for g in json.loads((REV / "unogo_dev_groups.json").read_text())}
    syms = set(a.symbols.split(",")) if a.symbols else None
    keep, drop = [], []
    for g in G:
        if g["group"] in dev:
            continue
        if syms is not None and g["symbol"] not in syms:
            drop += g["ids"]
            continue
        hs = [dhash256(REV / "unogo" / f"{i}.jpg") for i in g["ids"]]
        idx = set(farthest(hs, a.per_group))
        keep += [i for k, i in enumerate(g["ids"]) if k in idx]
        drop += [i for k, i in enumerate(g["ids"]) if k not in idx]
    prev = json.loads(PLAN.read_text()) if PLAN.exists() else {}
    PLAN.write_text(json.dumps({"per_group": a.per_group, "symbols": sorted(syms) if syms else "all",
                                "keep": keep, "disable": drop,
                                "disabled_ever": sorted(set(prev.get("disabled_ever", [])) | set(drop))}, indent=1))
    print(f"plan: keep {len(keep)} UNO Go! training photos, disable {len(drop)} "
          f"({'symbols ' + ','.join(sorted(syms)) if syms else 'all symbols'}, {a.per_group}/group)")


def _post(ids, action):
    import ei_dataset as E
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: E.request("POST", f"/raw-data/{i}/{action}"), ids))


def cmd_apply(a):
    p = json.loads(PLAN.read_text())
    _post(p["keep"], "enable")
    _post(p["disable"], "disable")
    print(f"enabled {len(p['keep'])}, disabled {len(p['disable'])}")


def cmd_restore(a):
    p = json.loads(PLAN.read_text())
    _post(p["disabled_ever"], "enable")
    print(f"re-enabled {len(p['disabled_ever'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--per-group", type=int, default=10)
    p.add_argument("--symbols", default="")
    p.set_defaults(func=cmd_plan)
    sub.add_parser("apply").set_defaults(func=cmd_apply)
    sub.add_parser("restore").set_defaults(func=cmd_restore)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
