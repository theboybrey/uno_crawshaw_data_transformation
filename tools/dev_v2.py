#!/usr/bin/env python3
"""
Turn the used test set test_unogo_s2 (243 photos, run once on U4) into DEV v2.

  python tools/dev_v2.py apply    # disable -> move testing to training -> metadata split: dev_v2
  python tools/dev_v2.py undo     # restore metadata, move back to testing, enable

Each sample is disabled BEFORE it is moved, so it is never enabled for training. The previous
metadata, category and disabled state are written to reports/dev_v2_manifest.json first.
Labels are not touched.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import ei_dataset as E  # noqa: E402
import go_project as G  # noqa: E402

MANIFEST = ROOT / "reports" / "dev_v2_manifest.json"


def md(s):
    return s.get("metadata") or {}


def pmap(f, xs):
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(f, xs))


def cmd_apply():
    G.check()
    d = E.all_samples()
    sel = [s for s in d["testing"] if md(s).get("source") == "test_unogo_s2"]
    if len(sel) != 243 or len(d["testing"]) != 243:
        raise SystemExit(f"expected 243 test_unogo_s2 samples in testing, found {len(sel)} of {len(d['testing'])}")
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} exists; refusing to overwrite")
    MANIFEST.write_text(json.dumps({"samples": {str(s["id"]): {"category": "testing", "disabled": s["isDisabled"],
                                                               "label": s["label"], "metadata": md(s)} for s in sel}},
                                   indent=1))
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/disable"), sel)
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/move", body={"newCategory": "training"}), sel)
    pmap(lambda s: E.request("POST", f"/raw-data/{s['id']}/metadata", body={"metadata": {
        **{k: str(v) for k, v in md(s).items()}, "split": "dev_v2", "former_split": "test_unogo_s2"}}), sel)
    G.log("dev_v2", [s["id"] for s in sel], "test_unogo_s2 -> training, disabled, split dev_v2")
    check()


def cmd_undo():
    m = json.loads(MANIFEST.read_text())["samples"]
    pmap(lambda i: E.request("POST", f"/raw-data/{i}/metadata",
                             body={"metadata": {k: str(v) for k, v in m[i]["metadata"].items()}}), list(m))
    pmap(lambda i: E.request("POST", f"/raw-data/{i}/move", body={"newCategory": "testing"}), list(m))
    pmap(lambda i: E.request("POST", f"/raw-data/{i}/enable"), [i for i in m if not m[i]["disabled"]])
    print(f"restored {len(m)} samples to testing")


def check():
    d = E.all_samples()
    v2 = [s for s in d["training"] if md(s).get("split") == "dev_v2"]
    print("dev_v2 in training:", len(v2), "| enabled:", sum(not s["isDisabled"] for s in v2),
          "| testing now:", len(d["testing"]),
          "| enabled training:", sum(1 for s in d["training"] if not s["isDisabled"]))


if __name__ == "__main__":
    {"apply": cmd_apply, "undo": cmd_undo, "check": check}[sys.argv[1]]()
