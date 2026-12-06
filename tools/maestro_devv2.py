#!/usr/bin/env python3
"""
DEV v2 regression check: the 243 UNO Go! test-batch images (unogo_test_batch in the test set), int8, one model.

  python tools/maestro_devv2.py <run> <model_created>

Disclosure: these 243 images are part of the 335-sample test set that was run once on run 5
(reports/maestro_test_run5.json: 197/243). Running them again on a later model is a second use; the result is a
regression check requested for the no_card change, not a fresh held-out estimate.
Scoring as in tools/maestro_test.py (six_nine counts for a test six or nine). Test samples stay disabled.
Writes reports/maestro_devv2_<run>.json.
"""
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import maestro_upload as M  # noqa: E402
import maestro_apply_split as A  # noqa: E402
import maestro_test as MT  # noqa: E402

run, created = sys.argv[1], sys.argv[2]
out = ROOT / "reports" / f"maestro_devv2_{run}.json"
if out.exists():
    sys.exit(f"refusing: {out.name} exists")
M.verify_project()
md = M.api("GET", "/training/keras/3/metadata")
if md.get("created") != created:
    sys.exit(f"refusing: live model created {md.get('created')}, expected {created}")
src = {r["sample_id"]: r["source"] for r in csv.DictReader(open(ROOT / "reports" / "maestro_split_proposal.csv"))}
live = A.live_all()
batch = [s for s in live.values() if s["category"] == "testing" and src.get(str(s["id"])) == "unogo_test_photos"]
if len(batch) != 243 or not all(s["isDisabled"] for s in batch):
    sys.exit(f"refusing: expected 243 disabled test-batch samples, got {len(batch)}")
with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(MT.classify, batch))
errors = [e for _, _, e in res if e]
lab = {s["id"]: s["label"] for s in batch}
per, conf, ok = defaultdict(lambda: [0, 0]), Counter(), 0
preds = {}
for i, r, e in res:
    if r is None:
        continue
    pred, _ = MT.top(r)
    want = MT.MERGED.get(lab[i], lab[i])
    hit = pred == want
    ok += hit
    per[lab[i]][0] += hit
    per[lab[i]][1] += 1
    if not hit:
        conf[(lab[i], pred)] += 1
    preds[str(i)] = {"label": lab[i], "pred": pred}
run5 = json.loads((ROOT / "reports" / "maestro_test_run5.json").read_text())
r5 = {"correct": 0, "total": 0}
for i, p in run5["predictions"].items():
    if src.get(i) == "unogo_test_photos":
        pr, _ = MT.top(p["result"])
        r5["correct"] += pr == MT.MERGED.get(p["label"], p["label"])
        r5["total"] += 1
summary = {"run": run, "model_created": created, "classified": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
           "errors": len(errors), "correct": ok, "total": len(batch), "accuracy": ok / len(batch),
           "run5_same_images": r5, "per_class": {k: f"{a}/{b}" for k, (a, b) in sorted(per.items())},
           "top_errors": [f"{t} -> {p}: {c}" for (t, p), c in conf.most_common(12)],
           "predicted_no_card": sum(1 for p in preds.values() if p["pred"] == "no_card")}
out.write_text(json.dumps({**summary, "predictions": preds}, indent=1))
print(json.dumps(summary, indent=1))
