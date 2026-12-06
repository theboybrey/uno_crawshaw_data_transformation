#!/usr/bin/env python3
"""
Merge the classes six and nine into one class six_nine in uno_maestro (1184383), training and validation only.

On UNO Go! cards the six is the nine rotated 180 degrees (only an underline differs), and runs 1-4 could not
separate them on unseen cards. Test labels are NOT changed: at test time a six_nine prediction is scored as
correct for a six or a nine.

  python tools/maestro_merge_six_nine.py plan    # list the samples that would change; writes nothing online
  python tools/maestro_merge_six_nine.py apply   # relabel them, record old labels in reports/maestro_merge_six_nine.json
  python tools/maestro_merge_six_nine.py undo    # restore every label from that manifest

Endpoint: POST /api/{projectId}/raw-data/{sampleId}/edit-label {"label": ...} (SDK edgeimpulse_api 1.98.9).
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import maestro_upload as M  # noqa: E402
import maestro_apply_split as A  # noqa: E402

MERGE = {"six", "nine"}
NEW = "six_nine"
MANIFEST = ROOT / "reports" / "maestro_merge_six_nine.json"


def targets(live):
    return {i: s for i, s in live.items()
            if s["label"] in MERGE and s["category"] in ("training", "validation")}


def summary(live):
    return dict(sorted(Counter(f"{s['category']}/{s['label']}" for s in live.values()
                               if s["label"] in MERGE | {NEW}).items()))


def cmd_plan():
    M.verify_project()
    live = A.live_all()
    t = targets(live)
    print("current six/nine/six_nine counts:", summary(live))
    print(f"would relabel {len(t)} samples to {NEW}:", dict(Counter(f"{s['category']}/{s['label']}" for s in t.values())))
    return live, t


def cmd_apply():
    if MANIFEST.exists():
        sys.exit(f"refusing: {MANIFEST.name} exists (already applied?); undo first")
    live, t = cmd_plan()
    if any(s["category"] == "testing" for s in t.values()):
        sys.exit("refusing: a test sample was selected")
    rec = {"applied": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "new_label": NEW,
           "samples": [{"id": i, "old_label": s["label"], "category": s["category"]} for i, s in sorted(t.items())]}
    MANIFEST.write_text(json.dumps(rec, indent=1))
    done = 0
    for i in sorted(t):
        M.api("POST", f"/raw-data/{i}/edit-label", {"label": NEW})
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{len(t)}", flush=True)
    after = A.live_all()
    print(f"relabelled {done}; counts now:", summary(after))
    bad = [i for i in t if after[i]["label"] != NEW]
    test_changed = [i for i, s in after.items() if s["category"] == "testing" and s["label"] != live[i]["label"]]
    print("not relabelled:", bad, "| test labels changed:", test_changed)


def cmd_undo():
    M.verify_project()
    rec = json.loads(MANIFEST.read_text())
    for s in rec["samples"]:
        M.api("POST", f"/raw-data/{s['id']}/edit-label", {"label": s["old_label"]})
    print("restored", len(rec["samples"]), "labels; counts now:", summary(A.live_all()))
    MANIFEST.rename(MANIFEST.with_suffix(f".undone_{int(time.time())}.json"))


if __name__ == "__main__":
    {"plan": cmd_plan, "apply": cmd_apply, "undo": cmd_undo}[sys.argv[1] if len(sys.argv) > 1 else "plan"]()
