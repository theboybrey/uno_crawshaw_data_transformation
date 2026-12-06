#!/usr/bin/env python3
"""
Single test run of the live uno_maestro (1184383) model on the 335 test samples, int8.

  python tools/maestro_test.py run      # classify every test sample once, save predictions, score
  python tools/maestro_test.py score    # re-score the saved predictions (no new classification)

The test samples stay in the testing category. If Edge Impulse refuses to classify a disabled sample, the script
enables the test samples, classifies them, and disables them again; that state change is recorded in the output.
Scoring: a six_nine prediction is correct for a test six or nine (test labels are unchanged; see
tools/maestro_merge_six_nine.py). Subsets come from reports/maestro_split_proposal.csv.
Endpoint: POST /api/{projectId}/classify/v2/{sampleId}?variant=int8.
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

OUT = ROOT / "reports" / "maestro_test_run5.json"
EXPECTED_MODEL_CREATED = "2026-12-06T05:53:02.372Z"   # run 5 (job 57175946)
MERGED = {"six": "six_nine", "nine": "six_nine"}
SUBSET = {"unogo_test_photos": "unogo_test_batch", "own_standard_photos": "standard_heldout",
          "nano_cam": "nano_camera"}


def top(res):
    if isinstance(res, list):
        res = res[0]
    if isinstance(res, dict) and "classification" in res:
        res = res["classification"]
    return max(res, key=res.get), res


def classify(s):
    err = None
    for _ in range(3):
        try:
            r = M.api("POST", f"/classify/v2/{s['id']}", variant="int8")
            res = r.get("result") or r.get("classifications", [{}])[0].get("result")
            return s["id"], res, None
        except Exception as e:  # noqa: BLE001
            err = str(e)[:300]
            time.sleep(2)
    return s["id"], None, err


def set_disabled(ids, disabled):
    for i in ids:
        M.api("POST", f"/raw-data/{i}/{'disable' if disabled else 'enable'}")


def cmd_run():
    if OUT.exists():
        sys.exit(f"refusing: {OUT.name} exists; the test set is run once")
    M.verify_project()
    md = M.api("GET", "/training/keras/3/metadata")
    if md.get("created") != EXPECTED_MODEL_CREATED or "six_nine" not in md.get("classNames", []):
        sys.exit(f"refusing: live model is not run 5 (created {md.get('created')})")
    live = A.live_all()
    test = [s for s in live.values() if s["category"] == "testing"]
    if len(test) != 335 or not all(s["isDisabled"] for s in test):
        sys.exit(f"refusing: expected 335 disabled test samples, got {len(test)}")
    state = {"enabled_temporarily": False}
    probe = classify(test[0])
    if probe[2]:
        print("classifying a disabled sample failed:", probe[2], "-> enabling test samples temporarily", flush=True)
        state["enabled_temporarily"] = True
        state["probe_error"] = probe[2]
        set_disabled([s["id"] for s in test], False)
    try:
        with ThreadPoolExecutor(6) as ex:
            out = list(ex.map(classify, test))
    finally:
        if state["enabled_temporarily"]:
            set_disabled([s["id"] for s in test], True)
            after = A.live_all()
            state["redisabled_ok"] = all(after[s["id"]]["isDisabled"] for s in test)
            print("test samples disabled again:", state["redisabled_ok"])
    errs = [(i, e) for i, r, e in out if e]
    preds = {str(i): {"label": next(s["label"] for s in test if s["id"] == i), "result": r, "error": e}
             for i, r, e in out}
    OUT.write_text(json.dumps({"run": "run5", "model_created": md["created"], "variant": "int8",
                               "classified": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                               "state": state, "errors": len(errs), "predictions": preds}, indent=1))
    print(f"classified {len(out)}; errors {len(errs)}", errs[:2])
    cmd_score()


def cmd_score():
    rec = json.loads(OUT.read_text())
    src = {r["sample_id"]: r for r in csv.DictReader(open(ROOT / "reports" / "maestro_split_proposal.csv"))}
    per_sub, per_cls, conf = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), Counter()
    ok = n = 0
    for i, p in rec["predictions"].items():
        if p["result"] is None:
            continue
        pred, _ = top(p["result"])
        want = MERGED.get(p["label"], p["label"])
        hit = pred == want
        sub = SUBSET.get(src[i]["source"], src[i]["source"])
        for d, k in ((per_sub, sub), (per_cls, p["label"])):
            d[k][0] += hit
            d[k][1] += 1
        ok += hit
        n += 1
        if not hit:
            conf[(p["label"], pred)] += 1
    summary = {"accuracy": ok / n, "correct": ok, "scored": n, "errors": rec["errors"],
               "per_subset": {k: {"correct": a, "total": b, "accuracy": a / b} for k, (a, b) in sorted(per_sub.items())},
               "per_class": {k: f"{a}/{b}" for k, (a, b) in sorted(per_cls.items())},
               "top_errors": [f"{t} -> {p}: {c}" for (t, p), c in conf.most_common(15)]}
    rec["summary"] = summary
    OUT.write_text(json.dumps(rec, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"run": cmd_run, "score": cmd_score}[sys.argv[1]]()
