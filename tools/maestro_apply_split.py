#!/usr/bin/env python3
"""
Apply the approved split (reports/maestro_split_proposal.csv) to uno_maestro (1184383).

  python tools/maestro_apply_split.py apply    # state manifest -> metadata -> explicit validation set -> moves -> enable
  python tools/maestro_apply_split.py verify   # live check: categories, enabled state, metadata, no unit crossing
  python tools/maestro_apply_split.py adjust   # apply only samples whose live partition differs from the plan
  python tools/maestro_apply_split.py undo     # restore metadata, category and disabled state from the manifest

Partitions -> Edge Impulse:
  train       training category, enabled
  validation  validation category (project setting explicitValidationEnabled), enabled
  test        testing category, kept DISABLED until the user runs the test (no accidental use)
Every sample gets metadata `partition` and `split_unit`; test samples also `eval_subset`. Nothing is trained.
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
import maestro_split_plan as P  # noqa: E402

PLAN = ROOT / "reports" / "maestro_split_proposal.csv"
STATE = ROOT / "reports" / "maestro_split_applied.json"
REPORT = ROOT / "reports" / "maestro_split_report.json"
CAT = {"train": "training", "validation": "validation", "test": "testing"}
SUBSET = {"unogo_test_photos": "unogo_test_batch", "nano_cam": "nano_camera", "own_standard_photos": "standard_heldout"}


def pmap(f, xs, n=8):
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(f, xs))


def plan():
    rows = {int(r["sample_id"]): r for r in csv.DictReader(open(PLAN))}
    man = {r["sample_id"]: r for r in json.loads(M.MANIFEST.read_text())["rows"]}
    if set(rows) != set(man) or len(rows) != 2813:
        sys.exit("plan and upload manifest do not cover the same 2,813 samples")
    return rows, man


def target_meta(sid, row, man):
    m = dict(man[sid]["meta"])
    m["partition"] = row["partition"]
    m["split_unit"] = row["split_unit"] or "none"
    if row["partition"] == "test":
        m["eval_subset"] = SUBSET[row["source"]]
    if sid in P.VISUAL_COLOUR and not m.get("colour"):
        m["colour"], m["colour_source"] = P.VISUAL_COLOUR[sid], "visual_check"
    if row["note"]:
        m["split_note"] = row["note"][:200]
    return m


def cmd_apply():
    rows, man = plan()
    M.verify_project()
    live = {s["id"]: s for s in M.list_samples()}
    if set(live) != set(rows):
        sys.exit(f"refusing: project samples differ from the plan ({len(live)} live)")
    odd = [i for i, s in live.items() if s["category"] != "training" or not s["isDisabled"]
           or s["sha256Hash"] != man[i]["sha256"]]
    if odd:
        sys.exit(f"refusing: {len(odd)} samples are not in the uploaded state (training, disabled, same hash)")
    if STATE.exists():
        sys.exit(f"{STATE} exists; refusing to apply twice")
    full = {}
    pmap(lambda i: full.__setitem__(i, M.api("GET", f"/raw-data/{i}")["sample"]), list(live))
    STATE.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "project": M.PROJECT_ID,
                                 "explicitValidationEnabled_before": M.api("GET", "").get("explicitValidationEnabled"),
                                 "samples": {str(i): {"category": s["category"], "disabled": s["isDisabled"],
                                                      "metadata": s.get("metadata") or {}} for i, s in full.items()}},
                                indent=1))
    print("state saved:", STATE.name)
    # 1. metadata
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/metadata", {"metadata": target_meta(i, rows[i], man)}), list(rows))
    print("metadata written")
    # 2. explicit validation set
    M.api("POST", "", {"explicitValidationEnabled": True})
    info = M.api("GET", "")
    if info.get("explicitValidationEnabled") is not True:
        sys.exit("explicitValidationEnabled did not become true; stopping before any move")
    print("explicitValidationEnabled: true")
    # 3. pilot move to validation
    val = [i for i, r in rows.items() if r["partition"] == "validation"]
    test = [i for i, r in rows.items() if r["partition"] == "test"]
    train = [i for i, r in rows.items() if r["partition"] == "train"]
    M.api("POST", f"/raw-data/{val[0]}/move", {"newCategory": "validation"})
    if M.api("GET", f"/raw-data/{val[0]}")["sample"]["category"] != "validation":
        sys.exit("pilot move to validation did not take effect; stopping")
    print("pilot move to validation ok")
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/move", {"newCategory": "validation"}), val[1:])
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/move", {"newCategory": "testing"}), test)
    print(f"moved {len(val)} to validation, {len(test)} to testing")
    # 4. enable train + validation; test stays disabled
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/enable"), train + val)
    print(f"enabled {len(train) + len(val)} (train + validation); {len(test)} test samples stay disabled")
    cmd_verify()


def cmd_verify():
    rows, man = plan()
    M.verify_project()
    full = {}
    live = M.list_samples()
    for c in ("validation",):
        off = 0
        while True:
            r = M.api("GET", "/raw-data", category=c, limit=500, offset=off, includeDisabled="both")
            live += r["samples"]
            off += len(r["samples"])
            if not r["samples"] or off >= r["totalCount"]:
                break
    ids = [s["id"] for s in live]
    pmap(lambda i: full.__setitem__(i, M.api("GET", f"/raw-data/{i}")["sample"]), ids)
    problems = []
    for i, r in rows.items():
        s = full.get(i)
        if not s:
            problems.append((i, "missing"))
            continue
        want = target_meta(i, r, man)
        md = s.get("metadata") or {}
        bad = [k for k, ok in {"category": s["category"] == CAT[r["partition"]],
                               "enabled": s["isDisabled"] == (r["partition"] == "test"),
                               "sha256": s["sha256Hash"] == man[i]["sha256"], "label": s["label"] == r["label"],
                               "metadata": all(md.get(k) == v for k, v in want.items())}.items() if not ok]
        if bad:
            problems.append((i, bad))
    extra = sorted(set(full) - set(rows))
    # crossing checks on live metadata
    parts = defaultdict(set)
    for s in full.values():
        md = s.get("metadata") or {}
        if md.get("split_unit") not in (None, "none"):
            parts["unit:" + md["split_unit"]].add(md["partition"])
        if md.get("capture_group"):
            parts["group:" + md["source"] + ":" + md["capture_group"]].add(md["partition"])
        if md.get("source") == "own_standard_photos" and md.get("colour") and md["colour"] != "black":
            parts["std_card:" + md["colour"] + "_" + s["label"]].add(md["partition"])
    crossing = sorted(k for k, v in parts.items() if len(v) > 1)
    # physical UNO Go! cards across sources (expected by design: test batch / Nano cards are also in phone training)
    cards = defaultdict(set)
    for s in full.values():
        md = s.get("metadata") or {}
        if md.get("deck") == "uno_go" and md.get("card"):
            cards[md["card"]].add((md["source"], md["partition"]))
    unogo_cross = Counter(tuple(sorted({p for _, p in v})) for v in cards.values())
    train_val_cards = sorted(k for k, v in cards.items() if {"train", "validation"} <= {p for _, p in v})
    P3 = ("train", "validation", "test")
    pc = {c: {p: sum(1 for i, r in rows.items() if r["label"] == c and r["partition"] == p) for p in P3}
          for c in sorted({r["label"] for r in rows.values()})}
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "project": M.PROJECT_ID,
           "explicitValidationEnabled": M.api("GET", "").get("explicitValidationEnabled"),
           "samples": len(full), "problems": problems[:50], "n_problems": len(problems), "extra_samples": extra,
           "live_category_state": dict(Counter(f"{s['category']}/{'disabled' if s['isDisabled'] else 'enabled'}"
                                               for s in full.values())),
           "by_partition": dict(Counter(r["partition"] for r in rows.values())),
           "by_source_partition": {src: dict(Counter(r["partition"] for r in rows.values() if r["source"] == src))
                                   for src in sorted({r["source"] for r in rows.values()})},
           "eval_subsets": dict(Counter((s.get("metadata") or {}).get("eval_subset") for s in full.values()
                                        if (s.get("metadata") or {}).get("partition") == "test")),
           "by_class": pc, "units_or_groups_crossing_partitions": crossing,
           "unogo_physical_cards_by_partition_set": {"+".join(k): v for k, v in unogo_cross.items()},
           "unogo_physical_cards_in_train_and_validation": train_val_cards}
    REPORT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "by_class"}, indent=1))


def live_all():
    out = []
    for c in ("training", "validation", "testing"):
        off = 0
        while True:
            r = M.api("GET", "/raw-data", category=c, limit=500, offset=off, includeDisabled="both")
            out += r["samples"]
            off += len(r["samples"])
            if not r["samples"] or off >= r["totalCount"]:
                break
    return {s["id"]: s for s in out}


def cmd_adjust():
    rows, man = plan()
    M.verify_project()
    live = live_all()
    if set(live) != set(rows):
        sys.exit("refusing: project samples differ from the plan")
    diff = [i for i, r in rows.items() if (live[i].get("metadata") or {}).get("partition") != r["partition"]]
    if any(rows[i]["partition"] == "test" or (live[i].get("metadata") or {}).get("partition") == "test" for i in diff):
        sys.exit("refusing: the adjustment would touch test samples")
    print(f"{len(diff)} samples to adjust:", sorted(diff))
    if not diff:
        return
    st = ROOT / "reports" / f"maestro_split_adjust_{time.strftime('%Y%m%d_%H%M%S')}.json"
    st.write_text(json.dumps({"samples": {str(i): {"category": live[i]["category"], "disabled": live[i]["isDisabled"],
                                                   "metadata": live[i].get("metadata") or {}} for i in diff}}, indent=1))
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/metadata", {"metadata": {
        **(live[i].get("metadata") or {}), "partition": rows[i]["partition"]}}), diff)
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/move", {"newCategory": CAT[rows[i]["partition"]]}), diff)
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/enable"), [i for i in diff if live[i]["isDisabled"]])
    print("adjusted; previous state in", st.name)
    cmd_verify()


def cmd_undo():
    st = json.loads(STATE.read_text())
    M.verify_project()
    S = st["samples"]
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/metadata", {"metadata": S[i]["metadata"]}), list(S))
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/move", {"newCategory": S[i]["category"]}), list(S))
    pmap(lambda i: M.api("POST", f"/raw-data/{i}/{'disable' if S[i]['disabled'] else 'enable'}"), list(S))
    print(f"restored {len(S)} samples (explicitValidationEnabled left as is; before: "
          f"{st['explicitValidationEnabled_before']})")


if __name__ == "__main__":
    {"apply": cmd_apply, "verify": cmd_verify, "adjust": cmd_adjust, "undo": cmd_undo}[sys.argv[1]]()
