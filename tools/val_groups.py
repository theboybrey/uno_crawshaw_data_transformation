#!/usr/bin/env python3
"""
Grouped train/validation split for Edge Impulse (metadata key `val_group`).

  python tools/val_groups.py plan     # compute groups -> reports/val_groups_plan.json (no changes)
  python tools/val_groups.py apply    # write val_group to the planned samples (manifest of old metadata)
  python tools/val_groups.py undo     # restore the exact previous metadata from the manifest

Groups (only samples in the training category; DEV, the 68 test photos and their crops are never touched):
  own photos      burst = the same card shot in a row: own photos (training, DEV and test together)
                  sorted by capture time, a new burst when the label changes, the gap is > 120 s,
                  or a new session starts (gap > 20 min). Group `own_b<NNN>`.
  own aug copies  the group of their parent photo (metadata orig_id).
  crop copies     the group of their parent (metadata parent), so a later crop run is also grouped.
  public          `<source>:<original image>`: the Roboflow export name without `_jpg.rf.<hash>`,
                  so all crops and exports of one original photo stay together.
  near-duplicates groups joined (union-find) when any two members are within `--dhash` bits
                  (256-bit dHash, reports/audit_near_duplicates.json uses 20).
Edge Impulse then keeps all samples with the same `val_group` value on one side of the
train/validation split ("Split train/validation set on metadata key" = customValidationMetadataKey).
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import ei_dataset as E  # noqa: E402

PLAN = ROOT / "reports" / "val_groups_plan.json"
MANIFEST = ROOT / "reports" / "val_groups_manifest.json"
KEY = "val_group"
SESSION_GAP, BURST_GAP = 1200, 120


def md(s):
    return s.get("metadata") or {}


def ts(s):
    return datetime.fromisoformat(s["created"].replace("Z", "+00:00")).timestamp()


def base(name):
    return re.split(r"_(jpe?g|png)\.rf\.", name)[0]


def cmd_plan(a):
    d = E.all_samples()
    tr = d["training"]
    byid = {s["id"]: s for s in tr}
    # bursts over ALL own photos (train, DEV, test) so the burst numbering is complete; only training
    # samples get the key
    own = [s for s in tr if md(s).get("source") is None and not md(s).get("crop")] + list(d["testing"])
    own.sort(key=ts)
    burst, prev, sess, b = {}, None, 0, 0
    for s in own:
        if prev is not None and ts(s) - ts(prev) > SESSION_GAP:
            sess += 1
        if prev is None or ts(s) - ts(prev) > BURST_GAP or s["label"] != prev["label"] or sess != prev_sess:
            b += 1
        burst[s["id"]], prev, prev_sess = b, s, sess
    roles = defaultdict(set)
    for s in own:
        roles[burst[s["id"]]].add("test" if s.get("category") == "testing" or s in d["testing"]
                                  else md(s).get("split", "train"))

    def raw_group(s):
        m = md(s)
        if m.get("split") in ("dev", "test", "test_uncropped", "dev_unogo"):
            return None                                  # DEV / test and their copies: untouched
        if m.get("crop"):
            p = byid.get(int(m["parent"]))
            return raw_group(p) if p else None
        src = m.get("source")
        if src is None:
            return f"own_b{burst[s['id']]:03d}"
        if src == "own":
            return raw_group(byid[int(float(m["orig_id"]))])
        if m.get("src_image"):
            return f"{src}:{base(m['src_image'])}"
        return f"{src}:{s['id']}"
    enabled_ids = {s["id"] for s in tr if not s["isDisabled"]}
    scope = [s for s in tr if s["id"] in enabled_ids
             or (md(s).get("crop") and int(md(s).get("parent", 0)) in enabled_ids)]
    key = {s["id"]: raw_group(s) for s in scope}           # enabled samples + crop copies of them only
    key = {i: k for i, k in key.items() if k}
    uf = {}

    def find(x):
        while uf.setdefault(x, x) != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x
    merged = 0
    for p in json.loads((ROOT / "reports" / "audit_near_duplicates.json").read_text())["pairs"]:
        if p["dist"] <= a.dhash and p["a"] in key and p["b"] in key and find(key[p["a"]]) != find(key[p["b"]]):
            uf[find(key[p["a"]])] = find(key[p["b"]])
            merged += 1
    group = {i: find(k) for i, k in key.items()}
    enabled = {s["id"] for s in tr if not s["isDisabled"]}
    G = defaultdict(list)
    for i in enabled:
        G[group[i]].append(i)
    kind = lambda i: md(byid[i]).get("source") or "own"  # noqa: E731
    summary = {}
    for so in ("own", "hof_university", "allal", "visual_interfaces"):
        gs = [g for g, v in G.items() if kind(v[0]) == so or (so == "own" and kind(v[0]) == "own")]
        sizes = [len(G[g]) for g in gs]
        summary[so] = {"enabled_samples": sum(sizes), "groups": len(gs), "max_group": max(sizes),
                       "mean_group": round(sum(sizes) / len(gs), 2)}
    own_b = {group[i] for i in enabled if group[i].startswith("own_b")}
    leak = Counter(tuple(sorted(roles[int(g[5:])])) for g in own_b)
    plan = {"key": KEY, "dhash_merge_bits": a.dhash, "burst_gap_s": BURST_GAP, "session_gap_s": SESSION_GAP,
            "near_dup_merges": merged, "enabled_samples": len(enabled), "enabled_groups": len(G),
            "summary": summary, "own_bursts_by_roles": {"+".join(k): v for k, v in leak.items()},
            "assign": {str(i): g for i, g in group.items()}}
    PLAN.write_text(json.dumps(plan, indent=1))
    print(json.dumps({k: v for k, v in plan.items() if k != "assign"}, indent=1))
    print(f"{len(group)} training-category samples would get {KEY} ({len(enabled)} enabled)")


def cmd_apply(a):
    plan = json.loads(PLAN.read_text())
    d = E.all_samples()
    byid = {s["id"]: s for s in d["training"]}
    if any(str(s["id"]) in plan["assign"] for s in d["testing"]):
        raise SystemExit("plan touches the test set; refusing")
    old = {i: md(byid[int(i)]) for i in plan["assign"]}
    if any(m.get("split") in ("dev", "test", "test_uncropped") for m in old.values()):
        raise SystemExit("plan touches DEV/test samples; refusing")
    MANIFEST.write_text(json.dumps({"key": KEY, "previous_metadata": old}, indent=1))

    def one(i):
        E.request("POST", f"/raw-data/{i}/metadata", body={"metadata": {**{k: str(v) for k, v in old[i].items()},
                                                                         KEY: plan["assign"][i]}})
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, plan["assign"]))
    print(f"wrote {KEY} on {len(plan['assign'])} samples; previous metadata in {MANIFEST}")


def cmd_undo(a):
    m = json.loads(MANIFEST.read_text())

    def one(item):
        i, meta = item
        E.request("POST", f"/raw-data/{i}/metadata", body={"metadata": {k: str(v) for k, v in meta.items()}})
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, m["previous_metadata"].items()))
    print(f"restored metadata on {len(m['previous_metadata'])} samples")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--dhash", type=int, default=20)
    p.set_defaults(func=cmd_plan)
    sub.add_parser("apply").set_defaults(func=cmd_apply)
    sub.add_parser("undo").set_defaults(func=cmd_undo)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
