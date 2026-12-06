#!/usr/bin/env python3
"""
Clean UNO Go! Edge Impulse project (uno-go): upload and data switching. Key: EDG_API_KEY (uno-go).

  python tools/go_project.py check                 # key's project must not be 1182926 (and empty, for upload)
  python tools/go_project.py upload                # go/{unogo,composites,extra,stdtest} -> training, then disable
                                                   # DEV, composites, extra and test_v1_standard
  python tools/go_project.py enable <source,...>   # enable a source set (e.g. go_synth) for a run
  python tools/go_project.py disable <source,...>
  python tools/go_project.py state                 # enabled/disabled counts per source and split

Every enable/disable is appended to reports/go_switch_log.json (IDs, time, action), so it can be undone.
DEV (split dev_unogo) and test_v1_standard can never be enabled by this script.
"""
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import ei_dataset as E  # noqa: E402

GO = ROOT / "go"
LOG = ROOT / "reports" / "go_switch_log.json"
OLD = 1182926
NEVER = {"dev_unogo", "dev_v2", "test_v1_standard", "test_unogo_s2", "test_unogo_s3", "nano_test"}


def md(s):
    return s.get("metadata") or {}


def check(empty=False):
    pid = E.project_id()
    if pid == OLD:
        raise SystemExit(f"refusing: the key opens project {OLD}, not the new uno-go project")
    if empty:
        d = E.all_samples()
        n = sum(len(v) for v in d.values())
        if n:
            raise SystemExit(f"refusing: project {pid} is not empty ({n} samples)")
    return pid


def log(action, ids, what):
    entries = json.loads(LOG.read_text()) if LOG.exists() else []
    entries.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "project": E.project_id(), "action": action,
                    "what": what, "ids": sorted(ids)})
    LOG.write_text(json.dumps(entries, indent=1))


def post(ids, action):
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: E.request("POST", f"/raw-data/{i}/{action}"), ids))


def cmd_check(a):
    print("project", check(), "ok")


def cmd_upload(a):
    pid = check(empty=True)
    print(f"uploading to project {pid}")
    for folder in ("unogo", "composites", "extra", "stdtest"):
        E.cmd_upload(type("A", (), {"info": str(GO / folder / "info.labels")}))
    d = E.all_samples()
    tr = d["training"]
    off = [s["id"] for s in tr if md(s).get("split") in NEVER or md(s).get("source") in
           ("go_synth", "std_own", "std_own_aug", "hof_university", "allal", "visual_interfaces", "own_standard_test")]
    post(off, "disable")
    log("disable", off, "after upload: DEV, composites, extra (standard/public), test_v1_standard")
    cmd_state(a)


def switch(sources, action, where=None):
    """where: optional extra metadata filter "key=value" or "key!=value" (e.g. parent_source!=unogo_photos)."""
    check()
    srcs = set(sources.split(","))
    d = E.all_samples()
    ok = lambda m: True  # noqa: E731
    if where:
        k, neg, v = (*where.split("!=", 1)[:1], True, where.split("!=", 1)[1]) if "!=" in where else \
            (where.split("=", 1)[0], False, where.split("=", 1)[1])
        ok = lambda m: (m.get(k) != v) if neg else (m.get(k) == v)  # noqa: E731
    ids = [s["id"] for s in d["training"] if md(s).get("source") in srcs and md(s).get("split") not in NEVER
           and ok(md(s))]
    post(ids, action)
    log(action, ids, f"source in {sorted(srcs)}" + (f", {where}" if where else ""))
    print(f"{action}d {len(ids)}")


def cmd_state(a):
    d = E.all_samples()
    c = Counter((md(s).get("source"), md(s).get("split", "-"), "disabled" if s["isDisabled"] else "enabled")
                for s in d["training"])
    for k, v in sorted(c.items(), key=str):
        print(" ", k, v)
    en = [s for s in d["training"] if not s["isDisabled"]]
    print("enabled training:", len(en), "| classes:", len({s["label"] for s in en}),
          "| enabled without val_group:", sum(1 for s in en if not md(s).get("val_group")),
          "| testing:", len(d["testing"]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("enable", "disable"):
        switch(sys.argv[2], cmd, sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        {"check": cmd_check, "upload": cmd_upload, "state": cmd_state}[cmd](None)
