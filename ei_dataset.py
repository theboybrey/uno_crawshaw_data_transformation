#!/usr/bin/env python3
"""
Edge Impulse dataset housekeeping for the UNO project, via the Studio API.

Endpoints (from https://studio.edgeimpulse.com/openapi.yml):
  GET  /v1/api/{project}/raw-data?category=&limit=&offset=     list samples (samples, totalCount)
  GET  /v1/api/{project}/raw-data/{id}/image                   sample as JPEG
  POST /v1/api/{project}/raw-data/{id}/edit-label   {"label": ...}
  POST /v1/api/{project}/raw-data/{id}/move         {"newCategory": "training"|"testing"}

The API key is read from the EDG_API_KEY environment variable (falling back to a fresh
login shell, so a key exported in ~/.zshrc is found). It is never printed or written.

  python ei_dataset.py summary
  python ei_dataset.py download-unlabeled --out review/unlabeled
  python ei_dataset.py apply-labels --csv review/labels_proposed.csv [--yes]
  python ei_dataset.py split --seed 42 --test-frac 0.2 [--yes]
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ID = None                 # resolved from the API key (a project key sees one project)
PROTECTED_PROJECTS = {1182818, 1182926}   # original colour project and uno-symbol: never written to
# (uno-symbol, 1182926, is no longer reachable; the key in EDG_API_KEY is the uno-go project's)
BASE = "https://studio.edgeimpulse.com/v1"
CATEGORIES = ("training", "testing")
COLOURS = ("red", "yellow", "green", "blue")
SYMBOLS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
           "plus_two", "reverse", "skip")
VALID_LABELS = {f"{c}_{s}" for c in COLOURS for s in SYMBOLS} | {"plus_four", "wild_pick",
                                                                 "shuffle_hands"}
UNLABELED = {"", "unknown"}         # this project uploaded its unlabeled photos as "unknown"
_KEY = None


def api_key():
    global _KEY
    if _KEY:
        return _KEY
    key = os.environ.get("EDG_API_KEY", "")
    if not key:
        marker = "__EDGKEY__"
        out = subprocess.run(["zsh", "-lic", f'print -rn -- "{marker}$EDG_API_KEY"'],
                             capture_output=True, text=True).stdout
        key = out.split(marker, 1)[1].strip() if marker in out else ""
    if not key:
        sys.exit("EDG_API_KEY is not set.")
    _KEY = key
    return key


def project_id():
    """The project this API key belongs to (EI_PROJECT_ID env var overrides)."""
    global PROJECT_ID
    if PROJECT_ID is None:
        if True:                                     # always resolved from the key; no override, no fallback
            req = urllib.request.Request(f"{BASE}/api/projects",
                                         headers={"x-api-key": api_key(), "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                projects = json.loads(r.read())["projects"]
            if len(projects) != 1:
                sys.exit(f"key sees {len(projects)} projects; set EI_PROJECT_ID")
            PROJECT_ID = projects[0]["id"]
    return PROJECT_ID


def request(method, path, params=None, body=None, raw=False, retries=3):
    if method != "GET" and project_id() in PROTECTED_PROJECTS:
        raise RuntimeError(f"refusing {method} {path}: project {project_id()} is protected")
    url = f"{BASE}/api/{project_id()}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(body).encode() if body is not None else None
    headers = {"x-api-key": api_key(), "Accept": "*/*" if raw else "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                payload = r.read()
            if raw:
                return payload
            res = json.loads(payload)
            if not res.get("success", True):
                raise RuntimeError(f"{method} {path}: {res.get('error')}")
            return res
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"{method} {path}: HTTP {e.code} {e.read()[:300]!r}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if attempt < retries - 1:                # dropped connection: retry
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"{method} {path}: {e}") from None


def list_samples(category, page=500):
    out, offset = [], 0
    while True:
        res = request("GET", "/raw-data", {"category": category, "limit": page, "offset": offset,
                                           "includeDisabled": "both"})
        out += res["samples"]
        offset += len(res["samples"])
        if not res["samples"] or offset >= res["totalCount"]:
            return out


def all_samples():
    return {c: list_samples(c) for c in CATEGORIES}


def is_unlabeled(s):
    return (s.get("label") or "").strip() in UNLABELED


def source_of(s):
    return (s.get("metadata") or {}).get("source") or "own"


def cmd_summary(args):
    data = all_samples()
    for cat, ss in data.items():
        by_src = Counter(source_of(s) for s in ss)
        print(f"{cat}: {len(ss)} samples  by source {dict(by_src)}  "
              f"unlabeled {sum(is_unlabeled(s) for s in ss)}  "
              f"disabled {sum(bool(s.get('isDisabled')) for s in ss)}")
        odd = Counter(s["label"] for s in ss if not is_unlabeled(s) and s["label"] not in VALID_LABELS)
        if odd:
            print(f"  labels not in the valid list: {dict(odd)}")
    if args.labels:
        for cat, ss in data.items():
            c = Counter((s["label"], source_of(s)) for s in ss if not is_unlabeled(s))
            print(cat, dict(sorted(c.items())))


def cmd_download_unlabeled(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cat, ss in all_samples().items():
        for s in ss:
            if not is_unlabeled(s):
                continue
            img = request("GET", f"/raw-data/{s['id']}/image", raw=True)
            (out / f"{s['id']}.jpg").write_bytes(img)
            rows.append({"sample_id": s["id"], "category": cat, "filename": s.get("filename", ""),
                         "label_raw": repr(s.get("label")), "source": source_of(s),
                         "width": (s.get("imageDimensions") or {}).get("width"),
                         "height": (s.get("imageDimensions") or {}).get("height")})
    with open(out / "_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["sample_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} unlabeled samples downloaded to {out}/ "
          f"({dict(Counter(r['category'] for r in rows))})")


def cmd_apply_labels(args):
    rows = list(csv.DictReader(open(args.csv)))
    todo = [r for r in rows if r["proposed_label"] != "SKIP"]
    bad = [r for r in todo if r["proposed_label"] not in VALID_LABELS]
    if bad:
        sys.exit(f"invalid labels, nothing applied: {[(r['sample_id'], r['proposed_label']) for r in bad]}")
    print(f"{len(todo)} labels to apply, {len(rows) - len(todo)} SKIP")
    if not args.yes:
        print("dry run; pass --yes to apply")
        return
    for r in todo:
        request("POST", f"/raw-data/{r['sample_id']}/edit-label", body={"label": r["proposed_label"]})
    print("applied")
    left = [s for ss in all_samples().values() for s in ss if is_unlabeled(s)]
    skips = {int(r["sample_id"]) for r in rows if r["proposed_label"] == "SKIP"}
    print(f"unlabeled remaining: {len(left)} (SKIP rows: {len(skips)})")
    for s in left:
        print(f"  {s['id']}  {'SKIP' if s['id'] in skips else 'NOT IN CSV'}  {s.get('filename', '')}")


def plan_split(data, sources, frac, seed):
    """For each (label, source) group in `sources`: round(frac*n) to testing (>=1 if n>=2)."""
    groups = defaultdict(list)
    for cat, ss in data.items():
        for s in ss:
            if is_unlabeled(s) or s.get("isDisabled"):
                continue
            groups[(s["label"], source_of(s))].append((s["id"], cat))
    rng = random.Random(seed)
    plan = {}
    for key in sorted(groups):
        items = sorted(groups[key])
        label, src = key
        if src in sources:
            n = len(items)
            k = int(frac * n + 0.5)
            if n >= 2:
                k = max(k, 1)
            test_ids = set(i for i, _ in rng.sample(items, k))
        else:
            test_ids = set()                # kept entirely in training
        plan[key] = [(i, cat, "testing" if i in test_ids else "training") for i, cat in items]
    return plan


def report_plan(plan, title):
    print(f"\n== {title}")
    print(f"{'label':<18} {'source':<9} {'n':>4} {'test':>5} {'train':>6} {'moves':>6}")
    tot = defaultdict(Counter)
    moves = 0
    for (label, src), items in plan.items():
        t = sum(1 for *_, new in items if new == "testing")
        m = sum(1 for _, old, new in items if old != new)
        moves += m
        tot[src]["testing"] += t
        tot[src]["training"] += len(items) - t
        tot[src]["moves"] += m
        print(f"{label:<18} {src:<9} {len(items):>4} {t:>5} {len(items) - t:>6} {m:>6}")
    for src, c in tot.items():
        n = c["training"] + c["testing"]
        print(f"TOTAL {src:<9} train {c['training']:>5}  test {c['testing']:>4}  "
              f"({c['testing'] / max(n, 1):.1%} test)  moves {c['moves']}")
    print(f"total moves: {moves}")
    return tot


def cmd_split(args):
    data = all_samples()
    sources = set(args.sources.split(","))
    plan = plan_split(data, sources, args.test_frac, args.seed)
    tot = report_plan(plan, f"PLAN: split sources {sorted(sources)}; others all training")
    if args.compare:
        alt = plan_split(data, set(source_of(s) for ss in data.values() for s in ss),
                         args.test_frac, args.seed)
        report_plan(alt, "FOR COMPARISON ONLY: every source split 80:20 (not applied)")
    if not args.yes:
        print("\ndry run; pass --yes to apply the PLAN")
        return
    moves = [(i, new) for items in plan.values() for i, old, new in items if old != new]
    for i, new in moves:
        request("POST", f"/raw-data/{i}/move", body={"newCategory": new})
    print(f"moved {len(moves)} samples; re-verifying")
    after = all_samples()
    where = {s["id"]: c for c, ss in after.items() for s in ss}
    wrong = [(i, new, where.get(i)) for items in plan.values() for i, _, new in items
             if where.get(i) != new]
    print(f"samples not where planned: {len(wrong)} {wrong[:10]}")
    for cat, ss in after.items():
        print(cat, dict(Counter(source_of(s) for s in ss)))


SYMBOL_LABELS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                 "plus_two", "reverse", "skip", "plus_four", "wild_pick", "shuffle_hands")


def to_symbol(label):
    c, _, rest = label.partition("_")
    if c in COLOURS and rest in SYMBOL_LABELS:
        return rest
    return label


def table(data, key):
    c = Counter()
    for cat, ss in data.items():
        for s in ss:
            c[(key(s), cat, source_of(s))] += 1
    return c


def print_table(c, title):
    print(f"\n== {title}")
    labels = sorted({k[0] for k in c})
    cols = sorted({(k[1], k[2]) for k in c})
    print(f"{'label':<16}" + "".join(f"{cat[:5]}/{src[:8]:>8}".rjust(16) for cat, src in cols) + "   total")
    for l in labels:
        row = [c.get((l, cat, src), 0) for cat, src in cols]
        print(f"{l:<16}" + "".join(f"{v:>16}" for v in row) + f"{sum(row):>8}")
    print(f"{'TOTAL':<16}" + "".join(f"{sum(v for k, v in c.items() if (k[1], k[2]) == col):>16}" for col in cols)
          + f"{sum(c.values()):>8}")


def cmd_relabel(args):
    print(f"project {project_id()}")
    data = all_samples()
    print_table(table(data, lambda s: s["label"] + (" [disabled]" if s.get("isDisabled") else "")),
                "BEFORE: label x category/source (disabled marked)")
    changes = [(s["id"], s["label"], to_symbol(s["label"])) for ss in data.values() for s in ss
               if to_symbol(s["label"]) != s["label"]]
    enables = [s["id"] for ss in data.values() for s in ss
               if s.get("isDisabled") and source_of(s) == "crawshaw"]
    print_table(table(data, lambda s: to_symbol(s["label"])), "AFTER (planned): symbol x category/source")
    print("\nold -> new label counts:")
    for (old, new), n in sorted(Counter((o, n) for _, o, n in changes).items(), key=lambda x: (x[0][1], x[0][0])):
        print(f"  {old:<20} -> {new:<14} {n:>5}")
    odd = Counter(to_symbol(s["label"]) for ss in data.values() for s in ss
                  if to_symbol(s["label"]) not in SYMBOL_LABELS)
    print(f"\nlabel edits: {len(changes)}   crawshaw samples to re-enable: {len(enables)}   "
          f"non-symbol labels left: {dict(odd) or 'none'}")
    if not args.yes:
        print("dry run; pass --yes to apply")
        return
    from concurrent.futures import ThreadPoolExecutor
    jobs = [("POST", f"/raw-data/{i}/edit-label", {"label": new}) for i, _, new in changes]
    jobs += [("POST", f"/raw-data/{i}/enable", None) for i in enables]
    failed = []

    def one(j):
        try:
            request(j[0], j[1], body=j[2], retries=5)
        except Exception as e:                       # collected and reported, not fatal
            failed.append((j[1], str(e)[:120]))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, _ in enumerate(ex.map(one, jobs), 1):
            if n % 1000 == 0:
                print(f"  {n}/{len(jobs)} calls done", flush=True)
    print(f"{len(jobs)} calls, {len(failed)} failed {failed[:5]}")
    after = all_samples()
    bad = [(s["id"], s["label"]) for ss in after.values() for s in ss if s["label"] not in SYMBOL_LABELS
           and not is_unlabeled(s)]
    dis = [s["id"] for ss in after.values() for s in ss if s.get("isDisabled") and source_of(s) == "crawshaw"]
    print(f"applied. non-symbol labels now: {len(bad)} {bad[:10]}   disabled crawshaw now: {len(dis)}")
    print_table(table(after, lambda s: s["label"]), "VERIFIED AFTER: label x category/source")


def cmd_upload(args):
    pid = project_id()
    if pid in PROTECTED_PROJECTS:
        sys.exit(f"refusing to upload: key belongs to protected project {pid}")
    print(f"uploading {args.info} to project {pid}")
    d = Path(args.info).resolve().parent
    r = subprocess.run(["edge-impulse-uploader", "--api-key", api_key(), "--info-file",
                        Path(args.info).name, "--silent"], cwd=d, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(api_key(), "<key>")
    print("\n".join(l for l in out.splitlines() if l.strip())[-3000:])
    if r.returncode:
        sys.exit(f"uploader exited {r.returncode}")


def cmd_find(args):
    for cat, ss in all_samples().items():
        for s in ss:
            if args.name in (s.get("filename") or ""):
                print(json.dumps({"id": s["id"], "category": cat, "label": s["label"],
                                  "filename": s.get("filename"), "metadata": s.get("metadata"),
                                  "disabled": s.get("isDisabled")}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("summary")
    p.add_argument("--labels", action="store_true")
    p.set_defaults(func=cmd_summary)
    p = sub.add_parser("download-unlabeled")
    p.add_argument("--out", default="review/unlabeled")
    p.set_defaults(func=cmd_download_unlabeled)
    p = sub.add_parser("apply-labels")
    p.add_argument("--csv", default="review/labels_proposed.csv")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_apply_labels)
    p = sub.add_parser("split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--sources", default="own", help="comma list of sources to split; others stay training")
    p.add_argument("--compare", action="store_true", help="also show the split-everything plan")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_split)
    p = sub.add_parser("relabel", help="colour_symbol -> symbol, re-enable disabled crawshaw")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_relabel)
    p = sub.add_parser("upload", help="upload an info.labels set (never to a protected project)")
    p.add_argument("info")
    p.set_defaults(func=cmd_upload)
    p = sub.add_parser("find", help="show samples whose filename contains NAME")
    p.add_argument("name")
    p.set_defaults(func=cmd_find)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
