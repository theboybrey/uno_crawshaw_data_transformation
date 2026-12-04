#!/usr/bin/env python3
"""
Lower the share of one source in training by DISABLING (never deleting) samples.

  python tools/rebalance.py keep --source crawshaw --per-symbol 30   # disable the rest (seed 7)
  python tools/rebalance.py restore --source crawshaw                # re-enable what this script disabled

Disabled IDs are recorded in reports/rebalance_<source>.json so the change can be undone.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ei_dataset as E  # noqa: E402


def apply(ids, action):
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda i: E.request("POST", f"/raw-data/{i}/{action}"), ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["keep", "restore"])
    ap.add_argument("--source", default="crawshaw")
    ap.add_argument("--per-symbol", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rec = ROOT / "reports" / f"rebalance_{a.source}.json"
    data = E.all_samples()
    pool = [s for s in data["training"] if E.source_of(s) == a.source]
    if a.cmd == "restore":
        ids = set(json.loads(rec.read_text())["disabled"]) if rec.exists() else set()
        todo = [s["id"] for s in pool if s["id"] in ids and s.get("isDisabled")]
        apply(todo, "enable")
        print(f"re-enabled {len(todo)} {a.source} samples")
        return
    by = defaultdict(list)
    for s in pool:
        by[s["label"]].append(s)
    rng = random.Random(a.seed)
    keep, drop = [], []
    for lab in sorted(by):
        ss = sorted(by[lab], key=lambda s: s["id"])
        rng.shuffle(ss)
        keep += ss[:a.per_symbol]
        drop += ss[a.per_symbol:]
    prev = set(json.loads(rec.read_text())["disabled"]) if rec.exists() else set()
    to_enable = [s["id"] for s in keep if s.get("isDisabled") and s["id"] in prev]
    to_disable = [s["id"] for s in drop if not s.get("isDisabled")]
    apply(to_enable, "enable")
    apply(to_disable, "disable")
    rec.write_text(json.dumps({"per_symbol": a.per_symbol, "seed": a.seed,
                               "disabled": sorted(prev | {s["id"] for s in drop})}))
    print(f"{a.source}: keep {len(keep)} ({a.per_symbol}/symbol), disabled {len(to_disable)} now, "
          f"re-enabled {len(to_enable)}; record {rec.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
