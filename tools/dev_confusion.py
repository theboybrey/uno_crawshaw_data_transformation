#!/usr/bin/env python3
"""
Original-DEV confusion side by side for several runs (from reports/experiments.jsonl).

  python tools/dev_confusion.py 14 15 17

Prints per-symbol DEV accuracy per run and every (true -> predicted) error pair per run, with the
pairs that involve the UNO Go! classes (one/plus_one, plus_two/wild_plus_two, wild_pick) marked.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main():
    runs = [int(x) for x in sys.argv[1:]]
    recs = {}
    for line in open(ROOT / "reports" / "experiments.jsonl"):
        r = json.loads(line)
        if r.get("run") in runs and r.get("dev_errors") is not None:
            recs[r["run"]] = r                      # last record of a run wins (retries)
    import ei_dataset as E
    import ei_train as T
    dev = T.dev_samples(E.all_samples())
    truth = {s["id"]: s["label"] for s in dev}
    tot = Counter(truth.values())
    print(f"original DEV: {len(dev)} photos")
    print(f"\n{'symbol':<14}{'n':>3}" + "".join(f"{'run ' + str(r):>10}" for r in runs))
    for sym in sorted(tot):
        row = f"{sym:<14}{tot[sym]:>3}"
        for r in runs:
            wrong = sum(1 for _, t, _p in recs[r]["dev_errors"] if t == sym)
            row += f"{tot[sym] - wrong:>7}/{tot[sym]:<2}"
        print(row)
    print(f"{'total':<14}{len(dev):>3}" + "".join(f"{round(recs[r]['dev_acc_int8'] * len(dev)):>7}/{len(dev):<2}" for r in runs))
    watch = {"one", "plus_one", "plus_two", "wild_plus_two", "wild_pick", "plus_four"}
    pairs = sorted({(t, p) for r in runs for _, t, p in recs[r]["dev_errors"]})
    print(f"\n{'true -> predicted':<28}" + "".join(f"{'run ' + str(r):>8}" for r in runs))
    for t, p in pairs:
        mark = " *" if (t in watch or p in watch) else ""
        cnt = [sum(1 for _, a, b in recs[r]["dev_errors"] if (a, b) == (t, p)) for r in runs]
        print(f"{t + ' -> ' + p + mark:<28}" + "".join(f"{c or '':>8}" for c in cnt))
    print("(* involves one/plus_one, plus_two/wild_plus_two, wild_pick or plus_four)")


if __name__ == "__main__":
    main()
