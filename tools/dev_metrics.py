#!/usr/bin/env python3
"""
DEV metrics per run from reports/experiments.jsonl: accuracy, macro-F1, per-class precision/recall,
confusion matrix and the watched confusion pairs.

  python tools/dev_metrics.py 20 22 24 [--out reports/dev_metrics.json]

Predictions are rebuilt from each run's dev_errors (wrong ones) plus the DEV labels (all others are
correct), so no model is re-run.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

PAIRS = [("two", "five"), ("three", "eight"), ("six", "nine"), ("four", "one"), ("seven", "one")]


def metrics(truth, pred):
    labels = sorted(set(truth.values()))
    cm = Counter((truth[i], pred[i]) for i in truth)
    per = {}
    for c in labels:
        tp = cm[(c, c)]
        fp = sum(v for (t, p), v in cm.items() if p == c and t != c)
        fn = sum(v for (t, p), v in cm.items() if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"n": tp + fn, "precision": prec, "recall": rec, "f1": f1}
    acc = sum(cm[(c, c)] for c in labels) / len(truth)
    return {"acc": acc, "correct": sum(cm[(c, c)] for c in labels), "n": len(truth),
            "macro_f1": sum(v["f1"] for v in per.values()) / len(per), "per_class": per,
            "confusion": {f"{t}->{p}": v for (t, p), v in sorted(cm.items())},
            "pairs": {f"{a}<->{b}": cm[(a, b)] + (cm[(b, a)] if b != "one" else 0) for a, b in PAIRS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    recs = {}
    for line in open(ROOT / "reports" / "experiments.jsonl"):
        r = json.loads(line)
        if str(r.get("run")) in a.runs and r.get("dev_errors") is not None and not r.get("invalid"):
            recs[str(r["run"])] = r
    import ei_dataset as E
    import ei_train as T
    data = E.all_samples()
    out = {}
    for run in a.runs:
        r = recs[run]
        dev = T.dev_samples(data, split=r.get("dev_split", "dev"), crop=r.get("dev_crop"))
        truth = {s["id"]: s["label"] for s in dev}
        pred = dict(truth)
        for i, _t, p in r["dev_errors"]:
            pred[i] = p
        out[run] = metrics(truth, pred)
    labels = sorted(next(iter(out.values()))["per_class"])
    print(f"{'':<14}" + "".join(f"{'run ' + str(k):>22}" for k in out))
    print(f"{'accuracy':<14}" + "".join(f"{m['correct']:>12}/{m['n']} {m['acc']:6.1%}" for m in out.values()))
    print(f"{'macro-F1':<14}" + "".join(f"{m['macro_f1']:>22.3f}" for m in out.values()))
    print(f"\n{'class (P / R)':<14}" + "".join(f"{'run ' + str(k):>22}" for k in out))
    for c in labels:
        print(f"{c:<14}" + "".join(f"{m['per_class'][c]['precision']:>14.2f} / {m['per_class'][c]['recall']:.2f}" for m in out.values()))
    print(f"\n{'watched pairs':<14}" + "".join(f"{'run ' + str(k):>22}" for k in out))
    for p in next(iter(out.values()))["pairs"]:
        print(f"{p:<14}" + "".join(f"{m['pairs'][p]:>22}" for m in out.values()))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
