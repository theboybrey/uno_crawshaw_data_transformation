#!/usr/bin/env python3
"""Per-card DEV accuracy (UNO Go! DEV groups: symbol + colour + group) for runs in reports/experiments.jsonl.

  python tools/dev_cards.py U1 U2 ...
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import ei_dataset as E  # noqa: E402
import ei_train as T  # noqa: E402

runs = sys.argv[1:]
recs = {}
for line in open(ROOT / "reports" / "experiments.jsonl"):
    r = json.loads(line)
    if str(r.get("run")) in runs and r.get("dev_errors") is not None:
        recs[str(r["run"])] = r
dev = T.dev_samples(E.all_samples(), split="dev_unogo")
card = {s["id"]: (s["label"], (s.get("metadata") or {}).get("colour"), (s.get("metadata") or {}).get("group")) for s in dev}
n = Counter(card.values())
print(f"{'card (symbol colour group)':<30}{'n':>4}" + "".join(f"{r:>16}" for r in runs))
for c in sorted(n):
    row = f"{' '.join(map(str, c)):<30}{n[c]:>4}"
    for r in runs:
        wrong = [p for i, t, p in recs[r]["dev_errors"] if card[i] == c]
        top = Counter(wrong).most_common(1)
        row += f"{n[c] - len(wrong):>6}/{n[c]:<3}" + (f"({top[0][0][:5]})" if top else "").ljust(7)
    print(row)
