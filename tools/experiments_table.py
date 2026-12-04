#!/usr/bin/env python3
"""Render reports/experiments.jsonl as the markdown run table used in EXPERIMENTS.md."""
import json
import sys
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "reports" / "experiments.jsonl"


def pct(x):
    return f"{x * 100:.1f}%" if isinstance(x, (int, float)) else "-"


def kb(x):
    return f"{x / 1024:.0f} KB" if isinstance(x, (int, float)) else "-"


def main():
    rows = [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()] if LOG.exists() else []
    print("| run | what changed | val f32 | val int8 | dev int8 | RAM int8 | flash int8 | latency | train time | notes |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        note = r.get("note", "")
        if not r.get("train_ok"):
            note = (note + " training failed").strip()
        dev = f"{pct(r.get('dev_acc_int8'))} (n={r.get('dev_n', '-')})"
        print(f"| {r['run']} | {r['change']} | {pct(r.get('val_acc_float32'))} | {pct(r.get('val_acc_int8'))} | "
              f"{dev} | {kb(r.get('int8_ram'))} | {kb(r.get('int8_flash'))} | "
              f"{r.get('int8_latency_ms', '-')} ms | {r.get('train_s', 0) // 60} min | {note} |")


if __name__ == "__main__":
    main()
