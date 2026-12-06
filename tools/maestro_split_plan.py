#!/usr/bin/env python3
"""
Proposed group-aware train/validation/test split for uno_maestro. LOCAL ONLY: reads
reports/maestro_manifest.json, writes reports/maestro_split_proposal.csv and .json. Changes nothing in Edge Impulse.

Split units (all frames of a unit go to one partition):
  unogo_photos       capture_group = one run = one physical card (54 runs)
  unogo_test_photos  card within the test session (bursts of the same card merged: 73 bursts -> 54 cards)
  own_standard       coloured cards: label+colour (one burst per card; the old DEV/test frames with unknown
                     burst join their card through its colour); black cards: burst. Frames with neither a burst
                     nor a colour cannot be placed safely and always go to training.
  nano_cam           card
Partitions:
  test        all unogo_test_photos units; 1 standard unit per class with >= 3 units; the 4 nano_test cards
  validation  UNO Go! runs only: per class one of its two smallest runs, classes in random order, until ~10%
              of all images (standard and Nano units are small and stay in training), plus the Nano training
              cards of the same physical cards as those runs
  train       everything else (every class keeps >= 2 units in training)
"""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 11
# colour determined by visual check (review/maestro_nocolour_all.jpg, 2026-12-05): the 22 standard photos without
# colour metadata (bursts b034/b035/b039/b040/b042 and 4 without burst: green; b064/b067/b068: blue)
VISUAL_COLOUR = {3262024144: "green", 3262024145: "green", 3262024149: "green", 3262024150: "green", 3262024151: "green", 3262024152: "green", 3262024153: "green", 3262024171: "green", 3262024174: "green", 3262024175: "green", 3262024179: "green", 3262024187: "green", 3262024188: "green", 3262024189: "green", 3262024332: "blue", 3262024345: "blue", 3262024347: "blue", 3262024352: "blue", 3262024382: "green", 3262024387: "green", 3262024389: "green", 3262024390: "green"}
# classes kept wholly in training: shuffle_hands (7 photos, 2 bursts); plus_four (2 old-test photos with unknown
# burst, 3262024354/55, could be frames of any plus_four burst, so no burst can be held out without leakage risk)
NO_TEST = {"shuffle_hands", "plus_four"}


def unit_of(r):
    m, src = r["meta"], r["meta"]["source"]
    if src == "unogo_photos":
        return "go_run:" + m["capture_group"]
    if src == "unogo_test_photos":
        return "s2_card:" + m["card"]
    if src == "nano_cam":
        return "nano_card:" + m["card"]
    col, g = m.get("colour") or VISUAL_COLOUR.get(r["sample_id"]), m.get("capture_group")
    if col and col != "black":
        return f"std_card:{col}_{r['label']}"
    if g:                                   # black card burst, or colour unknown but burst known
        return "std_burst:" + g
    return None                             # unplaceable -> train


def note(r):
    m = r["meta"]
    if r["sample_id"] in VISUAL_COLOUR:
        return f"colour {VISUAL_COLOUR[r['sample_id']]} from visual check (no colour in metadata)"
    if not r["unit"]:
        return "black card, burst unknown: cannot be placed, kept in train"
    if m.get("capture_group_quality") == "inferred_from_id_order" and m.get("colour") == "black":
        return "burst inferred from shot order, unverified; kept in train (cannot belong to any held-out unit)"
    return ""


def main():
    rows = json.loads((ROOT / "reports" / "maestro_manifest.json").read_text())["rows"]
    # colour-unknown photos with a known burst: adopt the burst's card when the burst has a colour
    burst_card = {}
    for r in rows:
        m = r["meta"]
        if m["source"] == "own_standard_photos" and m.get("capture_group") and m.get("colour") not in (None, "black"):
            burst_card[m["capture_group"]] = f"std_card:{m['colour']}_{r['label']}"
    units = defaultdict(list)
    for r in rows:
        u = unit_of(r)
        if u and u.startswith("std_burst:") and u[10:] in burst_card:
            u = burst_card[u[10:]]
        r["unit"] = u
        if u:
            units[u].append(r)
    label_of = {u: Counter(x["label"] for x in v).most_common(1)[0][0] for u, v in units.items()}
    part = {}
    rng = random.Random(SEED)
    # test: whole test session, nano_test cards, 1 std unit per class (>= 3 units)
    nano_test = {x["meta"]["card"] for x in rows if x["meta"]["source"] == "nano_cam"
                 and x["meta"]["previous_role"] == "nano_test"}
    for u in units:
        if u.startswith("s2_card:") or (u.startswith("nano_card:") and u[10:] in nano_test):
            part[u] = "test"
    std_by_class = defaultdict(list)
    for u in sorted(units):
        if u.startswith("std_"):
            std_by_class[label_of[u]].append(u)
    for c, us in sorted(std_by_class.items()):
        us = sorted(us)
        rng.shuffle(us)
        if len(us) >= 3 and c not in NO_TEST:
            part[us[0]] = "test"
    # validation: UNO Go! runs only (target deck); per class one of its two smallest runs, classes in random
    # order, until ~10% of all images. Standard and Nano units stay in training (they are small).
    runs = defaultdict(list)
    for u in sorted(units):
        if u.startswith("go_run:"):
            runs[label_of[u]].append(u)
    target = 0.10 * len(rows)
    classes = sorted(c for c, us in runs.items() if len(us) >= 4)
    rng.shuffle(classes)
    n = 0
    for c in classes:
        if n >= target:
            break
        u = rng.choice(sorted(runs[c], key=lambda x: (len(units[x]), x))[:2])
        part[u] = "validation"
        n += len(units[u])
    # Nano cards of a physical card whose phone run is in validation go to validation too, so no UNO Go!
    # physical card is shared between training and validation (approved 2026-12-05)
    val_cards = {units[u][0]["meta"]["card"] for u, p in part.items() if p == "validation" and u.startswith("go_run:")}
    for u in sorted(units):
        if u.startswith("nano_card:") and u not in part and u[10:] in val_cards:
            part[u] = "validation"
    out = []
    for r in rows:
        p = part.get(r["unit"], "train") if r["unit"] else "train"
        m = r["meta"]
        out.append({"sample_id": r["sample_id"], "label": r["label"], "source": m["source"], "deck": m["deck"],
                    "colour": m.get("colour", ""), "capture_group": m.get("capture_group", ""),
                    "capture_group_quality": m.get("capture_group_quality", ""), "split_unit": r["unit"] or "",
                    "previous_role": m.get("previous_role", ""), "partition": p,
                    "note": note(r)})
    with open(ROOT / "reports" / "maestro_split_proposal.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # leakage check: no unit in two partitions
    up = defaultdict(set)
    for o in out:
        if o["split_unit"]:
            up[o["split_unit"]].add(o["partition"])
    assert all(len(v) == 1 for v in up.values())
    P = ("train", "validation", "test")
    summ = {"seed": SEED, "total": len(out), "by_partition": {p: sum(o["partition"] == p for o in out) for p in P},
            "by_source": {s: {p: sum(o["partition"] == p and o["source"] == s for o in out) for p in P}
                          for s in sorted({o["source"] for o in out})},
            "by_class": {c: {p: sum(o["partition"] == p and o["label"] == c for o in out) for p in P}
                         for c in sorted({o["label"] for o in out})},
            "units_by_class": {c: {p: len({o["split_unit"] for o in out if o["label"] == c and o["partition"] == p
                                           and o["split_unit"]}) for p in P} for c in sorted({o["label"] for o in out})},
            "validation_units": sorted(u for u, p in part.items() if p == "validation"),
            "test_units_non_s2": sorted(u for u, p in part.items() if p == "test" and not u.startswith("s2_card:"))}
    (ROOT / "reports" / "maestro_split_proposal.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("by_partition", "by_source", "validation_units", "test_units_non_s2")}, indent=1))
    print(f"{'class':<14}{'train':>6}{'val':>5}{'test':>5}   units t/v/te")
    for c, v in summ["by_class"].items():
        uu = summ["units_by_class"][c]
        print(f"{c:<14}{v['train']:>6}{v['validation']:>5}{v['test']:>5}   {uu['train']}/{uu['validation']}/{uu['test']}")


if __name__ == "__main__":
    main()
