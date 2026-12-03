# Crawshaw UNO dataset → Edge Impulse crops: data report

Generated 2026-12-03 by `prepare_crawshaw.py` from the Roboflow export of the Crawshaw UNO dataset
(`lex-benjamin/uno-cards-e5smu` v1, MIT, YOLOv8 format). The export only labels each card's
**symbol**. The script adds the **colour** and writes crops named for Edge Impulse.

## 1. Input

| split | images | boxes |
|---|---|---|
| train | 6,295 | 18,885 |
| valid | 1,798 | 5,394 |
| test | 899 | 2,697 |
| **total** | **8,992** | **26,976** |

- Every image is 416×416 and has exactly 3 boxes, each covering one card's corner index.
- Boxes are small: the median is about 25 px square and 90% are 18–38 px. One box (out of 26,976) is about 116×154 px.
- Each of the 15 class IDs has 1,753–1,872 boxes.
- The Crawshaw split (train/valid/test) is ignored. Every crop is uploaded to Edge Impulse as **training** data (see §7).

## 2. Class-ID mapping (checked by eye on contact sheets)

The IDs in the label files are indices into the `data.yaml` `names` list, which Roboflow sorted as
strings: `['0','1','10','11','12','13','14','2',…,'9']`. So the IDs are **not** the digit values.

| ID | yaml name | symbol | EI label |
|---|---|---|---|
| 0 | 0 | zero | `<colour>_zero` |
| 1 | 1 | one | `<colour>_one` |
| 2 | 10 | Wild Draw Four (black) | `plus_four` |
| 3 | 11 | Draw Two | `<colour>_plus_two` |
| 4 | 12 | Reverse | `<colour>_reverse` |
| 5 | 13 | Skip | `<colour>_skip` |
| 6 | 14 | Wild (black, 4-colour oval) | `wild_pick` |
| 7–14 | 2–9 | two … nine | `<colour>_two` … `<colour>_nine` |

The result is 54 labels: 4 colours × 13 symbols, plus `plus_four` and `wild_pick`.
`shuffle_hands` does not appear in Crawshaw.

## 3. Cropping

- **Padding:** each box is padded by **10% per side** (`PAD = 0.10`). I compared 0.10, 0.25 and 0.40 on the same boxes. At 0.25 parts of the neighbouring card's symbol already show up in the crop, and at 0.40 many crops contain two symbols plus background.
- **Size:** crops are saved at **native resolution** (about 20–50 px) and only shrunk if the long side is over 64 px. They are never upscaled.
- **Occlusion filter:** a box is dropped if another box in the same image covers more than **10%** of its padded crop area (`MAX_OVERLAP = 0.10`). The filter runs before sampling.
  - It dropped **3,561 of 26,976 boxes (13.2%)**.
  - 41 of the dropped boxes were also unclear in colour.
  - The scarcest label after filtering is `blue_plus_two` with 126 boxes, so every label still reaches the cap.
- **Cap:** at most **80 crops per label** (`--per-class`), chosen at random (seed 42). This keeps Crawshaw from outweighing the project's own photos (about 5 per class).

## 4. Colour detection (OpenCV HSV, H 0–179, S/V 0–255)

A pixel counts as **coloured** if S ≥ 60 and V ≥ 70. Each coloured pixel votes for the colour whose hue range
contains it. The crop gets the winning colour if that colour has **≥ 60%** of the votes, and is sent to review
otherwise. Review also gets any crop with less than 5% coloured pixels. `plus_four` and `wild_pick` come
from the class ID, so they never go through colour detection.

**Hue boundaries** were placed at the low points between the four peaks of the hue histogram. The histogram
uses the coloured pixels of 500 random coloured-card crops (`huehist`):

![Hue histogram](reports/hue_histogram.png)

| colour | peak | hue range |
|---|---|---|
| red | 2 | 0–10 and 147–179 |
| yellow | 20 | 11–28 |
| green | 40 | 29–76 |
| blue | 116 | 77–146 |

- **11** (red|yellow) and **29** (yellow|green) are real valleys, at 12% and 11% of the lower peak. The yellow|green valley stayed at 29 for every saturation threshold tested (50, 60, 70, 90).
- **77** and **147** are the middles of empty stretches of the histogram.
- **MIN_SAT** was lowered from 90 to 60 because the pale blue cards have median saturation 80. At 90, 65% of blue pixels were ignored.

**Dark-olive brightness rule.** Some green 2s and 3s are printed in a dark olive whose hue (21–34) runs across
the yellow|green boundary. Before this rule, a scan of every box found 26 such crops labelled *yellow*. These cards are
far darker than any yellow card. Across all 6,463 crops on the yellow side of hue 29, the median brightness of
each crop's yellow and green pixels has a clear valley at **V = 137** (lower panel of the histogram). The rule:
**if yellow and green together win and their median V is below 137, the crop is green** (`OLIVE_MAX_VAL = 137`).

## 5. Output

Each cell is **boxes before filter / after occlusion filter / saved**:

| symbol | red | yellow | green | blue |
|---|---|---|---|---|
| zero | 521 / 456 / 80 | 245 / 219 / 80 | 419 / 367 / 80 | 614 / 527 / 80 |
| one | 323 / 292 / 80 | 536 / 489 / 80 | 382 / 349 / 80 | 513 / 478 / 80 |
| two | 394 / 346 / 80 | 525 / 442 / 80 | 397 / 340 / 80 | 459 / 394 / 80 |
| three | 382 / 325 / 80 | 655 / 558 / 80 | 292 / 248 / 80 | 422 / 355 / 80 |
| four | 485 / 425 / 80 | 573 / 521 / 80 | 405 / 363 / 80 | 317 / 280 / 80 |
| five | 465 / 400 / 80 | 535 / 465 / 80 | 446 / 380 / 80 | 340 / 294 / 80 |
| six | 518 / 456 / 80 | 469 / 411 / 80 | 499 / 435 / 80 | 331 / 285 / 80 |
| seven | 512 / 446 / 80 | 474 / 415 / 80 | 499 / 443 / 80 | 330 / 277 / 80 |
| eight | 446 / 395 / 80 | 501 / 440 / 80 | 505 / 445 / 80 | 306 / 259 / 80 |
| nine | 409 / 360 / 80 | 528 / 464 / 80 | 537 / 461 / 80 | 379 / 334 / 80 |
| plus_two | 855 / 711 / 80 | 440 / 351 / 80 | 418 / 340 / 80 | 150 / 126 / 80 |
| reverse | 430 / 393 / 80 | 422 / 376 / 80 | 494 / 438 / 80 | 414 / 383 / 80 |
| skip | 441 / 397 / 80 | 477 / 440 / 80 | 516 / 482 / 80 | 384 / 349 / 80 |
| **plus_four** (black) | 1824 / 1458 / 80 | | | |
| **wild_pick** (black) | 1768 / 1518 / 80 | | | |

| | crops |
|---|---|
| Colour assigned automatically by HSV | 4,160 (52 labels × 80) |
| Label taken from the class ID (black cards) | 160 (2 labels × 80) |
| Fixed in manual review | 0 (no manual review was done) |
| Rejected: colour unclear (winner share < 60%), not occluded | 14 → `crops/_rejected/` |
| **Saved for upload** | **4,320** |

The 14 rejected crops were not reviewed by hand (by choice). In the `--per-class 10` trial, the review crops were almost all corners half-covered by a card of another colour.
The "boxes" column counts only boxes that got a label. Boxes with an unclear colour are counted in the rejected row.
Before the occlusion filter, 55 of 23,329 coloured-card boxes
(0.24%) had an unclear colour.

**Imbalance in the source.** Colours are not evenly spread per symbol in Crawshaw. For example, `red_plus_two` has 855 boxes and
`blue_plus_two` only 150. I checked 60 crops from the most lopsided labels and found no labelling errors. The cap of 80 evens this out.

## 6. Spot checks

| check | crops looked at | colour errors |
|---|---|---|
| Sample run (`--per-class 10`), 10 random crops per colour | 40 | 0 |
| Same run, every crop of blue_skip, green_two, green_three, yellow_two, yellow_three (the labels the tuning changed) | 50 | 0 |
| Final set, 30 random crops | 30 | 0 |

That is **0 errors in 90** in the spot checks used for tuning, plus 0 in 30 on the final output. With
this sample size, the true error rate could still be up to about 3% (95% confidence, rule of three).
The dark-olive error (about 0.4% of yellow crops before the fix) was too rare for these random checks to catch. It was found by
scanning every box, which shows that random spot checks alone are not enough to find rare errors.

## 7. Edge Impulse upload

- File names follow `<label>.crawshaw_<n>_<source image>_<x>_<y>.jpg`. Edge Impulse reads the label from the part before the first dot, so every sample name contains `crawshaw`.
- `crops/info.labels` sets, for each crop:
  - `category: training`, so Crawshaw crops never go into the test set
  - the label
  - the sample name
  - metadata `source: crawshaw`, plus the original split, image name, class ID and whether the colour came from HSV or the class ID

## 8. Reproduce

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python prepare_crawshaw.py preview  --data data/crawshaw
.venv/bin/python prepare_crawshaw.py padcheck --data data/crawshaw --pads 0.10 0.25 0.40
.venv/bin/python prepare_crawshaw.py huehist  --data data/crawshaw --n 500
.venv/bin/python prepare_crawshaw.py crops    --data data/crawshaw --out crops --per-class 80
mkdir -p crops/_rejected && mv crops/_review/*.jpg crops/_rejected/
```
