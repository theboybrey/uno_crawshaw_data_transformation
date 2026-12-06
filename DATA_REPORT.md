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

## 9. Labeling and train/test split (own photos)

Done on 2026-12-03 through the Edge Impulse Studio API (`ei_dataset.py`, project 1182818).
Endpoints: `raw-data` (list), `raw-data/{id}/image`, `raw-data/{id}/edit-label`, `raw-data/{id}/move`.

### Labeling

- The project held **360 of my own photos** (512×512) next to the 4,320 Crawshaw crops.
  - 22 already had labels.
  - **338 were unlabeled**, uploaded with the label `unknown` (268 training, 70 testing).
- Each of the 338 was downloaded and **looked at individually**, and given one of the 55 valid labels or SKIP.
  - 6 vs 9 was decided by the underline under the upright digit, with 6s and 9s checked at full size.
  - Colour was judged from the card body.
- Proposed confidence: 307 high, 21 medium (mostly slight blur), 10 low.
- I checked the proposals on a contact sheet. Decisions:
  - **7 blank Customizable Wild cards** (plain white oval): labelled `wild_pick`. They have no label of their own.
  - **2 very dark photos** in the blue_zero sequence: kept as `blue_zero`.
  - **1 SKIP** (3259057453: card mostly out of frame, plus the corner of a second card). Left as `unknown`, to be deleted in Studio.
  - No other corrections. All the other proposed labels were accepted.
- **337 labels were applied** through the API. Every label was then read back and matched the proposal (0 mismatches).
- Result: **359 labelled photos of my own, covering all 55 labels, with at least 5 per label**. One sample is left as `unknown`.

### Train/test split

- **Only my own photos were split. All 4,320 Crawshaw crops stay in training**, so the test set measures performance on real photos of my own cards only.
- **Method:** stratified by label. For each label:
  - n = that label's own photos
  - round(0.2 × n) of them go to testing, chosen at random (Python `random.Random(42)`, groups processed in sorted order, samples sorted by ID)
  - at least 1 goes to testing if the label has 2 or more photos
  - the rest go to training
  - this applies regardless of each photo's earlier category
- The split moved 117 samples. Afterwards I listed the project again and every sample was in its planned category, and re-running the plan gave 0 moves.
- Most labels have 5–7 photos, and rounding gives those only 1 test photo. That's why the test share is 18.9% rather than 20%.

| | training | testing |
|---|---|---|
| Own photos | 291 | 68 (+1 `unknown` SKIP awaiting deletion) |
| Crawshaw crops | 4,320 | 0 |
| **Total** | **4,611** | **68** labelled |

Test photos per label: 1 for 43 labels, 2 for 11 labels, 3 for `wild_pick` (14 photos).
For comparison, splitting Crawshaw 80:20 as well would have put 864 Crawshaw crops in testing, 93% of the test set.

Reproduce: `python ei_dataset.py split --seed 42 --test-frac 0.2 --sources own` (dry run; add `--yes` to apply).

## 10. Symbol-only model

From here on, the Edge Impulse model predicts only the card **symbol**. Colour is detected
in firmware (`firmware/colour_classify.h`). Work was done on 2026-12-03 in a clone of the
project, **uno-symbol (1182926)**. The original colour project (1182818) was not changed:
`ei_dataset.py` refuses any write to it.

Symbol labels (16): `zero one two three four five six seven eight nine plus_two reverse skip
plus_four wild_pick shuffle_hands`.

### 10.1 Relabel of the clone

- Every `{red,yellow,green,blue}_<symbol>` label was changed to `<symbol>`. `plus_four`, `wild_pick` and `shuffle_hands` were kept as they were.
- In the clone, all 4,320 Crawshaw samples were disabled. They were **re-enabled**.
- That came to **4,486 label edits and 4,320 re-enables** (8,806 API calls, 0 failed).
- I listed the project again afterwards: no colour labels and no disabled samples remain.
- Each of the 52 old colour labels covered 85–90 samples.

### 10.2 PDE3821 dataset (training only)

- **Source:** "UNO Card Recognition Software" by PDE3821, Roboflow Universe
  (https://universe.roboflow.com/pde3821-62doj/uno-card-recognition-software), **CC BY 4.0**.
  - The author name comes from Roboflow Universe search results. The dataset page refuses automated reads, so the name is **not yet checked** against the page.
- **What it is:** 1,890 images (train 1,323 / valid 377 / test 190), each with one card.
  - There are 54 colour+symbol classes with 35 annotations each.
  - Labels are 4-point polygons around the **whole card**: 1,867 have 4 points, a few have more, and 5 are plain boxes.
  - The images are synthetic: computer-drawn cards pasted onto texture photos, 416×416.
  - I don't know of any link to Crawshaw. It uses different card art and one card per image.
- **Mapping:** I checked it by eye with one preview sheet per symbol.
  - `<colour>_<symbol>` → `<symbol>`
  - `drawTwo` → `plus_two`
  - `wild_drawFour` → `plus_four`
  - `wild` → `wild_pick`
  - No class was left unmapped, and there is no `shuffle_hands` source.
- **Crops** (`prepare_pde.py`):
  - Each crop is the polygon's bounding rectangle, padded 5% per side, at native size, shrunk only if the long side is over 128 px. Long sides are 56–128 px.
  - All splits were used, with a cap of **100 per symbol** (seed 42), spread evenly: 25 per colour.
  - Nothing was skipped. plus_four and wild_pick have only 35 source images each.
- **Upload:** category **training**, metadata `source: pde3821` (plus the original class, split and image name).
  - I uploaded one file first and checked it through the API, then uploaded the rest.
  - Checked afterwards: 1,370 samples, all training, all enabled, labels match, no duplicates.

### 10.3 Final dataset of uno-symbol (counted through the API)

| symbol | crawshaw (train) | pde3821 (train) | own (train) | own (test) | total |
|---|---|---|---|---|---|
| zero | 320 | 100 | 18 | 4 | 442 |
| one | 320 | 100 | 24 | 6 | 450 |
| two | 320 | 100 | 18 | 4 | 442 |
| three | 320 | 100 | 19 | 5 | 444 |
| four | 320 | 100 | 21 | 5 | 446 |
| five | 320 | 100 | 21 | 5 | 446 |
| six | 320 | 100 | 18 | 4 | 442 |
| seven | 320 | 100 | 22 | 5 | 447 |
| eight | 320 | 100 | 21 | 5 | 446 |
| nine | 320 | 100 | 19 | 4 | 443 |
| plus_two | 320 | 100 | 21 | 5 | 446 |
| reverse | 320 | 100 | 20 | 5 | 445 |
| skip | 320 | 100 | 22 | 5 | 447 |
| plus_four | 80 | 35 | 10 | 2 | 127 |
| wild_pick | 80 | 35 | 11 | 3 | 129 |
| shuffle_hands | 0 | 0 | 6 | 1 | 7 |
| **total** | **4,320** | **1,370** | **291** | **68** | **6,049** |

- That's 5,981 training samples and 68 testing samples. **The test set is only my own photos.**
- **shuffle_hands has only 7 photos**, so expect it to be the weakest class.

### 10.4 Colour detection in firmware

- `firmware/colour_classify.h`, function `classify_colour(rgb, width, height[, cfg])`:
  - takes an RGB888 image and returns `RED/YELLOW/GREEN/BLUE/BLACK`
  - uses integer maths only, with no floating point and no heap memory
- **Method:**
  - Look at the central region of the frame and convert sampled pixels to 8-bit HSV.
  - Count votes from "coloured" pixels, using the hue boundaries from section 4.
  - Return BLACK if under 5% of pixels are coloured, or if no colour gets 60% of the votes.
- The integer HSV conversion matches OpenCV to within ±1 on 20,000 random pixels.
- `tools/test_colour.py` compiles the real header and runs it on all **359 labelled own photos**.
  - The true colour comes from the photo's label (`plus_four`, `wild_pick` and `shuffle_hands` count as BLACK).
  - Settings were **tuned only on the 291 training photos** and checked on the 68 test photos.

| configuration | train | test | all |
|---|---|---|---|
| Section 4 values (Crawshaw corners), whole frame | 68.0% | 70.6% | 68.5% |
| … central 50% of the frame | 77.7% | 73.5% | 76.9% |
| **Firmware default (tuned)** | **98.3%** | **98.5%** (67/68) | **98.3%** (353/359) |

What changed for whole-card photos of the physical deck, all in `COLOUR_CFG_DEFAULT`:
- **Central 50% of the frame**, sampling every 2nd pixel.
- **min_sat 60 → 150.** Under warm light the white parts of the card read as orange (hue 11–28, S 60–110) and outvoted the card colour. Card bodies have S around 185–245.
- **New `min_sat_blue` = 25, and min_val 70 → 30.** The deck's navy blue is dark (V around 45–70) and muted (S around 55–110).
- **Dark-olive rule off** (`olive_max_val = 0`). The deck's green is separated from yellow by hue alone (about 36 vs 23–27). With the rule on, dimly lit yellow cards were called green. The rule is still in `COLOUR_CFG_CRAWSHAW`.
- Values were taken from the middle of a range of settings that all scored 95.5–96.9% on the training photos, not from the single best point.
- The hue boundaries (11/29/77/147) are unchanged.

Confusion matrix (all 359 photos; rows = true, columns = predicted):

| | RED | YELLOW | GREEN | BLUE | BLACK |
|---|---|---|---|---|---|
| RED | 90 | 0 | 0 | 0 | 0 |
| YELLOW | 0 | 76 | 0 | 1 | 0 |
| GREEN | 0 | 0 | 77 | 0 | 0 |
| BLUE | 0 | 0 | 0 | 77 | 5 |
| BLACK | 0 | 0 | 0 | 0 | 33 |

Remaining errors:
- 5 very dark blue photos return BLACK. Two of them are the very dark blue_zero photos noted in section 9.
- 1 yellow +2 returns BLUE.

Reproduce:
```
python tools/test_colour.py                    # firmware default
python tools/test_colour.py --config crawshaw  # section 4 values
```

## 11. Training campaign data changes (uno-symbol, project 1182926)

All changes are training-only and nothing was deleted. Edge Impulse version 1 is the snapshot from
before the campaign, and version 2 is the final model. Results are in EXPERIMENTS.md.

| change | how | samples |
|---|---|---|
| DEV set | 20 % of own training photos, stratified by symbol, seed 7; metadata `split: dev`; **disabled** (still classifiable through the API) | 58 |
| rot180 copies | 180-degree copy of every non-DEV own training photo; metadata `aug: rot180`, `orig_id` | +233 |
| rotation/brightness/zoom copies | 3 per non-DEV own training photo, seed 7: rotation U(-15, 15) deg, brightness x U(0.7, 1.3), zoom 1/U(0.85, 1.0); metadata `aug: rot_bright_zoom` | +699 |
| Crawshaw share | kept 30 per symbol (seed 7), **disabled** the rest; IDs in reports/rebalance_crawshaw.json | 3870 disabled |
| PDE3821 share | kept 30 per symbol (seed 7), **disabled** the rest; IDs in reports/rebalance_pde3821.json | 920 disabled |

The 68 test photos were not touched. No augmented copy is made from a DEV or test photo; this is
checked through `orig_id`.

Enabled training data at the end: 1165 own (233 photos + 932 copies), 450 Crawshaw, 450 PDE3821.

Reproduce / undo:
```
python tools/make_aug.py rot180 && python ei_dataset.py upload aug/rot180/info.labels
python tools/make_aug.py aug3   && python ei_dataset.py upload aug/own_aug3/info.labels
python tools/rebalance.py keep --source crawshaw --per-symbol 30
python tools/rebalance.py keep --source pde3821  --per-symbol 30
python tools/rebalance.py restore --source crawshaw   # re-enable (undo)
python tools/ei_train.py run '{"run_no": 9, "change": "...", "lr": 0.001, "neurons": 256, "dropout": 0.1, "cycles": 100}'
```

## 12. More training data without new videos (campaign 2, 2026-12-04)

Training only. Nothing was deleted, and the 58 DEV and 68 test photos were never used as sources.
Results are in EXPERIMENTS.md ("Campaign 2").

### 12.1 own_synth: copy-paste composites from my own training photos
- **Script:** `tools/synth_own.py`.
- **Sources:** the 233 non-DEV own training photos (`aug/own_train_orig/`).
- **Cutouts:** the card is found as the largest bright region (Otsu on V, closing, convex
  hull), with GrabCut seeded from that region when the shape check fails (57 photos).
  Contact sheet of 30: 27 correct; the 3 wrong ones were cards running off the frame, where
  the hull took in a background wedge. All 32 cutouts whose mask touches the image border on
  more than 3 % of the border were excluded, leaving 201 cutouts (5-17 per symbol).
- **Composites:** 150 per symbol (2400; 9-30 per cutout, more for rare symbols).
  - Background: DTD textures (60 %) or generated plain/wood/cloth.
  - Card: scale 40-90 % of the frame, rotation 0-360°, corner perspective jitter up to 8 %.
  - Image changes: colour temperature, brightness and contrast shifts; blur (50 %), noise (50 %),
    shadow (60 %), glare spot (20 %), edge occluder (15 %).
- **Metadata:** `source: own_synth`, `parent: <sample id>`.
- **Outcome:** made DEV worse (run 10), so all 2400 are **disabled** (`reports/rebalance_own_synth.json`).

### 12.2 Public real-photo datasets (`ext_real/`, all CC BY 4.0)
The folder names do not match the sources. Metadata `source` gives the true dataset, and
`src_folder` gives the folder.

| folder | dataset (author) | `source` tag | used |
|---|---|---|---|
| ext_real/whatsapp | "UnoCards", Hof University of Applied Sciences, https://universe.roboflow.com/hof-university-of-applied-sciences-5x05r/unocards-z8f0f | hof_university | all 15 symbols (no shuffle_hands) |
| ext_real/hof | "UNO-Card (Detection 2)", testing-autolabeling, https://universe.roboflow.com/testing-autolabeling/detection-2-ts3nd | testing_autolabeling | digits 1-9, plus_two, skip, plus_four |
| ext_real/visual_interface | "Uno Card Detector", visual-interfaces, https://universe.roboflow.com/visual-interfaces/uno-card-detector | visual_interfaces | action cards only |
| ext_real/allal | "UnoCards", allal, https://universe.roboflow.com/allal/unocards-txo1n-2kvgy | allal | 15 symbols, corner indices |

**Checks:**
- All four are real photos, none grayscale.
- No near-duplicate image hashes against 1,200 sampled Crawshaw and PDE3821 images.
- The class → symbol mapping was checked on one preview sheet per symbol (`preview/ext_real/`).
- Colour-only classes were skipped, and so was visual_interface's `card_Draw Four Wild -4 and wild-`
  (mixes +4 and wild).

**Crops:** `tools/prepare_ext_real.py crops`, with these defaults:
- polygon → bounding box, PAD 0.05, long side ≤ 320 px;
- boxes < 24 px skipped, boxes overlapping another symbol box by > 10 % of their own area skipped;
- at most 100 per symbol per dataset (seed 42).

Per-dataset rules:
- **hof_university:** everything outside the card polygon is set to grey, so no face or
  background remains; crops where the YuNet face detector still finds a face were dropped (2).
  Full frames were never uploaded.
- **visual_interfaces:** phone photos only (`IMG_*`; 162 web/stock/product/screenshot boxes
  dropped), action cards only. 32 crops with wrong labels were dropped after review
  (`reports/ext_real_drop.json`):
  - shuffle_hands labelled wild: 17;
  - reverse/skip swapped: 8;
  - number cards labelled as actions (including a red 0 labelled draw_four): 3;
  - boxes around a whole table scene: 2;
  - a +4 labelled wild: 1;
  - an unclear partial card: 1.
- **testing_autolabeling:** boxes touching the image border on > 3 % of their perimeter dropped
  (26). 3 crops dropped after review: two upside-down 9s labelled "six" (this deck has no
  underline) and one partial card.
- **allal:** phone photos only (`IMG_*`/`PXL_*`; 117 boxes from screenshots and renders dropped),
  30 per symbol, 14 blank or misplaced boxes dropped. These crops are the small corner
  indices, not whole cards. Uploaded and then **disabled**; enabled only if DEV improves (run 12).

| source | crops uploaded | per symbol |
|---|---|---|
| hof_university | 958 | zero 31, one 55, two 49, three 54, four 85, five 52, six 50, seven 50, eight 48, nine 50, plus_two 100, reverse 100, skip 100, plus_four 69, wild_pick 65 |
| visual_interfaces | 383 | plus_two 99, reverse 94, skip 83, plus_four 27, wild_pick 80 |
| testing_autolabeling | 40 | one 6, two 1, three 7, four 4, five 4, six 5, seven 3, eight 2, nine 3, plus_two 3, skip 1, plus_four 1 |
| allal (disabled) | 436 | 25-30 per symbol (no shuffle_hands) |

Reproduce:
```
python tools/synth_own.py cutout && python tools/synth_own.py textures
python tools/synth_own.py compose --per-symbol 150 --exclude "$(cat synth/excluded.txt)"
python tools/prepare_ext_real.py inspect | samples | symbols | crops
python ei_dataset.py upload crops_real/<folder>/info.labels
python tools/rebalance.py keep --source allal --per-symbol 0      # disable a source
```

### 12.3 Final training data state (run 14, Edge Impulse version 3)
- **Enabled:**
  - own 1165 (233 photos + 932 copies);
  - hof_university 958, visual_interfaces 383, allal 436 (enabled after run 12 improved DEV),
    testing_autolabeling 40.
- **Disabled (not deleted):**
  - Crawshaw 4320 and PDE3821 1370 (all of each, after run 13);
  - own_synth 2400;
  - DEV 58.
- **Testing:** 68 own photos, untouched.

To re-enable a source: `python tools/rebalance.py restore --source <source>`.

## 13. Second deck: UNO Go! photos (2026-12-04)

**Source:** 2,132 of my own photos of a second deck, UNO Go! (UNO Express design, 56 cards).
- Uploaded to Edge Impulse with label `unknown`: 1,705 in training and 427 in testing.
- The 427 were moved to training (IDs in `reports/unogo_moved_from_testing.json`). The official
  test set stays the original 68 own photos, and the 58 DEV photos were not touched.
- Copies are in `review/unogo/` (gitignored). Each photo is a single card on a wooden table,
  shot in runs of 18-85 photos per card.

**New classes:**
- `plus_one`: coloured Draw One.
- `wild_plus_two`: black Wild Draw Two.

This deck has no coloured plus_two, no plus_four and no shuffle_hands. No other unknown symbols
were found.

**Labelling method** (`tools/label_unogo.py`):
1. **Order:** Edge Impulse sample ID = upload order = shot order. The 512x512 uploads carry no
   capture time.
2. **Automatic grouping** (card cut-out + 48x64 patch + hue histogram + dHash between consecutive
   photos) was **not reliable**. It merged same-colour cards in 4 places: green 4 + reverse,
   red skip + red +1, red 6 + red 9, and yellow +1 + yellow 1.
3. **Every photo was checked:** all 2,132 photos were viewed in order as zoomed card tiles
   (`review/unogo_pages/`), and the card changes were written as exact index ranges, giving
   54 runs (`review/unogo_ranges.json`).
4. **6 vs 9:** decided on the upright corner index (underline below), zoomed for every 6/9 run.
   This deck prints the centre digit in both orientations, and some cards were shot rotated 180°,
   so the centre digit alone is misleading.
5. **+1 vs 1 and black +2:** checked on the tiles.
6. **Groups:** 70, made of the runs split where the shot changes a lot (distance > 5), at least
   5 photos each (`review/unogo_groups_final.json`). Proposals were written to
   `review/unogo_labels.csv` and checked before applying.
7. **Low-confidence photos** (labels still certain):
   - 484 (blue +1) and 1107 (red 8): partial card at the frame edge;
   - 489-496: motion blur.

**Applied through the API:**
- Label = symbol.
- Metadata: `source: unogo_photos, deck: uno_go, colour: <c>, group, run, label_conf`.

**UNO Go! DEV set:** one group per coloured symbol (13 groups, 313 photos), with metadata
`split: dev_unogo`, disabled. For each symbol the group was chosen so that its colour keeps the
most photos in training; ties were broken at random (seed 7). Wild and Wild Draw Two were not
held out (one group each). For two, five and plus_one, the held-out colour has no other photos
in training.

| symbol | held-out group | colour | photos |
|---|---|---|---|
| zero | g10 | green | 20 |
| one | g58 | yellow | 10 |
| two | g55 | yellow | 65 |
| three | g48 | red | 15 |
| four | g53 | yellow | 31 |
| five | g3 | green | 21 |
| six | g35 | red | 13 |
| seven | g33 | red | 15 |
| eight | g67 | yellow | 20 |
| nine | g61 | yellow | 10 |
| reverse | g14 | blue | 14 |
| skip | g51 | yellow | 15 |
| plus_one | g57 | yellow | 64 |

**Leakage note:** DEV groups are whole shot sequences, but the same physical card may also
appear in training in another sequence (for example the second green-zero group).

Photos per symbol: plus_one 226, seven 177, six 173, zero 172, reverse 152, two 150, eight 144,
nine 144, four 143, skip 143, one 135, five 130, three 124, wild_pick 61, wild_plus_two 58.

### 13.1 How much UNO Go! went into training (campaign 3 runs)

| run | UNO Go! photos enabled | original DEV (int8) |
|---|---|---|
| 14 (campaign 2) | 0 | 67.2 % (39/58) |
| 15 (A), 16 (C) | 1,819 (all training groups) | 55.2 %, 51.7 % |
| 17 (D) | 556: 10 per group, farthest-apart by dHash | 51.7 % (30/58) |
| 18 (E), 19 | 40: plus_one 30 and wild_plus_two 10, 10 per group, farthest-apart | 56.9 %, 60.3 % |

- **Cap** (`tools/cap_unogo.py`): within each training group, greedy farthest-point sampling on a
  256-bit dHash of the card cut-out. DEV groups are never touched. Disabled photos are listed in
  `reports/unogo_cap.json`; `python tools/cap_unogo.py restore` re-enables them.
- **External test crops:** the "wa_detection2" crops are the 40 crops with source
  `testing_autolabeling` (section 12.2). They were disabled for run 19
  (`reports/rebalance_testing_autolabeling.json`) and used as an external test.

### 13.2 Final training data state (run 19, Edge Impulse version 4)

- **Enabled (2,982):** own 1,165 (233 photos + 932 copies), hof_university 958, allal 436,
  visual_interfaces 383, UNO Go! 40 (plus_one 30, wild_plus_two 10).
- **Disabled (not deleted):**
  - Crawshaw 4,320, PDE3821 1,370, own_synth 2,400;
  - UNO Go! 1,779 (cap) and 313 (UNO Go! held-out test);
  - testing_autolabeling 40 (external test);
  - DEV 58.
- **Testing:** 68 own photos, untouched.

### 13.3 Multi-deck evaluation (final model run 19, int8, top-1, threshold 0, each set run once)

| test set | photos | accuracy |
|---|---|---|
| Original 68 (own deck) | 68 | 60.3 % (41/68) |
| UNO Go! held-out test (13 groups) | 313 | 49.2 % (154/313) |
| External crops (testing_autolabeling) | 40 | 47.5 % (19/40) |
| Combined (pooled) | 421 | 50.8 % (214/421) |

- Val accuracy (int8): 79.4 %.
- Size: RAM 123 KB, flash 349 KB.
- Per-symbol results and the error analysis are in EXPERIMENTS.md (campaign 3).
- 106 of the 159 UNO Go! errors are predictions of plus_one, because plus_one is the main UNO Go!
  class in training: the model partly learned the deck's design rather than the symbol.

## 14. Audit (2026-12-05)

The full dataset and training-configuration audit (per-class counts, label and duplicate checks, train/validation/test roles, the 100 %/0 % split warning, and classification against detection) is in DATASET_AUDIT.md. Flagged samples are in reports/audit_flags.csv; nothing was relabelled.

## 15. Campaign 5: UNO Go! is the target deck (2026-12-05)

New clean Edge Impulse project **uno-go (1183917)**; the old project (1182926) is no longer reachable and is protected in `ei_dataset.py` (the key's project is checked before every upload; there is no fallback).

- **Local source:** `go/` (gitignored), built by `tools/go_prepare.py`:
  - `unogo` 2,132 UNO Go! photos (1,819 training + 313 DEV);
  - `composites` 1,500;
  - `extra` 2,438 standard-deck and public photos in the 15 classes;
  - `stdtest` the old 68 standard-deck test photos.
- **Classes (15):** zero to nine, reverse, skip, plus_one, wild_pick, wild_plus_two.
- **Grouped validation:** metadata `val_group`. UNO Go! photos use 10 consecutive shots of one card per group (`go_r<run>_c<k>`); extra photos keep their campaign-4 group, prefixed `std:`.
- **Switching:** `tools/go_project.py enable|disable <source>` logs every change in `reports/go_switch_log.json`. DEV (`dev_unogo`), `test_v1_standard` and `test_unogo_s2` can never be enabled by it.
- **State of the final candidate (U4):**
  - enabled training 4,257 = UNO Go! 1,819 + std_own 203 + std_own_aug 812 + hof_university 789 + allal 377 + visual_interfaces 257;
  - disabled: go_synth 1,500, dev_unogo 313, test_v1_standard 68;
  - testing category: empty.
- **Test set test_unogo_s2 (243 photos, category testing in uno-go, never trained on):**
  - Batch 1: 103 photos, iPhone 17, 2026-12-04 20:48-20:55, labels in `review/test_unogo_s2_labels.csv`.
  - Batch 2: 140 photos, 2026-12-05 07:49-07:56.
    - Inventory in `reports/photos_manifest_unogo_batch3.csv`: capture time, sha256; no placeholders, all ≥ 789 KB.
    - Converted with sips (JPEG q88, long side 640, sRGB). The HEIC originals were moved to the macOS Trash.
    - Labels in `review/test_unogo_s2_labels_batch3.csv`.
  - The user confirmed all 243 labels.
  - All 243 JPEGs were rotated upright from their EXIF orientation tag, losslessly with `jpegtran -perfect` (`reports/unogo_batch2_rotation.json`: before/after sha256).
  - Coverage: every card of the deck, 15-20 photos per number and action symbol, 6 each for Wild and Wild Draw Two. Green zero has 3 (1 of the 2 extra was shot).
  - **Distribution shift against training:**
    - The cards lie mostly sideways (landscape, 174 of 243) on carpet, in a different room and light.
    - All UNO Go! training and DEV photos show the card upright (portrait) on a wooden table.
- Run results are in EXPERIMENTS.md (Campaign 5).


## 16. Nano 33 BLE Sense camera captures (2026-12-05)

- **What arrived:** 79 captures added through Edge Impulse Studio to uno-go, 2026-12-05 22:58-23:47 UTC.
  - 160x120 RGB, device type EDGE_IMPULSE_CLI, no metadata, all in training and enabled.
  - Labels were symbol-only, two with a leading space (" three" 22, " five" 21, nine 18, six 18).
  - No new photo folders (photos/unogo_train3/, photos/unogo_test3/ absent).
- **Labelling (`tools/nano_cam.py`, `reports/nano_cam_cards.csv`, manifest `reports/nano_cam_manifest.json`):**
  - Labels stripped of spaces; the symbol labels were already correct.
  - Upside-down cards were read by the upright corner digit and its underline, not the centre.
  - Colour from the card's edge marker (UNO Go!: circle red, star yellow, triangle green, square blue).
    The Nano's colour cast makes blue and green look alike, so hue alone is not reliable.
  - Metadata: source nano_cam, device nano33ble_cam, colour, card = colour_symbol, frame, captured.
  - 16 cards: four symbols (three, five, six, nine) x four colours.
    Frame 68 has no visible marker and was kept as green five, as the user decided.
  - Flagged frames (double exposure, rolling-shutter warp, pen over the centre, blur) are kept.
  - The user checked and confirmed the labels and cards.
- **Provisional nano_test split (seed 11, whole cards, 1 of 4 per symbol):**
  - Held out (split nano_test, disabled): green_three, yellow_five, yellow_nine, yellow_six = 19 frames.
  - Training: 60 frames, enabled, val_group = nano_<card>. Enabled training is now 9,774 (V1 data + 60).
  - nano_test is in the never-enable list of `tools/go_project.py`. History in `reports/nano_split.json`.
  - This split will be redone over all 15 symbols once the other 11 symbols are captured.
    nano_test has not been run on any model, so redoing it does not use the test.

## 17. Migration of the personally collected originals to uno_maestro (2026-12-05)

- **Target:** Edge Impulse project uno_maestro (1184383), key `EDG_UNO_MAESTRO_KEY` (sent only as a request header).
  The project ID and name were re-checked right before the upload. It was empty (0 samples, no impulse).
- **Uploaded: 2,813 original images, 18 classes** (`tools/maestro_upload.py`, manifest `reports/maestro_manifest.json`):

  | source | images | from |
  |---|---|---|
  | own_standard_photos | 359 | `crop/orig/`: 233 training + 58 old DEV + 68 old test (standard deck) |
  | unogo_photos | 2,132 | `go/unogo/`: 1,819 training + 313 dev_unogo |
  | unogo_test_photos | 243 | `go/test_s2/`: test_unogo_s2, later DEV v2 |
  | nano_cam | 79 | `go/nano_cam/`: Nano 33 BLE Sense captures |

- **Excluded:** the 932 augmented copies, the synthetic composites and own_synth, and all public data
  (Crawshaw, PDE3821, Hof University, Allal, Visual Interfaces, testing_autolabeling). The unusable SKIP photo was also left out.
- **Labels:** kept as they were. plus_two (26), plus_four (12) and shuffle_hands (7) exist only in the standard deck,
  and plus_one and wild_plus_two only in UNO Go!.
- **Metadata on every sample:**
  - `source`, `deck`, `previous_role`, `sha256`, original project and sample ID;
  - `colour` and `card` where known;
  - `capture_group` with `capture_group_quality`:
    - card run (UNO Go!), burst (test photos, standard training photos), card (Nano);
    - `inferred_from_id_order` for 56 old DEV photos;
    - `unknown` for the 68 old test photos and 2 DEV photos, whose capture times were only in the unreachable project 1182926.
  - Standard-deck colour comes from the checked colour labels of the byte-identical photos in the first project (337 of 359).
    The 22 photos that already had labels there have no local colour record and were left without colour.
- **Out of training until the split:** every sample is in the training category and **disabled**.
  - Edge Impulse has no unassigned category.
  - Its API documents disable as "excluded from the dataset". In uno-go, V1 trained on 233 steps per epoch, which matches its enabled samples only, not the thousands of disabled ones.
- **Verification (`reports/maestro_upload_report.json`):**
  - 2,813 of 2,813 match on SHA-256, label, metadata, category and disabled state.
  - 0 failed, 0 skipped, 0 extra samples, 0 duplicate hashes.
- **Leakage note for the split:** in the old standard-deck split, 56 of 67 bursts contained old test photos (60 contained DEV or test photos).
  The old 68 test photos are therefore near-duplicates of training photos, and are not an independent test.

## 18. Train/validation/test split applied in uno_maestro (2026-12-05)

- **Plan:** `tools/maestro_split_plan.py` (seed 11) produced `reports/maestro_split_proposal.csv`.
  `tools/maestro_apply_split.py` applied it. The pre-change state of every sample is saved in `reports/maestro_split_applied.json` (`undo`).
  Live verification is in `reports/maestro_split_report.json`.
- **Split units** (all frames of a unit go to one partition):
  - UNO Go! run (= one physical card);
  - test-batch card (its bursts merged);
  - standard-deck card (label + colour);
  - standard black-card burst;
  - Nano card.
- **Edge Impulse mechanism:**
  - Project setting `explicitValidationEnabled` turned on (documented as a first-class validation set, "fixed ... instead of drawn automatically").
  - Validation samples moved to the `validation` category; test to `testing`; train stays in `training`.
  - The random metadata split was not used.
  - The docs do not say whether the classifier's "validation set size" is ignored once an explicit set exists. The first training log must show exactly 307 validation samples, otherwise the run is stopped.
- **Result (live, 0 problems):**

  | partition | category / state | images | sources |
  |---|---|---|---|
  | train | training, enabled | 2,171 (77%) | UNO Go! 1,825, standard 286, Nano 60 |
  | validation | validation, enabled | 307 (11%) | 11 whole UNO Go! runs |
  | test | testing, **disabled until the test is run** | 335 (12%) | UNO Go! test batch 243, standard held-out cards 73, Nano 19 |

- **Test subsets (metadata `eval_subset`):**
  - `unogo_test_batch` (243): previously run once as the test on U4 and then used as DEV v2 for model selection, so it is not untouched.
  - `standard_heldout` (73): 14 whole cards, unseen physical cards.
  - `nano_camera` (19): a camera-domain subset. The same physical cards appear in the phone training data, so it is not an unseen-card test.
- **No independent test:** shuffle_hands (7, all in training) and plus_four (12, all in training).
  - For plus_four, two old-test photos (3262024354/55) have no burst and could be frames of any plus_four burst, so holding one out would risk leakage.
- **Adjustments found during the review:**
  - 22 standard photos had no colour metadata. A visual check (`review/maestro_nocolour_all.jpg`) gave green (18) and blue (4).
    They now join their card (`colour_source: visual_check`).
    Without this, the green two 3262024389 (no colour, no burst) would have sat in training while its card was in test.
  - The 4 black-card photos with an inferred burst (3639 shuffle_hands, 3647/3649 wild_pick, 3655 plus_four):
    - shot order places each next to its inferred burst, and none can belong to a held-out unit;
    - they stay in training with `split_note`.
    - The 7 black photos with no burst also stay in training.
- **Crossing check:** 0 split units, 0 capture groups and 0 standard-deck cards in more than one partition.
  - UNO Go! physical cards do cross by design: all 54 are in the test batch and also in phone training or validation.
  - 3 validation cards (blue_five, green_six, red_nine) also had Nano frames in training (a different camera and session, but the same physical card).
    Those 12 Nano frames (4 per card) were then moved to validation (`maestro_apply_split.py adjust`; previous state in `reports/maestro_split_adjust_20261205_202626.json`).
    Their metadata was kept, only `partition` changed.
- **After the adjustment (live, 0 problems):**
  - train 2,159 (UNO Go! 1,825, standard 286, Nano 48);
  - validation 319 (UNO Go! 307, Nano 12);
  - test 335, unchanged and disabled.
  - No UNO Go! physical card is in both training and validation. 43 cards are in train+test and 11 in validation+test, with test being the test batch and Nano test cards.
  - The first training log must show 319 validation samples.
