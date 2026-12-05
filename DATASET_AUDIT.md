# Dataset and training-configuration audit (uno-symbol, Edge Impulse project 1182926), 2026-12-05

State audited: after campaign 4's run G and the crop undo. The enabled data is run 20's selection (run 14 data, no UNO Go!, external crops held out). Every count below comes from the Edge Impulse API, not from memory. Run H (128x128) was already training when the audit was requested. It changes no data, and its result is not used here.

## 1. Dataset

### 1.1 Per-class counts (all 16,398 samples: 16,330 in training, 68 in testing)

| class | total | enabled | disabled | own photos | own aug copies | own_synth | Crawshaw | PDE3821 | other public | UNO Go! | cropped | uncropped | enabled own photos (train) | enabled public photos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eight | 1060 | 168 | 892 | 26 | 68 | 150 | 320 | 100 | 80 | 144 | 172 | 888 | 17 | 78 |
| five | 1052 | 170 | 882 | 26 | 68 | 150 | 320 | 100 | 84 | 130 | 174 | 878 | 17 | 80 |
| four | 1135 | 205 | 930 | 26 | 68 | 150 | 320 | 100 | 119 | 143 | 209 | 926 | 17 | 115 |
| nine | 1043 | 159 | 884 | 23 | 60 | 150 | 320 | 100 | 83 | 144 | 163 | 880 | 15 | 80 |
| one | 1089 | 184 | 905 | 30 | 76 | 150 | 320 | 100 | 89 | 135 | 189 | 900 | 19 | 83 |
| plus_four | 604 | 167 | 437 | 12 | 32 | 150 | 80 | 35 | 126 | 0 | 169 | 435 | **8** | 125 |
| plus_one | 226 | 0 | 226 | 0 | 0 | 0 | 0 | 0 | 0 | 226 | 0 | 226 | **0** | 0 |
| plus_two | 1219 | 319 | 900 | 26 | 68 | 150 | 320 | 100 | 232 | 0 | 323 | 896 | 17 | 229 |
| reverse | 1348 | 309 | 1039 | 25 | 64 | 150 | 320 | 100 | 224 | 152 | 313 | 1035 | 16 | 224 |
| seven | 1102 | 172 | 930 | 27 | 72 | 150 | 320 | 100 | 80 | 177 | 176 | 926 | 18 | 77 |
| shuffle_hands | 204 | 26 | 178 | 7 | 20 | 150 | 0 | 0 | 0 | 0 | 27 | 177 | **5** | 0 |
| six | 1064 | 154 | 910 | 22 | 56 | 150 | 320 | 100 | 85 | 173 | 158 | 906 | 14 | 80 |
| skip | 1338 | 308 | 1030 | 27 | 72 | 150 | 320 | 100 | 214 | 143 | 312 | 1026 | 18 | 213 |
| three | 1027 | 159 | 868 | 24 | 60 | 150 | 320 | 100 | 86 | 124 | 163 | 864 | 15 | 79 |
| two | 1035 | 153 | 882 | 22 | 56 | 150 | 320 | 100 | 80 | 150 | 157 | 878 | 14 | 79 |
| wild_pick | 774 | 222 | 552 | 14 | 36 | 150 | 80 | 35 | 174 | 61 | 224 | 550 | **9** | 174 |
| wild_plus_two | 58 | 0 | 58 | 0 | 0 | 0 | 0 | 0 | 0 | 58 | 0 | 58 | **0** | 0 |
| zero | 1020 | 135 | 885 | 22 | 56 | 150 | 320 | 100 | 61 | 172 | 139 | 881 | 14 | 61 |
| **total** | 16398 | 3010 | 13388 | 359 | 932 | 2400 | 4320 | 1370 | 1817 | 2132 | 3068 | 13330 | 233 | 1777 |

**Column definitions:**
- **own photos:** uncropped photos of my standard deck. 233 are in training, 58 are DEV (disabled) and 68 are the test set.
- **own aug copies:** 233 rot180 copies plus 699 rotation/brightness/zoom copies of the 233 training photos.
- **other public:** hof_university 958, allal 436, visual_interfaces 383, testing_autolabeling 40 (disabled, external test).
- **cropped:** the campaign 4 card-crop copies, all disabled now.
- **Enabled (3,010):** 2,942 training samples plus the 68 test photos.

**The headline number is misleading.**
- The project holds 16,398 samples, but only **359 are real photos of the standard deck**, and only **233 of them are used for training**. That is 14-19 per digit or action class and 5-9 for the black cards.
- The "about 3,000 own photographs" are mostly other things: the 2,132 UNO Go! photos (a different deck, all disabled), the 932 augmented copies, and the 3,068 card-crop copies.
- **About 82 % of all samples are disabled:** 4,320 Crawshaw, 2,400 own_synth, 2,132 UNO Go!, 1,370 PDE3821, 3,068 crops, 58 DEV and 40 external.
- **The enabled training set is 60 % public photos of other decks** (1,777 of 2,942), 32 % augmented copies of my photos and only **8 % (233) my own deck photos**.

**Classes with very few enabled real photos of my deck:**
- shuffle_hands: **5** photos, and no public photos at all. Only 26 samples in total, with copies.
- plus_four: **8** photos (plus 125 public).
- wild_pick: **9** photos (plus 174 public).
- zero, two, six: 14 photos each.
- plus_one and wild_plus_two have no enabled samples; they are UNO Go! classes and out of scope.

## 2. Label verification

Every flagged sample is in `reports/audit_flags.csv`. **Nothing was relabelled.**

### 2.1 Incorrect or ambiguous labels
- **Mislabel:** hof_university 3260824335 is labelled `plus_two` but shows a red **2**. It was found as a near-duplicate of four `two` samples. I checked all 100 hof_university plus_two images by eye; this is the only wrong one (about 1 %).
- **Own six/nine:** all 45 photos (training, DEV and test) were checked by eye. Every card was shot upright, and the labels match the upright corner index and underline. No errors.
- **Earlier checks:** label problems found in earlier campaigns are already handled. 32 visual_interfaces mislabels and 14 allal blanks were dropped, and hof "six" crops that were really upside-down 9s were dropped (DATA_REPORT.md 12.2).
- **Not checked image by image:** the remaining ~1,700 public images. There, a label error rate of about 1 % is the estimate from the plus_two check.

### 2.2 Duplicates and near-duplicates (`reports/audit_near_duplicates.json`)
- **Exact duplicates** (same SHA-256): none.
- **Near-duplicates:** 202 pairs at a 256-bit dHash distance of 20 or less, among the 3,068 run 20 images.
  - Most are inside public sets: hof_university 115 and visual_interfaces 59 (burst or video frames of the same card).
  - The rest are my photos against their own augmented copies (27).
- **Pairs with different labels:** 5.
  - Four of them are the plus_two/2 mislabel above.
  - One (hof eight against five) is a hash collision between different cards.
- **DEV against training:** DEV photos were chosen at random from the same shooting sessions as the training photos.
  - 100 DEV photos are next to a training photo in shot order.
  - 5 DEV photos have a close twin in training (distance 30 or less): DEV 3259353675 nine against training 3259353676 nine, and similar pairs for two fives, one nine and one reverse.
  - So DEV accuracy is slightly optimistic.
- **Test against training:** the 68 test photos come from a separate session. None is next to a training photo in shot order, and the closest twin is at distance 30. The test set is cleaner than DEV, which fits test results usually landing at or below DEV.
- **Augmentation parents:** none of the 1,864 augmented copies (932 originals plus their crop copies) was made from a DEV or test photo.

### 2.3 Framing: cut-off, small or poorly framed cards (own photos, Part A detector; `reports/audit_framing_own.json`)

| set | photos | card detected | median card area | median card long side at 96x96 | card mask touches the frame | card < 15 % of image |
|---|---|---|---|---|---|---|
| training | 233 | 176 | 38 % | 81 px | 26 | 0 |
| DEV | 58 | 49 | 38 % | 82 px | 7 | 0 |
| test | 68 | 54 | 39 % | 79 px | 4 | 0 |

- **No own photo has a small card.** The card's long side spans about 80 of 96 pixels, and the centre symbol is about 22 px tall at 96x96.
- **"Touches the frame":** I checked the 37 cases by eye. Most are the detector mask leaking into the black background around dark blue or green cards. A few cards are really clipped at one edge, but the corner index or the centre symbol stays visible in all of them.
- **Detector failures:** 57 training, 9 DEV and 14 test photos. All are dark cards on the black table.
- **Public sets:**
  - hof_university and visual_interfaces are tight single-card crops.
  - allal images are **corner-index close-ups by design**, not whole cards.
  - Some visual_interfaces images show neighbouring cards at the edges. The class is still the centred card.

### 2.4 Images that do not match their class
- Apart from the plus_two/2 mislabel, no own or checked public image shows a different class.
- The real cause of class confusion is in the training configuration (section 3.3), not the labels.

## 3. Training configuration

### 3.1 Which samples do what

| role | samples | how it is set |
|---|---|---|
| **Training** (enabled) | 2,942 | category training, enabled: own 233 photos, 932 own aug copies, hof_university 958, allal 436, visual_interfaces 383 |
| **Validation** | ~589 per run (20 %) | Not a fixed set. Edge Impulse picks 20 % of the 2,942 enabled training samples at random for each run (`trainTestSplit: 0.2`, no `customValidationMetadataKey`); the other ~2,353 are trained on. |
| **DEV** (selection) | 58 own photos | category training, **disabled**, metadata `split: dev`. Never trained on; classified one by one through the API after each run. |
| **Test** | 68 own photos | category testing, enabled. Used only by the model-testing job. |
| **Disabled** | 13,388 | Crawshaw 4,320; own_synth 2,400; UNO Go! 2,132 (313 of them the UNO Go! held-out test); PDE3821 1,370; card crops 3,068; DEV 58; testing_autolabeling 40 (external test) |

### 3.2 Are the 68 test images untouched?
- **Images and labels:** unchanged. They are the same 68 sample IDs with the same labels as the campaign 2 test run (checked against reports/final_test.json).
- **Never trained on:** they were never enabled in the training category.
- **Test runs so far:** three, one per campaign. Campaign 1 scored 61.8 %, campaign 2 66.2 % and campaign 3 60.3 %. All three are recorded in reports/final_test.json.
- **Disclosure:** the campaign 4 crop experiment, as instructed, disabled them, tagged them `split: test_uncropped`, moved them to training (disabled) and back, and cleared the tag.
  - The undo step did not re-enable them, so **between the undo and this audit the test set was disabled**. No test ran in that time.
  - This audit re-enabled them, which restores the previous state, and `tools/card_crop.py undo` now re-enables them.
  - Their `lastModified` timestamps changed as a result.

### 3.3 Is the split configured correctly? Findings
1. **The "100 % / 0 %" train/test warning** compares all 16,330 training-category samples, including the 13,388 disabled ones, with the 68 test samples: 99.6 % / 0.4 %, shown rounded. The ratio among enabled samples is 2,942 : 68 (97.7 % / 2.3 %).
   - Edge Impulse recommends 80/20 and offers a "perform train/test split" button. **Do not press it.** It would move about 20 % of all samples, including synthetic and disabled ones, into testing and destroy the fixed 68-photo test set.
   - The small test set is deliberate: it is the only independent set of my own deck. The warning is cosmetic.
2. **Validation leaks.** The 20 % validation split is random per sample. A photo and its 4 augmented copies, and burst frames in hof_university and visual_interfaces, end up on both sides. So validation (80 %) is consistently 15-20 points above DEV (62 %) and test (60-66 %), and it is not a useful signal.
   - A fix would be a metadata-based validation split, for example `customValidationMetadataKey` on a session or parent-photo key, so whole photos and sessions stay on one side.
3. **The augmentation mirrors the cards.** `augmentationPolicyImage: "all"` runs Edge Impulse's script, which applies:
   - `tf.image.random_flip_left_right`;
   - a random crop after padding;
   - random brightness of ±0.2.

   A left-right flip makes mirror-image digits (2, 3, 4, 5, 6, 7, 9), which never occur on a real card. Together with the 233 rot180 copies, the model also sees vertically flipped cards. So it learns that mirrored and rotated digit shapes belong to the same class, and it has to separate 2/5, 3/8 and 6/9 from small cues. **These match the main DEV errors:** 8 → 5/6, 5 → 8/6, 6 ↔ 9, 2 → 5/7, 3 → 8/5.
4. **Class weights:** `autoClassWeights` is on. shuffle_hands has 26 enabled samples (5 own photos plus copies) against 300 or more for plus_two, reverse and skip, so its few photos get a large weight.

## 4. Image classification versus object detection

- **The project does not need bounding boxes.** It is single-label image classification (`labelingMethod: single_label`; the impulse is image → transfer learning). None of the 16,398 samples has bounding boxes, and the classification pipeline would ignore them.
- **Object detection** (for example FOMO) would only be needed to locate several cards in one frame, or very small cards. Neither is the case:
  - every training, DEV and test photo shows one card;
  - the card already spans about 80 of the 96 pixels.

  There is no technical reason to convert, and object-detection models would cost RAM on the Nano 33 BLE Sense.
- **Card localisation and standard framing were tested in campaign 4** (run G: crop to the card with the Part A detector, 70 % centre-crop fallback):
  - DEV was 60.3 % on crops against run 20's 62.1 % without cropping, a change within noise.
  - The detector failed on 15 % of images (23 % of own training photos, mostly dark cards on the black table), and those fallback crops cut off the corner indices.
- **Framing is not the bottleneck** on these photos. Reliable localisation would matter only if the deployed camera sees small or off-centre cards. That should be checked with frames from the board's own camera before adding a detector.

## 5. Recommendation

**Single most important change:** stop training on mirrored digits. Turn off the left-right flip in the augmentation and keep orientation-preserving augmentation (small rotations, crop/zoom and brightness).
- **How:** Edge Impulse expert mode, removing `random_flip_left_right` from `augment_image`, or `augmentationPolicyImage: "none"` while keeping the 699 rotation/brightness/zoom copies.
- **Why this one:**
  - It is the only finding that plausibly explains the observed confusions (2/5, 3/5/8, 6/9), though that is a hypothesis until a run tests it.
  - It affects every training image, whatever its source.
  - It costs no new data.
  - It is a configuration change that can be tested in one run against run 20 on DEV.
- **The rot180 copies** are a second, related step. Upside-down cards are physically real, but every DEV and test photo is upright.
- **The long-term limit** stays the 233 own-deck photos (5-19 per class). More photos of the standard deck, taken in new sessions and kept whole-session on one side of the split, remain the most reliable path past 70 %.
- **Fixes that need your review first** (not made): the hof_university plus_two/2 mislabel, and a session-based validation key.

No training run was started for this audit. All models (Edge Impulse versions 1-5), data and manifests are kept. No sample was deleted or relabelled.

## 6. Update after testing the recommendation (run 24, 2026-12-05)

The no-flip run (run 20 data and config, without `random_flip_left_right`) scored **53.4 % (31/58)** on original DEV, against 62.1 % (36/58) for run 20. The confusions did not change, so **the recommendation in section 5 is withdrawn**: the left-right flip is not the cause of the digit confusions.
- The best result so far is a larger input (run H, 128x128: 69.0 %, 40/58; it fits in 179 KB RAM, at 1.1 s latency).
- The structural limit stays the same: only 233 own-deck training photos, and a validation split that leaks.
- The other findings in this audit (the mislabel, DEV/training session overlap, the 100 %/0 % warning) are unchanged.

## 7. Correction: the 68 test photos are not a separate session (2026-12-05)

Section 2.2 said the test photos came from a separate session, because their upload IDs are not next to training IDs. That was wrong: the IDs reflect a separate upload, not a separate shoot.
- By capture time (the samples' `created` field), the 233 training, 58 DEV and 68 test photos come from the same 7 sessions.
- Every test photo was taken within 5 minutes of a training photo of the same symbol. The median gap is 11.5 s.
- Grouped into bursts (the same card shot in a row), 56 of the 67 bursts with training photos also contain test photos, and 42 contain DEV photos.
- So the historical test set has the same leak as DEV: the same physical card, light and background, seconds apart. Test scores on it (61.8 %, 66.2 %, 60.3 %) are optimistic estimates for new conditions.
- A new test set, shot in new sessions after the config is frozen, is required for the 80 % claim.

