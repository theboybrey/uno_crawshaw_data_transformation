# Training experiments: uno-symbol (Edge Impulse project 1182926)

## Summary (2026-12-04)

**Targets not met.** The best model reaches 71.9 % val (target 90 %) and 61.8 % on the real-photo
test set (target 80 %). It fits the board easily. The limit is the training data, not model size
or training settings: real photos of my deck are too few and too different from the synthetic crops.

| | result | target |
|---|---|---|
| Val accuracy (int8) | 71.9 % (float32 74.1 %) | >= 90 % |
| DEV accuracy (int8, 58 own photos) | 55.2 % (32/58) | used for selection |
| **Test accuracy (int8, 68 own photos, top-1, threshold 0)** | **61.8 % (42/68)** | >= 80 % |
| Peak RAM (int8, EON, Nano 33 BLE Sense) | 125,936 B (123 KB) | <= 200 KB |
| Flash (int8, EON) | 356,856 B (349 KB) | <= 900 KB |
| Latency (Studio estimate) | 742 ms | - |

Best config (run 9, Edge Impulse version 2, "Best model of training campaign (run 9, ...)"; the
project is left on this model): MobileNetV1 96x96 0.25, RGB, 96x96 fit-long; final layer 256
neurons, dropout 0.1, 100 cycles, learning rate 0.001, auto class weights on, augmentation on.
Data: 233 own training photos + 233 rot180 copies + 699 rotation/brightness/zoom copies,
Crawshaw and PDE3821 each cut to 30 crops per symbol (the rest disabled, not deleted),
58 DEV photos disabled.

Per-symbol test accuracy (int8):

| symbol | correct | symbol | correct |
|---|---|---|---|
| one | 6/6 | four | 2/5 |
| seven | 5/5 | five | 2/5 |
| wild_pick | 3/3 | three | 2/5 |
| plus_four | 2/2 | zero | 2/4 |
| shuffle_hands | 1/1 | eight | 1/5 |
| plus_two | 4/5 | six | 0/4 |
| nine | 3/4 | | |
| two | 3/4 | | |
| reverse | 3/5 | | |
| skip | 3/5 | | |

Remaining confusions on the test set: eight->three (3), six->eight (2), six->nine (2),
three->five (2), four->plus_two (2), and single cases among the digits (nine->six, five->four,
five->six, three->eight, eight->nine, zero->one) and the action cards (reverse->plus_two,
reverse->seven, skip->reverse, plus_two->seven). Most errors are between digits with similar
curves (3/5/6/8/9). The 6/9 pair is still confused even with rot180 copies.

**More real data is still needed.** The steps that helped were the ones that gave real photos
more weight (run 3, and run 9 once both synthetic sources were small). Every setting change
left DEV within +-2 photos. Frames from phone videos of the real deck (several angles, lighting
and distances per card, with whole videos kept on one side of the train/test split) are the most
likely way to reach 80 %.

### Honesty notes
- The test set was used once for the final model, but model testing was **launched twice**. The first
  job (57088443) ran only the float32 model because the request did not name a variant; its
  results were never read. The second job (57088469, int8) is the reported result. Both are
  recorded in reports/final_test.json.
- From run 4 on, val accuracy is partly inflated: Edge Impulse's random validation split can put
  an augmented copy in validation while its original (or another copy) is in training. That is
  why DEV, not val, was the main selection signal. Val is also not comparable across runs 1-2,
  3-8 and 9, because the source mix of the validation split changed.
- Run 10 was not used. Every setting tried after run 3 gave about the same DEV result, and a worse
  run 10 would have left the project on a worse model with no run left to restore the best one.
- On-device numbers for runs 6-8 came from a separate profile-tflite job because Studio skipped its
  estimate. That job reports lower latency than Studio for the same backbone (389-403 ms vs
  480-742 ms). RAM and flash agree.

## Setup

- Goal: val accuracy >= 90 % (int8), real-photo test accuracy >= 80 % (int8, top-1, threshold 0),
  int8 peak RAM <= 200 KB and flash <= 900 KB on the Arduino Nano 33 BLE Sense (Edge Impulse estimate, EON).
- Baseline snapshot: Edge Impulse version 1 ("Baseline before training campaign (2026-12-03) ...").
- DEV set: 58 of my own training photos (20 %, stratified by symbol, seed 7), metadata `split: dev`,
  disabled so they are not trained on, classified one by one through the API (int8).
- The 68 test photos are not used until the single final test run.
- Val accuracy is Edge Impulse's 20 % validation split of the training data (mostly Crawshaw/PDE crops).
- Reference (model trained before the DEV split, not used for DEV): val f32 86.3 %, int8 84.8 %.

## Runs

| run | what changed | val f32 | val int8 | dev int8 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Baseline: existing settings (MobileNetV1 96x96 0.25, 128 neurons, dropout 0.2, 60 cycles, lr 0.0005, auto-weights, aug all); DEV photos disabled | 86.2% | 85.5% | 44.8% (n=58) | 123 KB | 314 KB | 480 ms | 21 min | Big gap between synthetic val and real-photo DEV. DEV errors: many cards called "five", seven->one (x4), six->nine (x2), reverse->plus_two. |
| 2 | +233 rot180 copies of own training photos (aug: rot180) | 85.7% | 84.3% | 44.8% (n=58) | 123 KB | 314 KB | 480 ms | 23 min | No DEV change; own photos (466 incl. copies) still ~7% of training, swamped by 4320 Crawshaw crops. Kept for later runs. |
| 3 | Crawshaw cut to 30 per symbol (3870 disabled, not deleted); rot180 kept | 62.9% | 60.5% | 55.2% (n=58) | 123 KB | 314 KB | 480 ms | 10 min | DEV +10 pts. Val drops because the val split is now PDE+own instead of easy Crawshaw crops (not comparable to runs 1-2). Still seven->one (x3), six->nine (x2), many ->five/plus_two. |
| 4 | +699 augmented own copies (rot ±15°, brightness, zoom; 3 per training photo) | 63.3% | 59.5% | 53.4% (n=58) | 123 KB | 314 KB | 480 ms | 11 min | Neutral (-1 DEV photo, within noise). Learning curve shows underfitting: train acc only 84% after 60 epochs, val plateau ~63% from epoch 33. Val may now be slightly inflated (augmented siblings across the train/val split). Kept. |
| 5 | learning rate 0.0005 -> 0.001 | 65.5% | 61.3% | 51.7% (n=58) | 123 KB | 314 KB | 480 ms | 10 min | Val +1.8, DEV -1 photo: a tie with run 4. Kept 0.001 (faster convergence for an underfitting model). |
| 6 | bigger head: final layer 128 -> 256 neurons, dropout 0.2 -> 0.1 (lr 0.001) | 66.2% | 60.3% | 53.4% (n=58) | 123 KB | 349 KB | 403 ms* | 11 min | Tie with runs 4-5. *Studio skipped the on-device estimate; profiled the int8 model separately with Edge Impulse's profile-tflite job (EON), whose latency figure is lower than Studio's 480 ms for the same backbone. Kept. |
| 7 | input 96x96 -> 128x128, backbone MobileNetV1 0.25 -> 0.2 (to stay under 200 KB RAM) | 49.1% | 37.4% | 50.0% (n=58) | 138 KB | 257 KB | 813 ms* | 20 min | Clearly worse, and int8 loses 12 pts vs float32. Reverted to 96x96 / 0.25. *profiled separately. |
| 8 | back to 96x96 MobileNetV1 0.25 (run 6 settings); training cycles 60 -> 100 | 66.5% | 62.0% | 53.4% (n=58) | 123 KB | 349 KB | 389 ms* | 20 min | Best val int8 so far at 96x96, DEV unchanged. DEV errors drift towards plus_two (9 of 27). *profiled separately. |
| 9 | PDE3821 cut to 30 per symbol (920 disabled, not deleted); run 8 settings | 74.1% | 71.9% | 55.2% (n=58) | 123 KB | 349 KB | 742 ms | 14 min | Ties best DEV (32/58) with the best val. Val is now mostly own photos + their augmented copies, so it is partly inflated by near-duplicates across the split. No longer predicts plus_two as a sink; errors are digit look-alikes (->eight x6, ->nine x4). **Chosen as final model.** |

Run 10: not used (see summary).

## What helped / what didn't

- **Helped:** reducing the synthetic share. Cutting Crawshaw from 320 to 30 per symbol (run 3)
  raised DEV from 44.8 % to 55.2 %. Cutting PDE3821 to 30 per symbol (run 9) matched that DEV result
  and stopped the model from defaulting to plus_two.
- **No measurable effect on DEV (within +-1 photo):** rot180 copies (run 2), 3 rotation/brightness/
  zoom copies per photo (run 4), learning rate 0.001 (run 5), 256-neuron head with dropout 0.1
  (run 6), 100 cycles (run 8). These raised val slightly, partly because of augmented near-duplicates
  across the validation split.
- **Hurt:** 128x128 input with MobileNetV1 0.2 (run 7): val int8 37 %, DEV 50 %, int8 quantisation lost
  12 points.
- **Not tried:** every MobileNetV2 96x96 option is above the RAM limit by Edge Impulse's own figures
  (265-297 KB), and MobileNetV1 0.25 at 128x128 would be about 220 KB by scaling from runs 1 and 7.
- The run-4 learning curve shows underfitting (train accuracy 84 %). With only ~230 distinct real
  photos, more training does not close the gap to DEV. The model needs more varied real photos.

# Campaign 2 (2026-12-04): more data without new videos

## Campaign 2 summary

**Test accuracy rose from 61.8 % to 66.2 % (int8, 68 own photos, top-1, threshold 0). It is
still below the 80 % target.** The gain came from replacing the synthetic training data with
public real photos.

| | run 9 (campaign 1) | **run 14 (final)** |
|---|---|---|
| Test (int8, single run) | 61.8 % (42/68) | **66.2 % (45/68)** |
| DEV (int8, 58 own photos) | 55.2 % (32/58) | **67.2 % (39/58)** |
| Val (int8) | 71.9 % | 81.4 % (different val mix, not comparable) |
| RAM / flash (int8, EON, Nano 33 BLE Sense) | 123 KB / 349 KB | 123 KB / 349 KB |
| Latency (Studio estimate) | 742 ms | 742 ms |

**Final model:** run 14, stored as Edge Impulse version 3, and the project is left on it.
- **Network:** MobileNetV1 96x96 0.25; 256 neurons, dropout 0.3, 100 cycles, lr 0.001,
  auto class weights, augmentation on.
- **Training data (real photos only):**
  - my own 233 photos plus 932 rot180 and rotation/brightness/zoom copies;
  - public crops: hof_university 958, visual_interfaces 383, allal 436, testing_autolabeling 40.
- **Disabled, not deleted:** Crawshaw, PDE3821, own_synth and the 58 DEV photos.

**Which data source helped most (DEV, one change per run):**
1. Public real photos, mainly Hof University "UnoCards" (run 11): +3 DEV photos (55.2 → 60.3 %).
2. Removing the last Crawshaw/PDE3821 crops (run 13): +3 (62.1 → 67.2 %). Together with
   campaign 1's runs 3 and 9, every cut to the synthetic sources has helped.
3. allal corner crops (run 12): +1 (60.3 → 62.1 %), within noise but kept as specified.
4. own_synth copy-paste composites (run 10): **hurt**, -5 against run 9 (55.2 → 46.6 %), so they are
   disabled. Pasting the same 201 cutouts many times likely over-weights a few card instances.
5. Dropout 0.3 (run 14): same DEV, +3.3 val points, chosen as the tie-break.

Per-symbol test accuracy (int8), run 9 → run 14:

| symbol | run 9 | run 14 | symbol | run 9 | run 14 |
|---|---|---|---|---|---|
| one | 6/6 | 6/6 | four | 2/5 | 3/5 |
| seven | 5/5 | 5/5 | skip | 3/5 | 3/5 |
| two | 3/4 | **4/4** | five | 2/5 | 2/5 |
| wild_pick | 3/3 | 3/3 | three | 2/5 | 2/5 |
| plus_four | 2/2 | 2/2 | six | 0/4 | 1/4 |
| shuffle_hands | 1/1 | 1/1 | nine | 3/4 | **1/4** |
| plus_two | 4/5 | 4/5 | eight | 1/5 | 1/5 |
| reverse | 3/5 | 4/5 | | | |
| zero | 2/4 | 3/4 | | | |

**Remaining confusions on the test set:**
- 6↔9: nine→six 3, six→nine 2.
- Other look-alike digits: three→five 2, eight→three 2, eight→five 2, and single cases.
- Action cards: reverse/skip/four → plus_two (one each).

The 6/9 pair got worse (nine 3/4 → 1/4). One possible cause: the public decks include one with
no underline under 6 and 9 (testing_autolabeling), where a 9 upside down looks like a 6.

**Honesty notes:**
- Test set: run once for this campaign (job 57122213, int8). Both campaigns' runs are in
  reports/final_test.json; campaign 1 also has its float32-only first attempt, whose results
  were never read.
- 5 of the 6 runs were used. Run 10 was retried once after Edge Impulse evicted the job before
  training (DiskPressure); the failed attempt trained nothing.
- Val accuracy is partly inflated by augmented near-duplicates across Edge Impulse's random split,
  and its mix of sources changed between runs. DEV is the selection signal.
- DEV has only 58 photos, so a 1-photo difference is 1.7 points. Only the run 11 and run 13 gains
  (+3 photos each) are clearly more than noise.

**Still needed:** real photos of *my* deck. The model now does well on whole-card real photos
from other decks, but the digits that look alike (3/5/8, 6/9) need many more varied photos of this
deck. Phone videos (frames from several angles, lights and distances, whole videos kept on one
side of the train/test split) remain the most likely way to reach 80 %.


Start: run 9 settings (MobileNetV1 96x96 0.25, 256 neurons, dropout 0.1, 100 cycles, lr 0.001,
auto-weights, aug on). DEV = the same 58 disabled own photos; selection by DEV only. Max 6 runs.
Data details: DATA_REPORT.md section 12.

| run | what changed | val f32 | val int8 | dev int8 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|
| 10 | run 9 + 2400 own_synth copy-paste composites (150/symbol from 201 cutouts) | 49.7% | 48.9% | 46.6% (27/58) | 123 KB | 349 KB | 742 ms | 21 min | **Worse than run 9 (55.2%).** DEV errors drift to six (6), eight (5). The first attempt was evicted by Edge Impulse (DiskPressure) after 31 s before training; it is not counted. own_synth then disabled (not deleted). |
| 11 | run 9 + public real crops: hof_university 958, visual_interfaces 383, testing_autolabeling 40 (own_synth disabled) | 82.9% | 79.0% | **60.3% (35/58)** | 123 KB | 349 KB | 742 ms | 18 min | Best DEV so far (+3 photos vs run 9). Val now includes the public crops, so it is not comparable with earlier runs. |
| 12 | run 11 + allal enabled (436 corner-index crops, phone photos only, 30/symbol) | 80.6% | 75.0% | **62.1% (36/58)** | 123 KB | 349 KB | 742 ms | 20 min | +1 DEV photo over run 11 (within noise, but an improvement), so allal stays enabled as specified. |
| 13 | run 12 with Crawshaw and PDE3821 fully disabled (900 more disabled) | 82.1% | 78.1% | **67.2% (39/58)** | 123 KB | 349 KB | 742 ms | 16 min | Best DEV (+3 photos over run 12). Training data is now only real photos (own + public). Curve: train 96 %, val flat at ~82 % from epoch 30, so it overfits. |
| 14 | run 13 settings, dropout 0.1 -> 0.3 | 85.3% | 81.4% | **67.2% (39/58)** | 123 KB | 349 KB | 742 ms | 15 min | Ties run 13 on DEV with better val (int8 +3.3 pts) and a smaller float/int8 gap. **Chosen as final model** (DEV tie broken by val). |

Run 15: not used. Tuning changes moved DEV by at most 1 photo, and a worse last run would leave the project on a worse model.

# Campaign 3 (2026-12-04): second deck (UNO Go!) and multi-deck evaluation

New data: 2,132 UNO Go! photos (DATA_REPORT.md section 13). 1,819 are in training; 313 are held
out in 13 groups (`split: dev_unogo`). The new classes are plus_one and wild_plus_two; **the
original 68-photo test set has no samples of either**, so it cannot measure them.

Selection is by **original DEV only**. The UNO Go! held-out groups were meant as a second DEV set,
but they are a **test set** from the instruction given after run A. The training script also
classified them automatically after runs 15 and 16, which had already started; those numbers are
kept in reports/experiments.jsonl but were not used for any decision. The reported UNO Go!
result is the single run on the final model.

| run | what changed | val f32 | val int8 | dev int8 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|
| 15 (A) | run 14 config + 1,819 UNO Go! training photos, 17 classes (+plus_one, +wild_plus_two) | 88.1% | 86.0% | 55.2% (32/58) | 123 KB | 349 KB | 387 ms* | 22 min | Original DEV down 7 photos from run 14 (67.2%). The new deck makes up about 40 % of training. *profiled separately. |
| 16 (C) | run A with 60 cycles (run B skipped: Crawshaw/PDE3821 already fully disabled since run 13, so B = A) | 89.5% | 87.0% | 51.7% (30/58) | 123 KB | 349 KB | 735 ms | 15 min | Worse than A by 2 photos. |
| 17 (D) | run 14 config + UNO Go! capped at 10 photos/group (556 kept by farthest-apart dHash, 1,263 disabled) | 82.2% | 79.8% | 51.7% (30/58) | 123 KB | 349 KB | 735 ms | 51 min | Below run 14 (67.2%), so run E follows. |
| 18 (E) | run 14 data + only UNO Go! plus_one and wild_plus_two, 10 photos/group (40 kept, 1,779 UNO Go! disabled) | 81.3% | 77.4% | 56.9% (33/58) | 123 KB | 349 KB | 735 ms | 15 min | Final config (the fallback in the plan); run 14 is still higher on original DEV but has no plus_one / wild_plus_two class. |
| 19 | external-test retrain: run 18 (E) config with the 40 testing_autolabeling crops disabled | 82.2% | 79.4% | **60.3% (35/58)** | 123 KB | 349 KB | 735 ms | 15 min | +2 DEV photos over run 18, so no drop beyond 2 points. **Tested and kept as the final model** (Edge Impulse version 4). |

Run order followed the plan. Run D was the allowed extra run. Its original DEV (30/58) was below run 14's (39/58), so run E (the planned fallback) was trained. Run 19 is the planned external-test retrain of the final config. Run B was skipped because it was identical to A.

**Choice of final config, stated plainly:** run 14 (67.2 %) is still the best on original DEV.
The plan named run E as the config to use if run D did not match run 14. Run 14 has no plus_one or
wild_plus_two class, so it cannot recognise the new deck's own cards. Choosing E costs 4-6
original-DEV photos.

## Original-DEV confusion: what the new deck changes (int8, 58 photos)

Full table: `reports/dev_confusion_campaign3.txt` (`python tools/dev_confusion.py 14 15 17 18 19`).

| symbol | n | 14 | 15 (A) | 17 (D) | 18 (E) | 19 (final) |
|---|---|---|---|---|---|---|
| one | 5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| plus_two | 4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| three | 4 | 3/4 | 0/4 | 0/4 | 1/4 | 2/4 |
| two | 4 | 1/4 | 0/4 | 0/4 | 2/4 | 2/4 |
| eight | 4 | 1/4 | 0/4 | 0/4 | 0/4 | 1/4 |
| six | 4 | 2/4 | 1/4 | 1/4 | 1/4 | 1/4 |
| five | 4 | 2/4 | 1/4 | 2/4 | 1/4 | 2/4 |
| skip | 4 | 3/4 | 4/4 | 1/4 | 3/4 | 3/4 |
| reverse | 4 | 4/4 | 3/4 | 3/4 | 3/4 | 4/4 |
| zero | 4 | 3/4 | 3/4 | 3/4 | 2/4 | 2/4 |
| other 6 symbols (four, nine, seven, plus_four, wild_pick, shuffle_hands) | 17 | 11/17 | 11/17 | 11/17 | 11/17 | 9/17 |
| **total** | 58 | **39** | 32 | 30 | 33 | 35 |

- **one ↔ plus_one:** no original-DEV photo was predicted as plus_one in any run, and one stays 5/5.
  The "→ one" errors are seven → one (2-3 in every run, already in run 14) and four → one (2, run 19 only).
- **plus_two ↔ wild_plus_two:** no original-DEV photo was predicted as wild_plus_two, and plus_two
  stays 4/4. The "→ plus_two" errors (nine, seven, six, zero; 1-3 per run) are the same kind as in
  run 14.
- **What did change:** the look-alike digits. With all 1,819 UNO Go! photos (run A), three fell
  3/4 → 0/4 (three → eight 3) and two fell 1/4 → 0/4. Capping per group (run D) did not fix this.
  Keeping only the two new classes (runs E/19) brought most of it back.
  UNO Go! digits are drawn in a different font, which seems to blur the 3/5/8 and 2/7 boundaries
  on the original deck.

## Multi-deck evaluation (final model: run 19, int8, top-1, threshold 0)

Each set was run once on the final model (`reports/final_test.json` campaign 3,
`reports/extra_tests.json`).

| test set | photos | correct | accuracy | notes |
|---|---|---|---|---|
| Original 68 (own deck) | 68 | 41 | **60.3 %** | Campaign 2 model (run 14): 66.2 % (45/68). No plus_one / wild_plus_two in this set. |
| UNO Go! held-out test | 313 | 154 | **49.2 %** | 13 whole shot sequences, one per coloured symbol. |
| External crops (testing_autolabeling, "wa_detection2") | 40 | 19 | **47.5 %** | Another public deck, not trained on in run 19. |
| **Combined (pooled)** | 421 | 214 | **50.8 %** | Mean of the three set accuracies: 52.3 %. |

| | final model (run 19) |
|---|---|
| Val accuracy (int8) | 79.4 % (float32 82.2 %) |
| Original DEV (int8) | 60.3 % (35/58) |
| Peak RAM (int8, EON, Nano 33 BLE Sense) | 125,936 B (123 KB) |
| Flash (int8, EON) | 357,384 B (349 KB) |
| Latency | 735 ms Studio estimate (387 ms when profiled separately for run 15, same network) |

Per-symbol accuracy (int8):

| symbol | original 68 | UNO Go! held-out | external | all |
|---|---|---|---|---|
| zero | 3/4 | 3/20 | - | 6/24 |
| one | 6/6 | 2/10 | 4/6 | 12/22 |
| two | 4/4 | 48/65 | 1/1 | 53/70 |
| three | 3/5 | 1/15 | 2/7 | 6/27 |
| four | 2/5 | 0/31 | 1/4 | 3/40 |
| five | 2/5 | 17/21 | 3/4 | 22/30 |
| six | 0/4 | 5/13 | 2/5 | 7/22 |
| seven | 5/5 | 9/15 | 1/3 | 15/23 |
| eight | 0/5 | 2/20 | 0/2 | 2/27 |
| nine | 0/4 | 0/10 | 0/3 | 0/17 |
| reverse | 4/5 | 3/14 | - | 7/19 |
| skip | 2/5 | 0/15 | 1/1 | 3/21 |
| plus_one | - | 64/64 | - | 64/64 |
| plus_two | 4/5 | - | 3/3 | 7/8 |
| plus_four | 2/2 | - | 1/1 | 3/3 |
| wild_pick | 3/3 | - | - | 3/3 |
| shuffle_hands | 1/1 | - | - | 1/1 |

**The UNO Go! result is mostly a shortcut.** 106 of the 159 UNO Go! errors are predictions of
plus_one: four → plus_one 31, zero 15, two 13, skip 13, one 8, eight 7, reverse 6, and 13 more. The only UNO
Go! cards in training are plus_one (30 photos) and wild_plus_two (10). The model has therefore
learnt "UNO Go! design → plus_one", which also explains plus_one's 64/64. The digits it does get
right on UNO Go! (two 48/65, five 17/21) still say something, but the 49.2 % overstates real
recognition of that deck.

**External crops:** errors are spread out: three → five 3, four → plus_two 3, seven → plus_two 2,
six → five 2, one → reverse 2. nine is 0/3 (this deck has no 6/9 underline, see campaign 2).

**Original 68 test, run 14 → run 19:** 45 → 41. eight → three rose from 2 to 4 and six → nine
from 2 to 3. No test photo was predicted as plus_one or wild_plus_two.

## Campaign 3 summary

- **New deck:** UNO Go! (2,132 own photos). Every photo was checked by eye, because automatic
  grouping merged different cards in 4 places. 6 vs 9 was read from the upright corner index.
  There are 2 new classes, plus_one and wild_plus_two (17 classes in total).
- **Adding the deck hurt the original deck:**
  - all 1,819 photos: 55.2 %;
  - 60 cycles: 51.7 %;
  - 10 per group: 51.7 %;
  - only the 2 new classes: 56.9 % / 60.3 %;

  all against run 14's 67.2 % on original DEV.
- **Final model:** run 19, Edge Impulse version 4, and the project is left on it.
  - Tests: original 68 test 60.3 %, UNO Go! held-out 49.2 % (mostly the plus_one shortcut),
    external crops 47.5 %; pooled 50.8 %.
  - Size is unchanged: 123 KB RAM / 349 KB flash.
- **Honesty notes:**
  - Each of the three test sets was run once.
  - The UNO Go! held-out set was also classified automatically after runs 15 and 16 (63.9 % for
    run 15, seen); no decision used it.
  - The 40 external crops were in training for runs 11-18 and held out only in run 19, so they
    are external to the final model but not to the selection history.
  - The original 68 / 58 DEV photos were never trained on.
- **What would help:** a balanced share of UNO Go! training data that does not cost the
  original deck. That means more original-deck photos, so that UNO Go! is not about 40 % of
  training. With only the 2 new classes from UNO Go!, the model learns the deck's design instead
  of the symbol.

# Campaign 4 (2026-12-05): standard deck only, card-crop preprocessing

Decision: the standard deck is the target, and the base is run 14.
- All UNO Go! photos are disabled (`reports/rebalance_unogo_photos.json`), so there is no
  plus_one / wild_plus_two class.
- testing_autolabeling (40) stays disabled as an external test.
- The data has 16 classes, as in run 14. The "15 classes" in the instruction is a miscount; the 16
  are zero-nine, reverse, skip, plus_two, plus_four, wild_pick and shuffle_hands.
- Selection is by original DEV only. **No test run in this campaign so far.**

| run | what changed | val f32 | val int8 | dev int8 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|
| 20 | run 14 restored: run 14 data and config, all UNO Go! disabled, testing_autolabeling disabled | 84.2% | 80.5% | 62.1% (36/58) | 123 KB | 349 KB | 401 ms | 15 min | 3 DEV photos below run 14 (39/58). Data differs only by the 40 external crops; the rest is run-to-run variation. Edge Impulse version 5 "run 14 restored". |
| 21 (G) | run 20 config on card-cropped data (2,942 crops; Part A detector, 70 % centre fallback for 15 %); DEV = the 58 crops | 84.0% | 79.8% | 60.3% (35/58) | 123 KB | 349 KB | 743 ms | 16 min | 1 photo below run 20, so cropping gives no gain. Uncropped DEV with the same model: 60.3 %. Crop moves undone afterwards. |

## Error view of run 20 (original DEV, int8)

`review/dev_errors.jpg` shows the 22 wrong DEV photos, each as the model sees it (96x96, fit-long)
and at full size; `reports/dev_errors_run20.json` holds the data.

- **Card size:** the Part A detector found the card on 49 of 58 DEV photos. The median card area is
  38.4 % of the image.
  - Below the median: 14/24 = 58.3 %.
  - At or above the median: 18/25 = 72.0 %.
  - The 9 undetected photos: 4/9.
- **Scale at 96x96:** the median card long side is 82 px. The median centre-symbol height is
  22 px (measured on 26 photos where the symbol could be isolated).
- **Reading of the errors:**
  - The cards already fill most of the frame, and the digits are readable at 96x96.
  - The errors are look-alike symbols: 8 → 5/6/2/skip, 5 → 8/6, 6 ↔ 9, 4/7 → one, 3 → 8/5,
    2 → 5/7, skip → 5. Many are dark blue or green cards on the black table, or strongly slanted
    shots.
  - Cropping can add only about 10 % more scale, so a small effect is expected.

A 1-cycle 128x128 build (MobileNetV1 0.25) was made only to read Edge Impulse's int8 estimate, which fits: RAM 183,280 B, flash 356,908 B (`reports/size_check_128.json`). It is not a run. Run H (128x128) was started next. A dataset and configuration audit was then requested; see DATASET_AUDIT.md.

| run | what changed | val f32 | val int8 | dev int8 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|
| 22 (H) | 128x128 input (fit-long), MobileNetV1 0.25, run 20 data (uncropped) and config | 90.2% | 87.8% | **69.0% (40/58)** | 179 KB (183,280 B) | 349 KB | 1,122 ms | 18 min | +4 DEV photos over run 20 (meets the >= 39/58 bar), so run 20 is not restored. Fits RAM <= 200 KB; latency is 1.5x that of 96x96. Edge Impulse version 6. |

Per-symbol original DEV (int8), runs 20 / G / H (`reports/dev_confusion_campaign4.txt`):

| symbol | n | 20 | G (21) | H (22) |
|---|---|---|---|---|
| eight | 4 | 0/4 | 0/4 | 2/4 |
| five | 4 | 2/4 | 2/4 | 1/4 |
| four | 4 | 2/4 | 0/4 | 2/4 |
| nine | 4 | 1/4 | 2/4 | 3/4 |
| one | 5 | 5/5 | 5/5 | 5/5 |
| plus_four | 2 | 2/2 | 2/2 | 2/2 |
| plus_two | 4 | 4/4 | 4/4 | 4/4 |
| reverse | 4 | 4/4 | 3/4 | 3/4 |
| seven | 4 | 2/4 | 2/4 | 3/4 |
| shuffle_hands | 1 | 1/1 | 1/1 | 1/1 |
| six | 4 | 1/4 | 1/4 | 1/4 |
| skip | 4 | 2/4 | 3/4 | 3/4 |
| three | 4 | 2/4 | 4/4 | 4/4 |
| two | 4 | 2/4 | 1/4 | 1/4 |
| wild_pick | 2 | 2/2 | 2/2 | 2/2 |
| zero | 4 | 4/4 | 3/4 | 3/4 |
| **total** | 58 | **36** | 35 | **40** |

**No-flip run (23), set-up notes:**
- A second 1-cycle probe at 96x96 (not a run) was used to get the exact script Edge Impulse generates for run 20's settings (`reports/run20_visual_script.py`). It loads the 128 ImageNet weights into the 96x96 input. The no-flip script is the same file with only the `random_flip_left_right` line removed (`reports/noflip_script.py`).
- Two launch attempts were cancelled during their first minute, before any training result. Edge Impulse rebuilt the default script (with the flip) from the visual-mode fields in the job request.
- The working launch stores the expert script first and sends only expert fields. `tools/ei_train.py` now checks that the stored script is unchanged after the job starts, and cancels the job if it is not.

| run | what changed | val f32 | val int8 | dev int8 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|
| 23 | no-flip, first try | - | - | - | - | - | - | - | **Invalid.** It trained 1 epoch (+10 fine-tune), because the script from the 1-cycle probe had `EPOCHS = args.epochs or 1` and expert mode does not pass the training cycles. The logged numbers (DEV 34.5 %) are not used; it is marked invalid in reports/experiments.jsonl. |
| 24 | no-flip: run 20 data and config (96x96, 100 epochs), Edge Impulse augmentation without `random_flip_left_right` (crop/zoom and brightness kept) | 83.0% | 81.5% | 53.4% (31/58) | 123 KB | 349 KB | 880 ms | 14 min | **5 DEV photos below run 20 (36/58).** The confusions did not change (6 → 9, 2 → 5, 8 → 6, seven/four → one). Checked during training: 100 epochs, and the stored script had no flip. |

**No-flip result:** the audit's hypothesis, that mirrored digits from the left-right flip cause the 2/5, 3/5/8 and 6/9 confusions, is **not supported**.
- Without the flip, DEV fell from 36 to 31 of 58, and the same pairs are still confused.
- Run 20 and run 24 differ by 5 DEV photos. That gap is about as large as the variation between runs seen so far (runs 14 and 20, with near-identical data and the same config, scored 39 and 36). So the flip most likely neither helps nor hurts much. It may also act as a useful regulariser with this little data.
- The training block is back in visual mode with run 20's settings.

**Campaign 4 so far (by original DEV):** run H (128x128) is best at 40/58 (69.0 %), against run 20 (36), run G (cropped, 35) and run 24 (no flip, 31). No test was run. The project's current model is run 24's. Run H is kept as Edge Impulse version 6, and run 20 as version 5.

## Run 25: exact repeat of run H (reproducibility check)

| run | what changed | val f32 | val int8 | train acc (last epoch) | dev int8 | macro-F1 (DEV) | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | nothing: run H's config (128x128 fit-long, MobileNetV1 0.25, 256 neurons, dropout 0.3, 100 cycles, lr 0.001, aug all, auto weights, random 20 % validation) on run 20's data | 90.0% | 86.1% | 97.0% | **74.1% (43/58)** | 0.763 | 179 KB | 349 KB | 695 ms | 19 min | Edge Impulse version 7. Validation still leaks (random split), so 86 % is not a reliable score. |

**96x96 and 128x128, same data and config** (`reports/dev_metrics_20_22_25.json`, `reports/dev_confusion_run25.txt`):

| input | runs | DEV correct | mean | macro-F1 |
|---|---|---|---|---|
| 96x96 | 14*, 20 | 39, 36 | 37.5 / 58 (64.7 %) | -, 0.653 |
| 128x128 | 22 (H), 25 | 40, 43 | 41.5 / 58 (71.6 %) | 0.718, 0.763 |

*Run 14 also had the 40 testing_autolabeling crops in training.

**Is the difference real?**
- Both 128 runs are above both 96 runs, by about +4 photos (+7 points) on average.
- No single comparison is significant. Exact McNemar tests on the same 58 photos give:
  - run 20 vs run 25: 13 photos fixed and 6 broken, p = 0.17;
  - run 20 vs run 22: p = 0.45.
- Run-to-run variation is large. Two 96x96 runs (14 and 20) disagree on 9 photos; the two 128x128 runs (22 and 25) on 7.
- Verdict: 128x128 is **probably** better, and the direction repeated, but two runs per setting on 58 DEV photos cannot prove it. A larger, independent evaluation set is needed to settle it.

**What changed per class (run 20 → run 25):**
- Recall rose for four (2/4 → 4/4), nine (1/4 → 4/4), skip (2/4 → 4/4) and eight (0/4 → 2/4).
- four → one and seven → one errors fell from 4 to 1.
- Still bad: six (1/4; six → nine in every run so far), two (1/4; two → five) and three/five (3 ↔ 5/8).

**Latency:** the Studio/profile estimate for the same 128x128 network was 1,122 ms in run H and 695 ms in run 25. These estimates are not reliable enough to judge against the 1 s target; it must be measured on the Nano.

**Training accuracy** (97.0 % on the training split at the last epoch) is above DEV (74 %), as the course requires. Validation (86-90 %) is not a reliable middle point until the grouped split is in place.

## Run 26: grouped validation split

`val_group` was applied to 5,884 training-category samples (`tools/val_groups.py apply`; previous metadata in `reports/val_groups_manifest.json`; plan in GROUPED_VALIDATION_PLAN.md). The training block now splits train/validation on `customValidationMetadataKey: val_group`, and the training log confirms "Using custom validation split".

| run | what changed | val f32 | val int8 | train acc (last epoch) | dev int8 | macro-F1 (DEV) | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 26 | run 25 config (128x128) + validation split on `val_group`, nothing else | 73.2% | **71.5%** (593 samples) | 92.9% | **72.4% (42/58)** | 0.750 | 179 KB | 349 KB | 1,291 ms (estimate) | 18 min | Edge Impulse version 8. |

**Validation against DEV:**
- With the random split, validation was 15-20 points above DEV: run 25 had 86.1 % against 74.1 %, run 20 80.5 % against 62.1 %.
- With the grouped split, validation is 71.5 % against DEV's 72.4 %. Related images no longer leak into validation, and validation now agrees with the DEV photos of my deck.
- Training accuracy (92.9 %) stays above both, as required.

**128x128 DEV results so far:** 40, 43 and 42 of 58 (mean 41.7, 71.8 %), against 39 and 36 for 96x96.

The latency estimate for the same network varies again (695-1,291 ms), so it still has to be measured on the Nano.

# Campaign 5 (2026-12-05): UNO Go! is the target deck (clean project uno-go, 1183917)

Only one physical deck is available (UNO Go!), so it is now the target. All work is in a new, clean Edge Impulse project, **uno-go (1183917)**. Studio's numbers there are this campaign's data alone. The uno-symbol project (1182926) is no longer reachable and is protected in `ei_dataset.py`.

**Data in uno-go** (uploaded from `go/`, built by `tools/go_prepare.py`, switched with `tools/go_project.py`; every switch is logged in `reports/go_switch_log.json`):
- **Training:** 1,819 UNO Go! photos in 15 classes (zero-nine, reverse, skip, plus_one, wild_pick, wild_plus_two).
  - Grouped validation on `val_group` = 10 consecutive shots of one card inside a shooting run: 205 groups, at least 6 per class.
  - Whole runs were not used as groups, because Wild and Wild Draw Two are one run each and could vanish from training.
- **DEV:** the 313 photos of the 13 held-out UNO Go! groups (`split: dev_unogo`, disabled). Each DEV group is one physical card in one colour, so per-class DEV is in fact per card.
  - These groups were looked at in campaign 3 (disclosed there). From now on they are DEV only.
- **Disabled and available:**
  - 1,500 UNO Go! copy-paste composites (`go_synth`);
  - 2,438 standard-deck and public photos in the 15 classes (plus_two, plus_four and shuffle_hands left out);
  - the old 68 standard-deck test photos as `test_v1_standard`, never enabled.
- **Test:** none yet. test_unogo_s2 will be the 103 photos in `photos/unogo_batch2/` plus the missing cards still to be shot. It will be run once, after the model is chosen.
- **Set-up note:** the project was created with object-detection labelling, so the uploaded labels showed as "-". After switching to single-label they appeared unchanged (`reports/go_label_fix.json`). No sample was relabelled.

| run | what changed | val f32 | val int8 | dev int8 (UNO Go!) | macro-F1 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| U1 | UNO Go! only (1,819), run 26 config: 128x128 RGB, MobileNetV1 0.25, 256 neurons, dropout 0.3, 100 cycles, lr 0.001, aug all, auto weights, grouped validation | 89.8% | 88.7% | **70.9% (222/313)** | 0.630 | 179 KB | 348 KB | 668 ms | 14 min | Best so far. |
| U2 | U1 + 1,500 composites (100 per class, from 25 white-border cut-outs per class; val_group = parent photo's group) | 69.6% | 66.5% | 60.0% (188/313) | - | 179 KB | 348 KB | 610 ms | 21 min | **Worse by 34 photos.** Composites disabled again, as own_synth was in campaign 2. |
| U3 | U1 data and config with the Image block set to **grayscale** | 93.5% | 80.4% | **24.3% (76/313)** (float32: 38.3 %) | 0.250 | 147 KB | 348 KB | 698 ms | 14 min | **Collapses on yellow cards.** Rejected. |

**Per-card DEV, U1 / U2** (`python tools/dev_cards.py U1 U2`):

| card | n | U1 | U2 |
|---|---|---|---|
| eight yellow | 20 | 19 | 17 |
| **five green** | 21 | **0** (→ six) | 0 (→ nine) |
| four yellow | 31 | 21 | 3 |
| nine yellow | 10 | 10 | 9 |
| one yellow | 10 | 10 | 10 |
| plus_one yellow | 64 | 64 | 63 |
| reverse blue | 14 | 14 | 14 |
| seven red | 15 | 15 | 14 |
| six red | 13 | 6 (→ nine) | 0 |
| skip yellow | 15 | 6 (→ nine) | 1 |
| three red | 15 | 0 (→ six) | 0 |
| **two yellow** | 65 | **37** (→ nine) | 37 |
| zero green | 20 | 20 | 20 |

**Colour shortcut:**
- For the green five and the yellow two, the held-out colour has no other training photo of that symbol (DATA_REPORT.md section 13). Both fail, mostly read as six or nine.
- The model seems to use colour as a cue for the symbol.
- Colour is read separately in firmware (`colour_classify.h`), so the next run trains the symbol model in grayscale.

**Why grayscale fails:**
- U3's DEV collapse is almost entirely on the yellow cards: eight 3/20, four 0/31, nine 1/10, plus_one 0/64 (→ one), skip 0/15, two 5/65.
- Red, green and blue cards stay good: seven 15/15, six 10/13, reverse 12/14, zero 19/20.
- Measured on the DEV photos, the grey-level gap between a card's white symbol and its card colour is:
  - yellow 35;
  - green 97;
  - blue 137;
  - red 157.
- In grayscale, the symbol on a yellow card nearly vanishes. Only its thin black outline is left.
- Validation looked fine (93.5 % float32) because its groups share cards and lighting with training. The int8 drop (93.5 → 80.4 %) is also unusually large.
- Per-card DEV for the two watched cards: the green five is 0/21 (→ two) and the yellow two 5/65 (→ six), both worse than U1.
- Conclusion: plain grayscale is not a usable way to remove the colour cue on this deck.

## U4: U1 plus standard-deck and public photos (RGB)

| run | what changed | val f32 | val int8 | dev int8 (UNO Go!) | macro-F1 | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| U4 | Image block back to RGB; U1 + 2,438 standard-deck and public photos in the 15 classes (std_own 203, std_own_aug 812, hof 789, allal 377, visual_interfaces 257; their campaign-4 val_group prefixed `std:`); composites off; same config | 83.7% | 82.4% | **73.2% (229/313)** | 0.632 | 179 KB (183,280 B) | 348 KB (356,660 B) | 693 ms (Studio estimate) | 28 min | Best DEV of campaign 5. |

Validation is lower than U1's because it now also holds standard-deck and public groups; it is not comparable across U1 and U4. DEV is.

**Per-card DEV, U1 / U4** (`python tools/dev_cards.py U1 U4`; main wrong prediction in brackets):

| card | n | U1 | U4 |
|---|---|---|---|
| eight yellow | 20 | 19 (nine) | 18 (nine) |
| **five green** | 21 | **0** (six) | **5** (six) |
| four yellow | 31 | 21 (reverse) | 20 (seven) |
| nine yellow | 10 | 10 | 10 |
| one yellow | 10 | 10 | 10 |
| plus_one yellow | 64 | 64 | 64 |
| reverse blue | 14 | 14 | 14 |
| seven red | 15 | 15 | 14 (one) |
| six red | 13 | 6 (nine) | 7 (nine) |
| skip yellow | 15 | 6 (nine) | 1 (nine) |
| **three red** | 15 | **0** (six) | **1** (eight) |
| **two yellow** | 65 | **37** (nine) | **45** (nine) |
| zero green | 20 | 20 | 20 |

- **Watched cards:**
  - The green five improves from 0 to 5 of 21.
  - The yellow two improves from 37 to 45 of 65.
  - The red three barely moves, from 0 to 1 of 15.
  - The yellow skip gets worse, from 6 to 1 of 15.
- **Paired comparison on the same 313 photos:**
  - U4 fixes 22 photos that U1 got wrong.
  - U4 breaks 15 photos that U1 got right.
  - Exact McNemar test: p = 0.32.
  - So the +7 is **not statistically significant**. U4 is chosen because the rule is "best DEV", not because it is clearly better.
- **The six/nine family is still the main failure.** Most remaining errors are read as nine or six (two, skip, eight, six).

**Final candidate:**
- U4 was already the active model in uno-go when it won.
- No retrain was done. A retrain would have replaced the evaluated model with an unevaluated one, from a different random seed.
- The active model (trained 2026-12-05 14:28 UTC, val int8 82.4 %) was stored as Edge Impulse version 1, "uno-go final candidate" (id 101412).
- The project state is RGB, 128x128, U1 data + extra data enabled (4,257 samples), composites, DEV and test_v1_standard disabled.
- Test (test_unogo_s2): run once on 2026-12-05; see below.

## Test: test_unogo_s2 on U4 (run once, 2026-12-05)

**Set-up:**
- 243 photos, labels confirmed by the user (`review/test_unogo_s2_labels*.csv`).
  - Batch 1: 103 photos, 2026-12-04 20:48-20:55.
  - Batch 2: 140 photos, 2026-12-05 07:49-07:56.
- Uploaded to uno-go as testing data, `source/split: test_unogo_s2`. Studio's test count was 243 before the run.
- Model: uno-go final candidate (version 1, run U4), int8, top-1, no threshold, Edge Impulse model testing (job 57159878).
- The run is recorded in `reports/final_test.json` (campaign 5); per photo in `reports/test_unogo_s2_U4_rows.json`.
- Wrong photos: `review/test_unogo_s2_U4_errors.jpg`.

**Result: 42.4 % (103/243). Target 80 %: not met.**

| | test | target |
|---|---|---|
| overall | **42.4 % (103/243)** | 80 % |
| batch 1 / batch 2 | 45.6 % (47/103) / 40.0 % (56/140) | |
| validation f32 / int8 (grouped) | 83.7 % / 82.4 % | |
| DEV int8 (UNO Go!, 313) | 73.2 % | |
| RAM / flash int8 | 179 KB / 348 KB | ≤ 200 KB / ≤ 900 KB |
| latency | 693 ms (Studio estimate; still to be measured on the Nano) | < 1 s |

Edge Impulse's version "trainingAccuracy" (83.7 %) is the float32 validation accuracy, not accuracy on the training samples.

**Per symbol** (pass = ≥ 80 %):

| symbol | test | | symbol | test |
|---|---|---|---|---|
| zero | 4/15 26.7 % | | eight | 5/20 25.0 % |
| one | 6/16 37.5 % | | nine | 2/18 11.1 % |
| two | 6/20 30.0 % | | reverse | **16/16 100 %** |
| three | 1/20 5.0 % | | skip | **16/16 100 %** |
| four | 13/18 72.2 % | | plus_one | **13/16 81.2 %** |
| five | 5/19 26.3 % | | wild_pick | **6/6 100 %** |
| six | 4/19 21.1 % | | wild_plus_two | 0/6 0 % (→ wild_pick 5) |
| seven | 6/18 33.3 % | | | |

Four of 15 symbols pass.

**Per colour:** no colour reaches 80 %.

| colour | test |
|---|---|
| blue | 35/65 53.8 % |
| black (Wild, Wild Draw Two) | 6/12 50.0 % |
| green | 24/61 39.3 % |
| red | 20/53 37.7 % |
| yellow | 18/52 34.6 % |

**Confusion list (140 errors, true → predicted):**
- Into skip: zero 11, eight 10, six 9, three 9, two 6, nine 5, five 4, seven 2.
- six/nine: nine → six 9, six → nine 4.
- three → eight 8.
- five → six 5.
- wild_plus_two → wild_pick 5.
- one → four 4.
- two → nine 4.
- four → wild_pick 4 (all green four).
- seven → one 3, seven → plus_one 3.
- 33 single or double cases.

"skip" is the main attractor: 56 of 140 errors.

**Why (diagnosis on the test result; no second test run):**
- **Card orientation.**
  - Every UNO Go! training and DEV photo shows the card upright, in portrait, on the wooden table.
  - In the test photos the card mostly lies sideways (landscape, the centre symbol turned 90°), on carpet.
  - By the card's long axis, measured on the test photos:
    - landscape: 36.8 % (64/174);
    - portrait: 56.5 % (39/69).
  - The symbols that look the same when turned (reverse, skip, Wild) are 38/38 correct in both orientations.
  - Number cards lying sideways: 21.4 % (30/140).
  - The model has not learned to read a turned digit. A turned digit is mostly read as skip, the round symbol.
- **New room, light and background.** Even upright number cards are only 53.8 % (35/65), against 73.2 % on DEV. The carpet background and new light cost more on top of the orientation.
- **Wild Draw Two → Wild (5/6).** Both are black, four-colour cards; the "+2" and the two small cards are small.
- The JPEGs were rotated upright from their EXIF tag before upload (`reports/unogo_batch2_rotation.json`). The photos therefore show the cards as they lay in front of the camera, which is the situation the Nano will see.

**Consequences:**
- U4 does not meet the 80 % target on new photos.
- The DEV split did not predict this, because DEV comes from the same table, lighting and card orientation as training.
- Next steps that the data points to (not done; for decision):
  1. Train with 90°/180°/270° rotations of the UNO Go! photos, or fix the card orientation in front of the camera in the firmware set-up.
  2. Add training photos taken on other surfaces and in other light.
  3. Pick the next model on a DEV set that contains turned cards and a different background.
- test_unogo_s2 has now been used once. Any later model should be reported against a new test set, or the re-use stated.

# Campaign 6 (2026-12-05): rotation and new surfaces after the 42.4 % test

## DEV v2 (disclosure)

- test_unogo_s2 (243 photos) was run once on U4 (42.4 %). It is therefore no longer an unseen test set.
- On the user's decision it is now **DEV v2** (`tools/dev_v2.py apply`):
  - moved from testing to training;
  - disabled before the move, so it was never enabled for training;
  - metadata `split: dev_v2`, `former_split: test_unogo_s2`;
  - labels unchanged.
  - The previous state is in `reports/dev_v2_manifest.json` (undo: `tools/dev_v2.py undo`).
  - `tools/go_project.py` can never enable it.
- From now on, models are chosen by **DEV v2**.
  - DEV v2 has sideways cards, carpet and a new room. The old dev_unogo has none of these.
  - The old dev_unogo (313) is still reported.
- U4's DEV v2 score is its test result: 42.4 % (103/243).
- Because DEV v2 now guides model choice, its numbers will be optimistic. The new official test set is test_unogo_s3 (`photos/unogo_test3/`, still to be shot). It will be run once on the best model by DEV v2.

| run | what changed | val f32 | val int8 | DEV v2 int8 (243) | dev_unogo int8 (313) | RAM int8 | flash int8 | latency | train time | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| U4 | baseline (campaign 5 final candidate) | 83.7% | 82.4% | 42.4% (103/243) | 73.2% (229/313) | 179 KB | 348 KB | 693 ms | 28 min | |
| V1 (100 cycles) | U4 + 90/180/270 rotated copies of the 1,819 UNO Go! training photos (`aug_rot`, 5,457, same val_group as the original); 9,714 enabled | - | - | - | - | - | - | - | cancelled at ~4 min | 27 s per epoch: 110 epochs (100 + 10 fine-tuning) + overhead ≈ 55 min, too close to the 60-min job limit. Cancelled, recorded in experiments.jsonl as train_ok false. |
| V1 | same data, **45 cycles** (233 steps × 45 ≈ U4's 104 × 100 steps) | 85.2% | 82.0% | **58.4% (142/243)** | 72.5% (227/313) | 179 KB | 348 KB | 1,291 ms (Studio estimate) | 30 min | **+39 photos on DEV v2.** Stored as EI version 2 (id 101415). |

The latency estimate for V1 differs from U4's (693 ms) although the model and input are identical. Studio's estimates vary from run to run; latency has to be measured on the Nano.

**V1 against U4 on DEV v2 (243, int8):**

| | U4 | V1 |
|---|---|---|
| all | 103 (42.4 %) | **142 (58.4 %)** |
| card sideways (landscape, 174) | 64 (36.8 %) | **100 (57.5 %)** |
| card upright (portrait, 69) | 39 (56.5 %) | 42 (60.9 %) |

- **Paired comparison on the same 243 photos:** V1 fixes 46 photos that U4 got wrong and breaks 7. Exact McNemar test: p = 4e-8, so the gain is significant.
- **Sideways cards** gain the most (+20.7 points). Upright cards gain little: the new surface and light are still a problem.
- **Per symbol, U4 → V1** (pass ≥ 80 %):
  - pass: seven 6 → 17/18, four 13 → 16/18, plus reverse, skip and Wild, which stay at 100 %;
  - improved but below 80 %: eight 5 → 10/20, one 6 → 10/16, zero 4 → 9/15, two 6 → 10/20, six 4 → 8/19, three 1 → 5/20, Wild Draw Two 0 → 2/6;
  - flat or worse: nine 2 → 3/18, five 5 → 4/19, plus_one 13 → 10/16.
- **Per colour:**

  | colour | U4 | V1 |
  |---|---|---|
  | black (Wild cards) | 50.0 % | 66.7 % |
  | blue | 53.8 % | 64.6 % |
  | green | 39.3 % | 57.4 % |
  | red | 37.7 % | 50.9 % |
  | yellow | 34.6 % | 57.7 % |

- **Remaining confusions (V1):**
  - nine → six 10;
  - six → skip 7;
  - five → six 7;
  - zero → skip 6;
  - three → six 5, three → skip 5;
  - one → seven 5.
  - "Skip" as an attractor has fallen from 56 to 28 errors.
- **Old dev_unogo:** 72.5 % (227/313), against U4's 73.2 % (229/313): unchanged within noise.
| V2 | V1 + 90/180/270 rotated copies of the 2,438 standard-deck/public photos (7,111 new; the 203 std_own 180° copies already existed as std_own_aug `rot180` and were skipped by the uploader as duplicates); 16,825 enabled; 45 cycles | 81.7% | 80.5% | 58.4% (142/243) | 70.9% (222/313) | 179 KB | 348 KB | 1,291 ms (Studio estimate) | 55 min (52 min job) | **Tie with V1 on DEV v2; worse on dev_unogo.** Not chosen. Stored as EI version 3 (id 101419). |

**V2 against V1 on DEV v2:**
- Overall: the same 142/243.
- Paired: V2 fixes 28 photos that V1 got wrong and breaks 28 that V1 got right; McNemar p = 1. The errors move around; there is no net gain.
- By orientation: sideways 102/174 against V1's 100/174; upright 40/69 against 42/69.
- Per symbol (V1 → V2):
  - better: five 4 → 11/19, plus_one 10 → 16/16, two 10 → 15/20, zero 9 → 11/15;
  - worse: one 10 → 5/16, seven 17 → 13/18, four 16 → 13/18, six 8 → 5/19, skip 16 → 13/16.
- Per colour: red 50.9 → 67.9 %, yellow 57.7 → 63.5 %, blue 64.6 → 52.3 %, green 57.4 → 49.2 %.

**Choice:**
- V1 stays the best model. DEV v2 is a tie; the tie-break is the old dev_unogo (72.5 % against 70.9 %).
- V1 also trains in 30 min instead of 55 min, which is close to the 60-min job limit.
- The 7,111 standard/public rotations are disabled again (`go_project.py disable aug_rot 'parent_source!=unogo_photos'`, logged), so the project data is V1's (9,714 enabled).
- The trained model in Studio is still V2. V1 is Edge Impulse version 2.


## uno_maestro run 1: Run H configuration on the personally collected data (2026-12-05)

Project uno_maestro (1184383). Data: 2,813 personally collected originals, grouped split (DATA_REPORT section 18).
Training 2,159; explicit validation set 319 (11 unseen UNO Go! cards + their Nano frames); test 335 disabled, not run.

- **Impulse** (`tools/maestro_train.py`):
  - input 128x128, fit-long, lanczos3;
  - Image DSP, RGB (49,152 features);
  - Transfer Learning (Images), 18 classes.
- **Training (Run H):** MobileNetV1 0.25 (`transfer_mobilenetv1_a25_d100`), 256 neurons, dropout 0.3, 100 cycles + 10 fine-tuning epochs,
  lr 0.001, batch 32, augmentation "all", auto class weights, int8 profiling. Edge Impulse fine-tunes "best model" at the end.
- **Validation check:**
  - the log says "Using explicit validation split OK" and "Training on 2159 inputs, validating on 319 inputs";
  - 68 steps per epoch;
  - both confusion matrices sum to 319.
- **Job:** 57173999, finished successfully in 16 min. Log: `reports/maestro_run1_train.log`. Results: `reports/maestro_run1.json`.

| | value |
|---|---|
| training accuracy | 97.6% at epoch 97 of 100; 85.1% at the last fine-tuning epoch |
| validation accuracy float32 / int8 | **45.8% / 40.4%** |
| validation loss float32 / int8 | 1.406 / 1.530 |
| macro F1 (float32) | 0.386 |
| int8 RAM / flash / latency (Nano 33 BLE, profiled separately) | 183,280 B / 357,456 B / 622 ms |

- **Overfitting:**
  - validation accuracy peaked at 50.2% at epoch 18;
  - training accuracy rose to 97%;
  - validation loss climbed from about 1.7 to about 2.9 before fine-tuning.
- **Per class (int8 recall on validation):**
  - reverse 95%, plus_one 96%, four 52%, seven 45%, zero 38%, nine 30%, eight 20%, five 12%, six 8%, skip 5%, three 0%.
  - Most errors are predictions of **nine**: six → nine 46/52, skip → nine 19/21, three → nine 16/19, five → nine 14/24, eight → nine 12/20.
- **Reading:** on unseen physical cards the model does not generalise. It falls back to "nine" for many digit-like cards.
  The validation set measures unseen cards of the same deck, which is harder than the deployment case (the same cards in a new session).
- **Not changed automatically.** The next experiment is the user's decision.

## uno_maestro runs 2-4: expert-mode scripts (2026-12-05)

Same project, data, split and impulse as run 1 (training 2,159, validation 319, test 335 disabled and not run).
Every run was checked: "Training on 2159 inputs, validating on 319 inputs", 68 steps per epoch, both confusion matrices sum to 319.
Chosen by validation only.

- **Run 2** (`scripts_ei/maestro_r2.py`, job in `reports/maestro_run2.json`): colour invariance and rotation.
  - Random channel permutation, hue shift ±0.5, saturation 0.6-1.4, 90-degree rotations, no flip, crop, brightness, contrast.
  - 30 epochs + 25 fine-tuning epochs (65% of layers). Original flatten head.
- **Run 3** (`scripts_ei/maestro_r3.py`, job 57174812): run 2 plus a GlobalAveragePooling2D head (Dense 256, dropout 0.3),
  15 epochs + 40 fine-tuning epochs over 100% of layers at lr 1e-4.
- **Run 4** (`scripts_ei/maestro_r4.py`, job 57175178): run 3 plus ReLU6 head, label smoothing 0.1, ±15-degree rotation,
  60 fine-tuning epochs with ReduceLROnPlateau (val_loss, x0.5, patience 6) and EarlyStopping (patience 20, best weights).

| run | val float32 | val int8 | int8 RAM / flash / latency |
|---|---|---|---|
| 1 | 45.8% | 40.4% | 183,280 B / 357,456 B / 622 ms |
| 2 | 54.9% | 48.0% | |
| 3 | 69.3% | **69.3%** | 184,432 B / 357,468 B / 682 ms |
| 4 | **71.8%** | 66.8% | 184,432 B / 357,448 B / 710 ms |

- **Best by int8 validation: run 3.** Run 4 is better in float32 but loses 5 points in int8.
  The Edge Impulse project now holds the run 4 weights, so run 3 must be retrained to deploy it (training is not deterministic).
- **Per class, int8 recall (run 3 → run 4):**
  - eight 17/20 → 20/20, four 21/21 → 21/21, plus_one 57/57 → 57/57, reverse 22/22 → 22/22, skip 21/21 → 21/21;
  - seven 19/22 → 22/22, zero 18/21 → 14/21;
  - five 3/24 → 2/24 (mostly → eight and nine);
  - three 9/19 → 2/19 (run 3: → nine; run 4: → four, eight, nine);
  - six 5/52 → 14/52 and nine 29/40 → 18/40. Six and nine are confused both ways: run 3 six → nine 47; run 4 six → nine 38, nine → six 21.
- **Reading:**
  - Six and nine make up 92 of the 319 validation samples.
    In UNO Go! they are the same glyph rotated 180 degrees, told apart only by the underline.
    The model cannot separate them on unseen cards: about 34 of the 92 are right in either run.
  - If six and nine were one class, int8 validation would be 86.5% for run 3 (276/319) and 85.3% for run 4 (272/319).
    This is a calculation only. No labels were changed.
  - Five and three are the other weak classes (3 training cards each).

## uno_maestro run 5: six and nine merged into six_nine (2026-12-05)

- **Labels:** six and nine relabelled six_nine in training (286) and validation (92) with `tools/maestro_merge_six_nine.py`.
  The old labels are in `reports/maestro_merge_six_nine.json` (undo restores them). The 57 test samples keep six/nine;
  at test time a six_nine prediction counts as correct for either. 17 classes.
- **Training:** run 3 script unchanged (`scripts_ei/maestro_r3.py`), job 57175946, 24 min.
  "Training on 2159 inputs, validating on 319 inputs", 68 steps per epoch, both confusion matrices sum to 319.

| | float32 | int8 |
|---|---|---|
| validation accuracy | 91.8% | **90.6%** (289/319) |
| validation loss | 0.237 | 0.262 |
| RAM / flash / latency (Nano 33 BLE) | | 184,432 B / 357,212 B / 694 ms |

- **Per class, int8 recall:** four 21/21, reverse 22/22, skip 21/21, plus_one 56/57, seven 21/22, six_nine 91/92,
  three 18/19, zero 19/21, eight 18/20, **five 2/24** (→ six_nine 15, eight 5, skip 1, three 1).
- **Reading:** merging removed the six/nine confusion (int8 validation from 69.3% to 90.6%).
  Five is the only weak class. Its validation set is one unseen card, plus its Nano frames.
- **Best model by validation so far:** run 5.

## Test: run 5 int8 on the 335 test samples (run once, 2026-12-06)

`tools/maestro_test.py run`: live model checked to be run 5 (17 classes), each test sample classified once with the
int8 model. The test samples were never enabled (classification works on disabled samples) and are still
335 disabled; no labels changed. A six_nine prediction counts as correct for a test six or nine.
Predictions: `reports/maestro_test_run5.json`.

| subset | correct | accuracy |
|---|---|---|
| UNO Go! test batch (disclosed: earlier used as DEV v2) | 197/243 | 81.1% |
| standard deck, held-out cards | 61/73 | 83.6% |
| Nano camera frames (camera-domain subset, not unseen cards) | 15/19 | 78.9% |
| **all** | **273/335** | **81.5%** |

- **Per class:** plus_two 8/8, wild_pick 6/6, skip 23/23, one 20/21, reverse 20/21, zero 18/20, nine 26/29, seven 21/23,
  three 25/29, six 24/28, four 20/25, eight 19/25, two 17/25, plus_one 10/16, five 16/30, **wild_plus_two 0/6**.
- **Main errors:**
  - five → six_nine 9;
  - plus_one → plus_two 6;
  - wild_plus_two → plus_four 6 (all of them);
  - eight → three 5;
  - two → plus_two 3 and → skip 3.
- **Caveats:**
  - The UNO Go! batch was used for model selection in the uno-go project (DEV v2) before this migration.
  - shuffle_hands and plus_four have no test samples.
  - Six and nine are scored as one class. The firmware must tell them apart (or the game treats them as one).

## uno_maestro runs 6-7: no_card class (2026-12-06)

- **Data:** 264 no_card images added with `tools/maestro_nocard.py` (list: `reports/maestro_nocard.csv`; uploaded ids:
  `reports/maestro_nocard_uploaded.json`; `undo` disables them):
  - 146 corner crops of personal training/validation photos (wood tables, dark cloth), filtered by card-pixel fraction
    and checked by eye (24 crops showing card edges rejected);
  - 112 DTD textures (local `textures/dtd`; 3 images with faces rejected). These are not personally collected,
    so uno_maestro is no longer "own photos only"; they are tagged `source: nocard_dtd`;
  - 6 frames of a wall from the Nano camera (training only).
  - Split: 229 training, 35 validation, none in test. Training 2,388, validation 354 (log and confusion totals checked).
- **Run 6** (`scripts_ei/maestro_r3.py`, the run 5 configuration, job 57195139):
  - no_card 35/35;
  - card classes 266/319 = 83.4% int8 (run 5: 289/319 = 90.6%), with more digit confusions (five <-> six_nine).
    Validation accuracy was still rising at the last epoch. Not deployed.
- **Run 7** (`scripts_ei/maestro_r7.py` = r3 with 60 fine-tuning epochs, job 57195567):

| validation | float32 | int8 |
|---|---|---|
| all 354 | 94.6% | **94.1%** |
| card classes (the 319 of runs 1-5) | 300/319 = 94.0% | **298/319 = 93.4%** |
| no_card | 35/35 | 35/35 |
| cards predicted no_card | 1 | 2 |

- **Run 7 per class (int8):**
  - perfect: three 19/19, four 21/21, plus_one 57/57, reverse 22/22, seven 22/22, skip 21/21;
  - eight 19/20, zero 19/21, six_nine 89/92;
  - **five 9/24** (→ six_nine 14).
- **DEV v2 check (243 UNO Go! test-batch images, `tools/maestro_devv2.py`, `reports/maestro_devv2_run7.json`):**
  - run 7: 199/243 = 81.9%; run 5 on the same images: 197/243. No drop. 3 cards predicted no_card.
  - **Disclosure:** these images are part of the test set already run once on run 5. This is a second use of them,
    run as the requested regression check. It is not a fresh held-out estimate.
- **Deployed: run 7.** Arduino library, EON, int8, build job 57196416 (`reports/maestro_deploy_run7.json`).

## Hardware metrics (official): run 7 on the Arduino Nano 33 BLE Sense + OV7675 (2026-12-06)

Firmware: `firmware/uno_maestro_nano` (arduino:mbed_nano 4.6.0, `arduino-cli compile --fqbn arduino:mbed_nano:nano33ble`).

| | value |
|---|---|
| Flash (whole sketch, from the build) | 483,136 B of 983,040 (49%) |
| Static RAM (from the build) | 232,776 B of 262,144 (88%), including the model's 179,968 B tensor arena (static) |
| Largest free heap block at run time | 20,736 B |
| Edge Impulse estimate for the model alone (int8, EON) | 184,432 B RAM, 357,448 B flash, 1,121 ms |
| **Measured: inference (neural network)** | **1,242 ms** (every frame) |
| Measured: image DSP | 32 ms |
| Measured: colour detector + presence gate | 163-178 ms |
| Measured: camera capture (128x96, 1 fps) | 1,601-3,012 ms (1.6-1.7 s or 3.0 s, depending on where the frame period falls) |
| **Measured: total per reading, card present (capture + gate + model)** | **3,156-4,502 ms** |
| Measured: total per reading, no card (gate skips the model) | 1,774-3,186 ms |

- **Source of the measurements:** the firmware's serial output (`ms cap … col+gate … dsp … nn … total …`), 40-60 s of
  frames, network forced with the `f` command.
- **Latency is above the 1 s target.** Measured inference (1.24 s) is slower than the Edge Impulse estimate. The camera
  driver captures the full VGA sensor at 1 fps: 2 fps hung the board and 5 fps corrupted the frame.
- **Memory layout:** the arena did not fit in the heap next to a frame buffer. The arena is now one static block, and the
  camera frame sits inside the model's input tensor. `tools/maestro_deploy.py` re-checks that layout on every export.
- **Behaviour on an empty view (a wall):**
  - run 5 reported "three" at 0.92;
  - with run 7 and the presence gate, every frame prints "CARD: none";
  - when the network is forced on the same view, it reports no_card at 0.996.
