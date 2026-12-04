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
