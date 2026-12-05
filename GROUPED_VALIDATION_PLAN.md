# Grouped validation plan (for review; nothing applied yet), 2026-12-05

**Goal:** Edge Impulse's validation split must never put two related images on opposite sides.
Related images are the same photo, its copies, the same card shot seconds apart, or exports and
crops of one public image.

**Tool:** `tools/val_groups.py`.
- `plan` has been run: it changed nothing and wrote `reports/val_groups_plan.json`.
- `apply` and `undo` have **not** been run.

## 1. What gets a group, and how

One new metadata key, `val_group`, goes on 5,884 training-category samples: the 2,942 enabled
training samples and the 2,942 (disabled) card-crop copies of them.

| sample kind | enabled | grouping rule | groups (enabled) | group size |
|---|---|---|---|---|
| own photo (233) | yes | **Burst:** own photos (training, DEV and test together) sorted by capture time (`created`). A new burst starts when the label changes, the gap to the previous photo is > 120 s, or a new session starts (gap > 20 min). Key `own_b<NNN>`. | 67 bursts | 1-6 photos |
| own aug copy (932: rot180, rot/brightness/zoom) | yes | the burst of its parent photo (`orig_id`) | in the 67 above | own groups total 1,165 samples, mean 17, max 30 |
| card-crop copy (2,942, disabled) | no | the group of its parent (`parent`), so a later crop run is grouped the same way | - | - |
| hof_university (958) | yes | `<source>:<original image>`: the Roboflow export name without `_jpg.rf.<hash>` | 862 | mean 1.1, max 7 |
| allal (436, corner crops) | yes | same; all corner crops of one photo stay together | 354 | mean 1.2, max 4 |
| visual_interfaces (383, multi-card photos) | yes | same; all cards cropped from one photo stay together | 117 | mean 3.3, max 35 |
| near-duplicates across groups | - | groups are joined (union-find) when any two members are within 20 of 256 dHash bits (the audit's near-duplicate pairs; 118 joins, mostly hof and visual_interfaces burst frames) | - | - |

- **Result:** 1,400 groups over the 2,942 enabled samples.
- **Mixed labels in one group:** 110 groups hold more than one label. This is expected: several cards cropped from one visual_interfaces or allal photo.

**Not touched:**
- the 58 DEV photos and the 68 test photos;
- their crop copies;
- UNO Go!, Crawshaw, PDE3821, own_synth and testing_autolabeling (all disabled).

`apply` refuses to run if the plan includes any DEV or test sample.

## 2. How Edge Impulse uses it

- **Setting:** the training block's advanced setting "Split train/validation set on metadata key" (`customValidationMetadataKey: "val_group"`). Edge Impulse documents that all samples with the same value of the key go to the same side of the split. Validation size stays 20 %.
- **Effect:**
  - A photo and its four copies, a burst of the same card, all crops and exports of one public image, and near-identical frames can no longer straddle train and validation.
  - Validation becomes a fair estimate for *new photos from the same sources*, not for new sessions or decks.
- **Size:** with 1,400 groups, a 20 % split puts about 13 of the 67 own bursts (about 230 own samples) in validation. In simulated random 20 % group splits, every class kept at least 3 validation samples **except shuffle_hands**, which has only 2 bursts and may get 0 or 5 photos.
- **Known risk:** a forum report says this setting raised an error with some validation-size settings. The first grouped run will show whether it works here. If it errors, I will stop and report rather than work around it.

## 3. Checks after the first grouped run

1. The training log mentions the metadata-key split, and the stored config shows `customValidationMetadataKey: val_group`.
2. The validation sample count (the sum of the validation confusion matrix) is about 20 % of 2,942. It will no longer be exactly 589, because whole groups move.
3. Validation accuracy should **drop** towards DEV. If it stays at 86-90 %, the split is not working.
4. **Limit:** Edge Impulse does not list which samples went to validation, so membership cannot be checked one by one.
   - Fallback, if exact control is needed: hold out about 20 % of the groups myself (disabled, `split: val_grouped`) and score them through the per-sample classify API, the same way DEV is scored.
   - That removes them from training, which is a bigger change, so it needs your approval.

## 4. What grouping does not fix

- **DEV and test are outside the split.** Grouping does not remove their overlap with training: 42 of the 67 training bursts also contain DEV photos, and 56 contain test photos (DATASET_AUDIT.md section 7).
- Fixing that inside the current data would mean disabling the training photos from those bursts. That would remove most of the 233 own photos, so I **don't recommend it**.
- The clean fix is a newly shot test set (and ideally a new DEV set) from new sessions.

## 5. Reversibility

- `apply` writes `reports/val_groups_manifest.json` with every sample's previous metadata before changing anything.
- `undo` writes that metadata back exactly.
- The setting itself is reversed by clearing `customValidationMetadataKey`.
- No sample is enabled, disabled, moved, relabelled or deleted.

## 6. Proposed next run, after approval

- **Run 26:** run 25's config (128x128) with `customValidationMetadataKey: val_group` and no other change.
- **Purpose:** the first validation score that does not leak, and a third 128x128 DEV result for the variation estimate.
- **Selection still uses DEV.** Training accuracy will be read from the log, as in run 25.
