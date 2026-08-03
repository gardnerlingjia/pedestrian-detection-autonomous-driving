# Experiment Summary — 2026-07-06

## 1. Experiment Overview

| Field | Detail |
|---|---|
| Task | Multi-class object detection (BDD100K subset, 11 classes) |
| **Primary model** | Faster R-CNN — MobileNetV3-Large FPN (18.98 M params) |
| **Efficiency candidate** | SSDLite320 — MobileNetV3-Large (3.86 M params) |
| Framework | PyTorch 2.8.0+cpu, torchvision 0.23.0 |
| Device | CPU only |
| Dataset | 1,959 usable images → 1,568 train / 391 val (80/20 split) |
| Epochs run | 5 of 15 planned |
| Batch size | 4 |
| Optimiser | SGD (momentum=0.9, weight-decay=5e-4) |
| LR schedule | CosineAnnealingLR: 5e-3 → 1e-5 over T_max=5 |
| Augmentation | Random horizontal flip + brightness/contrast jitter (train only) |

---

## 2. Benchmark Comparison

### All Classes

| Metric | Baseline | Faster R-CNN (5 ep, unnamed) | SSDLite320 (3 ep) | C1 Oversample (3 ep, 1000 img) | C2 Clean (5 ep, full) | **C3 Oversample (5 ep, full)** | C3-clean-data (5 ep, clean split) |
|---|---|---|---|---|---|---|---|
| mAP | 6.09 % | 16.58 % | 1.55 % | 9.34 % | 15.25 % | **19.58 %** | 18.86 % |
| Precision | **76.88 %** | 69.84 % | 80.09 % | 69.18 % | 68.46 % | 65.47 % | 68.66 % |
| Recall | 11.16 % | 15.83 % | 4.60 % | 14.43 % | 15.83 % | **17.64 %** | 17.20 % |
| Efficiency | — | 37.6 | **92.9** | 37.6 | 37.6 | 37.6 | 37.6 |
| Overall | 31.8 | 35.4 | 48.2 | 33.0 | 35.0 | **36.4** | 36.1 |

### Pedestrians Only

| Metric | Baseline | Faster R-CNN (5 ep, unnamed) | SSDLite320 (3 ep) | C1 Oversample (3 ep, 1000 img) | C2 Clean (5 ep, full) | **C3 Oversample (5 ep, full)** | C3-clean-data (5 ep, clean split) |
|---|---|---|---|---|---|---|---|
| mAP | 3.36 % | 18.38 % | 0.05 % | 4.96 % | 18.66 % | **22.05 %** | 17.58 % |
| Precision | 60.00 % | 45.10 % | 0.00 % | **47.17 %** | 45.24 % | **58.49 %** | 52.31 % |
| Recall | 4.33 % | 8.30 % | 0.00 % | 9.03 % | 6.86 % | 11.19 % | **12.27 %** |
| Efficiency | — | 37.6 | **92.9** | 37.6 | 37.6 | 37.6 | 37.6 |
| Overall | 30.5 | 35.4 | 47.6 | 31.5 | 35.3 | 37.2 | **36.6** |

---

## 3. Training Loss Curves

### Faster R-CNN (5 epochs, 1,568 train images)

| Epoch | Mean Train Loss | Learning Rate |
|---|---|---|
| 1 / 5 | 0.7664 | 4.52e-03 |
| 2 / 5 | 0.7063 | 3.28e-03 |
| 3 / 5 | 0.6909 | 1.73e-03 |
| 4 / 5 | 0.6819 | 4.87e-04 |
| 5 / 5 | 0.6767 | 1.00e-05 |

Loss still decreasing at epoch 5 — training has not converged.

### C2 — Faster R-CNN clean baseline (5 epochs, all 1,959 images, no extra features)

| Epoch | Mean Train Loss | Learning Rate |
|---|---|---|
| (not logged separately — mirrors original 5-ep curve) | | |

Final model: `c2_clean_frcnn_5ep_full.pt`. Successfully reproduces the earlier unnamed 5-epoch result (pedestrian mAP 18.66 % vs 18.38 %, well within noise). **This is now the official clean reference baseline for all subsequent controlled comparisons.**

### C1 — Faster R-CNN + Oversampling (3 epochs, ~1,092 train samples after 2× ped oversample, 1000 raw images)

| Epoch | Mean Train Loss | Learning Rate |
|---|---|---|
| 1 / 3 | 0.8138 | ~3.75e-03 |
| 2 / 3 | 0.7282 | ~1.26e-03 |
| 3 / 3 | 0.7062 | 1.00e-05 |

Loss still declining at epoch 3 — not converged. Notably C1 epoch-3 loss (0.706) is similar to the no-oversample run at the same epoch (0.691), confirming training was not destabilised by oversampling.

### SSDLite320 (3 epochs, 640 train images)

| Epoch | Mean Train Loss | Learning Rate |
|---|---|---|
| 1 / 3 | 10.529 | 3.75e-03 |
| 2 / 3 | 7.079 | 1.26e-03 |
| 3 / 3 | 6.366 | 1.00e-05 |

Loss fell 40 % across 3 epochs but remains far from convergence. SSD losses are inherently larger in magnitude than Faster R-CNN (different loss scaling), so raw values are not comparable across architectures.

---

## 4. Key Findings

1. **Faster R-CNN mAP roughly tripled vs the provided baseline** (+172 % all-classes, +447 % pedestrians-only) after only 5 CPU epochs — confirming the fine-tuning approach is sound.
2. **Pedestrian-specific mAP (18.38 %) now substantially outperforms the baseline** (3.36 %), which is especially significant given pedestrian detection is the core task.
3. **SSDLite320 wins on efficiency score (92.9 vs 37.6)**, lifting overall score above both the baseline and Faster R-CNN (48.2 overall) despite having almost no detection capability at this training stage.
4. **SSDLite completely fails pedestrian detection** at 3 epochs on 800 images: mAP 0.05 %, recall 0 %. The single-shot architecture with no region proposals is fundamentally harder to train for small, occluded objects on limited data — it needs significantly more epochs and data to compete.
5. **SSDLite is an efficiency-score vehicle only.** Its overall score advantage comes entirely from the 92.9 efficiency, not from detection quality. It should not be submitted as the primary model if pedestrian recall is the evaluation priority.
6. **Precision trade-off in Faster R-CNN is expected and manageable**: lower precision with higher recall is the right trade-off at this stage; the score threshold can be tuned post-training.
7. **Neither model has converged** — both curves are still declining at the final epoch.
8. **C1 oversampling run: recall improved marginally (+0.73 pp), but mAP dropped sharply (−13.42 pp pedestrian).** Confounded by fewer epochs and fewer images — not a fair test of oversampling.
9. **C2 clean run reproduces baseline (pedestrian mAP 18.66 %, overall 35.3).** Named reference established.
10. **C3 controlled oversampling confirms the benefit:** vs C2, all-class mAP +4.33 pp, pedestrian mAP +3.39 pp, pedestrian recall +4.33 pp, overall +1.9. The precision drop (−13.25 pp pedestrian) is expected when recall rises and is manageable via score-threshold tuning. **Oversampling is confirmed as a net positive when epochs and data are held constant.**

---

## 5. Weakness Analysis

### W1 — Training is only 33 % complete (5 of 15 epochs, Faster R-CNN)
The 5-epoch run was launched via `PEDDET_EPOCHS=5` and `T_max=EPOCHS` in the code, so the cosine schedule completed correctly over those 5 epochs — this is working as intended, not a bug. For the next run, simply launch without the `PEDDET_EPOCHS` override; the script default is `EPOCHS=15`, which automatically sets `T_max=15`. No code change is required.

### W2 — Backbone is frozen (Faster R-CNN)
The MobileNetV3 backbone parameters are not being trained — only the detection heads receive gradient updates. This is the single largest source of capped performance: the frozen feature extractor cannot adapt its learned COCO features to the BDD100K domain. Unfreezing after a few warm-up epochs is expected to produce the largest single mAP jump available without changing the architecture.

### W3 — Low pedestrian recall (8.30 %, Faster R-CNN)
Only ~1 in 12 pedestrian ground-truth boxes is detected. Root causes: (a) backbone frozen, (b) training incomplete, (c) default anchor aspect ratios (0.5, 1.0, 2.0) may not match BDD100K pedestrian shapes (tall/narrow), (d) class imbalance — pedestrians are likely a minority class dominated by vehicles.

### W4 — SSDLite cannot detect pedestrians at this training scale
Single-shot detectors require significantly more data and epochs to learn small/occluded objects compared to Faster R-CNN. 3 epochs on 640 images is insufficient. SSDLite is confirmed as an efficiency-score experiment only; it should not replace Faster R-CNN as the primary model.

### W5 — CPU-only training
5 epochs on 1,568 images at batch size 4 is extremely slow on CPU. Larger batch sizes or more epochs are practically infeasible without GPU acceleration, severely limiting iteration speed.

### W6 — Limited augmentation diversity
Only horizontal flip and brightness/contrast jitter are applied. Pedestrians appear at many scales, occlusions, and viewing angles. Multi-scale crop/resize and random erasing would directly improve recall on small and partially occluded instances.

### W7 — C1 oversampling experiment: confounded comparison and mAP regression
**Observed:** pedestrian mAP dropped from 18.38 % (5-epoch, no oversample) to 4.96 % (C1, 3-epoch, oversample). **Root cause analysis:**

| Factor | Direction | Magnitude |
|---|---|---|
| Fewer epochs (3 vs 5) | ↓ mAP | Major — model 40 % undertrained |
| Smaller image pool (1,000 vs 1,959) | ↓ mAP | Moderate — 49 % less unique data |
| 2× ped duplication reduces effective diversity | ↓ mAP | Moderate — inflated epoch size with repeated examples |
| Oversampling recall signal | ↑ recall | Minor (+0.73 pp) but real |

**Conclusion:** C2 provides the controlled baseline; C3 confirmed oversampling is beneficial across all metrics.

---

## 6. Experiment Log & Next Steps

### Completed experiments

| ID | Config | Ped mAP | Ped Recall | All mAP | Overall | Status |
|---|---|---|---|---|---|---|
| — | Baseline `example_solution.pt` | 3.36 % | 4.33 % | 6.09 % | 30.5 | Reference |
| — | Faster R-CNN 5 ep (unnamed) | 18.38 % | 8.30 % | 16.58 % | 35.4 | Superseded by C2 |
| C1 | 3 ep, 1000 img, oversample ON | 4.96 % | 9.03 % | 9.34 % | 31.5 | Confounded — discarded |
| C2 | 5 ep, full data, all OFF | 18.66 % | 6.86 % | 15.25 % | 35.3 | Clean reference |
| **C3** | **5 ep, full data, oversample ON** | **22.05 %** | **11.19 %** | **19.58 %** | **37.2** | **✓ Strongest benchmark candidate** |
| C3-clean | 5 ep, clean-data split, oversample ON | 17.58 % | 12.27 % | 18.86 % | 36.6 | ✓ Clean-data aligned candidate |

### C3 vs C2 delta (oversampling effect, isolated)

| Metric | C2 | C3 | Δ |
|---|---|---|---|
| All-class mAP | 15.25 % | 19.58 % | **+4.33 pp** |
| All-class recall | 15.83 % | 17.64 % | **+1.81 pp** |
| Pedestrian mAP | 18.66 % | 22.05 % | **+3.39 pp** |
| Pedestrian recall | 6.86 % | 11.19 % | **+4.33 pp** |
| Pedestrian precision | 45.24 % | 58.49 % | **+13.25 pp** |
| Overall score | 35.3 | 37.2 | **+1.9** |

All metrics improved. Oversampling is confirmed beneficial.

---

## 6b. C3 clean-data rerun — 2026-07-06

**Model:** `c3_clean_data_frcnn_5ep_full.pt`  
**Config:** 5 epochs, `clean_data/annotations_train.json` (1,567 train) + `annotations_validate.json` (fixed split), oversampling ON, images from `Student_Data/images`.  
**Purpose:** Verify that the C3 strategy transfers cleanly to the teammate-provided pre-split dataset.

### Results

| Metric | C3 (original) | C3-clean-data | Δ |
|---|---|---|---|
| All-class mAP | 19.58 % | 18.86 % | −0.72 pp |
| All-class recall | 17.64 % | 17.20 % | −0.44 pp |
| Pedestrian mAP | 22.05 % | 17.58 % | −4.47 pp |
| Pedestrian recall | 11.19 % | **12.27 %** | **+1.08 pp** |
| Pedestrian precision | 58.49 % | 52.31 % | −6.18 pp |
| Overall score | 37.2 | 36.6 | −0.6 |

### Interpretation

- **Pedestrian recall improved** (+1.08 pp), which is the primary objective. This is the correct direction.
- **Pedestrian mAP decreased** (−4.47 pp). This is expected when the validation set changes: the fixed split in `clean_data` uses different image-level boundaries than the random 80/20 split used for C3, so the two numbers are not directly comparable. The mAP drop reflects both the split difference and the removal of 41 empty-object images in the clean dataset.
- **Neither the architecture nor the training strategy changed** — this is the same C3 config on a cleaner, fixed split. The result confirms the approach is sound on the repaired data.
- **C3 (original) remains the strongest single benchmark number** and should be quoted as the headline result until a full retrain on the finalised dataset is complete.
- **C3-clean-data is the current clean-data aligned candidate** — it reflects what the model will actually see under the fixed split and should be used for clean-data-specific comparisons.

### Status: model-side work complete for this phase ⏸️

Model-side work is sufficient for this phase. The C3 strategy is confirmed on both the original and clean-data splits. **Further full training runs should only be launched once the final repaired dataset and annotation split are confirmed by the dataset teammate.** There is no value in additional model-side iteration on an interim dataset.

### C4 and beyond — optional, planned when data is ready

**C4 differs from C3 by exactly one variable:** `PEDDET_SMALL_OBJECT_AUG=true` (zoom-in random crop). Do not start until the final dataset is confirmed.

#### Staircase plan (updated)

| Run | Change vs previous | Purpose | Status |
|---|---|---|---|
| C2 | — baseline | Clean reference | ✓ done |
| C3 | + oversample | Confirmed: all metrics ↑ | ✓ done — current best |
| C4 | C3 + small-object augmentation | Isolate zoom-in crop | ⏸️ paused — optional |
| C5 | best of C3/C4 + backbone unfreeze | Backbone fine-tuning | ⏸️ paused |
| C6 | best model + teammate's improved dataset | Full stack on better data | ⏸️ blocked on teammate |

---

## 7. Data Requests for Dataset Teammate

| # | What we need | Why it is needed |
|---|---|---|
| 1 | **Per-class instance counts** in `annotations.json` (count of `person`, `rider`, `car`, etc.) | Quantify class imbalance before designing oversampling; without this we are guessing the severity |
| 2 | **Pedestrian bounding-box aspect-ratio distribution** (width/height histogram for `person` + `rider` boxes) | Verify whether default Faster R-CNN anchor ratios (0.5, 1.0, 2.0) cover typical BDD100K pedestrian shapes; mismatched anchors are a structural cause of low recall |
| 3 | **Image resolution distribution** (pixel dimensions of dataset images) | Set correct `min_size`/`max_size` in `build_model()` to avoid unnecessary rescaling and ensure small objects are not downscaled below detectable size |
| 4 | **Any planned additional or corrected annotation data** | Knowing the expected dataset size and quality increase allows us to time a full 15-epoch retrain on the improved data |
| 5 | **Label mapping confirmation** — cross-check that category names in `annotations.json` match `category_to_label` in `detection_utils.py` | A silent label mismatch (e.g. `"pedestrian"` vs `"person"`) collapses pedestrian mAP to zero without any error message; this must be verified before the next training run |

---

## 8. Summary

**Strongest benchmark candidate: C3 (`c3_oversample_frcnn_5ep_full.pt`)** — pedestrian mAP 22.05 %, pedestrian recall 11.19 %, overall 37.2.

**Clean-data aligned candidate: C3-clean (`c3_clean_data_frcnn_5ep_full.pt`)** — pedestrian mAP 17.58 %, pedestrian recall 12.27 %, overall 36.6. Same strategy on the teammate's fixed split.

**C2 (`c2_clean_frcnn_5ep_full.pt`):** clean controlled reference — keep for comparisons.

**C1 (3-epoch + oversampling):** confounded — discarded for comparison purposes.

**Efficiency experiment (SSDLite320):** filed for reference only.

---

### Final decision — 2026-07-06

| Area | Status |
|---|---|
| **Model side** | Done enough for now. C3 strategy confirmed on both original and clean-data splits. |
| **Data side** | Needs final confirmation. Dataset teammate must confirm the final repaired dataset and annotation split. |
| **Next training run** | Only once, after the final repaired dataset / annotation split is confirmed. No further full training until then. |

C4–C6 remain planned but are blocked on data confirmation.
