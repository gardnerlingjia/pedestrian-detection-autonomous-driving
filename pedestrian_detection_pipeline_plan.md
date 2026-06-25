# Pedestrian Detection Pipeline Plan

This document defines a practical pipeline for a pedestrian detection project, starting from dataset ingestion and analysis, moving through stratified splitting, preprocessing, augmentation, training, evaluation, and deployment-oriented inference. It also includes a custom evaluation strategy and a tracking approach using MLflow and DVC for reproducibility and iterative fine-tuning.[cite:253][cite:267][cite:269]

## Pipeline flow diagram

```text
Raw Images + Labels
        |
        v
Dataset Ingestion
        |
        v
Dataset Analysis
        |
        v
Split Strategy Design
        |
        v
Stratified Train / Val / Test Split
        |
        +--------------------------+
        |                          |
        v                          v
 Training Split              Val/Test Splits
        |                          |
        v                          v
Deterministic Preprocessing  Deterministic Preprocessing
        |                          |
        v                          v
Data Augmentation            Validation / Test Evaluation
(occlusion, scaling,
 corruption, flips, etc.)
        |
        v
Model Training
        |
        v
Validation + Error Analysis
        |
        v
Model Selection
        |
        v
Export + Inference Wrapper
        |
        v
Image / Video Inference
        |
        v
Monitoring, New Data Ingestion, Retraining Loop
```

The order above places dataset analysis before splitting so the split can preserve important properties such as pedestrian scale, scene difficulty, source, and occlusion level.[cite:253] This reduces leakage risk and makes validation/test performance more representative of deployment behavior.[cite:253][cite:255]

## Goals and smaller tasks

## 1. Dataset ingestion

Goal: turn raw images and annotations into a validated dataset object that the rest of the pipeline can trust.[cite:253]
When: Once per new raw dataset or new data batch.
Why: You only need to ingest again when data changes

Smaller tasks:
- Load image paths and labels from the raw dataset directory.
- Validate annotation format, missing labels, invalid coordinates, empty files, and duplicate samples.
- Build metadata for each image, such as image size, number of pedestrians, average box size, source camera, and quality flags.
- Save a dataset manifest so later stages work from a consistent view of the data.[cite:253][cite:269]

Metadata helps you do dataset analysis and stratified splitting more intelligently. For example, if one camera produces mostly night images, you can avoid putting all of them into only one split. If some images contain many small pedestrians, you can make sure those hard cases are represented in both training and validation.

Simple example
For one image, the metadata might look like:

```json
{
  "image_path": "data/raw/img_00123.jpg",
  "width": 1920,
  "height": 1080,
  "num_pedestrians": 4,
  "avg_box_area": 1250.5,
  "source_camera": "cam_03",
  "quality_flags": ["occluded", "crowded"]
}
```

## 2. Dataset analysis

Goal: understand the structure of the dataset before deciding how to split, augment, or fine-tune the detector.[cite:255]
When: Once per new dataset version, or when new data arrives.
Why: Analysis is for understanding the dataset, not for every training run

Smaller tasks:
- Compute pedestrian count distribution per image.
- Measure box size distribution and group pedestrians into small, medium, and large buckets.
- Flag difficult cases such as occlusion, blur, truncation, low light, and crowding.
- Identify data imbalance by source, environment, or scene type.
- Produce a short analysis report that will guide split strategy and augmentation design.[cite:255][cite:252]

## 3. Split strategy design

Goal: define a split policy that keeps train, validation, and test distributions comparable.[cite:253]
When: Once per dataset version, or whenever the dataset composition changes.
Why: Splits should stay frozen during normal training runs

Smaller tasks:
- Choose stratification keys, for example pedestrian count, scale bucket, camera source, lighting condition, or difficulty score.
- Decide split ratios, such as 70/20/10 or 80/10/10, depending on dataset size and testing needs.[cite:253]
- Check for near-duplicate leakage across splits.
- Save split manifests as versioned files for reproducibility.[cite:269]

## 4. Stratified train/val/test split

Goal: create stable train, validation, and test subsets from the raw analyzed dataset.[cite:253]

Smaller tasks:
- Generate split files from the selected strategy.
- Freeze validation and test so they remain untouched by augmentation.
- Store split statistics to verify that each subset keeps the intended distribution.[cite:253]

## 5. Deterministic preprocessing

Goal: define input preparation that is identical between validation and inference, and compatible with training.[cite:267]

Smaller tasks:
- Convert images to RGB.
- Resize or letterbox to the training input size.
- Normalize images to the expected range.
- Convert labels into the detector-specific format.
- Reuse the same deterministic preprocessing in validation and inference to avoid training-serving skew.[cite:267]

## 6. Data augmentation

Goal: expand robustness of the training data without corrupting label correctness.[cite:71][cite:251]

Smaller tasks:
- Add safe geometric augmentation such as flips, scale jitter, crop, and translation.
- Add occlusion-focused transforms such as cutout, erase, or copy-paste for partially visible pedestrians.[cite:71][cite:247]
- Add corruption transforms such as blur, sensor noise, JPEG artifacts, brightness shifts, and weather-like effects.[cite:71][cite:251]
- Keep augmentation restricted to the training split only.[cite:253]
- Visualize augmented samples with bounding boxes and reject transforms that break annotation quality.[cite:71]

## 7. Model training

Goal: train a lightweight pedestrian detector with reproducible settings and checkpointing.[cite:243][cite:267]

Smaller tasks:
- Choose the detector baseline, such as YOLOv8n or YOLOv8s.
- Define configuration for image size, batch size, epochs, optimizer, scheduler, and augmentation profile.
- Train with checkpoint saving, resume support, and deterministic seeding.
- Log all hyperparameters and metrics during training.[cite:267]

## 8. Validation and error analysis

Goal: use validation not only for model selection but also for understanding failure modes.[cite:255][cite:268]

Smaller tasks:
- Evaluate validation mAP, precision, recall, and F1.
- Slice validation results by small pedestrians, occluded pedestrians, crowded scenes, and corrupted images.[cite:255][cite:252]
- Save representative false positives and false negatives.
- Compare current run against previous best model.
- Adjust augmentation, thresholds, or training settings based on failure patterns.[cite:71][cite:266]

## 9. Final test bench

Goal: keep a final benchmark that is untouched during development and only used for the last unbiased check.[cite:253]

Smaller tasks:
- Run the final selected model on the frozen test split.
- Report final metrics separately from validation metrics.
- Save the final test report as a versioned artifact.[cite:269]

## 10. Export and inference wrapper

Goal: make the trained detector easy to deploy on images and video streams.[cite:222]

Smaller tasks:
- Export the model to the required format if needed, such as ONNX or TensorRT-compatible form.
- Wrap postprocessing so output is stable for downstream systems, for example fixed `(N, max_detections, 6)` after thresholding and NMS.
- Reuse deterministic preprocessing from validation/inference.
- Save inference configuration with the model artifact.[cite:222][cite:267]

## 11. Video inference and monitoring

Goal: verify that the model works in stream-based conditions and measure operational behavior.[cite:172][cite:248]

Smaller tasks:
- Run frame-by-frame inference on video, webcam, or RTSP.
- Measure FPS, latency, dropped frames, and confidence stability.
- Optionally attach a tracker if the application needs temporal consistency.[cite:172]
- Save hard examples from deployment for future retraining.[cite:266]

## 12. New-data retraining loop

Goal: integrate new collected samples into the project without breaking performance on older data.[cite:266][cite:269]

Smaller tasks:
- Ingest and analyze new data separately first.
- Compare new data distribution with the existing dataset.
- Merge old and new data into a new dataset version.
- Rebuild splits or define a new dataset snapshot.
- Retrain or fine-tune using old and new data together unless a continual-learning setup is explicitly implemented.[cite:269]

## Evaluation strategy

A useful evaluation setup for pedestrian detection should go beyond a single mAP number because real deployment quality is strongly affected by scale, occlusion, scene complexity, and model confidence behavior.[cite:255][cite:268]

### 1. Core metrics

These metrics should be tracked for every run:
- mAP50
- mAP50-95
- Precision
- Recall
- F1 score at the deployment confidence threshold.[cite:255]

### 2. Slice-based metrics

Validation and test should also be sliced into operationally meaningful subsets:[cite:255][cite:252]
- Small, medium, and large pedestrians.
- Occluded vs non-occluded pedestrians.
- Sparse vs crowded scenes.
- Day vs night, or clean vs corrupted conditions when those labels are available.
- Old-data vs new-data slices after dataset updates.[cite:252]

### 3. Operational metrics

These metrics help bridge the gap between benchmark quality and system behavior:[cite:248][cite:268]
- False positives per image.
- Miss rate on hard cases.
- Confidence calibration quality, such as detector calibration error.[cite:268]
- FPS and latency on target hardware.[cite:248]

### 4. Error analysis outputs

Every important run should produce artifacts for inspection:[cite:267]
- Top false positives.
- Top missed pedestrians.
- Localization failures on partially visible pedestrians.
- Confidence-vs-correctness plots or calibration summaries.[cite:268]

### 5. Model selection score

Instead of choosing models only by mAP, a weighted score should reflect the actual deployment goal. One example is:

- 35 percent mAP50
- 25 percent recall on small pedestrians
- 20 percent recall on occluded pedestrians
- 10 percent calibration quality
- 10 percent FPS or latency score.[cite:255][cite:268]

This kind of weighted decision rule makes fine-tuning more aligned with deployment needs than using a single benchmark value.[cite:255][cite:268]

## How MLflow fits

MLflow should be used as the experiment tracking and model-comparison layer.[cite:267][cite:279][cite:257]

Recommended MLflow logging:
- Params: model name, image size, batch size, epochs, learning rate, optimizer, augmentation profile, thresholds.[cite:267]
- Metrics: `val/map50`, `val/map50_95`, `val/precision`, `val/recall`, `val/f1`, `val/recall_small`, `val/recall_occluded`, `val/fp_per_image`, `val/ece`, `infer/fps`, `infer/latency_ms`.[cite:267][cite:279]
- Artifacts: failure-case images, PR curves, calibration plots, evaluation reports, exported model, inference config.[cite:267]
- Tags: Git commit, dataset version, split version, hardware, and run purpose.[cite:267][cite:262]

A strong structure is to use one parent run for an experiment campaign and child runs for augmentation variants, hyperparameter sweeps, or model variants.[cite:264][cite:267]

## How DVC fits

DVC should be used as the dataset, pipeline, and artifact lineage layer.[cite:263][cite:262][cite:269]

Recommended DVC tracking:
- Raw dataset version.
- Processed dataset version.
- Split manifests.
- Evaluation reports.
- Exported model artifacts if the project wants full lineage from data to deployable output.[cite:269][cite:271]

A clean DVC structure can include:
- `data/raw/`
- `data/processed/`
- `splits/`
- `reports/eval/`
- `artifacts/model/`.[cite:269]

The practical division of responsibility is:
- DVC answers: which exact data, split, and artifact versions were used.[cite:262][cite:263]
- MLflow answers: what settings were used, how the run performed, and which model is best.[cite:267][cite:279]

## Recommended implementation order

A sensible build order for the repository is:[cite:250][cite:253]
1. Dataset ingestion.
2. Dataset analysis.
3. Split strategy and stratified splitting.
4. Deterministic preprocessing.
5. Data augmentation.
6. Training pipeline.
7. Validation and error analysis.
8. Test bench evaluation.
9. Export and inference wrapper.
10. Video inference.
11. New-data retraining loop.
12. MLflow and DVC integration hardening.[cite:250][cite:269]

This order keeps the foundation stable first, then adds model-development capability, then deployment support, and finally lifecycle management.[cite:250][cite:267]
