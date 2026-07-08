Pedestrian / Object Detection — Autonomous Driving ML Engineering Project

This project demonstrates a PyTorch object-detection workflow for street-scene perception:
- Faster R-CNN MobileNetV3 training pipeline
- benchmark-compatible model saving
- pedestrian/rider oversampling strategy
- clean-data train/validation split support
- local Streamlit benchmark app
- experiment comparison across baseline, C2, C3, and clean-data C3

Note:
Dataset and model binaries are not included due to size/licensing constraints.

Everything you need to train and test an object-detection model on a subset of
the BDD100K driving dataset. **You do not need the Moderator folder.**

```
Students/
├── Student_Data/              the data: images/ + annotations.json
├── train_model.py            a baseline training script to start from
├── detection_utils.py        shared model + metrics (imported by the scripts)
├── testbenchmark/
│   └── benchmark_app.py      self-check benchmark (Streamlit)
├── Models/                   your trained models are saved here (model.pt)
└── requirements.txt
```

## 1. Set up the environment

Python **3.11, 3.12, or 3.13**.

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Student data (already extracted for you)

The dataset is already prepared and bundled as `Student_Data/`
(`images/` + `annotations.json`) — a 2000-image subset of BDD100K with all
object classes. The moderator generated it from the full BDD100K dataset with
`dataextraction.py`, so **you don't need to extract anything**.

If the folder is missing, download `Student_Data` from the link your moderator
provided and place it here as `Students/Student_Data/`.

## 3. Train a model

```bash
python train_model.py
```

`train_model.py` is a baseline you can edit:
- adjust `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE` at the top
  (or via the `PEDDET_*` environment variables),
- change the detector in `detection_utils.build_model` (backbone, input size),
- add data augmentation, unfreeze the backbone, etc.

It fine-tunes a small pre-trained detector (Faster R-CNN / MobileNetV3) into a
**multi-object, multi-class** detector: for each image it predicts a variable
number of boxes, each with a class label and a confidence score.

Your model is saved to `Models/model.pt`. It must follow the detection contract
to work with the benchmark (see requirements below).

## 4. Check your model

```bash
streamlit run testbenchmark/benchmark_app.py
```

This opens a browser page. Pick your model in the sidebar and click
**Run benchmark**. It confirms your model loads, runs, and produces compatible
output, and shows indicative scores. (The moderator runs the *official*
benchmark on held-out data, so treat the numbers here as a sanity check.)

## Model requirements

Your model is a detector following the standard torchvision contract:
- **Input:** a list of image tensors `(3, H, W)`, RGB, float in `[0, 1]`
- **Output:** a list (one entry per image) of dicts
  `{"boxes": [M, 4] xyxy pixels, "labels": [M], "scores": [M]}`
- **Saved as:** `Models/model.pt` (the training script saves the whole model)

**Classes (BDD100K):** car, traffic sign, traffic light, person, truck, bus,
bike, motor, rider, train. (Label 0 is the background class.)

## How you are scored

Real detection metrics (IoU 0.5) underlie three scores on a 0-100 scale:
- **Accuracy** - mAP@0.5 (localisation + classification quality)
- **Robustness** - recall and consistency across classes
- **Efficiency** - smaller models score higher

## Tips

- Start simple, get the full pipeline working, then improve.
- Train longer (`PEDDET_EPOCHS`) and unfreeze more of the backbone.
- Add data augmentation to fight overfitting.
- Try a different backbone or input size in `detection_utils.build_model`.
- Use the "pedestrians only" toggle in the benchmark for focused evaluation.

---

## Training — experiments & current best model

### Current best: C3 (`Models/c3_oversample_frcnn_5ep_full.pt`)

Faster R-CNN (MobileNetV3-Large FPN, 18.98 M params), 5 epochs, full dataset,
pedestrian oversampling ON.  Pedestrian mAP **22.05 %** | overall **37.2**.

The clean reference baseline is `Models/c2_clean_frcnn_5ep_full.pt` (same
config, oversampling OFF — pedestrian mAP 18.66 %, overall 35.3).

### Reproducing C3

```powershell
$env:PEDDET_EPOCHS          = "5"
$env:PEDDET_OVERSAMPLE_PEDS = "true"
$env:PEDDET_RUN_NAME        = "c3_oversample_frcnn_5ep_full"
python train_model.py
```

Or use `start_training.ps1` / `run_training.bat` as a launch template.

### Environment variables

The new experiment controls are opt-in. When unset, they preserve the baseline
training path as much as possible.

| Variable | Default | Effect |
|---|---|---|
| `PEDDET_EPOCHS` | `15` | Number of training epochs |
| `PEDDET_BATCH` | `4` | Batch size |
| `PEDDET_LR` | `0.005` | Initial learning rate (cosine decay → 1e-5) |
| `PEDDET_MAX_IMAGES` | `0` (all) | Cap dataset size (useful for quick smoke tests) |
| `PEDDET_MODEL` | `frcnn_mobilenet` | `frcnn_mobilenet` or `ssdlite320` |
| `PEDDET_RUN_NAME` | `""` | Output file prefix — prevents overwriting previous runs |
| `PEDDET_OVERSAMPLE_PEDS` | `false` | Duplicate `person`/`rider` images to balance classes |
| `PEDDET_SMALL_OBJECT_AUG` | `false` | Add random zoom-in crop augmentation |
| `PEDDET_UNFREEZE_BACKBONE` | `false` | Unfreeze MobileNetV3 backbone at `PEDDET_UNFREEZE_EPOCH` |
| `PEDDET_UNFREEZE_EPOCH` | `3` | Epoch (1-based) at which backbone is unfrozen |

### Experiment log (summary)

| ID | Key change vs previous | Ped mAP | Overall | Status |
|---|---|---|---|---|
| C2 | Clean baseline (5 ep, full data) | 18.66 % | 35.3 | Reference — keep |
| **C3** | **+ oversampling** | **22.05 %** | **37.2** | **Current best** |
| C4 | C3 + small-object augmentation | — | — | ⏸️ paused |
| C5 | best of C3/C4 + backbone unfreeze | — | — | ⏸️ paused |
| C6 | best model + teammate's improved dataset | — | — | ⏸️ blocked on teammate |

Full loss curves, findings, and next-step rationale:
`experiment_summary_2026-07-03.md`

> **Model files and Git LFS:** `.pt` files are typically 70–90 MB each.
> They should be committed only if Git LFS is enabled for this repository
> (`git lfs track "*.pt"`). Otherwise share them as external artifacts
> (e.g. a shared drive or release attachment) and reference the download
> location here.
