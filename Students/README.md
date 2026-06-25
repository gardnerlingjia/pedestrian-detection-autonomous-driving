# Student Materials - Object Detection Project

Everything you need to train and test an object-detection model on a subset of
the BDD100K driving dataset. **You do not need the Moderator folder.**

```
Students/
├── Student_Data/              the data: images/ + annotations.json
├── train_model.py            a baseline training script to start from
├── testbenchmark/
│   └── benchmark_app.py      self-check benchmark (Streamlit)
├── Models/                   your trained models are saved here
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

If you don't already have the data, download `Student_Data` from the link your
moderator provided and place it in this folder as `Students/Student_Data/`.

## 2. Train a model

```bash
python train_model.py
```

`train_model.py` is a baseline you can edit:
- adjust `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE` at the top,
- change the model architecture or loss,
- add data augmentation, transfer learning, etc.

Your model is saved to `Models/`. It **must** output `(N, 4)` normalised
bounding boxes to work with the benchmark (see requirements below).

## 3. Check your model

```bash
streamlit run testbenchmark/benchmark_app.py
```

This opens a browser page. Pick your model in the sidebar and click
**Run benchmark**. It confirms your model loads, runs, and produces compatible
output, and shows indicative scores. (The moderator runs the *official*
benchmark on held-out data, so treat the numbers here as a sanity check.)

## Model requirements

Your model **must**:
- **Input:** `(N, 416, 416, 3)` - RGB images normalised to `[0, 1]`
- **Output:** `(N, 4)` - normalised box `[x_center, y_center, width, height]`, all in `[0, 1]`
- **Saved as:** `.keras` (recommended), `.h5`, SavedModel, or `model_config.json` + `model.weights.h5`

## How you are scored

Three scores on a 0-100 scale:
- **Accuracy** - prediction precision and confidence
- **Robustness** - high-confidence detection rate and consistency across classes
- **Efficiency** - smaller models score higher

## Tips

- Start simple, get the full pipeline working, then improve.
- Try transfer learning (MobileNetV2, ResNet, EfficientNet) - it helps a lot with limited data.
- Add data augmentation to fight overfitting.
- Watch training vs. validation loss to spot overfitting.
- Use the "pedestrians only" toggle in the benchmark for focused evaluation.
