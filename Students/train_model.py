"""
Student Training Script: Object Detection Model (PyTorch)
========================================================

A student-friendly baseline for **multi-object, multi-class** detection on a
subset of BDD100K. It fine-tunes a small pre-trained detector (Faster R-CNN with
a MobileNetV3 backbone) so that, for each image, it predicts a variable number
of boxes - each with a class label and a confidence score.

Structure:
  Step 1: Load Student_Data (all objects, all classes)
  Step 2: Split into train / val
  Step 3: Build a detector (transfer learning)
  Step 4: Train
  Step 5: Save in benchmark-compatible format (model.pt)

You can modify:
  - BATCH_SIZE, EPOCHS, LEARNING_RATE (hyperparameters)
  - the model in detection_utils.build_model (backbone, input size, ...)
  - data augmentation, optimiser, LR schedule

The model must follow the detection contract (see README / detection_utils):
  input  : a list of image tensors (3, H, W), float in [0, 1]
  output : a list of dicts {"boxes": [M,4] xyxy, "labels": [M], "scores": [M]}

Output: trained model saved to Students/Models/model.pt
"""

import os
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from detection_utils import build_model, category_to_label, count_params  # noqa: E402

# ============================================================================
# CONFIGURATION  (override any of these via environment variables)
# ============================================================================
RANDOM_SEED = 42
BATCH_SIZE = int(os.environ.get("PEDDET_BATCH", 4))
EPOCHS = int(os.environ.get("PEDDET_EPOCHS", 5))
LEARNING_RATE = float(os.environ.get("PEDDET_LR", 0.005))
MAX_IMAGES = int(os.environ.get("PEDDET_MAX_IMAGES", 0))  # 0 = use all
VALIDATION_SPLIT = 0.2

DATA_DIR = Path(os.environ.get("PEDDET_DATA_DIR", SCRIPT_DIR / "Student_Data"))
OUTPUT_MODEL_PATH = SCRIPT_DIR / "Models"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

print(f"""
{'='*70}
OBJECT DETECTION MODEL TRAINING (PyTorch)
{'='*70}
  PyTorch:       {torch.__version__}
  Device:        {DEVICE}
  Batch size:    {BATCH_SIZE}
  Max epochs:    {EPOCHS}
  Learning rate: {LEARNING_RATE}
""")


# ============================================================================
# STEP 1: DATASET
# ============================================================================
class BDDDetectionDataset(Dataset):
    """Reads Student_Data (images/ + annotations.json) as a detection dataset.

    Each item is (image_tensor, target) where target has every annotated object
    in the image as boxes [M,4] (xyxy, pixel coords) and integer class labels.
    """

    def __init__(self, data_dir: Path, max_images: int = 0):
        self.images_dir = Path(data_dir) / "images"
        with open(Path(data_dir) / "annotations.json") as f:
            entries = json.load(f).get("images", [])

        self.samples = []
        for e in entries:
            boxes, labels = [], []
            for o in e.get("objects", []):
                b = o.get("box2d")
                lbl = category_to_label(o.get("category"))
                if not b or lbl is None:
                    continue
                boxes.append([b["x1"], b["y1"], b["x2"], b["y2"]])
                labels.append(lbl)
            if boxes and (self.images_dir / e["filename"]).exists():
                self.samples.append((e["filename"], boxes, labels))
            if max_images and len(self.samples) >= max_images:
                break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, boxes, labels = self.samples[idx]
        img = cv2.imread(str(self.images_dir / filename))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
        }
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


print("="*70, "\nSTEP 1: LOADING DATA\n", "="*70, sep="")
if not DATA_DIR.exists():
    print(f"[FAIL] Student_Data not found at {DATA_DIR}")
    sys.exit(1)

dataset = BDDDetectionDataset(DATA_DIR, max_images=MAX_IMAGES)
print(f"[OK] {len(dataset)} usable images (with >=1 annotated object)")
if len(dataset) == 0:
    sys.exit(1)


# ============================================================================
# STEP 2: SPLIT
# ============================================================================
print("\n" + "="*70 + "\nSTEP 2: SPLITTING DATA\n" + "="*70)
n_val = max(1, int(len(dataset) * VALIDATION_SPLIT))
n_train = len(dataset) - n_val
train_set, val_set = torch.utils.data.random_split(
    dataset, [n_train, n_val], generator=torch.Generator().manual_seed(RANDOM_SEED)
)
print(f"  Train: {n_train}  |  Val: {n_val}")

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                          collate_fn=collate_fn)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
                        collate_fn=collate_fn)


# ============================================================================
# STEP 3: MODEL
# ============================================================================
print("\n" + "="*70 + "\nSTEP 3: CREATING MODEL\n" + "="*70)
model = build_model(pretrained=True).to(DEVICE)
print(f"  Faster R-CNN (MobileNetV3-Large FPN) - {count_params(model):,} params")


# ============================================================================
# STEP 4: TRAIN
# ============================================================================
print("\n" + "="*70 + "\nSTEP 4: TRAINING\n" + "="*70)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=LEARNING_RATE, momentum=0.9, weight_decay=5e-4)

for epoch in range(EPOCHS):
    model.train()
    running = 0.0
    for i, (images, targets) in enumerate(train_loader):
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running += loss.item()
        if (i + 1) % 20 == 0:
            print(f"  epoch {epoch+1}/{EPOCHS}  batch {i+1}/{len(train_loader)}  "
                  f"loss {running/(i+1):.4f}")
    print(f"[epoch {epoch+1}] mean train loss: {running/max(1,len(train_loader)):.4f}")


# ============================================================================
# STEP 5: SAVE
# ============================================================================
print("\n" + "="*70 + "\nSTEP 5: SAVING MODEL\n" + "="*70)
OUTPUT_MODEL_PATH.mkdir(parents=True, exist_ok=True)
model_file = OUTPUT_MODEL_PATH / "model.pt"
model.eval()
torch.save(model.cpu(), model_file)
print(f"[OK] Saved {model_file} ({model_file.stat().st_size/1024/1024:.1f} MB)")

print(f"""
{'='*70}
TRAINING COMPLETE
{'='*70}
Next step - check your model with the self-check benchmark:
     streamlit run Students/testbenchmark/benchmark_app.py

Tips for improvement:
  - Train longer (increase EPOCHS) and/or unfreeze the backbone
  - Add data augmentation in the dataset
  - Try a different backbone / input size in detection_utils.build_model
{'='*70}
""")
