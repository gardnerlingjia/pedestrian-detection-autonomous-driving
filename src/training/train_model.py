"""
Student Training Script: Object Detection Model (PyTorch)
========================================================

A student-friendly baseline for **multi-object, multi-class** detection on a
subset of BDD100K. It fine-tunes a small pre-trained detector (Faster R-CNN with
a MobileNetV3 backbone) so that, for each image, it predicts a variable number
of boxes - each with a class label and a confidence score.

Structure:
  Step 1: Load Student_Data (all objects, all classes)
  Step 2: Split into train / val  (augmentation applied to train split only)
  Step 3: Build a detector (transfer learning)
  Step 4: Train  (cosine LR decay)
  Step 5: Save in benchmark-compatible format (model.pt)

You can modify:
  - BATCH_SIZE, EPOCHS, LEARNING_RATE (hyperparameters)
  - the model in detection_utils.build_model (backbone, input size, ...)
  - data augmentation in BDDDetectionDataset.__getitem__
  - optimiser, LR schedule

The model must follow the detection contract (see README / detection_utils):
  input  : a list of image tensors (3, H, W), float in [0, 1]
  output : a list of dicts {"boxes": [M,4] xyxy, "labels": [M], "scores": [M]}

Output: trained model saved to Students/Models/model.pt
"""

import os
import json
import sys
from pathlib import Path

import random

import numpy as np
import cv2
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader

import argparse

import shared.detection_utils
from shared.detection_utils import plot_and_log_loss_curve

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from shared.detection_utils import build_model, build_ssdlite_model, category_to_label, count_params, PEDESTRIAN_LABELS, \
    evaluate_detections, calculate_scores  # noqa: E402

# ============================================================================
# CONFIGURATION  (override any of these via environment variables)
# ============================================================================
RANDOM_SEED = 42
BATCH_SIZE = int(os.environ.get("PEDDET_BATCH", 4))
EPOCHS = int(os.environ.get("PEDDET_EPOCHS", 15))
LEARNING_RATE = float(os.environ.get("PEDDET_LR", 0.005))
MAX_IMAGES = int(os.environ.get("PEDDET_MAX_IMAGES", 0))  # 0 = use all
MODEL_NAME = os.environ.get("PEDDET_MODEL", "frcnn_mobilenet")  # frcnn_mobilenet | ssdlite320
RUN_NAME           = os.environ.get("PEDDET_RUN_NAME",          "")     # optional custom output prefix
OVERSAMPLE_PEDS    = os.environ.get("PEDDET_OVERSAMPLE_PEDS",    "false").lower() == "true"
SMALL_OBJECT_AUG   = os.environ.get("PEDDET_SMALL_OBJECT_AUG",  "false").lower() == "true"
UNFREEZE_BACKBONE  = os.environ.get("PEDDET_UNFREEZE_BACKBONE",  "false").lower() == "true"
UNFREEZE_EPOCH     = int(os.environ.get("PEDDET_UNFREEZE_EPOCH",  3))   # 1-based epoch to unfreeze
VALIDATION_SPLIT   = 0.2

DATA_DIR          = Path(os.environ.get("PEDDET_DATA_DIR", SCRIPT_DIR / "Student_Data"))
TRAIN_ANNOTATIONS = os.environ.get("PEDDET_TRAIN_ANNOTATIONS", "")  # filename inside DATA_DIR
VAL_ANNOTATIONS   = os.environ.get("PEDDET_VAL_ANNOTATIONS",   "")  # filename inside DATA_DIR
# When both are set the script uses a pre-split dataset (mode B).
# When either is unset the script falls back to a single annotations.json
# and creates its own 80/20 random split (mode A — default).
_images_dir_env   = os.environ.get("PEDDET_IMAGES_DIR", "")  # override images subfolder
IMAGES_DIR        = Path(_images_dir_env) if _images_dir_env else DATA_DIR / "images"
# When unset, IMAGES_DIR defaults to DATA_DIR/images (existing behaviour).
# Set PEDDET_IMAGES_DIR when annotation files and images live in different folders
# (e.g. PEDDET_DATA_DIR=clean_data  PEDDET_IMAGES_DIR=Student_Data/images).
OUTPUT_MODEL_PATH = SCRIPT_DIR / "Models"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ============================================================================
# STEP 1: DATASET
# ============================================================================
class BDDDetectionDataset(Dataset):
    """Reads Student_Data (images/ + annotations.json) as a detection dataset.

    Each item is (image_tensor, target) where target has every annotated object
    in the image as boxes [M,4] (xyxy, pixel coords) and integer class labels.

    Parameters
    ----------
    augment : bool
        When True, applies random horizontal flip and light colour jitter at
        load time.  Set to True for the training split, False for validation.
    annotations_file : str
        Filename of the annotations JSON inside data_dir.  Defaults to
        ``annotations.json`` (the Student_Data layout).  Override to use a
        pre-split file such as ``annotations_train.json``.
    images_dir : Path | None
        Explicit path to the images folder.  When ``None`` (default) the
        loader uses ``data_dir / "images"`` — the original behaviour.
        Pass ``IMAGES_DIR`` to decouple annotation files from image storage.
    _samples : list | None
        Internal: pass a pre-built sample list to avoid re-parsing the JSON
        (used when constructing separate train / val dataset instances).
    """

    def __init__(self, data_dir: Path, max_images: int = 0,
                 augment: bool = False, small_obj_aug: bool = False,
                 annotations_file: str = "annotations.json",
                 images_dir: Path = None,
                 _samples=None):
        self.images_dir = Path(images_dir) if images_dir is not None else Path(data_dir) / "images"
        self.augment = augment
        self.small_obj_aug = small_obj_aug

        if _samples is not None:
            # Sample list supplied externally - skip JSON parsing.
            self.samples = _samples
            return

        with open(Path(data_dir) / annotations_file) as f:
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
        _img_path = self.images_dir / filename
        img = cv2.imread(str(_img_path))
        if img is None:
            raise FileNotFoundError(
                f"[FAIL] cv2.imread returned None for: {_img_path}\n"
                f"       Check PEDDET_IMAGES_DIR (currently: {self.images_dir})"
            )
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # (3, H, W)
        boxes  = torch.as_tensor(boxes,  dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if self.augment:
            # --- Random horizontal flip (mirrors boxes too) ---
            if random.random() > 0.5:
                img_w = img.shape[2]
                img = TF.hflip(img)
                flipped = boxes.clone()
                flipped[:, 0] = img_w - boxes[:, 2]
                flipped[:, 2] = img_w - boxes[:, 0]
                boxes = flipped

            # --- Light colour jitter (image only) ---
            img = TF.adjust_brightness(img, 1.0 + random.uniform(-0.3, 0.3))
            img = TF.adjust_contrast(img,   1.0 + random.uniform(-0.2, 0.2))
            img = torch.clamp(img, 0.0, 1.0)

            # --- Small-object zoom-in crop ---
            # Randomly crops a sub-region (50-100 % of each side) and resizes
            # back to the original resolution, making objects appear at varied
            # effective scales.  Guarantees at least one box survives.
            if self.small_obj_aug and random.random() > 0.5:
                _, orig_h, orig_w = img.shape
                for _attempt in range(10):
                    scale = random.uniform(0.5, 1.0)
                    crop_h = int(orig_h * scale)
                    crop_w = int(orig_w * scale)
                    top  = random.randint(0, orig_h - crop_h)
                    left = random.randint(0, orig_w - crop_w)
                    # Clip boxes to crop region
                    cb = boxes.clone()
                    cb[:, 0] = (boxes[:, 0] - left).clamp(min=0)
                    cb[:, 1] = (boxes[:, 1] - top ).clamp(min=0)
                    cb[:, 2] = (boxes[:, 2] - left).clamp(max=crop_w)
                    cb[:, 3] = (boxes[:, 3] - top ).clamp(max=crop_h)
                    valid = (cb[:, 2] - cb[:, 0] > 1) & (cb[:, 3] - cb[:, 1] > 1)
                    if valid.any():
                        img    = TF.resized_crop(img, top, left, crop_h, crop_w,
                                                 [orig_h, orig_w])
                        sx = orig_w / crop_w
                        sy = orig_h / crop_h
                        cb[:, 0] *= sx;  cb[:, 2] *= sx
                        cb[:, 1] *= sy;  cb[:, 3] *= sy
                        boxes  = cb[valid]
                        labels = labels[valid]
                        break

        target = {"boxes": boxes, "labels": labels}
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def compute_validation_loss(model, val_loader, device) -> float:
    """Compute average validation loss for torchvision detection models."""
    was_training = model.training
    model.train()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in target.items()} for target in targets]
            loss_dict = model(images, targets)
            total_loss += float(sum(loss_dict.values()).item())
            num_batches += 1

    if was_training:
        model.train()
    else:
        model.eval()

    return total_loss / max(1, num_batches)


def evaluate_model_on_loader(model, val_loader, device) -> tuple[dict, dict, dict]:
    """Run validation inference and compute detection metrics/scores."""
    model.eval()
    predictions = []
    targets_for_eval = []

    with torch.inference_mode():
        for images, targets in val_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                predictions.append({
                    "boxes": output["boxes"].detach().cpu().numpy(),
                    "scores": output["scores"].detach().cpu().numpy(),
                    "labels": output["labels"].detach().cpu().numpy(),
                })
                targets_for_eval.append({
                    "boxes": target["boxes"].detach().cpu().numpy(),
                    "labels": target["labels"].detach().cpu().numpy(),
                })

    eval_results = evaluate_detections(predictions, targets_for_eval)
    ped_results = evaluate_detections(predictions, targets_for_eval, shared.detection_utils.PEDESTRIAN_LABELS)
    score_results = calculate_scores(eval_results, model)
    return eval_results, score_results, ped_results

from pathlib import Path
import torch


def evaluate_model_checkpoint_on_loader(
    model,
    val_loader,
    device,
    checkpoint_path=None,
    state_dict_key="model_state_dict",
):
    """
    Optionally load model weights from a checkpoint, run validation inference,
    and compute detection metrics/scores.

    Returns:
        eval_results: dict
        score_results: dict
        checkpoint_info: dict
    """
    checkpoint_info = {
        "checkpoint_path": None,
        "loaded": False,
        "epoch": None,
    }

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)

        if isinstance(checkpoint, dict) and state_dict_key in checkpoint:
            model.load_state_dict(checkpoint[state_dict_key])
            checkpoint_info["epoch"] = checkpoint.get("epoch")
        else:
            model.load_state_dict(checkpoint)

        checkpoint_info["checkpoint_path"] = str(checkpoint_path)
        checkpoint_info["loaded"] = True

    eval_results, score_results, ped_results = evaluate_model_on_loader(model, val_loader, device)

    return eval_results, score_results, ped_results, checkpoint_info


def save_model_checkpoint(model, path: Path, device) -> None:
    """Save model on CPU, then move it back to the training device."""
    was_training = model.training
    model.eval()
    torch.save(model.cpu(), path)
    model.to(device)
    if was_training:
        model.train()
    else:
        model.eval()

def go(args):

    RANDOM_SEED = args.random_seed
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LEARNING_RATE = args.learning_rate
    MAX_IMAGES = args.max_images
    MODEL_NAME = args.model_name
    RUN_NAME = args.run_name
    OVERSAMPLE_PEDS = args.oversample_peds
    SMALL_OBJECT_AUG = args.small_object_aug
    UNFREEZE_BACKBONE = args.unfreeze_backbone
    UNFREEZE_EPOCH = args.unfreeze_epoch
    VALIDATION_SPLIT = args.validation_split

    DATA_DIR = Path(args.data_dir).resolve()
    TRAIN_ANNOTATIONS = args.train_annotations   # must stay a plain filename, not an abs path
    VAL_ANNOTATIONS = args.val_annotations         # must stay a plain filename, not an abs path
    IMAGES_DIR = Path(args.images_dir).resolve()
    OUTPUT_MODEL_PATH = Path(args.output_model_path).resolve()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"""
    {'=' * 70}
    OBJECT DETECTION MODEL TRAINING (PyTorch)
    {'=' * 70}
      PyTorch:       {torch.__version__}
      Device:        {DEVICE}
      Batch size:    {BATCH_SIZE}
      Max epochs:    {EPOCHS}
      Learning rate: {LEARNING_RATE}  (cosine decay -> 1e-5)
      Model:           {MODEL_NAME}
      Oversample peds: {OVERSAMPLE_PEDS}
      Small-obj aug:   {SMALL_OBJECT_AUG}
      Unfreeze backbone: {UNFREEZE_BACKBONE}  (at epoch {UNFREEZE_EPOCH})
      Augmentation:    random H-flip + colour jitter (+ zoom-in crop if small-obj aug)
      Data mode:       {'B — pre-split files' if (TRAIN_ANNOTATIONS and VAL_ANNOTATIONS) else 'A — combined annotations.json + internal 80/20 split'}
      Images dir:      {IMAGES_DIR}
    """)

    print("="*70, "\nSTEP 1: LOADING DATA\n", "="*70, sep="")
    if not DATA_DIR.exists():
        print(f"[FAIL] Data directory not found at {DATA_DIR}")
        sys.exit(1)
    if not IMAGES_DIR.exists():
        print(f"[FAIL] Images directory not found at {IMAGES_DIR}")
        sys.exit(1)

    _use_presplit = bool(TRAIN_ANNOTATIONS and VAL_ANNOTATIONS)

    if _use_presplit:
        # --- Mode B: caller supplies separate train / val annotation files ---
        print(f"  Mode B — pre-split annotation files")
        print(f"  Train annotations : {DATA_DIR / TRAIN_ANNOTATIONS}")
        print(f"  Val   annotations : {DATA_DIR / VAL_ANNOTATIONS}")
        for _af in (TRAIN_ANNOTATIONS, VAL_ANNOTATIONS):
            if not (DATA_DIR / _af).exists():
                print(f"[FAIL] Annotation file not found: {DATA_DIR / _af}")
                sys.exit(1)
        dataset = None  # not used in mode B
    else:
        # --- Mode A: single annotations.json + internal 80/20 random split ---
        print(f"  Mode A — combined annotations.json + internal 80/20 split")
        print(f"  Annotations       : {DATA_DIR / 'annotations.json'}")
        dataset = BDDDetectionDataset(DATA_DIR, max_images=MAX_IMAGES,
                                      images_dir=IMAGES_DIR)
        print(f"[OK] {len(dataset)} usable images (with >=1 annotated object)")
        if len(dataset) == 0:
            print("[FAIL] No samples loaded. Check whether annotation filenames match PEDDET_IMAGES_DIR.")
            sys.exit(1)


    # ============================================================================
    # STEP 2: SPLIT
    # ============================================================================
    print("\n" + "="*70 + "\nSTEP 2: SPLITTING DATA\n" + "="*70)

    if _use_presplit:
        # --- Mode B: load train and val from their own annotation files ---
        _train_raw = BDDDetectionDataset(DATA_DIR, max_images=MAX_IMAGES,
                                         annotations_file=TRAIN_ANNOTATIONS,
                                         images_dir=IMAGES_DIR)
        _val_raw   = BDDDetectionDataset(DATA_DIR,
                                         annotations_file=VAL_ANNOTATIONS,
                                         images_dir=IMAGES_DIR)
        _base_train  = _train_raw.samples[:]
        _val_samples = _val_raw.samples[:]
        print(f"  Loaded train samples : {len(_base_train)}")
        print(f"  Loaded val   samples : {len(_val_samples)}")
        if len(_base_train) == 0 or len(_val_samples) == 0:
            print("[FAIL] No samples loaded. Check whether annotation filenames match PEDDET_IMAGES_DIR.")
            sys.exit(1)
    else:
        # --- Mode A: shuffle all samples and slice off the val portion ---
        # Shuffle once, then build two separate Dataset instances so the training
        # split gets augmentation and the validation split stays clean.
        all_samples = dataset.samples[:]
        rng = np.random.default_rng(RANDOM_SEED)
        rng.shuffle(all_samples)
        n_val        = max(1, int(len(all_samples) * VALIDATION_SPLIT))
        _base_train  = all_samples[: len(all_samples) - n_val]
        _val_samples = all_samples[len(all_samples) - n_val :]
        print(f"  Loaded train samples : {len(_base_train)}")
        print(f"  Loaded val   samples : {len(_val_samples)}")

    n_train = len(_base_train)

    if OVERSAMPLE_PEDS:
        # Identify which training samples contain at least one pedestrian/rider.
        # Labels are stored as plain Python ints in the samples list: (filename, boxes, labels).
        _ped_samples = [s for s in _base_train if any(lbl in PEDESTRIAN_LABELS for lbl in s[2])]
        _n_ped = len(_ped_samples)
        _n_non_ped = n_train - _n_ped
        # Oversample factor: repeat ped images so they appear as often as non-ped images.
        # Capped at 5× to avoid extreme repetition on very imbalanced datasets.
        _factor = min(5, max(1, round(_n_non_ped / _n_ped))) if _n_ped > 0 else 1
        _train_samples = _base_train + _ped_samples * (_factor - 1)
        print(f"  Oversampling: {_n_ped} ped/rider images (of {n_train} train)  "
              f"non-ped={_n_non_ped}  factor={_factor}x  "
              f"final train size={len(_train_samples)}")
    else:
        _train_samples = _base_train
        print(f"  Oversampling: OFF")

    train_set = BDDDetectionDataset(DATA_DIR, augment=True, small_obj_aug=SMALL_OBJECT_AUG,
                                    images_dir=IMAGES_DIR, _samples=_train_samples)
    val_set   = BDDDetectionDataset(DATA_DIR, augment=False,
                                    images_dir=IMAGES_DIR, _samples=_val_samples)
    print(f"  Train (after oversample): {len(_train_samples)}  |  Val: {len(_val_samples)}  |  Augmentation: ON (train) / OFF (val)")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=2,pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn,num_workers=0,pin_memory=True)


    # ============================================================================
    # STEP 3: MODEL
    # ============================================================================
    print("\n" + "="*70 + "\nSTEP 3: CREATING MODEL\n" + "="*70)
    _VALID_MODELS = {"frcnn_mobilenet", "ssdlite320"}
    if MODEL_NAME not in _VALID_MODELS:
        print(f"[FAIL] Unknown PEDDET_MODEL='{MODEL_NAME}'. Choose: {sorted(_VALID_MODELS)}")
        sys.exit(1)
    if MODEL_NAME == "ssdlite320":
        model = build_ssdlite_model(pretrained=True).to(DEVICE)
        print(f"  SSDLite320 (MobileNetV3-Large) - {count_params(model):,} params")
    else:
        model = build_model(pretrained=True).to(DEVICE)
        print(f"  Faster R-CNN (MobileNetV3-Large FPN) - {count_params(model):,} params")

    _default_prefix = "model_ssdlite" if MODEL_NAME == "ssdlite320" else "model"
    _ckpt_prefix = RUN_NAME if RUN_NAME else _default_prefix

    # Optionally freeze the Faster R-CNN backbone body for warm-up epochs.
    _can_unfreeze = UNFREEZE_BACKBONE and MODEL_NAME == "frcnn_mobilenet"
    if _can_unfreeze:
        for p in model.backbone.body.parameters():
            p.requires_grad = False
        _frozen_params = sum(p.numel() for p in model.backbone.body.parameters())
        print(f"  Backbone frozen ({_frozen_params:,} params) — will unfreeze at epoch {UNFREEZE_EPOCH}")
    elif UNFREEZE_BACKBONE and MODEL_NAME != "frcnn_mobilenet":
        print(f"  [WARN] PEDDET_UNFREEZE_BACKBONE ignored for model '{MODEL_NAME}'")
    _backbone_unfrozen = False  # guard so unfreeze runs exactly once


    # ============================================================================
    # STEP 4: TRAIN
    # ============================================================================
    print("\n" + "="*70 + "\nSTEP 4: TRAINING\n" + "="*70)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LEARNING_RATE, momentum=0.9, weight_decay=5e-4)

    # Cosine annealing decays the LR smoothly from LEARNING_RATE down to eta_min
    # over all epochs, avoiding abrupt drops that can destabilise the detector.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5
    )
    print(f"  Optimiser: SGD (momentum=0.9, wd=5e-4)")
    print(f"  LR schedule: CosineAnnealingLR  "
          f"start={LEARNING_RATE:.4f}  end=1e-5  T_max={EPOCHS}")
    train_losses = []
    val_losses = []
    best_map50 = float("-inf")
    best_model_file = OUTPUT_MODEL_PATH / f"{MODEL_NAME}_best.pt"
    checkpoint_results: dict[str, dict] = {}
    for epoch in range(EPOCHS):
        # ---- Backbone unfreeze (runs once at UNFREEZE_EPOCH, 1-based) ----
        if _can_unfreeze and not _backbone_unfrozen and (epoch + 1) >= UNFREEZE_EPOCH:
            backbone_params = [p for p in model.backbone.body.parameters()]
            for p in backbone_params:
                p.requires_grad = True
            head_lr = optimizer.param_groups[0]['lr']
            backbone_lr = head_lr * 0.1
            optimizer.add_param_group({'params': backbone_params, 'lr': backbone_lr})
            _backbone_unfrozen = True
            print(f"  [unfreeze] epoch {epoch+1}: backbone unfrozen  "
                  f"backbone_lr={backbone_lr:.2e}  head_lr={head_lr:.2e}")

        model.train()
        running = 0.0
        for i, (images, targets) in enumerate(train_loader):
            images = [img.to(DEVICE, non_blocking=True) for img in images]
            targets = [{k: v.to(DEVICE, non_blocking=True) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running += loss.item()
            if (i + 1) % 20 == 0:
                print(f"  epoch {epoch+1}/{EPOCHS}  batch {i+1}/{len(train_loader)}  "
                      f"loss {running/(i+1):.4f}")

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        train_loss = running/max(1,len(train_loader))
        val_loss = compute_validation_loss(model, val_loader, DEVICE)
        eval_results, score_results, ped_results = evaluate_model_on_loader(model, val_loader, DEVICE)
        val_map50 = eval_results["map50"]
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"[epoch {epoch+1}/{EPOCHS}] mean train loss: "
              f"{train_loss:.4f}  val loss: {val_loss:.4f}  "
              f"mAP@50: {val_map50:.4f}  lr: {current_lr:.2e}")

        # ------------------------------------------------------------------
        # Checkpoints:
        # *_best.pt            : highest validation mAP@50 so far.
        # *_backup_epoch_XX.pt : periodic backup every 5 epochs.
        # ------------------------------------------------------------------
        OUTPUT_MODEL_PATH.mkdir(parents=True, exist_ok=True)
        if val_map50 > best_map50:
            best_map50 = val_map50
            save_model_checkpoint(model, best_model_file, DEVICE)
            checkpoint_results[str(best_model_file)] = {
                "scores": score_results,
                "metrics": eval_results,
                "ped_results": ped_results,
            }
            print(f"  [best] saved {best_model_file.name}  mAP@50={best_map50:.4f}")

        if (epoch + 1) % 5 == 0:
            backup_file = OUTPUT_MODEL_PATH / f"{MODEL_NAME}_epoch_{epoch+1:02d}.pt"
            save_model_checkpoint(model, backup_file, DEVICE)
            checkpoint_results[str(backup_file)] = {
                "scores": score_results,
                "metrics": eval_results,
            }
            print(f"  [backup] saved {backup_file.name}")

    # Evaluation metrics Per run
    print("\n" + "="*70 + "\nSTEP 4.1: EVALUATING MODEL\n" + "="*70)
    print(f"  Best validation mAP@50: {best_map50:.4f}  ({best_model_file.name})")
    #eval_results, score_results, ped_results = evaluate_model_on_loader(model, val_loader, DEVICE)
    # ============================================================================
    # STEP 5: SAVE FINAL MODEL
    # ============================================================================
    print("\n" + "="*70 + "\nSTEP 5: SAVING FINAL MODEL\n" + "="*70)
    OUTPUT_MODEL_PATH.mkdir(parents=True, exist_ok=True)
    model_file = OUTPUT_MODEL_PATH / f"{MODEL_NAME}_last.pt"
    save_model_checkpoint(model, model_file, DEVICE)
    print(f"[OK] Saved {model_file} ({model_file.stat().st_size/1024/1024:.1f} MB)")

    plot_and_log_loss_curve(train_losses, val_losses, OUTPUT_MODEL_PATH )

    print(f"""
    {'='*70}
    TRAINING COMPLETE
    {'='*70}
    Next step - check your model with the self-check benchmark:
         streamlit run Students/testbenchmark/benchmark_app.py
    
    Tips for improvement:
      - Unfreeze the backbone (remove 'if p.requires_grad' filter or explicitly
        set requires_grad=True on backbone params after a few warm-up epochs)
      - Add more augmentation: random crop/resize, saturation jitter, random rotation
      - Try a different backbone / input size in detection_utils.build_model
      - Increase BATCH_SIZE if you have GPU memory to spare
    {'='*70}
    """)
    return best_model_file, checkpoint_results



def str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).strip().lower()
    if v in {"true", "1", "yes", "y", "on"}:
        return True
    if v in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pedestrian detection training pipeline")

    parser.add_argument(
        "--random-seed",
        type=int,
        default=int(os.environ.get("PEDDET_RANDOM_SEED", 42)),
        help="Random seed."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("PEDDET_BATCH", 4)),
        help="Batch size."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(os.environ.get("PEDDET_EPOCHS", 15)),
        help="Number of training epochs."
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=float(os.environ.get("PEDDET_LR", 0.005)),
        help="Learning rate."
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=int(os.environ.get("PEDDET_MAX_IMAGES", 0)),
        help="Maximum images to use, 0 means all."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        choices=["frcnn_mobilenet", "ssdlite320"],
        default=os.environ.get("PEDDET_MODEL", "frcnn_mobilenet"),
        help="Model architecture."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=os.environ.get("PEDDET_RUN_NAME", ""),
        help="Optional custom output prefix."
    )
    parser.add_argument(
        "--oversample-peds",
        type=str2bool,
        default=str2bool(os.environ.get("PEDDET_OVERSAMPLE_PEDS", "false")),
        help="Enable pedestrian oversampling."
    )
    parser.add_argument(
        "--small-object-aug",
        type=str2bool,
        default=str2bool(os.environ.get("PEDDET_SMALL_OBJECT_AUG", "false")),
        help="Enable small-object augmentation."
    )
    parser.add_argument(
        "--unfreeze-backbone",
        type=str2bool,
        default=str2bool(os.environ.get("PEDDET_UNFREEZE_BACKBONE", "false")),
        help="Unfreeze backbone during training."
    )
    parser.add_argument(
        "--unfreeze-epoch",
        type=int,
        default=int(os.environ.get("PEDDET_UNFREEZE_EPOCH", 3)),
        help="1-based epoch to unfreeze backbone."
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=float(os.environ.get("PEDDET_VALIDATION_SPLIT", 0.2)),
        help="Validation split used when dataset is not pre-split."
    )

    default_data_dir = Path(os.environ.get("PEDDET_DATA_DIR", SCRIPT_DIR / "Student_Data"))
    default_images_dir_env = os.environ.get("PEDDET_IMAGES_DIR", "")
    default_images_dir = Path(default_images_dir_env) if default_images_dir_env else default_data_dir / "images"

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir,
        help="Dataset root directory."
    )
    parser.add_argument(
        "--train-annotations",
        type=str,
        default=os.environ.get("PEDDET_TRAIN_ANNOTATIONS", ""),
        help="Training annotations filename inside data-dir."
    )
    parser.add_argument(
        "--val-annotations",
        type=str,
        default=os.environ.get("PEDDET_VAL_ANNOTATIONS", ""),
        help="Validation annotations filename inside data-dir."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=default_images_dir,
        help="Images directory. Defaults to data-dir/images unless PEDDET_IMAGES_DIR is set."
    )
    parser.add_argument(
        "--output-model-path",
        type=Path,
        default=SCRIPT_DIR / "Models",
        help="Directory for saving trained models."
    )

    args = parser.parse_args()
    go(args)
