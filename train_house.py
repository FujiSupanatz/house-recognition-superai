"""
train_house.py
================================================================================
Hardware  : RTX 4060 (8 GB) + i5-13400
Model     : EfficientNet-V2-M  (pretrained, gradient checkpointing = STABLE)
Resolution: 640×640
AMP       : Mixed precision FP16
Batch     : 4 physical × 16 accum = 64 effective
TTA       : 5-fold (Original, HFlip, Scale 0.9, Scale 1.1, HFlip+Scale1.1)
Scheduler : OneCycleLR  (state saved & restored on resume)
Label Smoothing: 0.1
Safety Net: Auto-resume from house_checkpoint.pth if it exists

Usage:
    python train_house.py
"""

import os
import gc
import time
import csv
import traceback

import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torchvision import models, transforms

# ──────────────────────────── Config ────────────────────────────
ROOT_DIR        = os.path.dirname(os.path.abspath(__file__))
TRAIN_MANIFEST  = os.path.join(ROOT_DIR, "prepared", "all_train_manifest.csv")
TEST_MANIFEST   = os.path.join(ROOT_DIR, "prepared", "test_manifest.csv")
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "best_house_model.pth")
CHECKPOINT_PATH = os.path.join(ROOT_DIR, "house_checkpoint.pth")  # ← Safety Net
SUBMISSION_PATH = os.path.join(ROOT_DIR, "submission_final_beast.csv")

NUM_CLASSES   = 2
IMAGE_SIZE    = 640
BATCH_SIZE    = 4
ACCUM_STEPS   = 16           # effective batch = 4 × 16 = 64
NUM_EPOCHS    = 15
LEARNING_RATE = 1e-4
LABEL_SMOOTH  = 0.1
NUM_WORKERS   = 12             # ← forced low to prevent Windows Error 1455
PIN_MEMORY    = True
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

        
# ──────────────────────────── Helpers ───────────────────────────
def vram_mb() -> float:
    """Current VRAM allocated in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1e6
    return 0.0


def vram_peak_mb() -> float:
    """Peak VRAM allocated in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def flush_vram():
    """Aggressively free VRAM."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ──────────────────────────── Transforms ────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def make_tta_transform(hflip=False, scale=1.0):
    """Build a deterministic TTA transform pipeline."""
    ops = []
    if scale != 1.0:
        scaled = int(IMAGE_SIZE * scale)
        ops.append(transforms.Resize((scaled, scaled)))
        ops.append(transforms.CenterCrop(IMAGE_SIZE))
    else:
        ops.append(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)))
    if hflip:
        ops.append(transforms.RandomHorizontalFlip(p=1.0))
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(ops)


TTA_CONFIGS = [
    {"name": "original",         "hflip": False, "scale": 1.0},
    {"name": "hflip",            "hflip": True,  "scale": 1.0},
    {"name": "scale_0.9",        "hflip": False, "scale": 0.9},
    {"name": "scale_1.1",        "hflip": False, "scale": 1.1},
    {"name": "hflip+scale_1.1",  "hflip": True,  "scale": 1.1},
]


# ──────────────────────────── Dataset ───────────────────────────
class HouseDataset(Dataset):
    def __init__(self, dataframe, root_dir, transform=None, is_test=False):
        self.df = dataframe.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, row["prepared_path"])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        if self.is_test:
            return image, row["id"]
        else:
            return image, int(row["label"])


# ──────────────────────────── Model ─────────────────────────────
def _enable_gradient_checkpointing(model: nn.Module):
    """
    Enable gradient checkpointing on every MBConv / FusedMBConv block
    inside EfficientNet-V2-M.  This trades ~30% speed for ~40% VRAM savings
    – essential for 800px @ 8 GB.
    """
    for name, module in model.named_modules():
        if hasattr(module, "stochastic_depth"):
            # Each Sequential block in model.features contains MBConv layers
            module._forward_orig = module.forward

            def _ckpt_forward(self_mod):
                orig = self_mod._forward_orig
                def wrapper(x):
                    # use_reentrant=False is the modern, safer API
                    return grad_checkpoint(orig, x, use_reentrant=False)
                return wrapper

            module.forward = _ckpt_forward(module)

    print("  ✅ Gradient checkpointing enabled on all MBConv/FusedMBConv blocks")


def build_model(num_classes: int = 2) -> nn.Module:
    """EfficientNet-V2-M with gradient checkpointing for VRAM stability."""
    weights = models.EfficientNet_V2_M_Weights.IMAGENET1K_V1
    model = models.efficientnet_v2_m(weights=weights)

    # Enable gradient checkpointing BEFORE moving to GPU
    _enable_gradient_checkpointing(model)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


# ──────────────────────── Training loop ─────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scaler, scheduler,
                    epoch: int):
    """
    Rock-solid training loop with:
      - Gradient accumulation (32 micro-steps)
      - AMP mixed precision
      - OOM recovery (skip batch, flush VRAM, continue)
      - Gradient clipping (max_norm=1.0)
      - Per-step VRAM bookkeeping
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    skipped = 0

    optimizer.zero_grad(set_to_none=True)

    num_batches = len(loader)
    for step, (images, labels) in enumerate(loader, 1):
        try:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            # ── Forward (AMP) ──
            with autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels) / ACCUM_STEPS

            # ── Backward (scaled) ──
            scaler.scale(loss).backward()

            # ── Accumulation boundary ──
            if step % ACCUM_STEPS == 0 or step == num_batches:
                # Unscale before clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            # ── Metrics ──
            running_loss += loss.item() * ACCUM_STEPS * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                skipped += 1
                print(f"\n  ⚠️  OOM at step {step}/{num_batches} – "
                      f"flushing VRAM and skipping batch ...")
                # Clean up the failed backward graph
                optimizer.zero_grad(set_to_none=True)
                del images, labels
                if 'outputs' in dir():
                    del outputs
                if 'loss' in dir():
                    del loss
                flush_vram()
                continue
            else:
                raise  # re-raise non-OOM errors

        finally:
            # Proactively free batch tensors
            del images, labels

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, skipped


# ──────────────── 5-Fold TTA Inference ──────────────────────────
@torch.no_grad()
def predict_with_tta(model, test_df, root_dir):
    model.eval()
    flush_vram()

    num_samples = len(test_df)
    accumulated_logits = torch.zeros(num_samples, NUM_CLASSES)
    all_ids = []

    # Smaller batch for inference to stay within VRAM
    infer_batch = max(BATCH_SIZE * 2, 4)

    for i, cfg in enumerate(TTA_CONFIGS):
        tfm = make_tta_transform(hflip=cfg["hflip"], scale=cfg["scale"])
        ds  = HouseDataset(test_df, root_dir, transform=tfm, is_test=True)
        loader = DataLoader(ds, batch_size=infer_batch, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

        offset = 0
        for images, ids in loader:
            images = images.to(DEVICE, non_blocking=True)
            with autocast("cuda"):
                logits = model(images)
            bs = logits.size(0)
            accumulated_logits[offset:offset + bs] += logits.float().cpu()
            offset += bs
            if i == 0:
                all_ids.extend(ids)
            del images, logits
        
        flush_vram()
        print(f"    TTA pass {i+1}/5: {cfg['name']}")

    avg_logits = accumulated_logits / len(TTA_CONFIGS)
    _, preds = torch.max(avg_logits, 1)
    return all_ids, preds.numpy().tolist()


# ──────────────────────────── Main ──────────────────────────────
def main():
    # ── CUDA setup ──
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        # Prevent fragmentation on tight VRAM
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                              "expandable_segments:True")

    print("=" * 68)
    print("  🔥 BEAST v5 – EfficientNet-V2-M @ 640px + SAFETY NET 🔥")
    print("=" * 68)

    assert torch.cuda.is_available(), "CUDA is not available!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU       : {gpu_name}  ({vram_total:.1f} GB)")
    print(f"  PyTorch   : {torch.__version__}")
    print(f"  Model     : EfficientNet-V2-M  (gradient checkpointing = STABLE)")
    print(f"  Image     : {IMAGE_SIZE}×{IMAGE_SIZE}")
    print(f"  Batch     : {BATCH_SIZE} × {ACCUM_STEPS} accum = "
          f"{BATCH_SIZE * ACCUM_STEPS} effective")
    print(f"  Epochs    : {NUM_EPOCHS}")
    print(f"  LR        : {LEARNING_RATE}  (OneCycleLR)")
    print(f"  Label Sm  : {LABEL_SMOOTH}")
    print(f"  Workers   : {NUM_WORKERS}")
    print(f"  Grad Clip : max_norm=1.0")
    print(f"  TTA       : 5-fold")
    print(f"  Checkpoint: {CHECKPOINT_PATH}")
    print("=" * 68)

    # ── Load manifests ──
    print("\n[1/5] Loading manifests ...")
    train_df = pd.read_csv(TRAIN_MANIFEST)
    test_df  = pd.read_csv(TEST_MANIFEST)

    print(f"  Training : {len(train_df):,} images  (ALL folds)")
    print(f"  Test     : {len(test_df):,} images")
    counts = train_df["label"].value_counts().sort_index()
    for cls, cnt in counts.items():
        print(f"    class {cls}: {cnt:,}  ({cnt/len(train_df):.1%})")

    # ── Build loader ──
    print("\n[2/5] Building data loaders ...")
    train_dataset = HouseDataset(train_df, ROOT_DIR, transform=train_transforms)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True,
        persistent_workers=True,   # keep workers alive between epochs
    )

    steps_per_epoch = len(train_loader)
    accum_steps_per_epoch = steps_per_epoch // ACCUM_STEPS
    total_optim_steps = accum_steps_per_epoch * NUM_EPOCHS
    print(f"  Micro-batches/epoch : {steps_per_epoch}")
    print(f"  Optim steps/epoch   : {accum_steps_per_epoch}")
    print(f"  Total optim steps   : {total_optim_steps}")

    # ── Build model ──
    print("\n[3/5] Building EfficientNet-V2-M (with gradient checkpointing) ...")
    model = build_model(NUM_CLASSES).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters : {total_params/1e6:.1f}M")
    print(f"  VRAM after model load : {vram_mb():.0f} MB")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=1e-2)

    # OneCycleLR: one call per optimizer step (= every ACCUM_STEPS micro-batches)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=total_optim_steps + NUM_EPOCHS + 10,  # small padding
        pct_start=0.1,
        anneal_strategy="cos",
    )
    scaler = GradScaler("cuda")

    # ── Safety Net: Auto-Resume from checkpoint ──
    start_epoch = 1
    best_acc = 0.0

    if os.path.isfile(CHECKPOINT_PATH):
        print(f"\n[✅ SAFETY NET] Checkpoint found: {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1        # resume from NEXT epoch
        best_acc    = ckpt.get("best_acc", 0.0)

        print(f"  Resumed from epoch  : {ckpt['epoch']}")
        print(f"  Best accuracy so far: {best_acc:.2%}")
        print(f"  Continuing from epoch {start_epoch} ...")
        del ckpt
        flush_vram()
    else:
        print(f"\n[ℹ️  SAFETY NET] No checkpoint found – starting from epoch 1.")

    # ── Check if training is already complete ──
    if start_epoch > NUM_EPOCHS:
        print(f"\n  ✅ Training already complete ({NUM_EPOCHS} epochs).")
        print(f"  Skipping to TTA inference ...")
    else:
        # ── Training ──
        remaining = NUM_EPOCHS - start_epoch + 1
        print(f"\n[4/5] Training epochs {start_epoch}–{NUM_EPOCHS} "
              f"({remaining} remaining) ...\n")
        header = (f"{'Ep':>3}  {'Loss':>10}  {'Acc':>9}  "
                  f"{'LR':>12}  {'Time':>6}  {'Peak':>7}  {'Skip':>4}")
        print(header)
        print("─" * len(header))

        for epoch in range(start_epoch, NUM_EPOCHS + 1):
            torch.cuda.reset_peak_memory_stats()
            flush_vram()
            t0 = time.time()

            train_loss, train_acc, skipped = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, scheduler,
                epoch,
            )

            elapsed = time.time() - t0
            current_lr = optimizer.param_groups[0]["lr"]
            peak = vram_peak_mb()
            best_marker = ""

            if train_acc > best_acc:
                best_acc = train_acc
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                best_marker = " ★"

            # ── Save checkpoint EVERY epoch (Safety Net) ──
            torch.save({
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict":    scaler.state_dict(),
                "best_acc":             best_acc,
                "train_loss":           train_loss,
                "train_acc":            train_acc,
            }, CHECKPOINT_PATH)

            skip_str = f"{skipped}" if skipped > 0 else "0"
            print(
                f"{epoch:>3}  "
                f"{train_loss:>10.4f}  "
                f"{train_acc:>8.2%}  "
                f"{current_lr:>12.2e}  "
                f"{elapsed:>5.1f}s"
                f"{peak:>7.0f}"
                f"  {skip_str:>3}"
                f"{best_marker}"
            )

        print(f"\n  Best training accuracy : {best_acc:.2%}")
        print(f"  Model saved to         : {MODEL_SAVE_PATH}")
        print(f"  Checkpoint saved to    : {CHECKPOINT_PATH}")

    # ── 5-Fold TTA Inference ──
    print("\n[5/5] Running 5-fold TTA inference ...")
    flush_vram()
    model.load_state_dict(
        torch.load(MODEL_SAVE_PATH, map_location=DEVICE, weights_only=True)
    )
    ids, preds = predict_with_tta(model, test_df, ROOT_DIR)

    with open(SUBMISSION_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        for img_id, pred in zip(ids, preds):
            writer.writerow([img_id, pred])

    pred_counts = {0: preds.count(0), 1: preds.count(1)}
    print(f"\n  Predictions : class 0 = {pred_counts[0]}, "
          f"class 1 = {pred_counts[1]}")
    print(f"  Submission  : {SUBMISSION_PATH}  ({len(ids)} rows)")
    print("\n🔥 BEAST v5 SAFETY NET COMPLETE! 🔥")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ FATAL ERROR: {e}")
        traceback.print_exc()
        flush_vram()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted! Checkpoint is safe at:"
              f" {CHECKPOINT_PATH}")
    finally:
        flush_vram()
