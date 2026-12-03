
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from dataset import create_dataloaders


# =====================================================
# CONFIGURATION
# =====================================================

SEED = 42

WARMUP_EPOCHS = 2
FINETUNE_EPOCHS = 8
TOTAL_EPOCHS = WARMUP_EPOCHS + FINETUNE_EPOCHS

CLASSIFIER_LR = 0.0001
BACKBONE_LR = 0.00001
WEIGHT_DECAY = 0.0001

PATIENCE = 4

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True, parents=True)
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

BEST_MODEL_PATH = MODEL_DIR / "efficientnet_b0_exp3_best.pth"
HISTORY_PATH = RESULTS_DIR / "training_history_exp3.csv"


# =====================================================
# REPRODUCIBILITY
# =====================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DEEPFAKE DETECTIVE - EXPERIMENT 3")
print("Two-Stage Transfer Learning")
print("=" * 60)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================================
# DATA
# =====================================================

train_loader, val_loader, test_loader = create_dataloaders()

print("\nTraining images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))
print("Test images:", len(test_loader.dataset))


# =====================================================
# MODEL
# =====================================================

print("\nLoading pretrained EfficientNet-B0...")

model = efficientnet_b0(
    weights=EfficientNet_B0_Weights.DEFAULT
)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(input_features, 2)

model = model.to(device)

criterion = nn.CrossEntropyLoss()


# =====================================================
# PHASE 1: FREEZE BACKBONE
# =====================================================

print("\nPhase 1: Freezing feature extractor")

for parameter in model.features.parameters():
    parameter.requires_grad = False

for parameter in model.classifier.parameters():
    parameter.requires_grad = True

optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=CLASSIFIER_LR,
    weight_decay=WEIGHT_DECAY
)


# =====================================================
# TRAINING FUNCTION
# =====================================================

def run_epoch(loader, training=True):

    if training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return (
        running_loss / total,
        correct / total
    )


# =====================================================
# CHECKPOINTING
# =====================================================

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []


def train_one_epoch(epoch, phase):

    global best_val_loss
    global epochs_without_improvement

    train_loss, train_acc = run_epoch(
        train_loader,
        training=True
    )

    val_loss, val_acc = run_epoch(
        val_loader,
        training=False
    )

    print(f"\nEpoch {epoch}/{TOTAL_EPOCHS} [{phase}]")

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_acc:.4f}"
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_acc:.4f}"
    )

    history.append({
        "epoch": epoch,
        "phase": phase,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc
    })

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save({
            "epoch": epoch,
            "phase": phase,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "class_to_idx": {
                "real": 0,
                "fake": 1
            }
        }, BEST_MODEL_PATH)

        print("[SAVED] New best Experiment 3 checkpoint.")

    else:

        epochs_without_improvement += 1

        print(
            "No validation loss improvement:",
            epochs_without_improvement,
            "/",
            PATIENCE
        )


# =====================================================
# PHASE 1 TRAINING
# =====================================================

print("\nStarting Phase 1: Classifier training")

for epoch in range(1, WARMUP_EPOCHS + 1):

    train_one_epoch(
        epoch,
        "frozen_backbone"
    )


# =====================================================
# PHASE 2: UNFREEZE BACKBONE
# =====================================================

print("\nPhase 2: Unfreezing complete network")

for parameter in model.features.parameters():
    parameter.requires_grad = True

optimizer = torch.optim.AdamW(
    [
        {
            "params": model.features.parameters(),
            "lr": BACKBONE_LR
        },
        {
            "params": model.classifier.parameters(),
            "lr": CLASSIFIER_LR
        }
    ],
    weight_decay=WEIGHT_DECAY
)


# =====================================================
# PHASE 2 TRAINING
# =====================================================

print("\nStarting Phase 2: Full fine-tuning")

for epoch in range(
    WARMUP_EPOCHS + 1,
    TOTAL_EPOCHS + 1
):

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

    train_one_epoch(
        epoch,
        "full_finetuning"
    )


# =====================================================
# SAVE HISTORY
# =====================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


# =====================================================
# SUMMARY
# =====================================================

best_row = history_df.loc[
    history_df["val_loss"].idxmin()
]

print("\n" + "=" * 60)
print("EXPERIMENT 3 COMPLETED")
print("=" * 60)

print("Best epoch:", int(best_row["epoch"]))
print("Best phase:", best_row["phase"])

print(
    "Best validation loss:",
    round(best_row["val_loss"], 4)
)

print(
    "Best validation accuracy:",
    round(best_row["val_accuracy"], 4)
)

print("\nBest checkpoint:", BEST_MODEL_PATH)
print("Training history:", HISTORY_PATH)

print("\nGPU:", device)

print("\nExperiment 3 finished successfully!")
