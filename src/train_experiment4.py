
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
EPOCHS = 10

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
PATIENCE = 3

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "efficientnet_b0_exp4_best.pth"
HISTORY_PATH = RESULTS_DIR / "training_history_exp4.csv"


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
print("DEEPFAKE DETECTIVE - EXPERIMENT 4")
print("Compression-Aware Data Augmentation")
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

model.classifier[1] = nn.Linear(
    input_features,
    2
)

model = model.to(device)


# =====================================================
# LOSS AND OPTIMIZER
# =====================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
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

            loss = criterion(
                outputs,
                labels
            )

            if training:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return (
        running_loss / total,
        correct / total
    )


# =====================================================
# TRAINING LOOP
# =====================================================

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []

print("\nStarting Experiment 4...")


for epoch in range(1, EPOCHS + 1):

    print("\n" + "-" * 50)
    print(f"Epoch {epoch}/{EPOCHS}")

    train_loss, train_accuracy = run_epoch(
        train_loader,
        training=True
    )

    val_loss, val_accuracy = run_epoch(
        val_loader,
        training=False
    )

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.4f}"
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "val_loss": val_loss,

        "val_accuracy": val_accuracy

    })

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save({

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "class_to_idx": {
                "real": 0,
                "fake": 1
            }

        }, BEST_MODEL_PATH)

        print("[SAVED] Best Experiment 4 checkpoint.")

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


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
print("EXPERIMENT 4 COMPLETED")
print("=" * 60)

print("Best epoch:", int(best_row["epoch"]))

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

print("\nExperiment 4 finished successfully!")
