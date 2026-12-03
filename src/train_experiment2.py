
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from dataset import create_dataloaders


# =====================================================
# EXPERIMENT 2: CONFIGURATION
# =====================================================

SEED = 42

EPOCHS = 10
LEARNING_RATE = 0.00003
WEIGHT_DECAY = 0.0001
PATIENCE = 3

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "efficientnet_b0_exp2_best.pth"

HISTORY_PATH = RESULTS_DIR / "training_history_exp2.csv"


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
print("DEEPFAKE DETECTIVE - EXPERIMENT 2")
print("EfficientNet-B0 with Lower Learning Rate")
print("=" * 60)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Batch size: 16")
print("Epochs:", EPOCHS)


# =====================================================
# LOAD DATA
# =====================================================

print("\nLoading datasets...")

train_loader, val_loader, test_loader = create_dataloaders()

print("Training images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))
print("Testing images:", len(test_loader.dataset))


# =====================================================
# LOAD EFFICIENTNET-B0
# =====================================================

print("\nLoading pretrained EfficientNet-B0...")

weights = EfficientNet_B0_Weights.DEFAULT

model = efficientnet_b0(weights=weights)

# Replace the final classifier for binary classification
input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    2
)

model = model.to(device)


# =====================================================
# LOSS FUNCTION AND OPTIMIZER
# =====================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# =====================================================
# TRAINING AND VALIDATION FUNCTION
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

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# =====================================================
# EXPERIMENT 2 TRAINING LOOP
# =====================================================

best_val_loss = float("inf")

epochs_without_improvement = 0

history = []

print("\nStarting Experiment 2 training...")


for epoch in range(EPOCHS):

    print("\n" + "-" * 50)

    print(f"Epoch {epoch + 1}/{EPOCHS}")

    # Training
    train_loss, train_accuracy = run_epoch(
        train_loader,
        training=True
    )

    # Validation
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

    # Store history
    history.append({

        "epoch": epoch + 1,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "val_loss": val_loss,

        "val_accuracy": val_accuracy

    })

    # Save the best checkpoint
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        epochs_without_improvement = 0

        torch.save({

            "epoch": epoch + 1,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "learning_rate": LEARNING_RATE,

            "class_to_idx": {

                "real": 0,

                "fake": 1

            }

        }, BEST_MODEL_PATH)

        print("[SAVED] Experiment 2 best checkpoint updated.")

    else:

        epochs_without_improvement += 1

        print(
            "Validation loss did not improve. "
            f"Patience: {epochs_without_improvement}/{PATIENCE}"
        )

    # Early stopping
    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


# =====================================================
# SAVE EXPERIMENT 2 TRAINING HISTORY
# =====================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


# =====================================================
# EXPERIMENT SUMMARY
# =====================================================

best_epoch = history_df.loc[
    history_df["val_loss"].idxmin()
]

print("\n" + "=" * 60)
print("EXPERIMENT 2 COMPLETED")
print("=" * 60)

print("Best epoch:", int(best_epoch["epoch"]))

print(
    "Best validation loss:",
    round(best_epoch["val_loss"], 4)
)

print(
    "Best validation accuracy:",
    round(best_epoch["val_accuracy"], 4)
)

print("\nSaved model:")
print(BEST_MODEL_PATH)

print("\nSaved training history:")
print(HISTORY_PATH)

print("\nGPU used:", device)

if device.type == "cuda":
    print(
        "Peak GPU memory allocated:",
        round(
            torch.cuda.max_memory_allocated() / (1024 ** 3),
            2
        ),
        "GB"
    )

print("\nExperiment 2 finished successfully!")
