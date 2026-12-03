
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from dataset import create_dataloaders


# ---------------- CONFIGURATION ----------------

SEED = 42
EPOCHS = 10
LEARNING_RATE = 0.0001
PATIENCE = 3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "efficientnet_b0_best.pth"

# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 55)
print("DEEPFAKE DETECTIVE - EFFICIENTNET-B0 TRAINING")
print("=" * 55)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------- DATA ----------------

train_loader, val_loader, test_loader = create_dataloaders()

print("\nTraining images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))
print("Test images:", len(test_loader.dataset))


# ---------------- MODEL ----------------

print("\nLoading pretrained EfficientNet-B0...")

weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)

# Replace final classifier for binary classification
input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, 2)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# ---------------- TRAINING FUNCTIONS ----------------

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

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ---------------- TRAINING LOOP ----------------

best_val_loss = float("inf")
epochs_without_improvement = 0
history = []

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print("-" * 45)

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
        f"Val Loss:   {val_loss:.4f} | "
        f"Val Accuracy:   {val_accuracy:.4f}"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    # Save best model using validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "class_to_idx": {
                "real": 0,
                "fake": 1
            }
        }, BEST_MODEL_PATH)

        print("[SAVED] Best model checkpoint updated.")

    else:
        epochs_without_improvement += 1
        print("Validation loss did not improve.")

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# ---------------- SAVE TRAINING HISTORY ----------------

history_df = pd.DataFrame(history)

history_path = RESULTS_DIR / "training_history.csv"
history_df.to_csv(history_path, index=False)

print("\n" + "=" * 55)
print("TRAINING COMPLETED")
print("=" * 55)

print("Best validation loss:", round(best_val_loss, 4))
print("Best model:", BEST_MODEL_PATH)
print("Training history:", history_path)
print("Device used:", device)
