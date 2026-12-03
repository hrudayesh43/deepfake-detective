
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FOLD_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "cross_validation"
    / "all_cv_folds.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "cross_validation"
MODEL_DIR = PROJECT_ROOT / "models" / "cross_validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 10
PATIENCE = 3
N_FOLDS = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# TRANSFORMS
# Baseline-style augmentation, not Experiment 4
# ==================================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# DATASET
# ==================================================

class DeepfakeDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

        self.label_map = {
            "real": 0,
            "fake": 1
        }

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = PROJECT_ROOT / Path(row["image_path"])

        image = Image.open(image_path).convert("RGB")

        label = self.label_map[str(row["label"]).lower()]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# ==================================================
# MODEL
# ==================================================

def create_model():

    weights = EfficientNet_B0_Weights.DEFAULT

    model = efficientnet_b0(weights=weights)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(input_features, 2)

    return model.to(DEVICE)


# ==================================================
# EVALUATION
# ==================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    labels_all = []
    predictions_all = []
    probabilities_all = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)

            labels_all.extend(labels.cpu().numpy())
            predictions_all.extend(predictions.cpu().numpy())
            probabilities_all.extend(
                probabilities[:, 1].cpu().numpy()
            )

    average_loss = total_loss / len(loader.dataset)

    metrics = {
        "loss": average_loss,
        "accuracy": accuracy_score(labels_all, predictions_all),
        "precision": precision_score(
            labels_all, predictions_all, zero_division=0
        ),
        "recall": recall_score(
            labels_all, predictions_all, zero_division=0
        ),
        "f1_score": f1_score(
            labels_all, predictions_all, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            labels_all, probabilities_all
        )
    }

    return metrics


# ==================================================
# LOAD CROSS-VALIDATION DATA
# ==================================================

if not FOLD_FILE.exists():
    raise FileNotFoundError(
        f"Cross-validation file not found: {FOLD_FILE}"
    )

df = pd.read_csv(FOLD_FILE)

required_columns = {
    "label",
    "image_path",
    "pair_group",
    "fold",
    "cv_split"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("=" * 60)
print("DEEPFAKE DETECTIVE - 5-FOLD CROSS-VALIDATION")
print("=" * 60)

print("Device:", DEVICE)
print("Folds:", N_FOLDS)
print("Images:", df["image_path"].nunique())
print("Groups:", df["pair_group"].nunique())


# ==================================================
# TRAIN EACH FOLD
# ==================================================

fold_results = []
all_history = []

for fold in range(1, N_FOLDS + 1):

    print("\n" + "=" * 60)
    print(f"STARTING FOLD {fold}/{N_FOLDS}")
    print("=" * 60)

    set_seed(42 + fold)

    fold_df = df[df["fold"] == fold].copy()

    train_df = fold_df[
        fold_df["cv_split"] == "train"
    ].copy()

    val_df = fold_df[
        fold_df["cv_split"] == "validation"
    ].copy()

    train_groups = set(train_df["pair_group"])
    val_groups = set(val_df["pair_group"])

    if train_groups.intersection(val_groups):
        raise RuntimeError(
            f"Group leakage detected in fold {fold}"
        )

    print("Training images:", len(train_df))
    print("Validation images:", len(val_df))
    print("Training groups:", len(train_groups))
    print("Validation groups:", len(val_groups))

    train_dataset = DeepfakeDataset(
        train_df,
        transform=train_transform
    )

    val_dataset = DeepfakeDataset(
        val_df,
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    model = create_model()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    checkpoint_path = (
        MODEL_DIR / f"efficientnet_b0_fold_{fold}.pth"
    )

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        running_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        val_metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Fold {fold} | Epoch {epoch}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f}"
        )

        all_history.append({
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"]
        })

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0

            torch.save({
                "fold": fold,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "val_accuracy": val_metrics["accuracy"]
            }, checkpoint_path)

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    # Reload best checkpoint for final fold metrics
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    best_metrics = evaluate(
        model,
        val_loader,
        criterion
    )

    fold_results.append({
        "fold": fold,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "accuracy": best_metrics["accuracy"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1_score": best_metrics["f1_score"],
        "roc_auc": best_metrics["roc_auc"],
        "train_groups": len(train_groups),
        "validation_groups": len(val_groups)
    })

    print(f"\nFOLD {fold} COMPLETED")
    print("Best epoch:", best_epoch)
    print("Best validation accuracy:", best_metrics["accuracy"])
    print("Best validation F1:", best_metrics["f1_score"])

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==================================================
# SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(fold_results)
history_df = pd.DataFrame(all_history)

results_df.to_csv(
    OUTPUT_DIR / "five_fold_results.csv",
    index=False
)

history_df.to_csv(
    OUTPUT_DIR / "five_fold_training_history.csv",
    index=False
)


# ==================================================
# MEAN AND STANDARD DEVIATION
# ==================================================

metric_columns = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]

summary = results_df[metric_columns].agg(
    ["mean", "std"]
)

summary.to_csv(
    OUTPUT_DIR / "five_fold_summary.csv"
)

print("\n" + "=" * 60)
print("FIVE-FOLD CROSS-VALIDATION COMPLETED")
print("=" * 60)

print("\nIndividual fold results:")
print(results_df.to_string(index=False))

print("\nMean and standard deviation:")
print(summary)

print("\nSaved files:")
print("results/cross_validation/five_fold_results.csv")
print("results/cross_validation/five_fold_training_history.csv")
print("results/cross_validation/five_fold_summary.csv")

print("\nFold checkpoints saved in:")
print("models/cross_validation/")
