
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

from dataset import create_dataloaders


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT / "models" / "efficientnet_b0_exp4_best.pth"
)

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

_, _, test_loader = create_dataloaders()


# --------------------------------------------------
# RECREATE MODEL
# --------------------------------------------------

model = efficientnet_b0(weights=None)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(input_features, 2)


# --------------------------------------------------
# LOAD EXPERIMENT 4 CHECKPOINT
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

print("Loaded Experiment 4 checkpoint")
print("Best epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["val_loss"])

print("\nEvaluating on untouched test set...")


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

all_labels = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())
        all_probabilities.extend(
            probabilities[:, 1].cpu().numpy()
        )


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    all_labels,
    all_probabilities
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("DEEPFAKE DETECTOR - EXPERIMENT 4 TEST RESULTS")
print("=" * 55)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    )
)


# --------------------------------------------------
# SAVE EXPERIMENT 4 METRICS
# --------------------------------------------------

metrics = pd.DataFrame([{
    "experiment": "Experiment 4 - Compression Augmentation",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc,
    "checkpoint_epoch": checkpoint["epoch"]
}])

metrics.to_csv(
    RESULTS_DIR / "test_metrics_exp4.csv",
    index=False
)


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Fake"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title(
    "EfficientNet-B0 - Experiment 4 Test Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix_exp4.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nConfusion Matrix:")
print(cm)

print("\nSaved files:")
print("results/test_metrics_exp4.csv")
print("results/confusion_matrix_exp4.png")

print("\nExperiment 4 test evaluation completed!")
