
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

from dataset import create_dataloaders

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "efficientnet_b0_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_, _, test_loader = create_dataloaders()

model = efficientnet_b0(weights=None)
features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(features, 2)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

records = []
image_index = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        predictions = outputs.argmax(dim=1)

        for i in range(len(labels)):
            actual = labels[i].item()
            predicted = predictions[i].item()

            records.append({
                "image_index": image_index,
                "actual": "fake" if actual == 1 else "real",
                "predicted": "fake" if predicted == 1 else "real",
                "fake_probability": probabilities[i, 1].item(),
                "correct": actual == predicted
            })

            image_index += 1

df = pd.DataFrame(records)

df.to_csv(ROOT / "results" / "test_predictions.csv", index=False)

errors = df[df["correct"] == False]

print("Total test images:", len(df))
print("Correct predictions:", df["correct"].sum())
print("Incorrect predictions:", len(errors))

print("\nError breakdown:")
print(errors.groupby(["actual", "predicted"]).size())

print("\nLowest-confidence predictions:")
print(
    df.assign(
        confidence=lambda x: x["fake_probability"].apply(
            lambda p: max(p, 1 - p)
        )
    ).sort_values("confidence").head(10)
)

print("\nSaved results/test_predictions.csv")

