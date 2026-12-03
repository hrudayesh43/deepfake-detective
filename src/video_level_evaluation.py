
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parent.parent

predictions = pd.read_csv(
    ROOT / "results" / "test_predictions.csv"
)

test_data = pd.read_csv(
    ROOT / "dataset" / "splits" / "test.csv"
)

# Match each frame prediction with its video metadata
predictions["video_id"] = test_data["video_id"].values
predictions["pair_group"] = test_data["pair_group"].values

# Aggregate frame probabilities into video predictions
video_results = (
    predictions.groupby(["pair_group", "video_id"])
    .agg(
        actual=("actual", "first"),
        frame_count=("image_index", "count"),
        mean_fake_probability=("fake_probability", "mean"),
        frame_accuracy=("correct", "mean")
    )
    .reset_index()
)

video_results["predicted"] = (
    video_results["mean_fake_probability"] >= 0.5
).map({True: "fake", False: "real"})

video_results["correct"] = (
    video_results["actual"] == video_results["predicted"]
)

y_true = video_results["actual"].map(
    {"real": 0, "fake": 1}
)

y_pred = video_results["predicted"].map(
    {"real": 0, "fake": 1}
)

print("\nVIDEO-LEVEL EVALUATION")
print("=" * 55)

print(video_results.to_string(index=False))

print("\nVideo-level metrics")
print("-" * 40)

print("Videos evaluated:", len(video_results))
print(
    "Accuracy:",
    round(accuracy_score(y_true, y_pred), 4)
)
print(
    "Precision:",
    round(precision_score(y_true, y_pred, zero_division=0), 4)
)
print(
    "Recall:",
    round(recall_score(y_true, y_pred, zero_division=0), 4)
)
print(
    "F1-score:",
    round(f1_score(y_true, y_pred, zero_division=0), 4)
)

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0
    )
)

print("Confusion matrix:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

output_path = ROOT / "results" / "video_level_results.csv"
video_results.to_csv(output_path, index=False)

print("\nSaved:", output_path)
