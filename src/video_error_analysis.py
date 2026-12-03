
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

predictions = pd.read_csv(
    ROOT / "results" / "test_predictions.csv"
)

test_data = pd.read_csv(
    ROOT / "dataset" / "splits" / "test.csv"
)

# Attach video-level information using the original CSV row order
predictions["video_id"] = test_data["video_id"].values
predictions["pair_group"] = test_data["pair_group"].values

# Summarise performance by video
video_summary = (
    predictions.groupby(["pair_group", "video_id"])
    .agg(
        total_images=("correct", "count"),
        correct_images=("correct", "sum"),
        accuracy=("correct", "mean"),
        actual_class=("actual", "first"),
        errors=("correct", lambda x: (~x).sum())
    )
    .reset_index()
)

video_summary["accuracy"] *= 100

video_summary = video_summary.sort_values(
    by="accuracy"
)

print("\nVIDEO-LEVEL ERROR ANALYSIS")
print("=" * 65)

print(video_summary.to_string(index=False))

output_path = ROOT / "results" / "video_error_analysis.csv"
video_summary.to_csv(output_path, index=False)

print("\nSaved:", output_path)
