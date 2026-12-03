
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

predictions = pd.read_csv(
    ROOT / "results" / "test_predictions.csv"
)

test_data = pd.read_csv(
    ROOT / "dataset" / "splits" / "test.csv"
)

errors = predictions[predictions["correct"] == False].copy()

# Match predictions to the original test CSV row order
errors["image_path"] = errors["image_index"].apply(
    lambda i: test_data.iloc[i]["image_path"]
)

# Display the first 12 errors
samples = errors.head(12)

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for ax, (_, row) in zip(axes, samples.iterrows()):

    image_path = ROOT / row["image_path"]
    image = Image.open(image_path).convert("RGB")

    ax.imshow(image)

    ax.set_title(
        f"Actual: {row['actual'].upper()}\n"
        f"Predicted: {row['predicted'].upper()}\n"
        f"Fake probability: {row['fake_probability']:.3f}",
        fontsize=9
    )

    ax.axis("off")

for ax in axes[len(samples):]:
    ax.axis("off")

plt.suptitle(
    "DeepFake Detective - Misclassified Test Images",
    fontsize=16
)

plt.tight_layout()

output_path = ROOT / "results" / "misclassified_images.png"

plt.savefig(output_path, dpi=250, bbox_inches="tight")
plt.show()

print("Saved:", output_path)
