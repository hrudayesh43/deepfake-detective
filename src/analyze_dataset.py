
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset" / "processed"
REPORT = DATASET_DIR / "preprocessing_report.csv"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

# Load preprocessing report
if not REPORT.exists():
    raise FileNotFoundError(f"Report not found: {REPORT}")

df = pd.read_csv(REPORT)

if df.empty:
    raise ValueError("Preprocessing report contains no images.")

df["image_path"] = df["image_path"].apply(
    lambda p: ROOT / p
)

df = df[df["image_path"].apply(lambda p: p.exists())].copy()

if df.empty:
    raise ValueError("No valid image files found.")

print("\n========== DATASET ANALYSIS ==========")

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nUnique videos:")
print(df.groupby("label")["video_id"].nunique())

# -------------------------------------
# 1. CLASS DISTRIBUTION
# -------------------------------------

counts = df["label"].value_counts()

plt.figure(figsize=(7, 5))
counts.plot(kind="bar")
plt.title("Real vs Fake Image Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(RESULTS / "class_distribution.png", dpi=200)
plt.show()
plt.close()

# -------------------------------------
# 2. SAMPLE IMAGE VISUALIZATION
# -------------------------------------

fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for row, label in enumerate(["real", "fake"]):

    samples = df[df["label"] == label].head(4)

    for col, (_, item) in enumerate(samples.iterrows()):

        image = cv2.imread(str(item["image_path"]))

        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        axes[row, col].imshow(image)
        axes[row, col].set_title(
            f"{label.upper()}\n{item['video_id']}"
        )
        axes[row, col].axis("off")

plt.suptitle("Sample Facial Images")
plt.tight_layout()

plt.savefig(RESULTS / "sample_faces.png", dpi=200)
plt.show()
plt.close()

# -------------------------------------
# 3. IMAGE DIMENSIONS AND BRIGHTNESS
# -------------------------------------

dimensions = []
brightness = []

for image_path in df["image_path"]:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    dimensions.append((width, height))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness.append(gray.mean())

print("\nImage dimensions:")
print(Counter(dimensions))

print("\nBrightness statistics:")
print(f"Mean: {sum(brightness) / len(brightness):.2f}")
print(f"Minimum: {min(brightness):.2f}")
print(f"Maximum: {max(brightness):.2f}")

# -------------------------------------
# 4. BRIGHTNESS DISTRIBUTION
# -------------------------------------

plt.figure(figsize=(8, 5))

for label in ["real", "fake"]:

    values = []

    subset = df[df["label"] == label]

    for image_path in subset["image_path"]:

        image = cv2.imread(str(image_path))

        if image is not None:
            gray = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            )
            values.append(gray.mean())

    if values:
        plt.hist(
            values,
            bins=10,
            alpha=0.6,
            label=label
        )

plt.title("Image Brightness Distribution")
plt.xlabel("Mean Pixel Intensity")
plt.ylabel("Number of Images")
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS / "brightness_distribution.png", dpi=200)
plt.show()
plt.close()

# -------------------------------------
# 5. FINAL SUMMARY
# -------------------------------------

print("\n========== FINAL SUMMARY ==========")
print(f"Total images: {len(df)}")
print(f"Real images: {(df['label'] == 'real').sum()}")
print(f"Fake images: {(df['label'] == 'fake').sum()}")
print(f"Unique videos: {df['video_id'].nunique()}")
print(f"Results directory: {RESULTS}")

print("\nEDA completed successfully.")
