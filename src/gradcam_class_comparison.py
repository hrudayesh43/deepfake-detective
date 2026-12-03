
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "efficientnet_b0_best.pth"
TEST_CSV = PROJECT_ROOT / "dataset" / "splits" / "test.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "gradcam_class_comparison"
)

MAX_IMAGES_PER_CATEGORY = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = {
    0: "Real",
    1: "Fake"
}

ERROR_CATEGORIES = {
    (1, 0): "fake_predicted_real",
    (0, 1): "real_predicted_fake"
}


# ==================================================
# IMAGE TRANSFORM
# ==================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==================================================
# LOAD MODEL
# ==================================================

print("=" * 60)
print("CLASS-SPECIFIC GRAD-CAM COMPARISON")
print("=" * 60)

print("\nDevice:", DEVICE)
print("Loading baseline checkpoint...")

model = efficientnet_b0(weights=None)

input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, 2)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE)
model.eval()

print("Checkpoint loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])


# ==================================================
# LOAD TEST DATA
# ==================================================

test_df = pd.read_csv(TEST_CSV)

label_map = {
    "real": 0,
    "fake": 1
}

test_df["target"] = (
    test_df["label"].str.lower().map(label_map)
)

if test_df["target"].isna().any():
    raise ValueError("Unexpected labels found in test CSV.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

selected_images = {
    category: []
    for category in ERROR_CATEGORIES.values()
}

prediction_records = []


# ==================================================
# FIND MISCLASSIFIED IMAGES
# ==================================================

print("\nIdentifying misclassified test images...")

for _, row in test_df.iterrows():

    actual_class = int(row["target"])

    image_path = PROJECT_ROOT / Path(row["image_path"])

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        predicted_class = outputs.argmax(dim=1).item()

        confidence = probabilities[
            0, predicted_class
        ].item()

    prediction_records.append({
        "image_path": row["image_path"],
        "actual_class": CLASS_NAMES[actual_class],
        "predicted_class": CLASS_NAMES[predicted_class],
        "confidence": confidence,
        "correct": actual_class == predicted_class
    })

    category = ERROR_CATEGORIES.get(
        (actual_class, predicted_class)
    )

    if category is not None:
        if len(selected_images[category]) < MAX_IMAGES_PER_CATEGORY:
            selected_images[category].append(row.copy())


# ==================================================
# GRAD-CAM FUNCTION
# ==================================================

def generate_class_gradcams(image_tensor):

    activations = {}

    target_layer = model.features[-1]

    def forward_hook(module, inputs, output):
        activations["features"] = output

    hook = target_layer.register_forward_hook(forward_hook)

    model.zero_grad(set_to_none=True)

    with torch.enable_grad():

        outputs = model(image_tensor)

        feature_maps = activations["features"]

        class_maps = {}

        # Generate one map for each class using the same forward pass.
        for target_class in [0, 1]:

            gradients = torch.autograd.grad(
                outputs=outputs[0, target_class],
                inputs=feature_maps,
                retain_graph=(target_class == 0)
            )[0]

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.sum(
                weights * feature_maps,
                dim=1
            ).squeeze(0)

            cam = torch.relu(cam)

            cam = cam.detach().cpu().numpy()

            minimum = cam.min()
            maximum = cam.max()

            if maximum > minimum:
                cam = (cam - minimum) / (maximum - minimum)
            else:
                cam = np.zeros_like(cam)

            class_maps[target_class] = cam

    hook.remove()

    return outputs.detach(), class_maps


# ==================================================
# CREATE VISUALIZATION
# ==================================================

def create_visualization(row, category):

    image_path = PROJECT_ROOT / Path(row["image_path"])

    original_image = Image.open(
        image_path
    ).convert("RGB").resize((224, 224))

    image_tensor = transform(
        Image.open(image_path).convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    outputs, class_maps = generate_class_gradcams(
        image_tensor
    )

    probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_class = outputs.argmax(dim=1).item()
    actual_class = int(row["target"])

    confidence = probabilities[predicted_class].item() * 100

    original_array = np.array(original_image)

    fig, axes = plt.subplots(
        1, 5,
        figsize=(21, 5)
    )

    axes[0].imshow(original_array)
    axes[0].set_title("Original Image")

    cmap = plt.get_cmap("jet")

    for class_id in [0, 1]:

        heatmap = class_maps[class_id]

        heatmap_image = Image.fromarray(
            np.uint8(heatmap * 255)
        ).resize(
            (224, 224),
            Image.Resampling.BILINEAR
        )

        heatmap_array = np.array(heatmap_image)

        colored_heatmap = cmap(
            heatmap_array / 255.0
        )[:, :, :3]

        colored_heatmap = np.uint8(
            colored_heatmap * 255
        )

        overlay = (
            0.55 * original_array +
            0.45 * colored_heatmap
        ).clip(0, 255).astype(np.uint8)

        start = 1 if class_id == 0 else 3

        axes[start].imshow(
            heatmap_array,
            cmap="jet"
        )

        axes[start].set_title(
            f"{CLASS_NAMES[class_id]} Class Heatmap"
        )

        axes[start + 1].imshow(overlay)

        axes[start + 1].set_title(
            f"{CLASS_NAMES[class_id]} Class Overlay"
        )

    for axis in axes:
        axis.axis("off")

    fig.suptitle(
        f"Actual: {CLASS_NAMES[actual_class]} | "
        f"Predicted: {CLASS_NAMES[predicted_class]} | "
        f"Confidence: {confidence:.2f}%",
        fontsize=13
    )

    plt.tight_layout()

    category_dir = OUTPUT_DIR / category
    category_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        category_dir
        / f"{image_path.stem}_class_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path.name)


# ==================================================
# GENERATE CLASS-SPECIFIC EXPLANATIONS
# ==================================================

print("\nGenerating class-specific heatmaps...")

for category, rows in selected_images.items():

    print("\n" + "-" * 50)
    print("CATEGORY:", category)
    print("Selected images:", len(rows))

    for row in rows:
        create_visualization(row, category)


# ==================================================
# SAVE PREDICTION SUMMARY
# ==================================================

predictions_df = pd.DataFrame(prediction_records)

predictions_df.to_csv(
    OUTPUT_DIR / "prediction_summary.csv",
    index=False
)


# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("CLASS-SPECIFIC GRAD-CAM COMPLETED")
print("=" * 60)

for category, rows in selected_images.items():
    print(f"{category}: {len(rows)} comparisons")

print("\nTotal test images:", len(predictions_df))

print(
    "Baseline accuracy:",
    round(predictions_df["correct"].mean() * 100, 2),
    "%"
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nAnalysis completed successfully!")
