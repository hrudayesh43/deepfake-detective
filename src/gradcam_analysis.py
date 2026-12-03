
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

OUTPUT_DIR = PROJECT_ROOT / "results" / "gradcam_analysis"

MAX_IMAGES_PER_CATEGORY = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = {
    0: "Real",
    1: "Fake"
}

CATEGORIES = {
    (0, 0): "correct_real",
    (1, 1): "correct_fake",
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
print("DEEPFAKE DETECTIVE - GRAD-CAM ANALYSIS")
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

print("Checkpoint loaded.")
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

for category in CATEGORIES.values():
    (OUTPUT_DIR / category).mkdir(
        parents=True,
        exist_ok=True
    )


# ==================================================
# GRAD-CAM FUNCTION
# ==================================================

def generate_gradcam(image_tensor, target_class):

    activations = {}
    gradients = {}

    target_layer = model.features[-1]

    def forward_hook(module, inputs, output):
        activations["value"] = output

        output.register_hook(
            lambda grad: gradients.update(
                {"value": grad}
            )
        )

    hook = target_layer.register_forward_hook(forward_hook)

    model.zero_grad(set_to_none=True)

    with torch.enable_grad():

        outputs = model(image_tensor)

        score = outputs[0, target_class]

        score.backward()

    hook.remove()

    feature_maps = activations["value"].detach()
    feature_gradients = gradients["value"].detach()

    weights = feature_gradients.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = torch.sum(
        weights * feature_maps,
        dim=1
    ).squeeze(0)

    cam = torch.relu(cam)

    cam = cam.cpu().numpy()

    minimum = cam.min()
    maximum = cam.max()

    if maximum > minimum:
        cam = (cam - minimum) / (maximum - minimum)
    else:
        cam = np.zeros_like(cam)

    cam = np.uint8(255 * cam)

    return cam


# ==================================================
# PROCESS TEST IMAGES
# ==================================================

category_counts = {
    category: 0
    for category in CATEGORIES.values()
}

prediction_records = []

print("\nProcessing test images...")

for index, row in test_df.iterrows():

    actual_class = int(row["target"])

    image_path = PROJECT_ROOT / Path(row["image_path"])

    original_image = Image.open(
        image_path
    ).convert("RGB")

    resized_image = original_image.resize((224, 224))

    image_tensor = transform(original_image).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    # Prediction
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

    category = CATEGORIES.get(
        (actual_class, predicted_class)
    )

    if category is None:
        continue

    if category_counts[category] >= MAX_IMAGES_PER_CATEGORY:
        continue

    print(
        f"\nGenerating Grad-CAM: {image_path.name}"
    )

    # Explain the predicted class
    cam = generate_gradcam(
        image_tensor,
        predicted_class
    )

    heatmap = Image.fromarray(cam).resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.array(heatmap)

    # Apply colour map using Matplotlib
    cmap = plt.get_cmap("jet")

    colored_heatmap = cmap(
        heatmap_array / 255.0
    )[:, :, :3]

    colored_heatmap = np.uint8(
        colored_heatmap * 255
    )

    original_array = np.array(resized_image)

    overlay = (
        0.55 * original_array +
        0.45 * colored_heatmap
    ).clip(0, 255).astype(np.uint8)

    # Save visualization
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    axes[0].imshow(original_array)
    axes[0].set_title("Original Image")

    axes[1].imshow(heatmap_array, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay")

    for axis in axes:
        axis.axis("off")

    actual_name = CLASS_NAMES[actual_class]
    predicted_name = CLASS_NAMES[predicted_class]

    fig.suptitle(
        f"Actual: {actual_name} | "
        f"Predicted: {predicted_name} | "
        f"Confidence: {confidence * 100:.2f}%",
        fontsize=12
    )

    plt.tight_layout()

    category_counts[category] += 1

    output_name = (
        f"{category_counts[category]}_"
        f"{Path(image_path).stem}_gradcam.png"
    )

    output_path = OUTPUT_DIR / category / output_name

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()


# ==================================================
# SAVE PREDICTION SUMMARY
# ==================================================

predictions_df = pd.DataFrame(prediction_records)

predictions_df.to_csv(
    OUTPUT_DIR / "prediction_summary.csv",
    index=False
)


# ==================================================
# PRINT FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("GRAD-CAM ANALYSIS COMPLETED")
print("=" * 60)

print("\nTest prediction categories:")

for category, count in category_counts.items():

    print(f"{category}: {count} visualizations saved")

print("\nTotal test images processed:", len(predictions_df))

print("\nOverall test accuracy:",
      round(predictions_df["correct"].mean() * 100, 2), "%")

print("\nSaved prediction summary:")
print(OUTPUT_DIR / "prediction_summary.csv")

print("\nGrad-CAM output directory:")
print(OUTPUT_DIR)

print("\nAnalysis completed successfully!")
