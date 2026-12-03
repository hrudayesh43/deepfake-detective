
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import cv2

from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "efficientnet_b0_best.pth"

TEST_CSV = PROJECT_ROOT / "dataset" / "splits" / "test.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "gradcam"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = ["Real", "Fake"]


# ==================================================
# IMAGE TRANSFORM
# Must match the baseline evaluation transform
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

print("Loading EfficientNet-B0...")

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

print("Model loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])


# ==================================================
# SELECT A TEST IMAGE
# ==================================================

test_df = pd.read_csv(TEST_CSV)

# Fixed seed ensures reproducible sample selection.
sample = test_df.sample(n=1, random_state=42).iloc[0]

image_path = PROJECT_ROOT / Path(sample["image_path"])

actual_label = str(sample["label"]).lower()

print("\nSelected test image:", image_path.name)
print("Actual class:", actual_label)


# ==================================================
# LOAD IMAGE
# ==================================================

original_image = Image.open(image_path).convert("RGB")

resized_image = original_image.resize((224, 224))

input_tensor = transform(original_image).unsqueeze(0)

input_tensor = input_tensor.to(DEVICE)


# ==================================================
# GRAD-CAM
# Target layer: Final EfficientNet feature block
# ==================================================

activations = {}

target_layer = model.features[-1]


def save_activation(module, input, output):
    activations["features"] = output


hook = target_layer.register_forward_hook(save_activation)

model.zero_grad(set_to_none=True)

# Forward pass
outputs = model(input_tensor)

probabilities = torch.softmax(outputs, dim=1)

predicted_class = outputs.argmax(dim=1).item()

predicted_probability = probabilities[0, predicted_class].item()

# Calculate gradients for the predicted class
target_score = outputs[0, predicted_class]

feature_maps = activations["features"]

gradients = torch.autograd.grad(
    outputs=target_score,
    inputs=feature_maps
)[0]

hook.remove()


# ==================================================
# GENERATE CLASS ACTIVATION MAP
# ==================================================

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

# Normalize heatmap
cam_min = cam.min()
cam_max = cam.max()

if cam_max > cam_min:
    cam = (cam - cam_min) / (cam_max - cam_min)
else:
    cam = np.zeros_like(cam)

# Resize to original input dimensions
heatmap = cv2.resize(
    cam,
    (224, 224)
)

heatmap_uint8 = np.uint8(255 * heatmap)

colored_heatmap = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)

colored_heatmap = cv2.cvtColor(
    colored_heatmap,
    cv2.COLOR_BGR2RGB
)


# ==================================================
# OVERLAY HEATMAP
# ==================================================

original_array = np.array(resized_image)

overlay = cv2.addWeighted(
    original_array,
    0.55,
    colored_heatmap,
    0.45,
    0
)


# ==================================================
# SAVE VISUALIZATION
# ==================================================

actual_name = actual_label.capitalize()

predicted_name = CLASS_NAMES[predicted_class]

confidence = predicted_probability * 100

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(original_array)
axes[0].set_title("Original Image")

axes[1].imshow(heatmap, cmap="jet")
axes[1].set_title("Grad-CAM Heatmap")

axes[2].imshow(overlay)
axes[2].set_title("Grad-CAM Overlay")

for axis in axes:
    axis.axis("off")

fig.suptitle(
    f"Actual: {actual_name} | "
    f"Predicted: {predicted_name} | "
    f"Confidence: {confidence:.2f}%",
    fontsize=12
)

plt.tight_layout()

output_path = OUTPUT_DIR / "gradcam_sample.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# PRINT RESULTS
# ==================================================

print("\n" + "=" * 55)
print("DEEPFAKE DETECTIVE - GRAD-CAM RESULTS")
print("=" * 55)

print("Actual class:", actual_name)
print("Predicted class:", predicted_name)
print(f"Prediction confidence: {confidence:.2f}%")

print("\nSaved visualization:")
print(output_path)

print("\nGrad-CAM generation completed successfully!")
