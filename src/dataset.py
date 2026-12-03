
from pathlib import Path
import io
import random

import pandas as pd
import torch

from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_SIZE = 224
BATCH_SIZE = 16


# =====================================================
# COMPRESSION-AWARE AUGMENTATION
# =====================================================

class CompressionAugmentation:
    """
    Simulates image degradation using JPEG compression
    and mild Gaussian blur.
    """

    def __call__(self, image):

        # Random JPEG compression
        if random.random() < 0.5:

            quality = random.randint(40, 90)

            buffer = io.BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=quality
            )

            buffer.seek(0)

            image = Image.open(buffer).convert("RGB")

        # Mild Gaussian blur
        if random.random() < 0.2:

            radius = random.uniform(0.1, 1.0)

            image = image.filter(
                ImageFilter.GaussianBlur(radius=radius)
            )

        return image


# =====================================================
# TRAINING TRANSFORMATIONS
# =====================================================

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    CompressionAugmentation(),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=10),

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


# =====================================================
# VALIDATION AND TEST TRANSFORMATIONS
# =====================================================

# No random augmentation during validation or testing.

eval_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# =====================================================
# DEEPFAKE DATASET CLASS
# =====================================================

class DeepfakeDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        self.data = pd.read_csv(csv_file)

        self.transform = transform

        self.label_map = {
            "real": 0,
            "fake": 1
        }

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = PROJECT_ROOT / row["image_path"]

        image = Image.open(image_path).convert("RGB")

        label = self.label_map[row["label"]]

        if self.transform:

            image = self.transform(image)

        return (
            image,
            torch.tensor(label, dtype=torch.long)
        )


# =====================================================
# CREATE DATALOADERS
# =====================================================

def create_dataloaders():

    train_dataset = DeepfakeDataset(

        PROJECT_ROOT / "dataset/splits/train.csv",

        transform=train_transform

    )

    validation_dataset = DeepfakeDataset(

        PROJECT_ROOT / "dataset/splits/validation.csv",

        transform=eval_transform

    )

    test_dataset = DeepfakeDataset(

        PROJECT_ROOT / "dataset/splits/test.csv",

        transform=eval_transform

    )


    # Training DataLoader

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=0,

        pin_memory=torch.cuda.is_available()

    )


    # Validation DataLoader

    validation_loader = DataLoader(

        validation_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,

        pin_memory=torch.cuda.is_available()

    )


    # Testing DataLoader

    test_loader = DataLoader(

        test_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,

        pin_memory=torch.cuda.is_available()

    )


    return (
        train_loader,
        validation_loader,
        test_loader
    )


# =====================================================
# MODULE VERIFICATION
# =====================================================

if __name__ == "__main__":

    print("DeepFake Detective Dataset Module")

    print("-" * 45)

    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    print("CUDA available:", torch.cuda.is_available())

    train_loader, val_loader, test_loader = create_dataloaders()

    for name, loader in [
        ("Training", train_loader),
        ("Validation", val_loader),
        ("Testing", test_loader)
    ]:

        images, labels = next(iter(loader))

        print(f"\n{name}:")

        print("Batch shape:", images.shape)

        print("Labels shape:", labels.shape)

        print("Image dtype:", images.dtype)

    print("\nDataset module verified successfully!")
