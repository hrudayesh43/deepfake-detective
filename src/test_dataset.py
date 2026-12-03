
import torch

from dataset import create_dataloaders

train_loader, val_loader, test_loader = create_dataloaders()

print("Dataset pipeline verification")
print("-" * 40)

for name, loader in [
    ("Training", train_loader),
    ("Validation", val_loader),
    ("Testing", test_loader)
]:
    images, labels = next(iter(loader))

    print(f"\n{name}:")
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    print("Labels:", labels.tolist())
    print("Image tensor dtype:", images.dtype)

print("\nGPU available:", torch.cuda.is_available())
print("Dataset pipeline test completed!")
