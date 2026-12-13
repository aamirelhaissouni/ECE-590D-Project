
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset
from collections import defaultdict
from pathlib import Path
import random
import json

# Configuration
SEED = 42
EPOCHS = 15
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)

# Image preprocessing and augmentation
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(15),
    transforms.RandomPerspective(
        distortion_scale=0.2, p=0.5
    ),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2
    ),
    transforms.ToTensor(),
    normalize
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])

# Load dataset
root = "dataset/grouped"

train_data = datasets.ImageFolder(
    root, transform=train_transform
)

val_data = datasets.ImageFolder(
    root, transform=val_transform
)

num_classes = len(train_data.classes)

# Separate photographs by class
class_indices = defaultdict(list)

for idx, (_, label) in enumerate(train_data.samples):
    class_indices[label].append(idx)


with open("results/expanded_split_111.json") as f:
    fixed_split = json.load(f)

sample_index = {
    Path(path).as_posix(): i
    for i, (path, _) in enumerate(train_data.samples)
}

train_indices = [
    sample_index[Path(p).as_posix()]
    for p in fixed_split["train"]
]

val_indices = [
    sample_index[Path(p).as_posix()]
    for p in fixed_split["validation"]
]

assert num_classes == 111
assert len(train_indices) == 227
assert len(val_indices) == 111
assert not set(train_indices) & set(val_indices)

train_loader = DataLoader(
    Subset(train_data, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    Subset(val_data, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Comic classes:", num_classes)
print("Training images:", len(train_indices))
print("Validation images:", len(val_indices))

# Save split for future optimization comparisons
Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

with open("results/finetuned_split.json", "w") as f:
    json.dump({
        "train": [train_data.samples[i][0]
                  for i in train_indices],
        "validation": [val_data.samples[i][0]
                       for i in val_indices]
    }, f, indent=2)

# Load pretrained ResNet18
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace original classifier
model.fc = nn.Linear(
    model.fc.in_features, num_classes
)

checkpoint = torch.load(
    "models/baseline_resnet18.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model_state_dict"])

for param in model.layer4.parameters():
    param.requires_grad = True

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    [
        {"params": model.layer4.parameters(), "lr": 0.00001},
        {"params": model.fc.parameters(), "lr": LEARNING_RATE}
    ],
    lr=LEARNING_RATE
)

best_accuracy = -1.0
history = []

# Training loop
for epoch in range(EPOCHS):

    model.eval()
    model.fc.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

    train_loss = running_loss / total
    train_accuracy = 100 * correct / total

    # Validation
    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            val_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Loss: {train_loss:.4f} | "
        f"Train: {train_accuracy:.2f}% | "
        f"Val: {val_accuracy:.2f}%"
    )

    history.append({
        "epoch": epoch + 1,
        "loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_accuracy": val_accuracy
    })

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "model_state_dict": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },
            "classes": train_data.classes,
            "num_classes": num_classes,
            "accuracy": best_accuracy
        }, "models/finetuned_resnet18.pth")

with open("results/finetuned_history.json", "w") as f:
    json.dump(history, f, indent=2)

print("\nTraining complete")
print(f"Best validation accuracy: {best_accuracy:.2f}%")
print("Model saved: models/finetuned_resnet18.pth")

