
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, Subset
from pathlib import Path
import json
import sys
import random

torch.manual_seed(42)
random.seed(42)

RATIO = int(sys.argv[1]) if len(sys.argv) > 1 else 25
EPOCHS = 20
TEMPERATURE = 2.0
ALPHA = 0.5

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", device)

# Load teacher and student checkpoints
teacher_ckpt = torch.load(
    "models/finetuned_resnet18.pth",
    map_location="cpu"
)

student_ckpt = torch.load(
    f"models/pruned_{RATIO}.pth",
    map_location="cpu"
)

classes = teacher_ckpt["classes"]
assert classes == student_ckpt["classes"]

# Original teacher model
teacher = models.resnet18(weights=None)
teacher.fc = nn.Linear(512, len(classes))

teacher.load_state_dict(
    teacher_ckpt["model_state_dict"]
)

teacher = teacher.to(device)
teacher.eval()

for param in teacher.parameters():
    param.requires_grad = False

# Reconstruct the smaller student model
student = models.resnet18(weights=None)
student.fc = nn.Linear(512, len(classes))

for name, channels in student_ckpt["channel_config"].items():

    block = student.get_submodule(name)

    c1 = block.conv1
    c2 = block.conv2

    block.conv1 = nn.Conv2d(
        c1.in_channels,
        channels,
        kernel_size=c1.kernel_size,
        stride=c1.stride,
        padding=c1.padding,
        bias=False
    )

    block.bn1 = nn.BatchNorm2d(channels)

    block.conv2 = nn.Conv2d(
        channels,
        c2.out_channels,
        kernel_size=c2.kernel_size,
        stride=c2.stride,
        padding=c2.padding,
        bias=False
    )

student.load_state_dict(
    student_ckpt["model_state_dict"]
)

student = student.to(device)

# Image preprocessing
normalize = transforms.Normalize(
    [0.485, 0.456, 0.406],
    [0.229, 0.224, 0.225]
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

train_data = datasets.ImageFolder(
    "dataset/grouped", transform=train_transform
)

val_data = datasets.ImageFolder(
    "dataset/grouped", transform=val_transform
)

assert train_data.classes == classes
assert val_data.classes == classes

# Reuse the original dataset split
with open("results/dataset_split.json") as f:
    split = json.load(f)

path_to_index = {
    str(Path(path).resolve()): i
    for i, (path, _) in enumerate(train_data.samples)
}

train_indices = [
    path_to_index[str(Path(p).resolve())]
    for p in split["train"]
]

val_indices = [
    path_to_index[str(Path(p).resolve())]
    for p in split["validation"]
]

train_loader = DataLoader(
    Subset(train_data, train_indices),
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    Subset(val_data, val_indices),
    batch_size=16,
    shuffle=False
)

# Train remaining student parameters
optimizer = torch.optim.Adam(
    student.parameters(),
    lr=0.0003,
    weight_decay=0.0001
)

@torch.no_grad()
def evaluate():
    student.eval()
    correct = 0
    total = 0

    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = student(images)

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

    return 100 * correct / total


def save_model(accuracy, epoch):

    torch.save({
        "model_state_dict": {
            k: v.detach().cpu()
            for k, v in student.state_dict().items()
        },
        "classes": classes,
        "num_classes": len(classes),
        "pruning_ratio": student_ckpt["pruning_ratio"],
        "channel_config": student_ckpt["channel_config"],
        "accuracy": accuracy,
        "epoch": epoch
    }, f"models/recovered_{RATIO}.pth")


best_accuracy = evaluate()
history = []

print(f"Pruning ratio: {RATIO}%")
print(f"Initial accuracy: {best_accuracy:.2f}%")

save_model(best_accuracy, 0)

# Training with knowledge distillation
for epoch in range(EPOCHS):

    student.train()

    correct = 0
    total = 0
    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.no_grad():
            teacher_logits = teacher(images)

        student_logits = student(images)

        classification_loss = F.cross_entropy(
            student_logits, labels
        )

        distillation_loss = F.kl_div(
            F.log_softmax(
                student_logits / TEMPERATURE, dim=1
            ),
            F.softmax(
                teacher_logits / TEMPERATURE, dim=1
            ),
            reduction="batchmean"
        ) * TEMPERATURE ** 2

        loss = (
            (1 - ALPHA) * classification_loss
            + ALPHA * distillation_loss
        )

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        correct += (
            student_logits.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

    train_acc = 100 * correct / total
    val_acc = evaluate()

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Loss: {running_loss/total:.4f} | "
        f"Train: {train_acc:.2f}% | "
        f"Val: {val_acc:.2f}%"
    )

    history.append({
        "epoch": epoch + 1,
        "loss": running_loss / total,
        "train_accuracy": train_acc,
        "val_accuracy": val_acc
    })

    if val_acc > best_accuracy:
        best_accuracy = val_acc
        save_model(best_accuracy, epoch + 1)

with open(f"results/recovery_{RATIO}.json", "w") as f:
    json.dump(history, f, indent=2)

print("\nRecovery complete")
print(f"Best validation accuracy: {best_accuracy:.2f}%")
print(f"Saved: models/recovered_{RATIO}.pth")

