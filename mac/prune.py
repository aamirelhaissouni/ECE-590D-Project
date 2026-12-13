
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torchvision.models.resnet import BasicBlock
from torch.utils.data import DataLoader, Subset

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Load our fine-tuned reference model
checkpoint = torch.load(
    "models/finetuned_resnet18.pth",
    map_location="cpu"
)

classes = checkpoint["classes"]

baseline = models.resnet18(weights=None)
baseline.fc = nn.Linear(512, len(classes))
baseline.load_state_dict(checkpoint["model_state_dict"])
baseline.eval()

# Use the original validation dataset
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    "dataset/grouped",
    transform=transform
)

assert dataset.classes == classes

with open("results/dataset_split.json") as f:
    split = json.load(f)

path_to_index = {
    str(Path(path).resolve()): i
    for i, (path, _) in enumerate(dataset.samples)
}

val_indices = [
    path_to_index[str(Path(path).resolve())]
    for path in split["validation"]
]

val_loader = DataLoader(
    Subset(dataset, val_indices),
    batch_size=16,
    shuffle=False
)

# Evaluate classification accuracy
@torch.no_grad()
def evaluate(model):
    model = model.to(device)
    model.eval()

    correct = 0
    total = 0

    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

    model.cpu()

    return 100 * correct / total


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# Physically prune internal channels
@torch.no_grad()
def prune_model(original, ratio):

    model = copy.deepcopy(original)
    channel_config = {}

    for name, block in list(model.named_modules()):

        if not isinstance(block, BasicBlock):
            continue

        conv1 = block.conv1
        bn1 = block.bn1
        conv2 = block.conv2

        old_channels = conv1.out_channels

        keep_channels = max(
            1, int(old_channels * (1 - ratio))
        )

        # Rank channels by L1 weight magnitude
        importance = conv1.weight.abs().sum(
            dim=(1, 2, 3)
        )

        keep = torch.topk(
            importance, keep_channels
        ).indices.sort().values

        # Smaller first convolution
        new_conv1 = nn.Conv2d(
            conv1.in_channels,
            keep_channels,
            kernel_size=conv1.kernel_size,
            stride=conv1.stride,
            padding=conv1.padding,
            bias=False
        )

        new_conv1.weight.copy_(
            conv1.weight[keep]
        )

        # Smaller batch normalization layer
        new_bn1 = nn.BatchNorm2d(
            keep_channels,
            eps=bn1.eps,
            momentum=bn1.momentum
        )

        new_bn1.weight.copy_(bn1.weight[keep])
        new_bn1.bias.copy_(bn1.bias[keep])

        new_bn1.running_mean.copy_(
            bn1.running_mean[keep]
        )

        new_bn1.running_var.copy_(
            bn1.running_var[keep]
        )

        new_bn1.num_batches_tracked.copy_(
            bn1.num_batches_tracked
        )

        # Reduce input channels of second convolution
        new_conv2 = nn.Conv2d(
            keep_channels,
            conv2.out_channels,
            kernel_size=conv2.kernel_size,
            stride=conv2.stride,
            padding=conv2.padding,
            bias=False
        )

        new_conv2.weight.copy_(
            conv2.weight[:, keep]
        )

        block.conv1 = new_conv1
        block.bn1 = new_bn1
        block.conv2 = new_conv2

        channel_config[name] = keep_channels

    model.eval()

    return model, channel_config


# Evaluate baseline
baseline_params = count_parameters(baseline)
baseline_acc = evaluate(baseline)

results = [{
    "pruning_ratio": 0,
    "parameters": baseline_params,
    "parameter_reduction": 0,
    "validation_accuracy": baseline_acc
}]

print("\nBASELINE MODEL")
print(f"Parameters: {baseline_params:,}")
print(f"Accuracy: {baseline_acc:.2f}%")

# Test multiple pruning ratios
for ratio in [0.25, 0.50, 0.75]:

    print(f"\nPRUNING: {ratio * 100:.0f}%")

    pruned, channel_config = prune_model(
        baseline, ratio
    )

    params = count_parameters(pruned)
    accuracy = evaluate(pruned)

    reduction = 100 * (
        1 - params / baseline_params
    )

    print(f"Parameters: {params:,}")
    print(f"Parameter reduction: {reduction:.2f}%")
    print(f"Validation accuracy: {accuracy:.2f}%")
    print(
        f"Accuracy change: "
        f"{accuracy - baseline_acc:+.2f} percentage points"
    )

    filename = (
        f"models/pruned_{int(ratio * 100)}.pth"
    )

    torch.save({
        "model_state_dict": pruned.state_dict(),
        "classes": classes,
        "num_classes": len(classes),
        "pruning_ratio": ratio,
        "channel_config": channel_config,
        "accuracy": accuracy
    }, filename)

    results.append({
        "pruning_ratio": ratio,
        "parameters": params,
        "parameter_reduction": reduction,
        "validation_accuracy": accuracy
    })

    print("Saved:", filename)

with open("results/pruning_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nStructured pruning complete.")

