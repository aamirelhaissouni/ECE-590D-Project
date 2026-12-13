
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import json
import sys

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

checkpoint = torch.load(
    "models/finetuned_resnet18.pth",
    map_location="cpu"
)

classes = checkpoint["classes"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(512, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

@torch.no_grad()
def predict(path):
    image = Image.open(path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    output = model(image)
    probabilities = torch.softmax(output, dim=1)
    confidence, index = probabilities.max(1)

    return classes[index.item()], confidence.item()

if len(sys.argv) > 1:
    label, confidence = predict(sys.argv[1])
    print("Predicted comic:", label)
    print(f"Confidence score: {confidence * 100:.2f}%")

else:
    with open("results/dataset_split.json") as f:
        split = json.load(f)

    with open("results/finetuned_split.json") as f:
        finetuned_split = json.load(f)

    assert split == finetuned_split, "Dataset splits differ"

    correct = 0

    for path in split["validation"]:
        actual = Path(path).parent.name
        predicted, confidence = predict(path)

        passed = actual == predicted
        correct += int(passed)

        print(
            f"Actual: {actual} | "
            f"Predicted: {predicted} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    total = len(split["validation"])
    print(f"\nCorrect: {correct}/{total}")
    print(f"Validation accuracy: {100 * correct / total:.2f}%")


