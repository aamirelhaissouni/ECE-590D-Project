
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import json
import time
import sys

MODEL_PATH = "models/onnx/recovered_50_int8.onnx"

# Load comic classes
with open("models/onnx/classes.json") as f:
    classes = json.load(f)

if isinstance(classes, dict):
    classes = classes["classes"]

# LOCAL COMIC METADATA
import csv
from pathlib import Path

with (Path(__file__).resolve().parent / "comic_metadata.csv").open(
    encoding="utf-8", newline=""
) as f:
    metadata = {row["class_id"]: row for row in csv.DictReader(f)}


def comic_title(label):
    row = metadata.get(label, {})
    title = row.get("title") or label
    issue = row.get("issue", "")
    return f"{title} #{issue}" if issue else title


def show_metadata(label):
    row = metadata.get(label, {})
    print("Title:", comic_title(label))
    print("Publisher:", row.get("publisher") or "Not verified")
    print("Item type:", row.get("item_type") or "Unknown")
    print("Synopsis:", row.get("synopsis") or "Not added yet")


# Load optimized neural network
session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

mean = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)


def preprocess(image):

    image = image.convert("RGB")
    image = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    image = np.asarray(
        image, dtype=np.float32
    ) / 255.0

    image = (image - mean) / std

    image = image.transpose(2, 0, 1)

    return np.ascontiguousarray(
        image[np.newaxis, ...]
    )


def predict(image):

    tensor = preprocess(image)

    start = time.perf_counter()

    logits = session.run(
        None, {input_name: tensor}
    )[0][0]

    elapsed = time.perf_counter() - start

    probabilities = np.exp(
        logits - np.max(logits)
    )

    probabilities /= probabilities.sum()

    top3 = np.argsort(probabilities)[-3:][::-1]

    print("\n--- Comic prediction ---")

    for index in top3:
        print(
            f"{classes[index]}: "
            f"{probabilities[index]*100:.2f}%"
        )

    print(f"Inference time: {elapsed*1000:.2f} ms")

    best = top3[0]

    show_metadata(classes[best])

    return (
        classes[best],
        probabilities[best] * 100
    )


# Allow prediction from an existing image
if len(sys.argv) > 1:

    predict(Image.open(sys.argv[1]))
    sys.exit(0)



# Open MacBook camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open camera")

print("Comic Scanner Ready")
print("Align cover inside green box")
print("SPACE: Scan comic")
print("Q: Quit")

result = "Align comic and press SPACE"

while True:

    ret, frame = camera.read()

    if not ret:
        break

    h, w = frame.shape[:2]

    # Region of interest
    roi_h = int(h * 0.85)
    roi_w = int(roi_h * 0.65)

    x1 = (w - roi_w) // 2
    y1 = (h - roi_h) // 2
    x2 = x1 + roi_w
    y2 = y1 + roi_h

    crop = frame[y1:y2, x1:x2].copy()

    # Darken background outside scanning area
    display = (frame * 0.35).astype(np.uint8)
    display[y1:y2, x1:x2] = crop

    cv2.rectangle(
        display,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    cv2.putText(
        display,
        result,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("Comic Scanner", display)

    key = cv2.waitKey(1) & 0xFF

    if key == 32:

        cv2.imwrite("results/last_capture.jpg", crop)

        rgb = cv2.cvtColor(
            crop, cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)

        label, confidence = predict(image)

        result = f"{comic_title(label)}: {confidence:.1f}%"

        cv2.imshow("CNN Input", crop)

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
