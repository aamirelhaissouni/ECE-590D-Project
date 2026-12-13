import csv
import json
import time
import secrets
import io

import numpy as np
import onnxruntime as ort

from PIL import Image, ImageOps
from flask import Flask, request, jsonify, abort

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

TOKEN = secrets.token_urlsafe(12)

MODELS = {
    "accuracy": "models/onnx/recovered_25_int8.onnx",
    "balanced": "models/onnx/recovered_50_int8.onnx",
    "efficiency": "models/onnx/recovered_75_int8.onnx"
}

with open("models/onnx/classes.json") as f:
    classes = json.load(f)

if isinstance(classes, dict):
    classes = classes["classes"]

assert len(classes) == 111

with open("comic_metadata.csv", encoding="utf-8-sig") as f:
    metadata = {
        row["class_id"]: row
        for row in csv.DictReader(f)
    }

sessions = {}

for mode, path in MODELS.items():
    print("Loading:", mode, flush=True)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry(
        "session.intra_op.allow_spinning", "0"
    )

    session = ort.InferenceSession(
        path,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    sessions[mode] = session

    session.run(None, {
        session.get_inputs()[0].name:
        np.zeros((1, 3, 224, 224), dtype=np.float32)
    })

mean = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)
std = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

HTML = """
<!DOCTYPE html>
<html>
<head>
<meta name="viewport"
 content="width=device-width, initial-scale=1">
<title>ComicScan AI</title>

<style>
* { box-sizing: border-box; }
body {
    background: #10141c;
    color: white;
    font-family: Arial, sans-serif;
    max-width: 550px;
    margin: auto;
    padding: 22px;
}
h1 { color: #62dfaa; }
p { line-height: 1.5; }
.panel {
    background: #1b2432;
    padding: 20px;
    border-radius: 14px;
    margin: 16px 0;
}
select, input, button {
    width: 100%;
    margin: 10px 0;
    padding: 14px;
    border-radius: 8px;
    font-size: 16px;
}
button {
    background: #62dfaa;
    color: #102019;
    border: none;
    font-weight: bold;
}
button:disabled { opacity: 0.5; }
img {
    width: 100%;
    max-height: 350px;
    object-fit: contain;
    border-radius: 8px;
}
#title { color: #62dfaa; }
#status { color: #aebed0; }
</style>
</head>

<body>

<h1>ComicScan AI</h1>
<p>Raspberry Pi 5 | Edge Machine Learning</p>

<div class="panel">

<label>Model mode</label>

<select id="mode">
<option value="accuracy">Accuracy - 25% INT8</option>
<option value="balanced">Balanced - 50% INT8</option>
<option value="efficiency">Efficiency - 75% INT8</option>
</select>

<p>Fill the photograph with the comic cover.</p>

<input id="photo" type="file"
 accept="image/*" capture="environment">

<img id="preview" hidden>

<button id="scan" onclick="scanComic()">
Scan Comic
</button>

<p id="status"></p>
</div>

<div class="panel" id="result" hidden>
<h2 id="title"></h2>
<p id="publisher"></p>
<p id="confidence"></p>
<p id="latency"></p>
<p id="total"></p>

<h3>Synopsis</h3>
<p id="synopsis"></p>

<h3>Top 3 predictions</h3>
<p id="top3" style="white-space:pre-line"></p>
</div>

<script>
const photo = document.getElementById("photo");
const preview = document.getElementById("preview");

let previewURL;

photo.onchange = () => {
    if (photo.files.length) {
        if (previewURL) URL.revokeObjectURL(previewURL);
        previewURL = URL.createObjectURL(photo.files[0]);
        preview.src = previewURL;
        preview.hidden = false;
        document.getElementById("result").hidden = true;
    }
};

function show(id, value) {
    document.getElementById(id).textContent = value;
}

async function scanComic() {
    if (!photo.files.length) {
        show("status", "Take a photo first.");
        return;
    }

    const button = document.getElementById("scan");
    button.disabled = true;

    show("status", "Running inference on Raspberry Pi...");
    document.getElementById("result").hidden = true;

    const data = new FormData();
    data.append("image", photo.files[0]);
    data.append("mode",
        document.getElementById("mode").value);

    const start = performance.now();

    try {
        const response = await fetch(location.pathname, {
            method: "POST",
            body: data
        });

        if (!response.ok) {
            throw new Error("Scan failed. Try a JPEG photo.");
        }

        const r = await response.json();
        const elapsed = performance.now() - start;

        show("title", r.title +
            (r.issue ? " #" + r.issue : ""));

        show("publisher", "Publisher: " + r.publisher);

        show("confidence",
            "Confidence: " + r.confidence.toFixed(2) + "%");

        show("latency",
            "Pi inference: " + r.latency.toFixed(2) + " ms");

        show("total",
            "Request-to-result: " + elapsed.toFixed(2) + " ms");

        show("synopsis", r.synopsis);

        show("top3", r.top3.map(x =>
            x.title + ": " + x.confidence.toFixed(2) + "%"
        ).join("\\n"));

        document.getElementById("result").hidden = false;
        show("status", "Scan complete.");

    } catch (e) {
        show("status", e.message);
    } finally {
        button.disabled = false;
    }
}
</script>
</body>
</html>
"""

@app.route("/scan/<token>", methods=["GET", "POST"])
def scan(token):
    if not secrets.compare_digest(token, TOKEN):
        abort(404)

    if request.method == "GET":
        return HTML

    start = time.perf_counter()

    mode = request.form.get("mode", "accuracy")
    if mode not in sessions:
        abort(400)

    if "image" not in request.files:
        abort(400)

    try:
        raw = request.files["image"].read()
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image = image.resize(
            (224, 224), Image.Resampling.BILINEAR
        )
    except (OSError, ValueError):
        abort(400)

    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - mean) / std
    x = np.ascontiguousarray(
        x.transpose(2, 0, 1)[None]
    )

    session = sessions[mode]

    t0 = time.perf_counter()

    logits = session.run(None, {
        session.get_inputs()[0].name: x
    })[0][0]

    latency = (time.perf_counter() - t0) * 1000

    probs = np.exp(logits - np.max(logits))
    probs /= probs.sum()

    top = np.argsort(probs)[-3:][::-1]

    class_id = classes[int(top[0])]
    info = metadata.get(class_id, {})

    top3 = []

    for idx in top:
        cid = classes[int(idx)]
        m = metadata.get(cid, {})
        title = m.get("title") or cid

        if m.get("issue"):
            title += " #" + m["issue"]

        top3.append({
            "title": title,
            "confidence": float(probs[idx] * 100)
        })

    result = {
        "class_id": class_id,
        "title": info.get("title") or class_id,
        "issue": info.get("issue", ""),
        "publisher": info.get("publisher") or "Unknown",
        "synopsis": info.get("synopsis") or "Not added yet.",
        "confidence": float(probs[top[0]] * 100),
        "latency": latency,
        "server_ms": (time.perf_counter()-start)*1000,
        "top3": top3
    }

    print(
        f"{mode} | {class_id} | "
        f"{result['confidence']:.2f}% | "
        f"{latency:.2f} ms",
        flush=True
    )

    return jsonify(result)

print("\nCOMIC SCANNER READY")
print("Loaded classes:", len(classes))
print("Metadata entries:", len(metadata))
print(f"Open: http://172.31.204.92:5000/scan/{TOKEN}")
print()

app.run(host="0.0.0.0", port=5000,
        debug=False, threaded=False)
