import csv
import json
import time
import re
import sys
import resource
import threading
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image

MODEL = Path(sys.argv[1])
WARMUP = 20
RUNS = 200
POWER_SECONDS = 20
THREADS = 4

process = psutil.Process()

def command(*args):
    return subprocess.check_output(
        args, text=True
    ).strip()

def read_power():
    raw = command("vcgencmd", "pmic_read_adc")

    currents = {}
    voltages = {}

    for line in raw.splitlines():
        match = re.search(
            r"(\S+)_([AV])\s+\w+\(\d+\)=([\d.]+)[AV]",
            line
        )

        if match:
            name, kind, value = match.groups()

            if kind == "A":
                currents[name] = float(value)
            else:
                voltages[name] = float(value)

    common = currents.keys() & voltages.keys()

    if not common:
        raise RuntimeError("No matching PMIC rails")

    return sum(
        currents[k] * voltages[k]
        for k in common
    )

def preprocess(path):
    image = Image.open(path).convert("RGB")
    image = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    x = np.asarray(image, dtype=np.float32) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406], dtype=np.float32
    )
    std = np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )

    x = (x - mean) / std

    return np.ascontiguousarray(
        x.transpose(2, 0, 1)[None]
    )

with open("models/onnx/classes.json") as f:
    classes = json.load(f)

if isinstance(classes, dict):
    classes = classes["classes"]

with open("results/dataset_split.json") as f:
    split = json.load(f)

validation = split.get("val", split.get("validation"))

if validation is None:
    raise RuntimeError(
        f"Validation key not found: {list(split)}"
    )

paths = [
    Path("grouped").joinpath(*Path(p).parts[-2:])
    for p in validation
]

assert len(paths) == 111
assert len(set(paths)) == 111
assert all(p.exists() for p in paths)

options = ort.SessionOptions()
options.intra_op_num_threads = THREADS
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.add_session_config_entry(
    "session.intra_op.allow_spinning", "0"
)

temp_before = command("vcgencmd", "measure_temp")
throttle_before = command("vcgencmd", "get_throttled")

session = ort.InferenceSession(
    str(MODEL),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

x = preprocess(paths[0])

def infer(x):
    return session.run(None, {input_name: x})[0]

print(f"\nBENCHMARKING: {MODEL.name}", flush=True)

# 1. Warm-up

for _ in range(WARMUP):
    infer(x)

# 2. Model-loaded idle power

time.sleep(5)

idle_samples = []

for _ in range(20):
    idle_samples.append(read_power())
    time.sleep(0.25)

idle_power = np.mean(idle_samples)

# 3. Latency and throughput

latencies = []

cpu_start = process.cpu_times()
start = time.perf_counter()

for _ in range(RUNS):
    t0 = time.perf_counter()
    infer(x)
    latencies.append(
        (time.perf_counter() - t0) * 1000
    )

elapsed = time.perf_counter() - start
cpu_end = process.cpu_times()

cpu_seconds = (
    cpu_end.user + cpu_end.system
    - cpu_start.user - cpu_start.system
)

cpu_percent = (
    cpu_seconds / elapsed
    / psutil.cpu_count() * 100
)

throughput = RUNS / elapsed

def read_memory_mb(key):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024 / 1e6
    raise RuntimeError(f"Missing memory metric: {key}")

rss_mb = read_memory_mb("VmRSS")

# 4. Sustained power measurement

power_samples = []
stop = threading.Event()

def sample_power():
    while not stop.is_set():
        power_samples.append(read_power())
        stop.wait(0.25)

sampler = threading.Thread(
    target=sample_power, daemon=True
)

sampler.start()

count = 0
start = time.perf_counter()

try:
    while time.perf_counter() - start < POWER_SECONDS:
        infer(x)
        count += 1
finally:
    duration = time.perf_counter() - start
    stop.set()
    sampler.join()

if not power_samples:
    raise RuntimeError("Power sampling failed")

avg_power = np.mean(power_samples)
peak_power = np.max(power_samples)

energy_mj = avg_power * duration / count * 1000

extra_energy_mj = (
    (avg_power - idle_power)
    * duration / count * 1000
)

peak_ram_mb = read_memory_mb("VmHWM")

# 5. Validation accuracy

correct = 0

for path in paths:
    output = infer(preprocess(path))
    prediction = classes[int(np.argmax(output))]

    if prediction == path.parent.name:
        correct += 1

accuracy = 100 * correct / len(paths)

temp_after = command("vcgencmd", "measure_temp")
throttle_after = command("vcgencmd", "get_throttled")

# 6. Save experimental results

result = {
    "model": MODEL.name,
    "size_mb": MODEL.stat().st_size / 1e6,
    "validation_accuracy_pct": accuracy,
    "correct": correct,
    "validation_images": len(paths),
    "mean_latency_ms": np.mean(latencies),
    "median_latency_ms": np.median(latencies),
    "p95_latency_ms": np.percentile(latencies, 95),
    "throughput_images_sec": throughput,
    "rss_mb": rss_mb,
    "peak_ram_mb": peak_ram_mb,
    "cpu_percent_total_capacity": cpu_percent,
    "idle_rail_power_w": idle_power,
    "mean_rail_power_w": avg_power,
    "peak_sampled_rail_power_w": peak_power,
    "rail_energy_mj_per_inference": energy_mj,
    "above_idle_energy_mj": extra_energy_mj,
    "power_samples": len(power_samples),
    "power_test_inferences": count,
    "power_test_seconds": duration,
    "threads": THREADS,
    "temp_before": temp_before,
    "temp_after": temp_after,
    "throttle_before": throttle_before,
    "throttle_after": throttle_after
}

output_path = Path("results/pi_benchmark_111.csv")

with output_path.open("a", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=result.keys()
    )

    if f.tell() == 0:
        writer.writeheader()

    writer.writerow(result)

print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("-" * 45)
print("RESULTS SAVED:", output_path)
