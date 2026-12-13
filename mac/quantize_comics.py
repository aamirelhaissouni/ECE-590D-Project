"""Export and evaluate comic classifiers; static INT8 PTQ uses training images only."""
import json
import csv
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from onnxruntime.quantization import (
    CalibrationDataReader, QuantFormat, QuantType, quantize_static
)
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
OUT = MODELS / 'onnx'
OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def image_array(path):
    with Image.open(path) as im:
        return transform(im.convert('RGB')).unsqueeze(0).numpy()


def load_model(path):
    ckpt = torch.load(path, map_location='cpu')
    classes = ckpt['classes']
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, len(classes))
    for name, channels in ckpt.get('channel_config', {}).items():
        block = model.get_submodule(name)
        c1, c2 = block.conv1, block.conv2
        block.conv1 = nn.Conv2d(c1.in_channels, channels, c1.kernel_size,
                                stride=c1.stride, padding=c1.padding, bias=False)
        block.bn1 = nn.BatchNorm2d(channels)
        block.conv2 = nn.Conv2d(channels, c2.out_channels, c2.kernel_size,
                                stride=c2.stride, padding=c2.padding, bias=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, classes


class Reader(CalibrationDataReader):
    def __init__(self, arrays):
        self.arrays = arrays
        self.rewind()

    def get_next(self):
        return next(self.iterator, None)

    def rewind(self):
        self.iterator = iter({'image': arr} for arr in self.arrays)


def evaluate(path, validation, class_to_idx):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    correct = sum(int(np.argmax(session.run(None, {'image': arr})[0][0]) == class_to_idx[label])
                  for arr, label in validation)
    return correct, 100 * correct / len(validation)


def main():
    torch.set_num_threads(4)
    split = json.loads((RESULTS / 'dataset_split.json').read_text())
    train = [ROOT / p for p in split['train']]
    val = [ROOT / p for p in split['validation']]
    assert not set(p.resolve() for p in train) & set(p.resolve() for p in val)
    calibration = [image_array(p) for p in train]
    validation = [(image_array(p), p.parent.name) for p in val]
    print(f'Calibration: {len(train)} training images; validation: {len(val)} images', flush=True)
    rows = []
    names = ['finetuned_resnet18', 'recovered_25', 'recovered_50', 'recovered_75']
    expected_classes = None
    for name in names:
        print(f'\n=== {name} ===', flush=True)
        model, classes = load_model(MODELS / f'{name}.pth')
        if expected_classes is None:
            expected_classes = classes
            (OUT / 'classes.json').write_text(json.dumps(classes, indent=2))
        assert expected_classes == classes
        class_to_idx = {c: i for i, c in enumerate(classes)}
        params = sum(p.numel() for p in model.parameters())
        fp32 = OUT / f'{name}_fp32.onnx'
        prepared = OUT / f'{name}_prepared.onnx'
        int8 = OUT / f'{name}_int8.onnx'
        with torch.no_grad():
            torch.onnx.export(model, torch.zeros(1, 3, 224, 224), str(fp32),
                              input_names=['image'], output_names=['logits'],
                              opset_version=17, dynamo=False)
        onnx.checker.check_model(str(fp32))
        correct, accuracy = evaluate(fp32, validation, class_to_idx)
        fp32_mb = fp32.stat().st_size / 1e6
        rows.append(dict(model=name, precision='FP32', parameters=params,
                         size_MB=fp32_mb, correct=correct, validation_accuracy=accuracy))
        print(f'FP32: {correct}/{len(val)} | {accuracy:.2f}% | {fp32_mb:.2f} MB', flush=True)
        # Preprocess before quantization so shape inference and graph optimization
        # happen separately. The FP32 reference remains unchanged.
        quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)
        quantize_static(str(prepared), str(int8), Reader(calibration),
                        quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=True, op_types_to_quantize=['Conv', 'Gemm', 'MatMul'])
        onnx.checker.check_model(str(int8))
        correct, accuracy = evaluate(int8, validation, class_to_idx)
        int8_mb = int8.stat().st_size / 1e6
        rows.append(dict(model=name, precision='INT8', parameters=params,
                         size_MB=int8_mb, correct=correct, validation_accuracy=accuracy))
        print(f'INT8: {correct}/{len(val)} | {accuracy:.2f}% | {int8_mb:.2f} MB', flush=True)
        print(f'File-size reduction vs FP32: {100*(1-int8_mb/fp32_mb):.2f}%', flush=True)
        prepared.unlink()
        with (RESULTS / 'quantization_results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('\nSaved models to', OUT)
    print('Saved results to', RESULTS / 'quantization_results.csv')


if __name__ == '__main__':
    main()
