#!/usr/bin/env python3
"""Add local metadata lookup to the existing ROI-enabled scanner."""
from pathlib import Path
import csv
import json
import ast
import shutil

root = Path(__file__).resolve().parent
scanner = root / 'scanner.py'
metadata_path = root / 'comic_metadata.csv'
with metadata_path.open(encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))
with (root / 'models/onnx/classes.json').open() as f:
    classes = json.load(f)
if isinstance(classes, dict):
    classes = classes['classes']
if len(rows) != len(classes) or {r['class_id'] for r in rows} != set(classes):
    raise SystemExit('Metadata does not match the trained model classes.')
code = scanner.read_text()
if '# LOCAL COMIC METADATA' in code:
    raise SystemExit('Metadata already integrated; no changes made.')
marker = '# Load optimized neural network'
old_return = '''    return (
        classes[best],
        probabilities[best] * 100
    )'''
old_overlay = '        result = f"{label}: {confidence:.1f}%"'
if not all(s in code for s in (marker, old_return, old_overlay)):
    raise SystemExit('Scanner differs from expected ROI version; no changes made.')
insert = '''# LOCAL COMIC METADATA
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


'''
code = code.replace(marker, insert + marker, 1)
code = code.replace(old_return, '    show_metadata(classes[best])\n\n' + old_return, 1)
code = code.replace(old_overlay, '        result = f"{comic_title(label)}: {confidence:.1f}%"', 1)
ast.parse(code)
backup = root / 'scanner_before_metadata.py'
if backup.exists():
    raise SystemExit('Backup already exists; no changes made.')
shutil.copy2(scanner, backup)
scanner.write_text(code)
print(f'Metadata linked: {len(rows)} classes')
print('Scanner updated. Backup:', backup.name)
