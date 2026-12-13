#!/usr/bin/env python3
"""Group the 212 comic photos by visually reviewed cover identity.
Run from ~/ComicClassifier. Original files are not moved or deleted.
"""
from pathlib import Path
import shutil
import csv

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dataset" / "Comic_Photos"
DEST = ROOT / "dataset" / "grouped"

# Reviewed cover groups, in class-ID order. IDs are not issue numbers.
GROUPS = [
    ['IMG_1311.jpg', 'IMG_1312.jpg', 'IMG_1313.jpg'],
    ['IMG_1314.jpg', 'IMG_1315.jpg', 'IMG_1316.jpg'],
    ['IMG_1329.jpg', 'IMG_1330.jpg', 'IMG_1331.jpg'],
    ['IMG_1332.jpg', 'IMG_1333.jpg', 'IMG_1334.jpg'],
    ['IMG_1335.jpg', 'IMG_1336.jpg', 'IMG_1337.jpg'],
    ['IMG_1338.jpg', 'IMG_1339.jpg', 'IMG_1340.jpg'],
    ['IMG_1341.jpg', 'IMG_1342.jpg', 'IMG_1343.jpg'],
    ['IMG_1345.jpg', 'IMG_1346.jpg', 'IMG_1347.jpg'],
    ['IMG_1348.jpg', 'IMG_1349.jpg', 'IMG_1350.jpg'],
    ['IMG_1351.jpg', 'IMG_1352.jpg', 'IMG_1353.jpg'],
    ['IMG_1354.jpg', 'IMG_1355.jpg', 'IMG_1356.jpg'],
    ['IMG_1357.jpg', 'IMG_1358.jpg', 'IMG_1360.jpg'],
    ['IMG_1361.jpg', 'IMG_1362.jpg', 'IMG_1363.jpg'],
    ['IMG_1364.jpg', 'IMG_1365.jpg', 'IMG_1366.jpg'],
    ['IMG_1367.jpg', 'IMG_1368.jpg', 'IMG_1369.jpg'],
    ['IMG_1370.jpg', 'IMG_1371.jpg', 'IMG_1372.jpg'],
    ['IMG_1373.jpg', 'IMG_1374.jpg', 'IMG_1375.jpg'],
    ['IMG_1376.jpg', 'IMG_1377.jpg', 'IMG_1378.jpg'],
    ['IMG_1379.jpg', 'IMG_1380.jpg', 'IMG_1381.jpg'],
    ['IMG_1382.jpg', 'IMG_1383.jpg', 'IMG_1384.jpg'],
    ['IMG_1385.jpg', 'IMG_1386.jpg', 'IMG_1387.jpg'],
    ['IMG_1388.jpg', 'IMG_1390.jpg', 'IMG_1391.jpg'],
    ['IMG_1392.jpg', 'IMG_1393.jpg', 'IMG_1394.jpg'],
    ['IMG_1395.jpg', 'IMG_1396.jpg', 'IMG_1397.jpg'],
    ['IMG_1398.jpg', 'IMG_1399.jpg', 'IMG_1400.jpg'],
    ['IMG_1401.jpg', 'IMG_1402.jpg', 'IMG_1403.jpg'],
    ['IMG_1404.jpg', 'IMG_1405.jpg', 'IMG_1406.jpg'],
    ['IMG_1407.jpg', 'IMG_1408.jpg', 'IMG_1409.jpg'],
    ['IMG_1410.jpg', 'IMG_1411.jpg', 'IMG_1412.jpg'],
    ['IMG_1413.jpg', 'IMG_1414.jpg', 'IMG_1415.jpg'],
    ['IMG_1416.jpg', 'IMG_1417.jpg', 'IMG_1418.jpg'],
    ['IMG_1419.jpg', 'IMG_1420.jpg', 'IMG_1421.jpg'],
    ['IMG_1422.jpg', 'IMG_1423.jpg', 'IMG_1424.jpg'],
    ['IMG_1425.jpg', 'IMG_1426.jpg', 'IMG_1427.jpg'],
    ['IMG_1428.jpg', 'IMG_1429.jpg', 'IMG_1430.jpg'],
    ['IMG_8920.jpg', 'IMG_8921.jpg', 'IMG_8922.jpg', 'IMG_8923.jpg'],
    ['IMG_8924.jpg', 'IMG_8925.jpg', 'IMG_8926.jpg'],
    ['IMG_8927.jpg', 'IMG_8928.jpg', 'IMG_8929.jpg'],
    ['IMG_8930.jpg', 'IMG_8931.jpg', 'IMG_8932.jpg'],
    ['IMG_8933.jpg', 'IMG_8934.jpg', 'IMG_8935.jpg'],
    ['IMG_8936.jpg', 'IMG_8937.jpg', 'IMG_8938.jpg'],
    ['IMG_8939.jpg', 'IMG_8940.jpg', 'IMG_8941.jpg'],
    ['IMG_8942.jpg', 'IMG_8943.jpg', 'IMG_8944.jpg'],
    ['IMG_8945.jpg', 'IMG_8946.jpg', 'IMG_8947.jpg'],
    ['IMG_8948.jpg', 'IMG_8949.jpg', 'IMG_8950.jpg'],
    ['IMG_8951.jpg', 'IMG_8952.jpg', 'IMG_8953.jpg'],
    ['IMG_8954.jpg', 'IMG_8955.jpg', 'IMG_8956.jpg'],
    ['IMG_8957.jpg', 'IMG_8958.jpg', 'IMG_8959.jpg', 'IMG_8960.jpg'],
    ['IMG_8961.jpg', 'IMG_8962.jpg', 'IMG_8963.jpg'],
    ['IMG_8964.jpg', 'IMG_8965.jpg', 'IMG_8966.jpg'],
    ['IMG_8967.jpg', 'IMG_8968.jpg', 'IMG_8969.jpg'],
    ['IMG_8970.jpg', 'IMG_8971.jpg', 'IMG_8972.jpg'],
    ['IMG_8973.jpg', 'IMG_8974.jpg', 'IMG_8975.jpg', 'IMG_8976.jpg'],
    ['IMG_8977.jpg', 'IMG_8978.jpg', 'IMG_8979.jpg'],
    ['IMG_8980.jpg', 'IMG_8981.jpg', 'IMG_8982.jpg'],
    ['IMG_8983.jpg', 'IMG_8984.jpg', 'IMG_8985.jpg'],
    ['IMG_8986.jpg', 'IMG_8987.jpg', 'IMG_8988.jpg'],
    ['IMG_8989.jpg', 'IMG_8990.jpg', 'IMG_8991.jpg'],
    ['IMG_8992.jpg', 'IMG_8993.jpg', 'IMG_8994.jpg', 'IMG_8995.jpg'],
    ['IMG_8996.jpg', 'IMG_8997.jpg', 'IMG_8998.jpg'],
    ['IMG_8999.jpg', 'IMG_9001.jpg', 'IMG_9002.jpg'],
    ['IMG_9003.jpg', 'IMG_9004.jpg', 'IMG_9005.jpg', 'IMG_9006.jpg'],
    ['IMG_9007.jpg', 'IMG_9008.jpg', 'IMG_9009.jpg'],
    ['IMG_9010.jpg', 'IMG_9011.jpg', 'IMG_9012.jpg'],
    ['IMG_9013.jpg', 'IMG_9014.jpg', 'IMG_9015.jpg'],
    ['IMG_9016.jpg', 'IMG_9017.jpg', 'IMG_9018.jpg'],
    ['IMG_9019.jpg', 'IMG_9020.jpg', 'IMG_9021.jpg'],
    ['IMG_9022.jpg', 'IMG_9023.jpg', 'IMG_9024.jpg'],
    ['IMG_9025.jpg', 'IMG_9026.jpg', 'IMG_9027.jpg'],
]


def main():
    expected = {name for group in GROUPS for name in group}
    actual = {p.name for p in SOURCE.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"}
    if expected != actual:
        raise SystemExit(f"Dataset mismatch. Missing: {sorted(expected-actual)}; extra: {sorted(actual-expected)}")
    if DEST.exists():
        raise SystemExit(f"{DEST} already exists; refusing to overwrite it.")
    DEST.mkdir(parents=True)
    rows = []
    for i, group in enumerate(GROUPS, 1):
        label = f"comic_{i:03d}"
        folder = DEST / label
        folder.mkdir()
        for name in group:
            shutil.copy2(SOURCE / name, folder / name)
            rows.append((label, name))
    with (ROOT / "comic_labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "filename"])
        writer.writerows(rows)
    print(f"Classes: {len(GROUPS)}")
    print(f"Photos: {len(rows)}")
    print(f"Grouped dataset: {DEST}")
    print("Class mapping: comic_labels.csv")

if __name__ == "__main__":
    main()
