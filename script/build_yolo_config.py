import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DET = ROOT / "data" / "InsPLAD-det"
LISTS = DET / "lists"
LISTS.mkdir(exist_ok=True)

split_of = {}
with open(ROOT / "splits" / "det_split.csv", newline="") as f:
    for row in csv.DictReader(f):
        split_of[row["file_name"]] = row["split"]

# 2. Write one list of absolute image paths per split
paths = {"train": [], "val": [], "test": []}
for name, split in split_of.items():
    # train and test images both live in data/.../train; val images live in data/.../val
    folder = "train" if (DET / "train" / name).exists() else "val"
    paths[split].append(str(DET / folder / name))

for split, plist in paths.items():
    (LISTS / f"{split}.txt").write_text("\n".join(sorted(plist)) + "\n")
    print(split, len(plist))

# 3. Write the YOLO dataset YAML
with open(DET / "annotations" / "instances_train.json") as f:
    cats = sorted(json.load(f)["categories"], key=lambda c: c["id"])
names = {i: c["name"] for i, c in enumerate(cats)}

cfg = {
    "path": str(DET),
    "train": "lists/train.txt",
    "val": "lists/val.txt",
    "test": "lists/test.txt",
    "names": names,
}
with open(DET / "insplad.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)