import csv 
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANN_DIR = ROOT / "data" / "InsPLAD-det" / "annotations"
SEED = 42
N_TEST_TOWERS = 25

def load(split):
    with open(ANN_DIR / f"instances_{split}.json") as f:
        return json.load(f)

def tower_id(file_name):
    return file_name.split("_DJI")[0]

train, val = load("train"), load("val")
train_towers = {tower_id(i["file_name"]) for i in train["images"]}


towers = sorted(train_towers)
test_towers = set(random.Random(SEED).sample(towers, N_TEST_TOWERS))

rows = []
seen = set ()
for img in train["images"]:
    name = img ["file_name"]
    if name in seen:
        continue 
    seen.add(name)
    rows.append([name, "test" if tower_id (name) in test_towers else "train"])
for img in val["images"]:
    name = img["file_name"]
    if name in seen :
        continue
    seen.add(name)
    rows.append([name, "val"])

by_name = defaultdict(list)
for img in train["images"]:
    by_name[img["file_name"]].append(img["id"])

anns_by_img = defaultdict(list)
for a in train ["annotations"]:
    anns_by_img[a["image_id"]].append((a["category_id"], tuple(a["bbox"])))

same = diff = 0
for name, ids in by_name.items():
    if len(ids) > 1:
        sets = [sorted(anns_by_img[i]) for i in ids]
        if all (s == sets[0] for s in sets):
            same += 1
        else:
            diff += 1
print("duplicated images with identical boxes:", same)
print("duplicated images with different boxes:", diff)
print("towers affected:", sorted({tower_id(n) for n, ids in by_name.items() if len(ids) > 1}))
split_of = dict(rows)
assert len(split_of) == len(rows)

cat_names = {c["id"]: c["name"] for c in train["categories"]}
counts = {"train": Counter(), "val": Counter(), "test": Counter()}

for coco in (train, val):
    id_to_file = {i["id"]: i["file_name"] for i in coco["images"]}
    for a in coco["annotations"]:
        
        split_name = split_of [id_to_file[a["image_id"]]]
        counts[split_name][cat_names[a["category_id"]]] +=1

out = ROOT / "splits"
out.mkdir(exist_ok=True)

print (f"{'class':35s} {'train':>6s} {'val':>6s} {'test':>6s}")
for name in cat_names.values():
    print (f"{name:35s} {counts['train'][name]:6d} {counts['val'][name]:6d}{counts['test'][name]:6d}")
print ({s: sum(1 for v in split_of.values() if v == s) for s in ("train", "val","test")})

with open(out / "det_split.csv","w", newline="") as f:
    writer =csv.writer(f)
    writer.writerow(["file_name", "split"])
    writer.writerows(rows)