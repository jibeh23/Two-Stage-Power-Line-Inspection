import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ANN_DIR = ROOT / "data" / "InsPLAD-det" / "annotations"

def load(split):
    with open(ANN_DIR / f"instances_{split}.json") as f:
        return json.load(f)

train, val = load("train"), load("val")

id_to_img = {img["id"]: img for img in train["images"]}
ratios, widths = [], []
for a in train["annotations"]:
    img = id_to_img[a["image_id"]]
    w, h = img["width"], img["height"]
    bw, bh = a["bbox"][2], a["bbox"][3] # box width , height in pixels
    ratios.append((bw * bh) / ( w * h)) # box area / image area
    widths.append(bw)
    pass
p5, p50, p95 = np.percentile(ratios, [5, 50, 95])
print (f"box area / frame area 5th: {p5:4f}, median: {p50:4f}, 95th: {p95:4f}")
print ("median box width in pixels:", np.median(widths))

for img in train["images"][:10]:
    print(img["file_name"])

def tower_id(file_name):
    return file_name.split("_DJI")[0] 

train_towers = {tower_id(i["file_name"]) for i in train["images"]}
val_towers = {tower_id(i["file_name"]) for i in val["images"]}
print("train towers:", len(train_towers))
print("val towers:", len(val_towers))
print("in BOTH", len(train_towers & val_towers))
