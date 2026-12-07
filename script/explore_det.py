import json 
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

data = Path("data/InsPLAD-det")
ANN = data / "annotations" / "instances_train.json"

# load the JSON

with open(ANN, "r") as f:
    coco = json.load(f)

print("top-level keys:", coco.keys())

# 2 Basic counts

print("Number of images:", len(coco["images"]))
print("Number of annotations:", len(coco["annotations"]))
print("Number of categories:", len(coco["categories"]))

# 3 Peak at examples of each type

print (coco["images"][0])
print (coco["annotations"][0])
print (coco["categories"][0])


# 4 Instances per class
id_to_name = {c["id"]: c["name"] for c in coco["categories"]}


counts = Counter(a["category_id"] for a in coco["annotations"])

for cat_id, n in counts.most_common():
    print(f"{id_to_name[cat_id]:40s} {n}")

# 5 Plot the distribution of instances per class

items = counts.most_common()
names = [id_to_name[cat_id] for cat_id, _ in items]
values = [n for _, n in items]

plt.figure(figsize=(8, 6))
plt.barh(names[::-1], values[::-1])
plt.xlabel("Number of instances")
plt.title("InsPLAD-det: instances per class(train)")
Path("outputs").mkdir(exist_ok=True)
plt.savefig("outputs/det_class_counts.png", bbox_inches="tight")
plt.show()
