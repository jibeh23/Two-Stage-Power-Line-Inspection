import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DET = ROOT / "data" / "InsPLAD-det"


def convert(split):
    with open(DET / "annotations" / f"instances_{split}.json") as f:
        coco = json.load(f)

    # contiguous 0-indexed classes, ordered by COCO id so train and val agree
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}

    id_to_file = {i["id"]: i["file_name"] for i in coco["images"]}
    size_of = {i["file_name"]: (i["width"], i["height"]) for i in coco["images"]}

    # merge boxes by FILE NAME (some images are listed twice with different boxes)
    boxes_by_file = defaultdict(set)
    for a in coco["annotations"]:
        boxes_by_file[id_to_file[a["image_id"]]].add((a["category_id"], tuple(a["bbox"])))

    n_files = 0
    for file_name, (W, H) in size_of.items():
        lines = []
        for cat_id, (x, y, w, h) in sorted(boxes_by_file[file_name]):
            x_c = (x + w / 2) / W
            y_c = (y + h / 2) / H
            lines.append(f"{cat_to_idx[cat_id]} {x_c:.6f} {y_c:.6f} {w / W:.6f} {h / H:.6f}")

        label_path = DET / split / (Path(file_name).stem + ".txt")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        n_files += 1

    print(f"{split}: wrote {n_files} label files")
    return [c["name"] for c in cats]


if __name__ == "__main__":
    for split in ["train", "val"]:
        names = convert(split)
    for i, name in enumerate(names):
        print(i, name)