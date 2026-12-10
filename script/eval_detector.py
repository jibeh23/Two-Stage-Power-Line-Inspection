import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "InsPLAD-det" / "insplad.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)              # e.g. outputs/runs/yolo_n_640/weights/best.pt
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    run_name = Path(args.weights).parent.parent.name             # folder name of the training run

    model = YOLO(args.weights)
    metrics = model.val(
        data=str(DATA_YAML),
        split=args.split,
        project=str(ROOT / "outputs" / "eval"),
        name=f"{run_name}_{args.split}",
    )

    result = {
        "run_name": run_name,
        "split": args.split,
        "map50": float(metrics.box.map50),
        "map": float(metrics.box.map),
        "mp": float(metrics.box.mp),
        "mr": float(metrics.box.mr),
        "per_class_ap50": {
            metrics.names[int(class_index)]: float(ap50)
            for class_index, ap50 in zip(metrics.box.ap_class_index, metrics.box.ap50)
        },
    }

    output_path = ROOT / "outputs" / "eval" / f"{run_name}_{args.split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, indent=2)

if __name__ == "__main__":
    main()
