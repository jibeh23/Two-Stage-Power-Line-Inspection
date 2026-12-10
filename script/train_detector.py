import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "InsPLAD-det" / "insplad.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)   # e.g. configs/yolo_n_640.yaml
    args = parser.parse_args()


    with open(args.config, "r", encoding="utf-8") as config_file:
        cfg = yaml.safe_load(config_file)

        name = Path(args.config).stem

        model = YOLO(cfg.pop("model"))

        model.train(
            data=str(DATA_YAML),
            project=str(ROOT / "outputs" / "runs" ),
            name=name,
            **cfg,
        )


if __name__ == "__main__":
    main()
