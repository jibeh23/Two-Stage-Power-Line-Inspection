# Two-Stage Power-Line Inspection

EGR 444 final project, University of Rhode Island. A detector finds hardware in drone photos of power lines (InsPLAD dataset), then a classifier checks the important parts for defects.

**Live demo:** [Space link here]

## Pipeline

1. **Detector:** YOLOv8 finds 18 types of line hardware in a full drone photo.
2. **Classifier:** a ResNet or EfficientNet checks cropped parts for defects, one model per asset type.
3. **Demo:** a Gradio app where you upload a photo and pick which parts to look for.

## Setup

```
python -m venv .venv
pip install -r requirements.txt
```

Download InsPLAD from its authors (license CC BY-NC 3.0) and put it under `data/`. The dataset is not in this repo.

## Detector

```
python script/convert_coco_to_yolo.py
python script/build_yolo_config.py
python script/train_detector.py --config configs/yolo_n_640.yaml
python script/eval_detector.py --weights outputs/runs/yolo_n_640/weights/best.pt --split val
```

- Splits are by tower, so pictures of the same tower never land in different splits. The split file is `splits/det_split.csv`, made by `script/make_det_split.py`.
- Each run is one file in `configs/`. Runs: `yolo_n_640`, `yolo_n_1280`, `yolo_s_640`.
- Each run's settings and per-epoch results are saved in `outputs/runs/<run>/`.

## Classifier

```
python script/train_classifier.py --arch resnet50 --asset all --epochs 15
```

Results are saved in `outputs/classifier/`.

## Demo and pipeline

```
python app/app.py
python models/pipeline.py --image photo.jpg --weights outputs/runs/yolo_n_640/weights/best.pt
```

The hosted version lives in `hf_space/`.

## Results

See `notebooks/det_results.ipynb` for the training curves, per-class scores and a live demo.

## Team

Hyber Gamboa (detector, splits, demo) and Josh Ibeh (classification data, EfficientNet baseline).