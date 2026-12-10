# Two-Stage Power-Line Inspection

EGR 444 final project (University of Rhode Island) by Hyber Gamboa and Josh Ibeh.

Drone photos of power lines contain dozens of pieces of hardware, and a person still has to look at every one. This project automates that in two stages:

```
drone photo ──► Stage 1: detector ──► crops of 5 asset types ──► Stage 2: classifier ──► defect report
                (YOLOv8, 18 classes)                             (EfficientNet-B2 + DenseNet-121)
```

1. **Detector:** YOLOv8 finds and boxes 18 types of line hardware in a full frame.
2. **Classifier:** each crop of the 5 assets we check is classified as good or as a specific fault (rust, missing cap, bird nest).

Both stages use the [InsPLAD](https://github.com/andreluizbvs/InsPLAD) dataset. A browser demo of stage 1 is live at [huggingface.co/spaces/imhyber05/power-line-inspection](https://huggingface.co/spaces/imhyber05/power-line-inspection). The script that runs both stages in one call is still to be written.

## Results so far

**Detector** (validation, all 2,626 validation images):

| Run | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| `yolo_n_640`, 50 epochs | 0.845 | 0.681 | 0.868 | 0.808 |
| `yolo_n_640`, 25 epochs | 0.838 | 0.672 | 0.888 | 0.784 |
| `yolo_n_1280` | still running | | | |
| `yolo_s_640` | still running | | | |

Large parts are found reliably (yoke suspension 0.99 AP50, stockbridge damper 0.98). The small glass-insulator shackles are the weak spot (0.35–0.41 AP50).

**Classifier** (test set, mean ± std over 3 seeds, in %):

| Model | Macro-F1 | Balanced acc. | Accuracy |
|---|---|---|---|
| EfficientNet-B2 (baseline) | 93.1 ± 0.5 | 92.6 ± 2.4 | 99.6 |
| DenseNet-121 | 92.3 ± 1.3 | 91.9 ± 1.3 | 99.6 |
| **Ensemble (average of both)** | **94.2 ± 0.9** | **94.0 ± 1.1** | **99.7** |
| Fallback (EfficientNet, unsure → DenseNet) | 93.5 ± 0.8 | 93.0 ± 1.3 | 99.7 |

Accuracy looks high only because about 9 in 10 test crops are good yokes, so we compare models on macro-F1 and balanced accuracy. Missing caps on glass insulators are the hardest class (about 2 in 3 found). Full per-class and per-asset results are in `outputs/results(colabensemble)/results/` on the `Ibeh-branch`.

## Repository layout

```
egr444-final-project/
├── README.md
├── requirements.txt
├── app/
│   └── app.py                  # Gradio demo for the detector
├── configs/
│   ├── yolo_n_640.yaml         # detector runs: YOLOv8n at 640 px (baseline)
│   ├── yolo_n_1280.yaml        #   YOLOv8n at 1280 px (resolution for small parts)
│   ├── yolo_s_640.yaml         #   YOLOv8s at 640 px (bigger model)
│   ├── smoke.yaml              #   quick pipeline check
│   ├── EffectiveNet.yaml       # classifier: EfficientNet-B2 baseline
│   └── DenseNet121.yaml        # classifier: DenseNet-121, same pipeline
├── script/                     # detector data prep, training and evaluation
│   ├── explore_det.py          #   first look at the COCO annotations
│   ├── det_stats.py            #   box counts and sizes per class
│   ├── convert_coco_to_yolo.py #   COCO JSON → YOLO label files
│   ├── make_det_split.py       #   tower-grouped train/val/test split → splits/det_split.csv
│   ├── build_yolo_config.py    #   image lists + data/InsPLAD-det/insplad.yaml
│   ├── Smoke_test.py           #   tiny training run to test the setup
│   ├── train_detector.py       #   train one YOLO run from a config
│   └── eval_detector.py        #   score a trained run on val or test → JSON
├── splits/
│   └── det_split.csv           # which tower goes in which split
├── train.py                    # classifier training and evaluation (config-driven)
├── ensemble.py                 # combine classifier runs: averaging and fallback
├── models/
│   └── EffectiveNet-B2.py      # early EfficientNet experiment (superseded by train.py)
├── notebooks/
│   ├── starter.ipynb           # classification data first look
│   ├── det_data_overview.ipynb # detection data overview and figures
│   └── colab_experiment.ipynb  # full classifier experiment on Google Colab
├── docs/
│   └── efficientnet_baseline.md# detailed walkthrough of train.py and the configs
├── outputs/                    # figures, run results and eval JSONs (no weights)
└── data/                       # InsPLAD (not committed, see below)
```

Detector work is on `main` (merged from `Hyber_branch`). Classifier work is on `Ibeh-branch`.

## Setup

Python 3.10 or newer. For training, use a machine with an NVIDIA GPU.

```bash
python -m venv .venv
```

Activate it (`source .venv/bin/activate` on macOS/Linux, `.venv\Scripts\activate` on Windows), then:

```bash
pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first.

### Data

InsPLAD is licensed CC BY-NC 3.0, so it is not in the repo. Download it and unzip it under `data/`:

```
data/
├── InsPLAD-det/                       # detection: images + annotations/instances_*.json
└── supervised_fault_classification/
    └── defect_supervised/
        ├── glass-insulator/{annotations,train,val}/<class>/*.jpg
        ├── lightning-rod-suspension/...
        ├── polymer-insulator-upper-shackle/...
        ├── vari-grip/...
        └── yoke-suspension/...
```

The download is a zip that contains three more zips. Only `InsPLAD-det` and `supervised_fault_classification` are used. Point `data.root` in the classifier configs at the folder that holds `defect_supervised`.

## Stage 1: detector

Run these from the repo root, in order:

```bash
python script/convert_coco_to_yolo.py
```

```bash
python script/make_det_split.py
```

```bash
python script/build_yolo_config.py
```

```bash
python script/train_detector.py --config configs/yolo_n_640.yaml
```

```bash
python script/eval_detector.py --weights outputs/runs/yolo_n_640/weights/best.pt --split val
```

- **Split by tower, not by photo.** Photos of the same tower are near-copies, so `make_det_split.py` groups frames by tower (the file-name part before `_DJI`) and puts 25 towers in test. No tower appears in two splits: 6,737 train / 2,626 val / 1,198 test images.
- **One YAML per run.** Each config is passed straight to Ultralytics, so every run can be reproduced from its file. Runs go to `outputs/runs/<config name>/`, eval results to `outputs/eval/<run>_<split>.json`.
- **Use the test split once,** on the final chosen run.

### Demo

```bash
python app/app.py
```

Upload a drone photo, tick the asset types to look for and set a confidence threshold. The app draws the boxes and lists every detection. `WEIGHTS` at the top of `app/app.py` points to a smoke-test run; change it to the final run's `best.pt`.

## Stage 2: classifier

The classifier is trained on InsPLAD-fault crops: 5 assets, 11 classes.

| Asset | Classes |
|---|---|
| Glass insulator | good, missing cap |
| Lightning rod suspension | good, rust |
| Polymer insulator upper shackle | good, rust |
| Vari-grip | good, rust, bird nest |
| Yoke suspension | good, rust |

Train each model once per seed. The ensemble step expects each seed in its own `seed_<n>` folder:

```bash
python train.py --config configs/EffectiveNet.yaml --set experiment.seed=0 experiment.output_dir=outputs/efficientnet_b2/seed_0
```

```bash
python train.py --config configs/DenseNet121.yaml --set experiment.seed=0 experiment.output_dir=outputs/densenet121/seed_0
```

Repeat with seeds 1 and 2. Any other setting can be overridden the same way, for example `--set training.epochs=1` for a quick check.

- **Same pipeline for both models:** 260 px input, ImageNet-pretrained weights, AdamW with a lower learning rate for the backbone, cosine schedule with warmup, class-weighted loss with label smoothing, up to 30 epochs with early stopping on validation macro-F1.
- **Splits:** InsPLAD's own `val` folders are used only as the test set. 15% of `train`, stratified by class, is held out as validation for picking the best epoch.
- **Class names come from the folders** (`data.assets: auto`), and the script prints what it found before training.
- **Outputs** go to `experiment.output_dir`: `summary.json`, best and last model, `history.csv`, `metrics.json` (per-class and per-asset scores, confusion matrix) and `predictions_{val,test}.csv` with every class probability.
- **`--eval-only`** reloads a saved model and rewrites the metrics and predictions without retraining.

Then combine the two models:

```bash
python ensemble.py --runs efficientnet_b2=outputs/efficientnet_b2 densenet121=outputs/densenet121 --out outputs/ensemble
```

It matches the models seed by seed and compares each model alone, the average of their probabilities, and fallbacks where one model hands unsure images to the other. Fallback thresholds are picked on validation; test is only reported. Run `python ensemble.py --help` for the options.

### On Google Colab

`notebooks/colab_experiment.ipynb` runs the whole classifier experiment on a free T4 GPU:

1. Put `train.py`, `ensemble.py`, `configs/` and the InsPLAD zip in `MyDrive/egr444/`.
2. Open the notebook in Colab and choose *Runtime → Change runtime type → T4 GPU*.
3. Check `PROJECT_DIR` and `DATASET` in the Settings cell, then *Runtime → Run all*.

It unpacks the dataset (including the zips inside the zip), trains both models for 3 seeds, saves every run to Drive as it finishes and skips finished runs if Colab disconnects. It ends with the comparison tables, learning curves, confusion matrices and the ensemble results.

See [`docs/efficientnet_baseline.md`](docs/efficientnet_baseline.md) for a section-by-section explanation of the configs and `train.py`.

## Known limitations

- **Sphere** has only 26 boxes and none in validation or test, so the detector can't be scored on it.
- **Polymer insulator is missing from the classifier test scores.** Its train folders are named `corrosão` and `normal` but its test folders `good` and `rust`, so its 64 test crops were skipped. Renaming the train folders and rerunning fixes this.
- **Small, rare classes are noisy.** Missing caps have 30 test crops; polymer insulator tower shackle has 2 detector test boxes.
- **Crop overlap:** classifier crops might come from towers the detector tests on. This still needs checking before the two stages are evaluated together.

## Next steps

- Finish the `yolo_n_1280` and `yolo_s_640` runs, pick one detector and score it on test once.
- Write the script that goes detect → crop → classify in one call, with the ensemble as stage 2.
- Put the final weights in the public Space.

## License

Code: EGR 444 course project. Data: InsPLAD, CC BY-NC 3.0, so this work is for non-commercial research only. If you use the data, cite the InsPLAD paper (Vieira-e-Silva et al., *InsPLAD: A Dataset and Benchmark for Power Line Asset Inspection in UAV Images*, International Journal of Remote Sensing, 2023).
