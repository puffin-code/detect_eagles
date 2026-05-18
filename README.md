# Eagle Observatory

Small local computer vision project for detecting whether an eagle is present on a perch.

The current pipeline is intentionally simple:

1. Run a YOLO11n perch detector on the full image.
2. Crop the highest-confidence perch region.
3. Classify that crop with a fastai ResNet18 `eagle` / `no_eagle` classifier.

This is an applied ML workspace for local experimentation on a Mac, not a production service.

## Repository Layout

```text
.
├── data/
│   ├── labeled_*/        # manually labeled source images
│   ├── pool/             # symlinked eagle/no_eagle image pool
│   ├── roi_pool/         # cropped perch ROIs for fastai classification
│   └── perch_yolo/       # YOLO dataset and perch.yaml
├── models/
│   ├── eagle_detector_resnet18.pkl
│   ├── eagle_detector_resnet18_roi.pkl
│   └── yolo11n.pt
├── notebooks/            # exploratory notebook exports / experiments
├── scripts/              # runnable project scripts
└── runs/                 # generated training and prediction outputs
```

## Setup

This project was cleaned up for macOS on an Apple Silicon MacBook Air. Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PyTorch install resolution is awkward on Apple Silicon, install the current macOS PyTorch build first from the official PyTorch instructions, then rerun `pip install -r requirements.txt`.

## Model Locations

- Fastai full-image classifier export: `models/eagle_detector_resnet18.pkl`
- Fastai perch ROI classifier export: `models/eagle_detector_resnet18_roi.pkl`
- YOLO base checkpoint: `models/yolo11n.pt`
- Trained YOLO perch detector: `runs/detect/train-2/weights/best.pt`

Generated model checkpoints and prediction outputs are ignored by Git by default. Keep important trained artifacts backed up separately if needed.

## Quick Start

Create or refresh the symlinked image pool:

```bash
python scripts/link_images.py
```

Interactively crop perch ROIs:

```bash
python scripts/make_roi_crops.py
```

Build the YOLO perch localization dataset from ROI coordinates:

```bash
python scripts/prepare_perch_yolo.py
```

Train the YOLO perch detector:

```bash
yolo detect train model=models/yolo11n.pt data=data/perch_yolo/perch.yaml imgsz=640 epochs=50
```

Train the fastai ROI classifier:

```bash
python scripts/train_eagle_detector.py \
  --data data/roi_pool \
  --output models/eagle_detector_resnet18_roi.pkl \
  --epochs 5
```

Run two-stage inference:

```bash
python scripts/predict_eagles_two_stage.py \
  --source data/pool/no_eagle \
  --yolo-model runs/detect/train-2/weights/best.pt \
  --fastai-model models/eagle_detector_resnet18_roi.pkl \
  --output runs/two_stage_predictions
```

The inference script writes:

- `runs/two_stage_predictions/predictions.csv`
- cropped perch images under `runs/two_stage_predictions/crops/`

## Notes

- Scripts can be run from the project root or another working directory because their defaults resolve relative to the repository root.
- `data/`, `models/`, and `runs/` can get large quickly. The `.gitignore` is set up to avoid accidentally committing raw images, checkpoints, and generated predictions.
- Keep notebooks for exploration, but prefer putting repeatable workflows in `scripts/`.
