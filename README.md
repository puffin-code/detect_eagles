# Eagle Observatory

Small local computer vision project for detecting whether an eagle is present on a perch.

The current pipeline is intentionally simple:

1. Run a YOLO11n perch detector on the full image.
2. Crop the highest-confidence perch region.
3. Classify that crop with a fastai ResNet18 `eagle` / `no_eagle` classifier.

This is an applied ML workspace for local experimentation on a Mac, not a production service. The current application candidate is a batch inference pipeline: image or folder in, ROI crops plus `predictions.csv` out.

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
│   ├── eagle_detector_resnet18_auto_roi.pkl
│   ├── eagle_classifier_resnet18_auto_roi.pkl
│   ├── perch_detector_yolo11n_best.pt
│   └── yolo11n.pt
├── notebooks/            # exploratory notebook exports / experiments
├── scripts/              # runnable training, inference, and utility scripts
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
- Current fastai auto-ROI classifier export: `models/eagle_detector_resnet18_auto_roi.pkl`
- Older/manual ROI classifier export, if present: `models/eagle_detector_resnet18_roi.pkl`
- YOLO base checkpoint: `models/yolo11n.pt`
- Production YOLO perch detector: `models/perch_detector_yolo11n_best.pt`
- Production fastai ROI classifier: `models/eagle_classifier_resnet18_auto_roi.pkl`
- Latest retrained YOLO perch detector, before promotion: `runs/detect/train/weights/best.pt`

Generated model checkpoints and prediction outputs are ignored by Git by default. Keep important trained artifacts backed up separately if needed.

## Production Candidate Models

The current application-oriented pipeline is:

```text
full image -> YOLO perch detector -> padded ROI crop -> fastai eagle/no_eagle classifier
```

Use these current candidate models:

- YOLO perch detector: `models/perch_detector_yolo11n_best.pt`.
- Fastai ROI classifier: `models/eagle_classifier_resnet18_auto_roi.pkl`.

The inference script defaults to those paths and writes timestamped runs under `runs/inference/`.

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

Train or refresh the fastai ROI classifier:

```bash
python scripts/train_eagle_detector.py \
  --data data/auto_roi_pool \
  --output models/eagle_detector_resnet18_auto_roi.pkl \
  --epochs 5
```

After retraining a production candidate, copy promoted artifacts into `models/`:

```bash
cp runs/detect/train/weights/best.pt models/perch_detector_yolo11n_best.pt
cp models/eagle_detector_resnet18_auto_roi.pkl models/eagle_classifier_resnet18_auto_roi.pkl
```

Run two-stage inference on a labeled folder for a quick local check:

```bash
python scripts/predict_eagles_two_stage.py \
  --source data/pool/no_eagle \
  --output runs/inference/no_eagle_check \
  --progress on
```

The inference script writes:

- `runs/inference/no_eagle_check/predictions.csv`
- cropped perch images under `runs/inference/no_eagle_check/crops/`

It does not copy full-size input images into the output folder. Annotated full-size images are saved only when `--save-annotated` is provided.

## Run Inference On One Image

```bash
python scripts/predict_eagles_two_stage.py \
  --source data/example.jpg \
  --output runs/inference/single_image_test \
  --threshold 0.5 \
  --progress on
```

The CSV has one row per source image with:

- `source_image`
- `timestamp`
- `perch_found`
- `perch_conf`
- `bbox_left`, `bbox_top`, `bbox_right`, `bbox_bottom`
- `crop_path`
- `predicted_label`
- `eagle_prob`
- `no_eagle_prob`
- `eagle_present`

`timestamp` comes from image EXIF date fields when available. If EXIF is missing, the script falls back to the file modified time.

## Run Inference On A Folder

```bash
python scripts/predict_eagles_two_stage.py \
  --source data/incoming \
  --output runs/inference/incoming_batch \
  --recursive \
  --conf 0.1 \
  --threshold 0.5 \
  --pad 40 \
  --progress on
```

Useful options:

- `--source`: image file or folder.
- `--output`: output folder. If omitted, uses `runs/inference/YYYYMMDD_HHMMSS`.
- `--yolo-model`: YOLO perch detector checkpoint. Defaults to `models/perch_detector_yolo11n_best.pt`.
- `--classifier`: fastai ROI classifier export. Defaults to `models/eagle_classifier_resnet18_auto_roi.pkl`.
- `--save-annotated`: save full-size annotated images under `annotated/`.
- `--follow-symlinks`: with `--recursive`, descend into symlinked folders such as a mounted camera folder.
- `--skip-existing`: read the output `predictions.csv`, skip images already listed in `source_image`, and append only new rows.
- `--delete-source-after-crop`: delete each source image after a crop is saved. This is off by default and should only be used after backing up raw images.
- `--model-output on`: show YOLO/fastai terminal output for debugging.

## Plot Eagle Presence Over Time

```bash
python scripts/plot_eagle_presence.py \
  --input runs/inference/incoming_batch/predictions.csv \
  --output-dir runs/inference/incoming_batch/plots
```

This writes:

- `runs/inference/incoming_batch/plots/eagle_presence_vs_time.png`
- `runs/inference/incoming_batch/plots/eagle_presence_daily_overlay.png`
- `runs/inference/incoming_batch/plots/eagle_occupancy_bars_by_day.png`
- `runs/inference/incoming_batch/plots/eagle_presence_by_5min.csv`

To plot 5-minute detection rate instead of per-image detections:

```bash
python scripts/plot_eagle_presence.py \
  --input runs/inference/incoming_batch/predictions.csv \
  --output-dir runs/inference/incoming_batch/plots \
  --aggregate-hour
```

The binned summary CSV includes `total_images`, `eagle_detections`, and `detection_rate`. Five-minute bins are the default; use `--bin-minutes` to choose a different bin size.

The daily overlay plot uses a single 24-hour x-axis and a different color for each date, which makes it easier to compare eagle occupancy patterns across days.

The occupancy bars plot uses one y-axis row per day. Blue bars show bins where an eagle was detected, and the thin gray track below them shows bins where images were observed.

## Storage Management

The application inference path is intentionally conservative with storage:

- Full-size source images are read in place and are not copied into run outputs.
- ROI crops are saved under `crops/`.
- Annotated full-size images are saved only with `--save-annotated`.
- Source image deletion requires the explicit `--delete-source-after-crop` flag and prints a warning.

Before deleting old raw images or runs, confirm that important source images and model artifacts are backed up. Good cleanup targets are old exploratory prediction folders under `runs/`, stale annotated images, and duplicate raw-image staging folders. Avoid deleting `models/`, current `runs/detect/train*/weights/best.pt` checkpoints, or any raw images that are the only copy.

## Notes

- Scripts can be run from the project root or another working directory because their defaults resolve relative to the repository root.
- `data/`, `models/`, and `runs/` can get large quickly. The `.gitignore` is set up to avoid accidentally committing raw images, checkpoints, and generated predictions.
- Keep notebooks for exploration, training scripts for model work, and `scripts/predict_eagles_two_stage.py` plus `scripts/plot_eagle_presence.py` for the application-facing batch pipeline.
