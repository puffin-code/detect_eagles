# Eagle Observatory

Small local computer vision project for counting eagles on a detected perch ROI.

The current pipeline is intentionally simple:

1. Run a YOLO11n perch detector on the full image.
2. Crop the highest-confidence perch region.
3. Classify that crop with a fastai ResNet18 4-class classifier.

Current classifier labels:

- `na`
- `no_eagle`
- `one_eagle`
- `two_eagles`

This is an applied ML workspace for local experimentation on a Mac, not a production service. The current application candidate is a batch inference pipeline: image or folder in, ROI crops plus `predictions.csv` out.

## Repository Layout

```text
.
├── data/
│   ├── labeled_*/        # manually labeled source images
│   ├── pool/             # symlinked 4-class image pool
│   ├── roi_pool/         # cropped perch ROIs for fastai classification
│   └── perch_yolo/       # YOLO dataset and perch.yaml
├── models/
│   ├── eagle_detector_resnet18.pkl
│   ├── eagle_detector_resnet18_roi.pkl
│   ├── eagle_detector_resnet18_auto_roi.pkl
│   ├── eagle_count_resnet18_auto_roi.pkl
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
- Production fastai ROI classifier: `models/eagle_count_resnet18_auto_roi.pkl`
- Latest retrained YOLO perch detector, before promotion: `runs/detect/train/weights/best.pt`

Generated model checkpoints and prediction outputs are ignored by Git by default. Keep important trained artifacts backed up separately if needed.

## Production Candidate Models

The current application-oriented pipeline is:

```text
full image -> YOLO perch detector -> padded ROI crop -> fastai 4-class eagle count classifier
```

Use these current candidate models:

- YOLO perch detector: `models/perch_detector_yolo11n_best.pt`.
- Fastai ROI classifier: `models/eagle_count_resnet18_auto_roi.pkl`.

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
  --output models/eagle_count_resnet18_auto_roi.pkl \
  --epochs 5
```

After retraining a YOLO production candidate, copy the promoted checkpoint into `models/`:

```bash
cp runs/detect/train/weights/best.pt models/perch_detector_yolo11n_best.pt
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
  --progress on
```

The CSV has one row per source image with:

- `source_image`
- `timestamp`
- `pred_class`
- `pred_probability`
- `crop_path`

It also includes useful debugging columns:

- `na_prob`
- `no_eagle_prob`
- `one_eagle_prob`
- `two_eagles_prob`
- `perch_found`
- `perch_conf`
- `bbox_left`, `bbox_top`, `bbox_right`, `bbox_bottom`

`timestamp` comes from image EXIF date fields when available. If EXIF is missing, the script falls back to the file modified time.

## Run Inference On A Folder

```bash
python scripts/predict_eagles_two_stage.py \
  --source data/incoming \
  --output runs/inference/incoming_batch \
  --recursive \
  --conf 0.1 \
  --pad 40 \
  --progress on
```

Useful options:

- `--source`: image file or folder.
- `--output`: output folder. If omitted, uses `runs/inference/YYYYMMDD_HHMMSS`.
- `--yolo-model`: YOLO perch detector checkpoint. Defaults to `models/perch_detector_yolo11n_best.pt`.
- `--classifier`: fastai ROI classifier export. Defaults to `models/eagle_count_resnet18_auto_roi.pkl`.
- `--save-annotated`: save full-size annotated images under `annotated/`.
- `--follow-symlinks`: with `--recursive`, descend into symlinked folders such as a mounted camera folder.
- `--skip-existing`: read the output `predictions.csv`, skip images already listed in `source_image`, and append only new rows.
- `--delete-source-after-crop`: delete each source image after a crop is saved. This is off by default and should only be used after backing up raw images.
- `--model-output on`: show YOLO/fastai terminal output for debugging.

## Plot Eagle Count Classes Over Time

```bash
python scripts/plot_eagle_presence.py \
  --input runs/inference/incoming_batch/predictions.csv \
  --output-dir runs/inference/incoming_batch/plots
```

This writes the weekly/hourly overview plots and summaries:

- `runs/inference/incoming_batch/plots/images_per_hour.png`
- `runs/inference/incoming_batch/plots/eagle_count_vs_time.png`
- `runs/inference/incoming_batch/plots/eagle_class_fraction_vs_time.png`
- `runs/inference/incoming_batch/plots/eagle_occupancy_bars_by_day.png`
- `runs/inference/incoming_batch/plots/hourly_class_summary.csv`
- `runs/inference/incoming_batch/plots/daily_hourly_count_summary.csv`

Use `--bin-minutes` to choose a different bin size:

```bash
python scripts/plot_eagle_presence.py \
  --input runs/inference/incoming_batch/predictions.csv \
  --output-dir runs/inference/incoming_batch/plots \
  --bin-minutes 30
```

The binned summary CSV includes `na`, `no_eagle`, `one_eagle`, `two_eagles`, `total_images`, `eagles_present`, and `eagles_present_rate`. `eagles_present` is computed as `one_eagle + two_eagles` for continuity with older presence plots.

To generate daily heatmaps for comparing a week of activity:

```bash
python scripts/plot_eagle_presence.py \
  --input runs/inference/incoming_batch/predictions.csv \
  --output-dir runs/inference/incoming_batch/plots \
  --daily-heatmaps
```

This adds:

- `runs/inference/incoming_batch/plots/daily_eagle_count_heatmap.png`
- `runs/inference/incoming_batch/plots/daily_image_count_heatmap.png`

To generate one stacked class-fraction panel per day:

```bash
python scripts/plot_eagle_presence.py \
  --input runs/inference/incoming_batch/predictions.csv \
  --output-dir runs/inference/incoming_batch/plots \
  --daily-stacked
```

You can combine both daily views and apply a timezone when timestamps need localization/conversion:

```bash
python scripts/plot_eagle_presence.py \
  --input runs/inference/incoming_batch/predictions.csv \
  --output-dir runs/inference/incoming_batch/plots \
  --daily-heatmaps \
  --daily-stacked \
  --timezone America/Vancouver
```

The occupancy bars plot uses one y-axis row per day. Blue bars show bins where one or more eagles were detected, and the thin gray track below them shows bins where images were observed.

## Process A GCS Batch

For cloud-style batch processing, stage raw images and models in GCS, process them on local scratch, then upload compact outputs back to GCS:

```bash
python scripts/process_gcs_batch.py \
  --input-gcs gs://eagle-observatory-rc-staging/staging/test-001/raw \
  --output-gcs gs://eagle-observatory-rc-staging/runs/test-001 \
  --models-gcs gs://eagle-observatory-rc-staging/models \
  --daily-heatmaps \
  --daily-stacked \
  --timezone America/Vancouver \
  --recursive
```

This wrapper downloads the batch and model files locally, runs `predict_eagles_two_stage.py`, runs `plot_eagle_presence.py`, and uploads `predictions.csv`, `crops/`, and `plots/` to the output GCS folder.

Use dated GCS staging folders for camera uploads so large backlogs can be processed and resumed in manageable chunks:

```bash
gcloud storage cp --recursive /path/to/camera/images \
  gs://eagle-observatory-rc-staging/staging/2026-05-17/raw
```

To preserve an existing run and append only new images, reuse the same `--output-gcs` folder and add `--skip-existing`:

```bash
python scripts/process_gcs_batch.py \
  --input-gcs gs://eagle-observatory-rc-staging/staging/2026-05-17/raw \
  --output-gcs gs://eagle-observatory-rc-staging/runs/2026-05-17 \
  --models-gcs gs://eagle-observatory-rc-staging/models \
  --daily-heatmaps \
  --daily-stacked \
  --timezone America/Vancouver \
  --recursive \
  --skip-existing
```

## Cloud Run Batch Job

The lightweight Cloud Run path uses the same wrapper inside a container. Build and push the image:

```bash
gcloud builds submit \
  --project eagle-observatory-rc \
  --tag us-west1-docker.pkg.dev/eagle-observatory-rc/eagle/eagle-observatory:latest .
```

Create or update a job for one staged folder:

```bash
gcloud run jobs create eagle-batch-2026-05-17 \
  --image us-west1-docker.pkg.dev/eagle-observatory-rc/eagle/eagle-observatory:latest \
  --region us-west1 \
  --project eagle-observatory-rc \
  --cpu 4 \
  --memory 8Gi \
  --task-timeout 3600 \
  --max-retries 0 \
  --args=--input-gcs=gs://eagle-observatory-rc-staging/staging/2026-05-17/raw,--output-gcs=gs://eagle-observatory-rc-staging/runs/2026-05-17,--models-gcs=gs://eagle-observatory-rc-staging/models,--daily-heatmaps,--daily-stacked,--timezone=America/Vancouver,--progress=off,--recursive,--skip-existing
```

Run it:

```bash
gcloud run jobs execute eagle-batch-2026-05-17 \
  --region us-west1 \
  --project eagle-observatory-rc \
  --wait
```

Outputs land in the configured `--output-gcs` folder. The `source_image` and `crop_path` columns are written as stable GCS URIs, so reruns with `--skip-existing` can append safely.

## Merge Cloud And Local Results

Use `merge_prediction_results.py` when you want plots that combine older local predictions with newer Cloud Run predictions:

```bash
python scripts/merge_prediction_results.py \
  --input \
    runs/inference/local_existing/predictions.csv \
    gs://eagle-observatory-rc-staging/runs/camera-2026-06-20/predictions.csv \
  --output runs/merged/camera-2026-06-20/predictions.csv \
  --plot-output-dir runs/merged/camera-2026-06-20/plots \
  --daily-heatmaps \
  --daily-stacked \
  --timezone America/Vancouver
```

Later inputs win if the same `source_image` appears more than once. Legacy binary CSVs with `eagle_present` are accepted and mapped as `False -> no_eagle` and `True -> one_eagle`.

## Download A Manual Review Sample

After a cloud run, download a small class-balanced set of ROI crops and a review manifest:

```bash
python scripts/download_review_sample.py \
  --predictions gs://eagle-observatory-rc-staging/runs/camera-2026-06-20/predictions.csv \
  --output-dir runs/review/camera-2026-06-20 \
  --per-class 25 \
  --sort-by random
```

This writes:

- `runs/review/camera-2026-06-20/review_manifest.csv`
- `runs/review/camera-2026-06-20/index.html`
- sampled crops under `runs/review/camera-2026-06-20/crops/`

Use `--sort-by uncertain` to review lower-confidence predictions first.

## Weekly Camera-To-Plots Workflow

Use this checklist for a new week of camera images.

1. Confirm the camera is mounted and count local images:

```bash
find /Volumes/LUMIX/DCIM -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.rw2' -o -iname '*.raw' \) | wc -l
```

2. Upload the camera folder to a dated GCS staging prefix:

```bash
gcloud storage rsync --recursive \
  /Volumes/LUMIX/DCIM \
  gs://eagle-observatory-rc-staging/staging/camera-YYYY-MM-DD/raw
```

3. Verify the cloud image count:

```bash
gcloud storage ls --recursive \
  gs://eagle-observatory-rc-staging/staging/camera-YYYY-MM-DD/raw \
  | grep -Ei '\.(jpg|jpeg|rw2|raw)$' \
  | wc -l
```

4. Process one camera subfolder at a time into one shared output prefix. Keep this loop sequential so `predictions.csv` is appended safely:

```bash
for folder in 126_PANA 127_PANA 128_PANA 129_PANA 130_PANA 131_PANA 132_PANA 133_PANA 134_PANA 135_PANA 136_PANA 137_PANA 138_PANA; do
  echo "=== Processing ${folder} ==="

  gcloud run jobs update eagle-batch-camera-folder \
    --region us-west1 \
    --project eagle-observatory-rc \
    --args=--input-gcs=gs://eagle-observatory-rc-staging/staging/camera-YYYY-MM-DD/raw/${folder},--output-gcs=gs://eagle-observatory-rc-staging/runs/camera-YYYY-MM-DD,--models-gcs=gs://eagle-observatory-rc-staging/models,--daily-heatmaps,--daily-stacked,--timezone=America/Vancouver,--progress=off,--recursive,--skip-existing

  gcloud run jobs execute eagle-batch-camera-folder \
    --region us-west1 \
    --project eagle-observatory-rc \
    --wait
done
```

Watch logs from another terminal if needed:

```bash
gcloud logging tail 'resource.type="cloud_run_job" AND resource.labels.job_name="eagle-batch-camera-folder"' \
  --project eagle-observatory-rc \
  --format='value(timestamp,severity,textPayload)'
```

5. Confirm the final prediction row count. The line count should be image count plus one header row:

```bash
gcloud storage cat \
  gs://eagle-observatory-rc-staging/runs/camera-YYYY-MM-DD/predictions.csv \
  | wc -l
```

6. Download plots and summaries:

```bash
mkdir -p ~/eagle-observatory-results/camera-YYYY-MM-DD/plots

gcloud storage cp \
  'gs://eagle-observatory-rc-staging/runs/camera-YYYY-MM-DD/plots/*' \
  ~/eagle-observatory-results/camera-YYYY-MM-DD/plots/
```

7. Merge with previous local results when you want continuous long-range plots:

```bash
.venv/bin/python scripts/merge_prediction_results.py \
  --input \
    runs/inference/YOUR_LOCAL_RUN/predictions.csv \
    gs://eagle-observatory-rc-staging/runs/camera-YYYY-MM-DD/predictions.csv \
  --output runs/merged/camera-YYYY-MM-DD/predictions.csv \
  --plot-output-dir runs/merged/camera-YYYY-MM-DD/plots \
  --daily-heatmaps \
  --daily-stacked \
  --timezone America/Vancouver
```

8. Download a review sample to spot-check the model:

```bash
.venv/bin/python scripts/download_review_sample.py \
  --predictions gs://eagle-observatory-rc-staging/runs/camera-YYYY-MM-DD/predictions.csv \
  --output-dir runs/review/camera-YYYY-MM-DD \
  --per-class 25 \
  --sort-by random
```

Open `runs/review/camera-YYYY-MM-DD/index.html` to inspect crops, predicted classes, probabilities, timestamps, and source image IDs.

## Migration Note

Legacy binary labels:

- `eagle`
- `no_eagle`

Current 4-class labels:

- `na`
- `no_eagle`
- `one_eagle`
- `two_eagles`

Downstream inference now writes `pred_class` and `pred_probability` instead of `eagle_present`, `eagle_prob`, and `no_eagle_prob`. Presence-style summaries should compute `eagles_present = one_eagle + two_eagles`.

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
