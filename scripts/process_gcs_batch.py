from pathlib import Path
import argparse
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YOLO_MODEL_NAME = "perch_detector_yolo11n_best.pt"
DEFAULT_CLASSIFIER_NAME = "eagle_count_resnet18_auto_roi.pkl"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download a GCS image batch, run eagle inference/plots locally, and upload outputs back to GCS."
    )
    parser.add_argument("--input-gcs", required=True, help="GCS folder containing source images, e.g. gs://bucket/staging/test-001/raw.")
    parser.add_argument("--output-gcs", required=True, help="GCS folder where outputs should be uploaded, e.g. gs://bucket/runs/test-001.")
    parser.add_argument("--models-gcs", required=True, help="GCS folder containing model files, e.g. gs://bucket/models.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Local scratch folder. Defaults to /tmp/eagle_gcs_batch_TIMESTAMP.")
    parser.add_argument("--yolo-model-name", default=DEFAULT_YOLO_MODEL_NAME)
    parser.add_argument("--classifier-name", default=DEFAULT_CLASSIFIER_NAME)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--pad", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--timezone", default=None, help="Optional timezone passed to plot_eagle_presence.py.")
    parser.add_argument("--daily-heatmaps", action="store_true", help="Generate daily heatmaps.")
    parser.add_argument("--daily-stacked", action="store_true", help="Generate daily stacked class-fraction panels.")
    parser.add_argument("--recursive", action="store_true", help="Process nested image folders after download.")
    parser.add_argument("--skip-existing", action="store_true", help="Pass --skip-existing to inference after downloading existing outputs.")
    parser.add_argument("--keep-work-dir", action="store_true", help="Keep local scratch files after completion.")
    parser.add_argument("--progress", choices=["auto", "on", "off"], default="on")
    return parser.parse_args()


def strip_gcs_slash(uri):
    return uri.rstrip("/")


def run(cmd):
    print("+", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run([str(part) for part in cmd], check=True)


def maybe_download_existing_output(output_gcs, output_dir):
    # This makes --skip-existing useful on repeated batch runs. If the folder does
    # not exist yet, gcloud exits non-zero; treat that as a fresh run.
    cmd = [
        "gcloud",
        "storage",
        "rsync",
        strip_gcs_slash(output_gcs),
        str(output_dir),
    ]
    print("+", " ".join(cmd), flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("No existing output downloaded; starting fresh.")


def main():
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    work_dir = args.work_dir or Path(tempfile.gettempdir()) / f"eagle_gcs_batch_{timestamp}"
    input_parent = work_dir / "input"
    models_dir = work_dir / "models"
    output_dir = work_dir / "output"

    if work_dir.exists() and not args.keep_work_dir:
        shutil.rmtree(work_dir)

    input_parent.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_gcs = strip_gcs_slash(args.input_gcs)
    output_gcs = strip_gcs_slash(args.output_gcs)
    models_gcs = strip_gcs_slash(args.models_gcs)

    run(["gcloud", "storage", "cp", "--recursive", input_gcs, str(input_parent)])

    source_dir = input_parent / Path(input_gcs).name
    if not source_dir.exists():
        # If gcloud ever changes basename behavior, fall back to the parent.
        source_dir = input_parent

    run(["gcloud", "storage", "cp", f"{models_gcs}/{args.yolo_model_name}", str(models_dir / args.yolo_model_name)])
    run(["gcloud", "storage", "cp", f"{models_gcs}/{args.classifier_name}", str(models_dir / args.classifier_name)])

    if args.skip_existing:
        maybe_download_existing_output(output_gcs, output_dir)

    predict_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/predict_eagles_two_stage.py"),
        "--source",
        source_dir,
        "--output",
        output_dir,
        "--yolo-model",
        models_dir / args.yolo_model_name,
        "--classifier",
        models_dir / args.classifier_name,
        "--conf",
        args.conf,
        "--pad",
        args.pad,
        "--imgsz",
        args.imgsz,
        "--progress",
        args.progress,
        "--source-id-root",
        source_dir,
        "--source-id-prefix",
        input_gcs,
        "--crop-path-prefix",
        f"{output_gcs}/crops",
    ]
    if args.recursive:
        predict_cmd.append("--recursive")
    if args.skip_existing:
        predict_cmd.append("--skip-existing")
    run(predict_cmd)

    plot_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/plot_eagle_presence.py"),
        "--input",
        output_dir / "predictions.csv",
        "--output-dir",
        output_dir / "plots",
    ]
    if args.timezone:
        plot_cmd.extend(["--timezone", args.timezone])
    if args.daily_heatmaps:
        plot_cmd.append("--daily-heatmaps")
    if args.daily_stacked:
        plot_cmd.append("--daily-stacked")
    run(plot_cmd)

    run(["gcloud", "storage", "rsync", "--recursive", str(output_dir), output_gcs])

    print()
    print("Batch complete.")
    print("Local work dir:", work_dir)
    print("Uploaded output:", output_gcs)

    if not args.keep_work_dir:
        shutil.rmtree(work_dir)
        print("Removed local work dir.")


if __name__ == "__main__":
    main()
