from pathlib import Path
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
import os
import sys
import tempfile

import pandas as pd
from PIL import ExifTags, Image, ImageDraw
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_YOLO_MODEL = MODEL_DIR / "perch_detector_yolo11n_best.pt"
DEFAULT_CLASSIFIER = MODEL_DIR / "eagle_count_resnet18_auto_roi.pkl"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]
PROB_COLUMNS = [f"{class_name}_prob" for class_name in CLASS_NAMES]
OUTPUT_COLUMNS = [
    "source_image",
    "timestamp",
    "pred_class",
    "pred_probability",
    "crop_path",
    *PROB_COLUMNS,
    "perch_found",
    "perch_conf",
    "bbox_left",
    "bbox_top",
    "bbox_right",
    "bbox_bottom",
]
EXIF_DATETIME_TAGS = {
    "DateTimeOriginal",
    "DateTimeDigitized",
    "DateTime",
}


@contextmanager
def suppress_output(enabled=True):
    if not enabled:
        yield
        return

    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            yield


def project_path(path):
    """Resolve relative CLI paths from the project root."""
    if path is None:
        return None

    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def default_output_dir():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "runs" / "inference" / timestamp


def configure_matplotlib_cache():
    cache_dir = Path(tempfile.gettempdir()) / "eagle_observatory_mpl"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))


def latest_yolo_model():
    return DEFAULT_YOLO_MODEL


def require_file(path, label):
    if path.exists():
        return

    raise SystemExit(
        f"{label} not found: {path}\n"
        "Restore the file from backup, choose another path, or retrain the model."
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO perch detection followed by fastai 4-class ROI eagle count classification."
    )
    parser.add_argument("--source", type=Path, required=True, help="Image file or folder of images.")
    parser.add_argument("--output", type=Path, default=None, help="Output folder. Defaults to runs/inference/YYYYMMDD_HHMMSS.")
    parser.add_argument("--yolo-model", type=Path, default=latest_yolo_model())
    parser.add_argument("--classifier", type=Path, default=DEFAULT_CLASSIFIER, help="fastai ROI classifier with classes: na, no_eagle, one_eagle, two_eagles.")
    parser.add_argument("--conf", type=float, default=0.1, help="YOLO perch detection confidence threshold.")
    parser.add_argument("--pad", type=int, default=40, help="Pixels to pad around the detected perch box.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--save-annotated", action="store_true", help="Save full-size images with the selected perch box drawn.")
    parser.add_argument("--recursive", action="store_true", help="Process image folders recursively.")
    parser.add_argument(
        "--follow-symlinks",
        action="store_true",
        help="When processing recursively, descend into symlinked directories.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip source images already present in the output predictions.csv and append only new rows.",
    )
    parser.add_argument(
        "--delete-source-after-crop",
        action="store_true",
        help="Delete each source image after its ROI crop is saved. Use only after backing up raw images.",
    )
    parser.add_argument("--progress", choices=["auto", "on", "off"], default="off")
    parser.add_argument("--model-output", choices=["quiet", "on"], default="quiet")
    parser.add_argument("--source-id-root", type=Path, default=None, help="Optional local root used to make stable source_image IDs.")
    parser.add_argument("--source-id-prefix", default=None, help="Optional prefix for source_image IDs, such as a GCS folder.")
    parser.add_argument("--crop-path-prefix", default=None, help="Optional prefix for crop_path values, such as a GCS crops folder.")
    return parser.parse_args()


def iter_images(source, recursive=False, follow_symlinks=False):
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image file type: {source}")
        return [source]

    if not source.is_dir():
        raise FileNotFoundError(f"Source does not exist: {source}")

    if recursive and follow_symlinks:
        files = []
        for root, dirs, names in os.walk(source, followlinks=True):
            dirs.sort()
            for name in sorted(names):
                path = Path(root) / name
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    files.append(path)
        return files

    pattern = "**/*" if recursive else "*"
    return sorted(
        path for path in source.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def prefixed_path_value(path, root=None, prefix=None):
    if root is not None and prefix:
        try:
            relative = Path(path).resolve().relative_to(Path(root).resolve())
            return f"{prefix.rstrip('/')}/{relative.as_posix()}"
        except ValueError:
            pass
    return str(path)


def source_image_value(image_path, source_id_root=None, source_id_prefix=None):
    return prefixed_path_value(image_path, source_id_root, source_id_prefix)


def load_existing_predictions(out_csv):
    if not out_csv.exists():
        return pd.DataFrame()
    return pd.read_csv(out_csv)


def existing_source_images(existing_df):
    if existing_df.empty or "source_image" not in existing_df.columns:
        return set()
    return set(existing_df["source_image"].dropna().astype(str))


def order_prediction_columns(df):
    ordered = [column for column in OUTPUT_COLUMNS if column in df.columns]
    extras = [column for column in df.columns if column not in ordered]
    return df[ordered + extras]


def parse_exif_datetime(value):
    if not value:
        return None
    if isinstance(value, bytes):
        value = value.decode(errors="ignore")
    value = str(value).strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).isoformat(sep=" ")
        except ValueError:
            pass
    return value


def image_timestamp(image_path):
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            for tag_id, value in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                if tag_name in EXIF_DATETIME_TAGS:
                    parsed = parse_exif_datetime(value)
                    if parsed:
                        return parsed
    except Exception:
        pass

    return datetime.fromtimestamp(image_path.stat().st_mtime).isoformat(sep=" ")


def empty_result(image_path, source_id_root=None, source_id_prefix=None):
    result = {
        "source_image": source_image_value(image_path, source_id_root, source_id_prefix),
        "timestamp": image_timestamp(image_path),
        "pred_class": "na",
        "pred_probability": None,
        "crop_path": None,
        "perch_found": False,
        "perch_conf": None,
        "bbox_left": None,
        "bbox_top": None,
        "bbox_right": None,
        "bbox_bottom": None,
    }
    result.update({column: None for column in PROB_COLUMNS})
    return result


def padded_box(box, image_size, pad):
    x1, y1, x2, y2 = [int(v) for v in box]
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)
    width, height = image_size
    return (
        max(0, left - pad),
        max(0, top - pad),
        min(width, right + pad),
        min(height, bottom + pad),
    )


def unique_output_path(directory, image_path):
    stem = image_path.stem
    suffix = image_path.suffix.lower()
    candidate = directory / f"{stem}{suffix}"
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def save_annotated_image(img, box, out_path, label):
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    draw.rectangle(box, outline="red", width=4)
    draw.text((box[0] + 6, max(0, box[1] - 18)), label, fill="red")
    annotated.save(out_path)


def predict_image(
    image_path,
    perch_model,
    eagle_model,
    crop_dir,
    annotated_dir=None,
    conf=0.1,
    pad=40,
    imgsz=640,
    quiet_models=True,
    source_id_root=None,
    source_id_prefix=None,
    crop_path_prefix=None,
):
    """Predict one image and return a CSV-ready result row."""
    result = empty_result(image_path, source_id_root, source_id_prefix)

    with Image.open(image_path) as source_img:
        img = source_img.convert("RGB")

    with suppress_output(quiet_models):
        yolo_results = perch_model.predict(
            source=str(image_path),
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )

    boxes = yolo_results[0].boxes
    if boxes is None or len(boxes) == 0:
        return result

    confs = boxes.conf.cpu().numpy()
    best_i = confs.argmax()
    perch_conf = float(confs[best_i])
    box = boxes.xyxy[best_i].cpu().numpy()
    left, top, right, bottom = padded_box(box, img.size, pad)

    if right <= left or bottom <= top:
        result["perch_conf"] = perch_conf
        return result

    crop = img.crop((left, top, right, bottom))
    crop_path = unique_output_path(crop_dir, image_path)
    crop.save(crop_path)
    output_crop_path = prefixed_path_value(crop_path, crop_dir, crop_path_prefix)

    with suppress_output(quiet_models):
        pred_class, pred_idx, probs = eagle_model.predict(crop_path)

    vocab = list(eagle_model.dls.vocab)
    prob_dict = {vocab[i]: float(probs[i]) for i in range(len(vocab))}
    pred_label = str(pred_class)
    if pred_label not in CLASS_NAMES:
        raise ValueError(
            f"Unexpected classifier label {pred_label!r}. "
            f"Expected one of: {', '.join(CLASS_NAMES)}"
        )
    pred_probability = float(probs[int(pred_idx)])

    if annotated_dir is not None:
        annotated_path = unique_output_path(annotated_dir, image_path)
        label = f"{pred_label} {pred_probability:.3f}"
        save_annotated_image(img, (left, top, right, bottom), annotated_path, label)

    class_probs = {f"{class_name}_prob": prob_dict.get(class_name) for class_name in CLASS_NAMES}
    result.update({
        "perch_found": True,
        "perch_conf": perch_conf,
        "bbox_left": left,
        "bbox_top": top,
        "bbox_right": right,
        "bbox_bottom": bottom,
        "crop_path": output_crop_path,
        "pred_class": pred_label,
        "pred_probability": pred_probability,
    })
    result.update(class_probs)
    return result


def main():
    args = parse_args()
    source = project_path(args.source)
    output_dir = project_path(args.output) if args.output else default_output_dir()
    yolo_model_path = project_path(args.yolo_model)
    classifier_path = project_path(args.classifier)
    require_file(yolo_model_path, "YOLO model")
    require_file(classifier_path, "Classifier")

    crop_dir = output_dir / "crops"
    out_csv = output_dir / "predictions.csv"
    annotated_dir = output_dir / "annotated" if args.save_annotated else None
    crop_dir.mkdir(parents=True, exist_ok=True)
    if annotated_dir is not None:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    files = iter_images(source, recursive=args.recursive, follow_symlinks=args.follow_symlinks)
    if not files:
        raise SystemExit(f"No supported images found in {source}")

    existing_df = load_existing_predictions(out_csv)
    if args.skip_existing:
        seen_sources = existing_source_images(existing_df)
        original_count = len(files)
        files = [
            path for path in files
            if source_image_value(path, args.source_id_root, args.source_id_prefix) not in seen_sources
        ]
        skipped_count = original_count - len(files)
    else:
        skipped_count = 0

    if args.delete_source_after_crop:
        print("WARNING: --delete-source-after-crop is enabled.")
        print("Source images will be deleted after a crop is saved and the row is recorded.")

    configure_matplotlib_cache()

    from ultralytics import YOLO
    from fastai.vision.all import load_learner

    print("YOLO model:", yolo_model_path)
    print("Classifier:", classifier_path)
    print("Images found:", len(files) + skipped_count)
    if args.skip_existing:
        print("Images skipped:", skipped_count)
    print("Images to process:", len(files))
    print("Output:", output_dir)

    if not files:
        print("No new images to process.")
        print("Existing predictions:", out_csv)
        return

    with suppress_output(args.model_output == "quiet"):
        perch_model = YOLO(str(yolo_model_path))
        eagle_model = load_learner(classifier_path)

    progress_disabled = {
        "auto": None,
        "on": False,
        "off": True,
    }[args.progress]

    rows = []
    for image_path in tqdm(
        files,
        dynamic_ncols=True,
        mininterval=0.5,
        file=sys.stdout,
        disable=progress_disabled,
    ):
        row = predict_image(
            image_path=image_path,
            perch_model=perch_model,
            eagle_model=eagle_model,
            crop_dir=crop_dir,
            annotated_dir=annotated_dir,
            conf=args.conf,
            pad=args.pad,
            imgsz=args.imgsz,
            quiet_models=args.model_output == "quiet",
            source_id_root=args.source_id_root,
            source_id_prefix=args.source_id_prefix,
            crop_path_prefix=args.crop_path_prefix,
        )
        rows.append(row)

        if args.delete_source_after_crop and row["crop_path"]:
            image_path.unlink()

    new_df = pd.DataFrame(rows)
    if args.skip_existing and not existing_df.empty:
        df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        df = new_df
    df = order_prediction_columns(df)
    df.to_csv(out_csv, index=False)

    print()
    print("Saved:", out_csv)
    print("Crops:", crop_dir)
    if annotated_dir is not None:
        print("Annotated:", annotated_dir)
    print("Images processed this run:", len(new_df))
    if args.skip_existing:
        print("Total prediction rows:", len(df))
    print("Perches found this run:", int(new_df["perch_found"].sum()))
    counts = new_df["pred_class"].value_counts()
    print("NA:", int(counts.get("na", 0)))
    print("No eagle:", int(counts.get("no_eagle", 0)))
    print("One eagle:", int(counts.get("one_eagle", 0)))
    print("Two eagles:", int(counts.get("two_eagles", 0)))


if __name__ == "__main__":
    main()
