from pathlib import Path
import argparse
import subprocess
import sys
import tempfile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge local and cloud eagle prediction CSVs, de-duplicate rows, and optionally regenerate plots."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more local paths or gs:// URIs for predictions.csv files. Later files win duplicate source_image rows.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Merged predictions.csv output path.")
    parser.add_argument("--plot-output-dir", type=Path, default=None, help="Optional folder for regenerated plots.")
    parser.add_argument("--timezone", default=None, help="Optional timezone passed to plot_eagle_presence.py.")
    parser.add_argument("--daily-heatmaps", action="store_true", help="Generate daily heatmaps if plotting.")
    parser.add_argument("--daily-stacked", action="store_true", help="Generate daily stacked class-fraction panels if plotting.")
    return parser.parse_args()


def project_path(path):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def is_gcs_uri(value):
    return str(value).startswith("gs://")


def read_csv(path_or_uri):
    if is_gcs_uri(path_or_uri):
        with tempfile.NamedTemporaryFile(suffix=".csv") as tmp:
            subprocess.run(
                ["gcloud", "storage", "cp", path_or_uri, tmp.name],
                check=True,
            )
            return pd.read_csv(tmp.name)
    return pd.read_csv(project_path(path_or_uri))


def boolish(value):
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "t", "yes", "y", "eagle"}


def normalize_legacy_binary(df):
    df = df.copy()
    if "pred_class" not in df.columns:
        if "eagle_present" in df.columns:
            df["pred_class"] = df["eagle_present"].map(lambda value: "one_eagle" if boolish(value) else "no_eagle")
        elif "label" in df.columns:
            df["pred_class"] = df["label"].replace({"eagle": "one_eagle"}).fillna("na")
        else:
            raise SystemExit("Prediction CSV is missing pred_class and no supported legacy class fields were found.")

    df["pred_class"] = df["pred_class"].replace({"eagle": "one_eagle"}).fillna("na").astype(str)
    unknown = sorted(set(df["pred_class"]) - set(CLASS_NAMES))
    if unknown:
        raise SystemExit(
            "Unexpected pred_class values after normalization: "
            + ", ".join(unknown)
            + f". Expected: {', '.join(CLASS_NAMES)}"
        )

    if "pred_probability" not in df.columns:
        if "eagle_prob" in df.columns:
            df["pred_probability"] = df["eagle_prob"]
        elif "probability" in df.columns:
            df["pred_probability"] = df["probability"]
        else:
            df["pred_probability"] = pd.NA

    for column in PROB_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA

    if "no_eagle_prob" in df.columns:
        df["no_eagle_prob"] = df["no_eagle_prob"]
    if "eagle_prob" in df.columns and "one_eagle_prob" in df.columns:
        df["one_eagle_prob"] = df["one_eagle_prob"].fillna(df["eagle_prob"])
    elif "eagle_prob" in df.columns:
        df["one_eagle_prob"] = df["eagle_prob"]

    if "crop_path" not in df.columns:
        df["crop_path"] = pd.NA

    return df


def order_columns(df):
    ordered = [column for column in OUTPUT_COLUMNS if column in df.columns]
    extras = [column for column in df.columns if column not in ordered]
    return df[ordered + extras]


def merge_predictions(inputs):
    frames = []
    for input_path in inputs:
        df = normalize_legacy_binary(read_csv(input_path))
        df["_merge_source"] = input_path
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    if "source_image" not in merged.columns:
        raise SystemExit("Merged predictions must include source_image.")

    before = len(merged)
    merged = merged.drop_duplicates(subset=["source_image"], keep="last")
    duplicates = before - len(merged)

    if "timestamp" in merged.columns:
        merged["_sort_timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce")
        merged = merged.sort_values(["_sort_timestamp", "source_image"], na_position="last")
        merged = merged.drop(columns=["_sort_timestamp"])
    else:
        merged = merged.sort_values("source_image")

    return order_columns(merged), duplicates


def run_plots(predictions_csv, output_dir, timezone=None, daily_heatmaps=False, daily_stacked=False):
    cmd = [
        sys.executable or "python3",
        str(PROJECT_ROOT / "scripts/plot_eagle_presence.py"),
        "--input",
        str(predictions_csv),
        "--output-dir",
        str(output_dir),
    ]
    if timezone:
        cmd.extend(["--timezone", timezone])
    if daily_heatmaps:
        cmd.append("--daily-heatmaps")
    if daily_stacked:
        cmd.append("--daily-stacked")
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    output_csv = project_path(args.output)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    merged, duplicates = merge_predictions(args.input)
    merged.to_csv(output_csv, index=False)

    print("Saved merged predictions:", output_csv)
    print("Input files:", len(args.input))
    print("Merged rows:", len(merged))
    print("Duplicate source_image rows removed:", duplicates)
    print("Class counts:")
    for class_name in CLASS_NAMES:
        print(f"  {class_name}: {int((merged['pred_class'] == class_name).sum())}")

    if args.plot_output_dir:
        run_plots(
            output_csv,
            project_path(args.plot_output_dir),
            timezone=args.timezone,
            daily_heatmaps=args.daily_heatmaps,
            daily_stacked=args.daily_stacked,
        )


if __name__ == "__main__":
    main()
