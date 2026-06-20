from pathlib import Path
import argparse
import random
import shutil
import subprocess
import tempfile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]
DEFAULT_CLASSES = ["no_eagle", "one_eagle", "two_eagles", "na"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download a small review set of cropped ROI images plus classifier results."
    )
    parser.add_argument("--predictions", required=True, help="Local path or gs:// URI for predictions.csv.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local folder where review crops and manifest are saved.")
    parser.add_argument("--per-class", type=int, default=25, help="Maximum rows to sample per class.")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES, choices=CLASS_NAMES, help="Classes to include.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible samples.")
    parser.add_argument("--include-missing-crops", action="store_true", help="Include rows without crop_path in the manifest.")
    parser.add_argument("--sort-by", choices=["random", "uncertain", "confidence"], default="random")
    return parser.parse_args()


def project_path(path):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def is_gcs_uri(value):
    return str(value).startswith("gs://")


def read_predictions(path_or_uri):
    if is_gcs_uri(path_or_uri):
        with tempfile.NamedTemporaryFile(suffix=".csv") as tmp:
            subprocess.run(["gcloud", "storage", "cp", path_or_uri, tmp.name], check=True)
            return pd.read_csv(tmp.name)
    return pd.read_csv(project_path(path_or_uri))


def safe_name(value):
    text = str(value).strip().replace("\\", "/")
    return text.rstrip("/").split("/")[-1] or "crop.jpg"


def choose_rows(df, classes, per_class, sort_by, seed):
    rng = random.Random(seed)
    chosen = []
    for class_name in classes:
        class_df = df[df["pred_class"] == class_name].copy()
        if class_df.empty:
            continue
        if sort_by == "uncertain":
            class_df["sort_key"] = (class_df["pred_probability"] - 0.5).abs()
            class_df = class_df.sort_values("sort_key", na_position="last")
            sample = class_df.head(per_class)
        elif sort_by == "confidence":
            class_df = class_df.sort_values("pred_probability", ascending=False, na_position="last")
            sample = class_df.head(per_class)
        else:
            indices = list(class_df.index)
            rng.shuffle(indices)
            sample = class_df.loc[indices[:per_class]]
        chosen.append(sample.drop(columns=["sort_key"], errors="ignore"))

    if not chosen:
        return pd.DataFrame(columns=df.columns)
    return pd.concat(chosen, ignore_index=True)


def copy_crop(crop_path, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if is_gcs_uri(crop_path):
        subprocess.run(["gcloud", "storage", "cp", crop_path, str(destination)], check=True)
    else:
        shutil.copy2(project_path(crop_path), destination)


def write_html_index(manifest, output_dir):
    html_path = output_dir / "index.html"
    rows = []
    for row in manifest.to_dict("records"):
        local_crop = row.get("local_crop_path")
        image_tag = ""
        if isinstance(local_crop, str) and local_crop:
            rel = Path(local_crop).relative_to(output_dir).as_posix()
            image_tag = f'<a href="{rel}"><img src="{rel}" loading="lazy"></a>'
        rows.append(
            "<tr>"
            f"<td>{image_tag}</td>"
            f"<td>{row.get('pred_class', '')}</td>"
            f"<td>{row.get('pred_probability', '')}</td>"
            f"<td>{row.get('timestamp', '')}</td>"
            f"<td>{row.get('source_image', '')}</td>"
            "</tr>"
        )

    html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Eagle Review Sample</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border-bottom: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }
    img { max-width: 220px; max-height: 180px; }
    td:nth-child(5) { font-family: ui-monospace, monospace; font-size: 12px; }
  </style>
</head>
<body>
  <h1>Eagle Review Sample</h1>
  <table>
    <thead>
      <tr><th>Crop</th><th>Class</th><th>Probability</th><th>Timestamp</th><th>Source image</th></tr>
    </thead>
    <tbody>
"""
    html += "\n".join(rows)
    html += """
    </tbody>
  </table>
</body>
</html>
"""
    html_path.write_text(html)
    return html_path


def main():
    args = parse_args()
    output_dir = project_path(args.output_dir)
    crops_dir = output_dir / "crops"
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    df = read_predictions(args.predictions)
    required = {"source_image", "pred_class", "pred_probability", "crop_path"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit("Predictions CSV is missing required columns: " + ", ".join(sorted(missing)))

    if not args.include_missing_crops:
        df = df.dropna(subset=["crop_path"])
        df = df[df["crop_path"].astype(str).str.len() > 0]

    sample = choose_rows(df, args.classes, args.per_class, args.sort_by, args.seed)
    copied_paths = []
    failures = []

    for idx, row in sample.iterrows():
        crop_path = row.get("crop_path")
        if pd.isna(crop_path) or not str(crop_path):
            copied_paths.append("")
            continue

        class_dir = crops_dir / str(row["pred_class"])
        destination = class_dir / safe_name(crop_path)
        if destination.exists():
            destination = class_dir / f"{destination.stem}_{idx}{destination.suffix}"

        try:
            copy_crop(str(crop_path), destination)
            copied_paths.append(str(destination))
        except Exception as exc:
            failures.append((crop_path, str(exc)))
            copied_paths.append("")

    sample = sample.copy()
    sample["local_crop_path"] = copied_paths
    manifest_path = output_dir / "review_manifest.csv"
    sample.to_csv(manifest_path, index=False)
    html_path = write_html_index(sample, output_dir)

    print("Saved review manifest:", manifest_path)
    print("Saved HTML index:", html_path)
    print("Rows selected:", len(sample))
    print("Crops copied:", sum(bool(path) for path in copied_paths))
    if failures:
        print("Crop copy failures:", len(failures))
        for crop_path, error in failures[:10]:
            print(f"  {crop_path}: {error}")


if __name__ == "__main__":
    main()
