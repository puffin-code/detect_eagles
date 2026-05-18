from pathlib import Path
import argparse
import pandas as pd
import random
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a YOLO perch localization dataset from ROI crop coordinates."
    )
    parser.add_argument("--coords", type=Path, default=PROJECT_ROOT / "data/roi_pool/roi_coords.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/perch_yolo")
    parser.add_argument("--val-pct", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


args = parse_args()
random.seed(args.seed)

coords_csv = args.coords
out_root = args.output
df = pd.read_csv(coords_csv)

# One object class: perch.
df = df.dropna(subset=["source_path", "x", "y", "width", "height", "image_width", "image_height"])

rows = df.to_dict("records")
random.shuffle(rows)

split_idx = int(len(rows) * (1 - args.val_pct))
splits = {
    "train": rows[:split_idx],
    "val": rows[split_idx:],
}

for split, split_rows in splits.items():
    img_dir = out_root / "images" / split
    lab_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(split_rows):
        src = Path(row["source_path"])

        if not src.exists():
            print("Missing source:", src)
            continue

        # Unique safe filename
        img_name = f"{src.stem}_{i}{src.suffix.lower()}"
        dst_img = img_dir / img_name

        if not dst_img.exists():
            shutil.copy2(src, dst_img)

        img_w = float(row["image_width"])
        img_h = float(row["image_height"])

        x = float(row["x"])
        y = float(row["y"])
        w = float(row["width"])
        h = float(row["height"])

        x_center = (x + w / 2) / img_w
        y_center = (y + h / 2) / img_h
        box_w = w / img_w
        box_h = h / img_h

        # class 0 = perch
        label_text = f"0 {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}\n"

        label_path = lab_dir / f"{Path(img_name).stem}.txt"
        label_path.write_text(label_text)

yaml_text = f"""path: {out_root.resolve()}
train: images/train
val: images/val

names:
  0: perch
"""

(out_root / "perch.yaml").write_text(yaml_text)

print("Wrote:", out_root / "perch.yaml")
print("Rows:", len(rows))
print("Train:", len(splits["train"]))
print("Val:", len(splits["val"]))
