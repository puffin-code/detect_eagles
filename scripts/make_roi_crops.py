from pathlib import Path
import argparse
import csv
import cv2
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Interactively crop perch ROIs from labeled 4-class eagle count images."
    )
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data/pool")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/roi_pool")
    parser.add_argument("--limit", type=int, default=75, help="Maximum images to review this run.")
    parser.add_argument("--seed", type=int, default=44)
    return parser.parse_args()


args = parse_args()
src = args.source
dst = args.output
coord_file = dst / "roi_coords.csv"

classes = CLASS_NAMES

for cls in classes:
    (dst / cls).mkdir(parents=True, exist_ok=True)

existing_crops = set()
for cls in classes:
    existing_crops.update(p.name for p in (dst / cls).glob("*"))

all_files = []
for cls in classes:
    class_dir = src / cls
    if not class_dir.exists():
        continue
    all_files.extend([
        p for p in class_dir.iterdir()
        if p.is_file() or p.is_symlink()
        if p.suffix.lower() in [".jpg", ".jpeg", ".JPG"]
    ])

# skip files already cropped
files = [p for p in all_files if p.name not in existing_crops]

random.seed(args.seed)
random.shuffle(files)

# Limit each annotation session so it is easy to stop and resume.
files = files[:args.limit]

write_header = not coord_file.exists()

print(f"Found {len(all_files)} total images")
print(f"{len(existing_crops)} already cropped")
print(f"Reviewing {len(files)} new images")
print("Controls: drag ROI, ENTER/SPACE saves, c/no ROI skips, ESC quits")

with coord_file.open("a", newline="") as csvfile:
    writer = csv.DictWriter(
        csvfile,
        fieldnames=[
            "source_path",
            "class",
            "crop_path",
            "x",
            "y",
            "width",
            "height",
            "image_width",
            "image_height",
        ],
    )

    if write_header:
        writer.writeheader()

    for f in files:
        cls = f.parent.name
        out = dst / cls / f.name

        img = cv2.imread(str(f))
        if img is None:
            print("Could not read:", f)
            continue

        h, w = img.shape[:2]

        scale = min(1.0, 1200 / max(w, h))
        display = cv2.resize(img, (int(w * scale), int(h * scale)))

        roi = cv2.selectROI(
            f"{cls}: {f.name}",
            display,
            showCrosshair=True,
            fromCenter=False,
        )

        cv2.destroyAllWindows()

        x, y, rw, rh = roi

        if rw == 0 or rh == 0:
            print("Skipped:", f.name)
            continue

        x = int(x / scale)
        y = int(y / scale)
        rw = int(rw / scale)
        rh = int(rh / scale)

        crop = img[y:y + rh, x:x + rw]
        cv2.imwrite(str(out), crop)

        writer.writerow({
            "source_path": str(f.resolve()),
            "class": cls,
            "crop_path": str(out.resolve()),
            "x": x,
            "y": y,
            "width": rw,
            "height": rh,
            "image_width": w,
            "image_height": h,
        })

        print("Saved:", out)

print("Done.")
