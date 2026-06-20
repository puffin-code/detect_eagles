from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]

SOURCE = PROJECT_ROOT / "data/pool"
OUT = PROJECT_ROOT / "data/auto_roi_pool"
YOLO_MODEL = PROJECT_ROOT / "models/perch_detector_yolo11n_best.pt"

PAD = 60
CONF = 0.10

model = YOLO(str(YOLO_MODEL))

rows = []

for cls in CLASS_NAMES:
    (OUT / cls).mkdir(parents=True, exist_ok=True)

    source_class_dir = SOURCE / cls
    if not source_class_dir.exists():
        print(cls, "0 (missing source folder)")
        continue

    files = sorted([
        p for p in source_class_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg"]
    ])

    print(cls, len(files))

    for img_path in tqdm(files):
        img = Image.open(img_path).convert("RGB")

        result = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=CONF,
            verbose=False,
        )[0]

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            rows.append({
                "file": img_path.name,
                "class": cls,
                "perch_found": False,
                "conf": None,
                "crop_path": None,
            })
            continue

        confs = boxes.conf.cpu().numpy()
        best_i = confs.argmax()
        x1, y1, x2, y2 = boxes.xyxy[best_i].cpu().numpy()
        conf = float(confs[best_i])

        left = int(max(0, min(x1, x2) - PAD))
        top = int(max(0, min(y1, y2) - PAD))
        right = int(min(img.width, max(x1, x2) + PAD))
        bottom = int(min(img.height, max(y1, y2) + PAD))

        if right <= left or bottom <= top:
            continue

        crop = img.crop((left, top, right, bottom))

        out_path = OUT / cls / img_path.name
        crop.save(out_path)

        rows.append({
            "file": img_path.name,
            "class": cls,
            "perch_found": True,
            "conf": conf,
            "crop_path": str(out_path),
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
        })

df = pd.DataFrame(rows)
df.to_csv(OUT / "auto_roi_manifest.csv", index=False)

print("Saved crops to:", OUT)
print(df["perch_found"].value_counts(dropna=False))
