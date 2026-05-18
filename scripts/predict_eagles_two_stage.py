from pathlib import Path
import argparse
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO perch detection followed by fastai ROI eagle classification."
    )
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data/pool/no_eagle")
    parser.add_argument("--yolo-model", type=Path, default=PROJECT_ROOT / "runs/detect/train-2/weights/best.pt")
    parser.add_argument("--fastai-model", type=Path, default=PROJECT_ROOT / "models/eagle_detector_resnet18_roi.pkl")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs/two_stage_predictions")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--pad", type=int, default=40)
    return parser.parse_args()


args = parse_args()
SOURCE = args.source
YOLO_MODEL = args.yolo_model
FASTAI_MODEL = args.fastai_model
OUT_DIR = args.output
CROP_DIR = OUT_DIR / "crops"
CROP_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------
# Load models
# -----------------------
from ultralytics import YOLO
from fastai.vision.all import load_learner

perch_model = YOLO(str(YOLO_MODEL))
eagle_model = load_learner(FASTAI_MODEL)

rows = []

# -----------------------
# Predict
# -----------------------
files = sorted([
        p for p in SOURCE.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg"]
])

for img_path in files:
    img = Image.open(img_path).convert("RGB")

    yolo_results = perch_model.predict(
        source=str(img_path),
        imgsz=args.imgsz,
        conf=args.conf,
        verbose=False,
    )

    boxes = yolo_results[0].boxes

    if boxes is None or len(boxes) == 0:
        rows.append({
            "file": img_path.name,
            "perch_found": False,
            "perch_conf": None,
            "pred": None,
            "eagle_prob": None,
            "no_eagle_prob": None,
            "crop_path": None,
        })
        continue

    # Use the highest-confidence perch proposal as the ROI.
    confs = boxes.conf.cpu().numpy()
    best_i = confs.argmax()
    best_box = boxes.xyxy[best_i].cpu().numpy()
    perch_conf = float(confs[best_i])
    x1, y1, x2, y2 = [int(v) for v in best_box]

    # Ensure proper coordinate order
    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    pad = args.pad
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(img.width, right + pad)
    bottom = min(img.height, bottom + pad)

    # Skip invalid boxes
    if right <= left or bottom <= top:
        rows.append({
            "file": img_path.name,
            "perch_found": False,
            "perch_conf": perch_conf,
            "pred": None,
            "eagle_prob": None,
            "no_eagle_prob": None,
            "crop_path": None,
        })
        continue

    crop = img.crop((left, top, right, bottom))

    crop_path = CROP_DIR / img_path.name
    crop.save(crop_path)

    pred_class, pred_idx, probs = eagle_model.predict(crop_path)

    vocab = list(eagle_model.dls.vocab)
    prob_dict = {vocab[i]: float(probs[i]) for i in range(len(vocab))}

    rows.append({
        "file": img_path.name,
        "perch_found": True,
        "perch_conf": perch_conf,
        "pred": str(pred_class),
        "eagle_prob": prob_dict.get("eagle"),
        "no_eagle_prob": prob_dict.get("no_eagle"),
        "crop_path": str(crop_path),
    })

df = pd.DataFrame(rows)
out_csv = OUT_DIR / "predictions.csv"
df.to_csv(out_csv, index=False)

print(df.head())
print()
print("Saved:", out_csv)
print("Crops:", CROP_DIR)
print(df["pred"].value_counts(dropna=False))

# -----------------------
# Simple evaluation
# -----------------------

# infer actual class from folder name
df["actual"] = SOURCE.name

# remove rows with failed prediction
eval_df = df.dropna(subset=["pred"]).copy()

if len(eval_df) > 0:

    accuracy = (eval_df["pred"] == eval_df["actual"]).mean()

    tp = ((eval_df["actual"] == "eagle") &
          (eval_df["pred"] == "eagle")).sum()

    tn = ((eval_df["actual"] == "no_eagle") &
          (eval_df["pred"] == "no_eagle")).sum()

    fp = ((eval_df["actual"] == "no_eagle") &
          (eval_df["pred"] == "eagle")).sum()

    fn = ((eval_df["actual"] == "eagle") &
          (eval_df["pred"] == "no_eagle")).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    print("\n====================")
    print("Evaluation")
    print("====================")
    print(f"Images evaluated: {len(eval_df)}")
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")

    print("\nConfusion Matrix")
    print("----------------")
    print(f"TP: {tp}")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")

else:
    print("No valid predictions to evaluate.")
