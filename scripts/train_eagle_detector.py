from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the fastai ResNet18 ROI eagle classifier.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/roi_pool")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/eagle_detector_resnet18_roi.pkl")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--show-batch", action="store_true")
    parser.add_argument("--inspect", action="store_true", help="Plot confusion matrix and top losses.")
    return parser.parse_args()


args = parse_args()
path = args.data

from fastai.vision.all import *
import torch

defaults.device = torch.device("cpu")

# -----------------------
# Data
# -----------------------
dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    get_y=parent_label,
    splitter=RandomSplitter(valid_pct=0.25, seed=42),
    item_tfms=Resize(460),
    batch_tfms=[
        Resize(224),
        FlipItem(p=0.5),
        Brightness(max_lighting=0.2, p=0.5),
        Contrast(max_lighting=0.2, p=0.5),
        Normalize.from_stats(*imagenet_stats),
    ],
)

dls = dblock.dataloaders(
    path,
    bs=args.batch_size,
    num_workers=0,  # safest on Mac
)

print("Classes:", dls.vocab)
print("Train/valid sizes:", len(dls.train_ds), len(dls.valid_ds))

if args.show_batch:
    dls.show_batch(max_n=9)

# -----------------------
# Model
# -----------------------
learn = vision_learner(
    dls,
    resnet18,
    metrics=[accuracy, error_rate],
)

# Use MPS if available
# if torch.backends.mps.is_available():
#     learn.to("mps")
#     print("Using MPS")
# else:
#     print("Using CPU")
learn.to("cpu")  # CPU is the most reliable default for fastai augmentation on Mac.

# -----------------------
# Train
# -----------------------
learn.fine_tune(args.epochs)

# -----------------------
# Inspect
# -----------------------
if args.inspect:
    interp = ClassificationInterpretation.from_learner(learn)
    interp.plot_confusion_matrix()
    interp.plot_top_losses(12, nrows=3)

# -----------------------
# Save
# -----------------------
args.output.parent.mkdir(parents=True, exist_ok=True)
learn.export(args.output)
print(f"Saved model to {args.output}")
