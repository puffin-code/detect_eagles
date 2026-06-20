# %%
from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_OUTPUT = PROJECT_ROOT / "models/eagle_count_resnet18_auto_roi.pkl"
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the fastai ResNet18 4-class ROI eagle count classifier.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/auto_roi_pool")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_OUTPUT)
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
    import matplotlib.pyplot as plt
    import pandas as pd

    inspect_dir = PROJECT_ROOT / "runs/fastai_inspect"
    inspect_dir.mkdir(parents=True, exist_ok=True)

    interp = ClassificationInterpretation.from_learner(learn)

    # Confusion matrix
    interp.plot_confusion_matrix()
    plt.savefig(inspect_dir / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Top losses plot
    interp.plot_top_losses(12, nrows=3)
    plt.savefig(inspect_dir / "top_losses.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Top losses table with filenames
    losses, idxs = interp.top_losses()

    rows = []
    for rank, i in enumerate(idxs[:50], start=1):
        f = learn.dls.valid_ds.items[i]
        pred, pred_idx, probs = learn.predict(f)
        actual = f.parent.name

        vocab = list(learn.dls.vocab)
        prob_dict = {vocab[j]: float(probs[j]) for j in range(len(vocab))}

        rows.append({
            "rank": rank,
            "file": str(f),
            "filename": f.name,
            "actual": actual,
            "pred": str(pred),
            "correct": str(pred) == actual,
            "loss": float(losses[rank - 1]),
            **{f"{class_name}_prob": prob_dict.get(class_name) for class_name in CLASS_NAMES},
        })

    df = pd.DataFrame(rows)
    df.to_csv(inspect_dir / "top_losses.csv", index=False)

    print(f"Saved inspection outputs to {inspect_dir}")

# -----------------------
# Save
# -----------------------
args.output.parent.mkdir(parents=True, exist_ok=True)
learn.export(args.output)
print(f"Saved model to {args.output}")

# %%
