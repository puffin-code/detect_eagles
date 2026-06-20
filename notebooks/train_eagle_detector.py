# %%
from fastai.vision.all import *
import torch

defaults.device = torch.device("cpu")


# %% Path stuff

print("cwd:", Path.cwd())

path = Path("../data/roi_pool/")
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]

print("path exists:", path.exists())

print("images found:", len(get_image_files(path)))

print("folders:", [p.name for p in path.iterdir()] if path.exists() else "missing")

print("example files:", get_image_files(path)[:5])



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
        #FlipItem(p=0.5),   # not needed because our view is fixed
        Brightness(max_lighting=0.2, p=0.5),
        Contrast(max_lighting=0.2, p=0.5),
        Normalize.from_stats(*imagenet_stats),
    ],
)

# %%

dls = dblock.dataloaders(
    path,
    bs=16,
    num_workers=0,  # safest on Mac
)

print("Classes:", dls.vocab)
print("Train/valid sizes:", len(dls.train_ds), len(dls.valid_ds))

# Show batch sanity check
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
learn.to("cpu") #stick to cpu - augmentation failed on MPS on first try


# %%
# -----------------------
# Train
# -----------------------
learn.fine_tune(5)

# -----------------------
# Inspect
# -----------------------
interp = ClassificationInterpretation.from_learner(learn)
interp.plot_confusion_matrix()
interp.plot_top_losses(12, nrows=3)

losses, idxs = interp.top_losses()
print(losses[:10])
print(idxs[:10])

# %%
# %%
for i in idxs[:20]:

    file = learn.dls.valid_ds.items[i]

    pred,pred_idx,probs = learn.predict(file)

    actual = file.parent.name

    print(
        f"\nFILE: {file.name}"
        f"\nACTUAL: {actual}"
        f"\nPRED: {pred}"
        f"\nPROBS: {probs}"
        f"\nCORRECT: {pred==actual}"
    )

# -----------------------
# Save
# -----------------------
learn.export("eagle_count_resnet18_auto_roi.pkl")
print("Saved model to eagle_count_resnet18_auto_roi.pkl")
# %%

#test on images from days after the training model was done
# %%
from fastai.vision.all import *
from pathlib import Path
import pandas as pd
from tqdm import tqdm

defaults.device = torch.device("cpu")
# %%
learn = load_learner("../models/eagle_count_resnet18_auto_roi.pkl")
# %%
holdout_path = Path("../data/holdout_manual")

files = get_image_files(holdout_path)

print("Images:", len(files))

# %%
results = []

for f in tqdm(files, miniters=25):
    pred_class, pred_idx, probs = learn.predict(f)

    true_class = f.parent.name
    vocab = list(learn.dls.vocab)
    prob_dict = {vocab[i]: float(probs[i]) for i in range(len(vocab))}

    results.append({
        "file": f.name,
        "true": true_class,
        "pred": str(pred_class),
        "pred_probability": float(probs[int(pred_idx)]),
        **{f"{class_name}_prob": prob_dict.get(class_name) for class_name in CLASS_NAMES},
        "correct": true_class == str(pred_class)
    })

df = pd.DataFrame(results)

df.head()

# %%
# %%
accuracy = df["correct"].mean()

print(f"Holdout accuracy: {accuracy:.3f}")

# %%
pd.crosstab(df["true"], df["pred"])

# %%
df["confidence"] = df[[f"{class_name}_prob" for class_name in CLASS_NAMES]].max(axis=1)

df.sort_values("confidence").head(20)

# %%
errors = df[df["correct"] == False]

print("Errors:", len(errors))

errors.head(20)

# %%
import matplotlib.pyplot as plt
from PIL import Image

for _, row in errors.head(12).iterrows():

    img_path = holdout_path / row["true"] / row["file"]

    img = Image.open(img_path)

    plt.figure(figsize=(8,6))
    plt.imshow(img)
    plt.title(
        f'True: {row["true"]} | Pred: {row["pred"]}'
    )
    plt.axis("off")
    plt.show()
