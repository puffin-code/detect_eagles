# %%
from pathlib import Path
import random, shutil

random.seed(42)

src = Path("../data/pool")
dst = Path("../data/pool_balanced")

max_per_session_class = 40

for cls in ["eagle", "no_eagle"]:
    (dst / cls).mkdir(parents=True, exist_ok=True)

    # clear old symlinks
    for p in (dst / cls).glob("*"):
        if p.is_symlink():
            p.unlink()

    files = list((src / cls).glob("*"))

    groups = {}
    for f in files:
        # assumes names like labeled_170526__filename.JPG
        session = f.name.split("__")[0]
        groups.setdefault(session, []).append(f)

    kept = []
    for session, fs in groups.items():
        sample = random.sample(fs, min(len(fs), max_per_session_class))
        kept.extend(sample)

    for f in kept:
        (dst / cls / f.name).symlink_to(f.resolve())

    print(cls, "input:", len(files), "kept:", len(kept))
# %%
