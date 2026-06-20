from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create data/pool symlinks from data/labeled_* 4-class folders."
    )
    parser.add_argument("--source-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/pool")
    return parser.parse_args()


def main():
    args = parse_args()

    for cls in CLASS_NAMES:
        out = args.output / cls
        out.mkdir(parents=True, exist_ok=True)

        # Refresh generated symlinks but leave real files alone.
        for p in out.iterdir():
            if p.is_symlink():
                p.unlink()

        files = []
        for folder in args.source_root.glob("labeled_*"):
            class_dir = folder / cls
            if class_dir.exists():
                files.extend([
                    p for p in class_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg"]
                ])

        for p in files:
            link_name = f"{p.parent.parent.name}__{p.name}"
            (out / link_name).symlink_to(p.resolve())

        print(cls, "linked", len(files), "files")


if __name__ == "__main__":
    main()
