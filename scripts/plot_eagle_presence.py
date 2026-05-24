from pathlib import Path
import argparse
import os
import tempfile

MPLCONFIGDIR = Path(tempfile.gettempdir()) / "eagle_observatory_mpl"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(path):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot eagle presence over time from an inference predictions.csv file."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to predictions.csv.")
    parser.add_argument("--output", type=Path, default=None, help="PNG output path.")
    parser.add_argument("--aggregate-hour", action="store_true", help="Plot hourly detection rate instead of per-image detections.")
    parser.add_argument("--summary-csv", type=Path, default=None, help="Hourly summary CSV output path.")
    return parser.parse_args()


def hourly_summary(df):
    grouped = (
        df.set_index("timestamp")
        .resample("h")["eagle_present"]
        .agg(["count", "sum"])
        .rename(columns={"count": "total_images", "sum": "eagle_detections"})
        .reset_index()
    )
    grouped["detection_rate"] = grouped["eagle_detections"] / grouped["total_images"]
    return grouped


def parse_bool_series(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def main():
    args = parse_args()
    input_csv = project_path(args.input)
    output_png = project_path(args.output) if args.output else input_csv.with_name("eagle_presence_vs_time.png")
    summary_csv = project_path(args.summary_csv) if args.summary_csv else input_csv.with_name("eagle_presence_by_hour.csv")

    df = pd.read_csv(input_csv)
    if "timestamp" not in df.columns or "eagle_present" not in df.columns:
        raise SystemExit("Input CSV must include timestamp and eagle_present columns.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    if df.empty:
        raise SystemExit("No valid timestamps found.")

    df["eagle_present"] = parse_bool_series(df["eagle_present"])
    summary = hourly_summary(df)
    summary.to_csv(summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    if args.aggregate_hour:
        ax.plot(summary["timestamp"], summary["detection_rate"], marker="o")
        ax.set_ylabel("Hourly detection rate")
        ax.set_ylim(-0.05, 1.05)
    else:
        ax.scatter(df["timestamp"], df["eagle_present"].astype(int), s=18)
        ax.set_ylabel("Eagle present")
        ax.set_yticks([0, 1], labels=["no", "yes"])

    ax.set_xlabel("Time")
    ax.set_title("Eagle Presence Over Time")
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_png, dpi=160)
    plt.close(fig)

    print("Saved plot:", output_png)
    print("Saved summary:", summary_csv)


if __name__ == "__main__":
    main()
