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
from matplotlib.patches import Patch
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
    parser.add_argument("--output-dir", type=Path, default=None, help="Folder for all generated plots and summary CSV.")
    parser.add_argument("--output", type=Path, default=None, help="Override the timeline PNG output path.")
    parser.add_argument("--daily-overlay-output", type=Path, default=None, help="Override the 24-hour overlay PNG output path.")
    parser.add_argument("--occupancy-bars-output", type=Path, default=None, help="Override the per-day occupancy bars PNG output path.")
    parser.add_argument("--aggregate-hour", action="store_true", help="Plot binned detection rate instead of per-image detections.")
    parser.add_argument("--bin-minutes", type=int, default=5, help="Minutes per detection-rate bin.")
    parser.add_argument("--summary-csv", type=Path, default=None, help="Binned summary CSV output path.")
    return parser.parse_args()


def binned_summary(df, bin_minutes):
    grouped = (
        df.set_index("timestamp")
        .resample(f"{bin_minutes}min")["eagle_present"]
        .agg(["count", "sum"])
        .rename(columns={"count": "total_images", "sum": "eagle_detections"})
        .reset_index()
    )
    grouped = grouped[grouped["total_images"] > 0].copy()
    grouped["detection_rate"] = grouped["eagle_detections"] / grouped["total_images"]
    return grouped


def daily_binned_summary(df, bin_minutes):
    daily = df.copy()
    daily["time_bin"] = daily["timestamp"].dt.floor(f"{bin_minutes}min")
    daily["date"] = daily["time_bin"].dt.date
    daily["hour_of_day"] = (
        daily["time_bin"].dt.hour
        + daily["time_bin"].dt.minute / 60
        + daily["time_bin"].dt.second / 3600
    )
    grouped = (
        daily.groupby(["date", "hour_of_day"])["eagle_present"]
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


def output_path(path, output_dir, filename):
    if path:
        return project_path(path)
    return output_dir / filename


def main():
    args = parse_args()
    input_csv = project_path(args.input)
    output_dir = project_path(args.output_dir) if args.output_dir else input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    output_png = output_path(args.output, output_dir, "eagle_presence_vs_time.png")
    daily_overlay_png = output_path(args.daily_overlay_output, output_dir, "eagle_presence_daily_overlay.png")
    occupancy_bars_png = output_path(args.occupancy_bars_output, output_dir, "eagle_occupancy_bars_by_day.png")
    summary_csv = output_path(args.summary_csv, output_dir, f"eagle_presence_by_{args.bin_minutes}min.csv")

    df = pd.read_csv(input_csv)
    if "timestamp" not in df.columns or "eagle_present" not in df.columns:
        raise SystemExit("Input CSV must include timestamp and eagle_present columns.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    if df.empty:
        raise SystemExit("No valid timestamps found.")
    if args.bin_minutes <= 0:
        raise SystemExit("--bin-minutes must be greater than zero.")

    df["eagle_present"] = parse_bool_series(df["eagle_present"])
    summary = binned_summary(df, args.bin_minutes)
    daily_summary = daily_binned_summary(df, args.bin_minutes)
    summary.to_csv(summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    if args.aggregate_hour:
        ax.scatter(summary["timestamp"], summary["detection_rate"], s=28)
        ax.set_ylabel(f"{args.bin_minutes}-minute detection rate")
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

    fig, ax = plt.subplots(figsize=(12, 5))
    for date, day_df in daily_summary.groupby("date"):
        day_df = day_df.sort_values("hour_of_day")
        ax.scatter(
            day_df["hour_of_day"],
            day_df["detection_rate"],
            s=32,
            label=str(date),
        )

    ax.set_xlabel("Hour of day")
    ax.set_ylabel(f"{args.bin_minutes}-minute detection rate")
    ax.set_title("Eagle Presence By Time Of Day")
    ax.set_xlim(0, 23)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.25)
    ax.legend(title="Date", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(daily_overlay_png, dpi=160)
    plt.close(fig)

    fig_height = max(4, 0.45 * daily_summary["date"].nunique() + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    occupied = daily_summary[daily_summary["eagle_detections"] > 0].copy()
    dates = list(daily_summary["date"].drop_duplicates())
    bin_width = args.bin_minutes / 60

    for y, date in enumerate(dates):
        observed_df = daily_summary[daily_summary["date"] == date].sort_values("hour_of_day")
        observed_spans = [(hour, bin_width) for hour in observed_df["hour_of_day"]]
        if observed_spans:
            ax.broken_barh(
                observed_spans,
                (y - 0.34, 0.12),
                facecolors="0.7",
                edgecolors="none",
            )

        day_df = occupied[occupied["date"] == date].sort_values("hour_of_day")
        spans = [(hour, bin_width) for hour in day_df["hour_of_day"]]
        if spans:
            ax.broken_barh(
                spans,
                (y - 0.12, 0.38),
                facecolors="tab:blue",
                edgecolors="none",
            )

    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Date")
    ax.set_title("Eagle Occupancy By Day")
    ax.set_xlim(0, 24)
    ax.set_ylim(-0.75, len(dates) - 0.25)
    ax.set_xticks(range(0, 25, 2))
    ax.set_yticks(range(len(dates)), labels=[str(date) for date in dates])
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(
        handles=[
            Patch(facecolor="tab:blue", label="Eagle detected"),
            Patch(facecolor="0.7", label="Images observed"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    fig.tight_layout()
    fig.savefig(occupancy_bars_png, dpi=160)
    plt.close(fig)

    print("Saved plot:", output_png)
    print("Saved daily overlay:", daily_overlay_png)
    print("Saved occupancy bars:", occupancy_bars_png)
    print("Saved summary:", summary_csv)


if __name__ == "__main__":
    main()
