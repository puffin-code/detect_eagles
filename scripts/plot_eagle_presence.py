from pathlib import Path
import argparse
import os
import tempfile

MPLCONFIGDIR = Path(tempfile.gettempdir()) / "eagle_observatory_mpl"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["na", "no_eagle", "one_eagle", "two_eagles"]
CLASS_LABELS = {
    "na": "NA",
    "no_eagle": "No eagle",
    "one_eagle": "One eagle",
    "two_eagles": "Two eagles",
}
EAGLE_COUNT_MAP = {
    "no_eagle": 0,
    "one_eagle": 1,
    "two_eagles": 2,
}
FRACTION_COLORS = {
    "no_eagle": "0.65",
    "one_eagle": "tab:blue",
    "two_eagles": "tab:orange",
    "na": "0.88",
}


def project_path(path):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot 4-class eagle count predictions over time from predictions.csv."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to predictions.csv.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Folder for all generated plots and summary CSV.")
    parser.add_argument("--images-output", type=Path, default=None, help="Override images_per_hour.png output path.")
    parser.add_argument("--count-output", type=Path, default=None, help="Override eagle_count_vs_time.png output path.")
    parser.add_argument("--fraction-output", type=Path, default=None, help="Override eagle_class_fraction_vs_time.png output path.")
    parser.add_argument("--occupancy-bars-output", type=Path, default=None, help="Override the per-day occupancy bars PNG output path.")
    parser.add_argument("--daily-heatmaps", action="store_true", help="Also save daily_eagle_count_heatmap.png and daily_image_count_heatmap.png.")
    parser.add_argument("--daily-stacked", action="store_true", help="Also save daily_class_fraction_by_hour.png.")
    parser.add_argument("--timezone", default=None, help="Optional IANA timezone for timestamp localization/conversion, e.g. America/Vancouver.")
    parser.add_argument("--bin-minutes", type=int, default=60, help="Minutes per summary bin. Use 60 for hourly plots.")
    parser.add_argument("--summary-csv", type=Path, default=None, help="Override hourly_class_summary.csv output path.")
    parser.add_argument("--daily-summary-csv", type=Path, default=None, help="Override daily_hourly_count_summary.csv output path.")
    return parser.parse_args()


def normalize_predictions(df, timezone=None):
    if "timestamp" not in df.columns:
        raise SystemExit("Input CSV must include timestamp.")
    if "pred_class" not in df.columns:
        raise SystemExit("Input CSV must include pred_class.")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    dropped_timestamps = int(df["timestamp"].isna().sum())
    if dropped_timestamps:
        print(f"Dropped rows with missing/unparsable timestamp: {dropped_timestamps}")

    if timezone:
        try:
            if df["timestamp"].dt.tz is None:
                df["timestamp"] = df["timestamp"].dt.tz_localize(timezone)
            else:
                df["timestamp"] = df["timestamp"].dt.tz_convert(timezone)
        except Exception as exc:
            raise SystemExit(f"Could not apply timezone {timezone!r}: {exc}") from exc

    df["pred_class"] = df["pred_class"].fillna("na").astype(str)
    unknown = sorted(set(df["pred_class"]) - set(CLASS_NAMES))
    if unknown:
        raise SystemExit(
            "Unexpected pred_class values: "
            + ", ".join(unknown)
            + f". Expected: {', '.join(CLASS_NAMES)}"
        )
    return df.dropna(subset=["timestamp"]).sort_values("timestamp")


def binned_summary(df, bin_minutes):
    binned = df.copy()
    binned["time_bin"] = binned["timestamp"].dt.floor(f"{bin_minutes}min")
    counts = (
        binned.groupby(["time_bin", "pred_class"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASS_NAMES, fill_value=0)
        .reset_index()
        .rename(columns={"time_bin": "timestamp"})
    )
    counts["total_images"] = counts[CLASS_NAMES].sum(axis=1)
    counts["eagles_present"] = counts["one_eagle"] + counts["two_eagles"]
    counts["eagles_present_rate"] = counts["eagles_present"] / counts["total_images"]
    count_values = binned["pred_class"].map(EAGLE_COUNT_MAP)
    mean_counts = (
        count_values.groupby(binned["time_bin"])
        .mean()
        .rename("mean_eagle_count")
        .reset_index()
        .rename(columns={"time_bin": "timestamp"})
    )
    counts = counts.merge(mean_counts, on="timestamp", how="left")
    for class_name in CLASS_NAMES:
        counts[f"{class_name}_fraction"] = counts[class_name] / counts["total_images"]
    return counts


def daily_binned_summary(summary):
    daily = summary.copy()
    daily["date"] = daily["timestamp"].dt.date
    daily["hour_of_day"] = (
        daily["timestamp"].dt.hour
        + daily["timestamp"].dt.minute / 60
        + daily["timestamp"].dt.second / 3600
    )
    return daily


def daily_hourly_summary(df):
    hourly = df.copy()
    hourly["date"] = hourly["timestamp"].dt.date
    hourly["hour"] = hourly["timestamp"].dt.hour
    counts = (
        hourly.groupby(["date", "hour", "pred_class"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASS_NAMES, fill_value=0)
        .reset_index()
    )
    counts["total_images"] = counts[CLASS_NAMES].sum(axis=1)
    counts["eagles_present"] = counts["one_eagle"] + counts["two_eagles"]
    count_values = hourly["pred_class"].map(EAGLE_COUNT_MAP)
    mean_counts = (
        count_values.groupby([hourly["date"], hourly["hour"]])
        .mean()
        .rename("mean_eagle_count")
        .reset_index()
    )
    counts = counts.merge(mean_counts, on=["date", "hour"], how="left")
    for class_name in CLASS_NAMES:
        counts[f"{class_name}_fraction"] = counts[class_name] / counts["total_images"]
    return counts.sort_values(["date", "hour"])


def output_path(path, output_dir, filename):
    if path:
        return project_path(path)
    return output_dir / filename


def plot_heatmap(table, output_path, title, colorbar_label, vmin=None, vmax=None, cmap="viridis"):
    fig_height = max(4, 0.45 * len(table.index) + 1.6)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    masked = np.ma.masked_invalid(table.to_numpy(dtype=float))
    image = ax.imshow(masked, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Date")
    ax.set_xticks(range(24), labels=[str(hour) for hour in range(24)])
    ax.set_yticks(range(len(table.index)), labels=[str(date) for date in table.index])
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def complete_hour_table(daily_summary, value_column):
    table = daily_summary.pivot(index="date", columns="hour", values=value_column)
    return table.reindex(columns=range(24))


def plot_daily_stacked_fractions(daily_summary, output_path):
    dates = list(daily_summary["date"].drop_duplicates())
    fig_height = max(4, 1.35 * len(dates))
    fig, axes = plt.subplots(len(dates), 1, figsize=(12, fig_height), sharex=True)
    if len(dates) == 1:
        axes = [axes]

    for ax, date in zip(axes, dates):
        day = daily_summary[daily_summary["date"] == date].set_index("hour").reindex(range(24))
        bottom = np.zeros(24)
        for class_name in ["no_eagle", "one_eagle", "two_eagles", "na"]:
            values = day[f"{class_name}_fraction"].fillna(0).to_numpy()
            ax.bar(
                range(24),
                values,
                bottom=bottom,
                width=0.85,
                label=CLASS_LABELS[class_name],
                color=FRACTION_COLORS[class_name],
            )
            bottom += values
        ax.set_ylim(0, 1)
        ax.set_ylabel(str(date))
        ax.grid(True, axis="y", alpha=0.2)

    axes[-1].set_xlabel("Hour of day")
    axes[-1].set_xticks(range(24))
    axes[0].set_title("Daily Class Fraction By Hour")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    input_csv = project_path(args.input)
    output_dir = project_path(args.output_dir) if args.output_dir else input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    images_per_hour_png = output_path(args.images_output, output_dir, "images_per_hour.png")
    eagle_count_png = output_path(args.count_output, output_dir, "eagle_count_vs_time.png")
    class_fraction_png = output_path(args.fraction_output, output_dir, "eagle_class_fraction_vs_time.png")
    occupancy_bars_png = output_path(args.occupancy_bars_output, output_dir, "eagle_occupancy_bars_by_day.png")
    hourly_summary_csv = output_path(args.summary_csv, output_dir, "hourly_class_summary.csv")
    daily_hourly_summary_csv = output_path(args.daily_summary_csv, output_dir, "daily_hourly_count_summary.csv")
    daily_eagle_count_heatmap_png = output_dir / "daily_eagle_count_heatmap.png"
    daily_image_count_heatmap_png = output_dir / "daily_image_count_heatmap.png"
    daily_stacked_png = output_dir / "daily_class_fraction_by_hour.png"

    df = normalize_predictions(pd.read_csv(input_csv), timezone=args.timezone)
    if df.empty:
        raise SystemExit("No valid timestamps found.")
    if args.bin_minutes <= 0:
        raise SystemExit("--bin-minutes must be greater than zero.")

    summary = binned_summary(df, args.bin_minutes)
    daily_summary = daily_binned_summary(summary)
    hourly_daily_summary = daily_hourly_summary(df)
    summary.to_csv(hourly_summary_csv, index=False)
    hourly_daily_summary.to_csv(daily_hourly_summary_csv, index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(summary["timestamp"], summary["total_images"], width=args.bin_minutes / 1440 * 0.85)
    ax.set_xlabel("Time")
    ax.set_ylabel("Images captured")
    ax.set_title("Images Per Hour")
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(images_per_hour_png, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        summary["timestamp"],
        summary["mean_eagle_count"],
        marker="o",
        linewidth=1.8,
        color="tab:blue",
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Mean eagle count")
    ax.set_title("Hourly Mean Eagle Count")
    ax.set_ylim(-0.05, 2.05)
    ax.set_yticks([0, 1, 2])
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(eagle_count_png, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    bottom = np.zeros(len(summary))
    for class_name in ["no_eagle", "one_eagle", "two_eagles", "na"]:
        values = summary[f"{class_name}_fraction"].to_numpy()
        ax.bar(
            summary["timestamp"],
            values,
            bottom=bottom,
            width=args.bin_minutes / 1440 * 0.85,
            label=CLASS_LABELS[class_name],
            color=FRACTION_COLORS[class_name],
        )
        bottom += values

    ax.set_xlabel("Time")
    ax.set_ylabel("Fraction of images")
    ax.set_title("Eagle Class Fraction Over Time")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(class_fraction_png, dpi=160)
    plt.close(fig)

    fig_height = max(4, 0.45 * daily_summary["date"].nunique() + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    occupied = daily_summary[daily_summary["eagles_present"] > 0].copy()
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
            Patch(facecolor="tab:blue", label="One or more eagles"),
            Patch(facecolor="0.7", label="Images observed"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    fig.tight_layout()
    fig.savefig(occupancy_bars_png, dpi=160)
    plt.close(fig)

    if args.daily_heatmaps:
        eagle_count_table = complete_hour_table(hourly_daily_summary, "mean_eagle_count")
        image_count_table = complete_hour_table(hourly_daily_summary, "total_images")
        plot_heatmap(
            eagle_count_table,
            daily_eagle_count_heatmap_png,
            "Daily Mean Eagle Count By Hour",
            "Mean eagle count",
            vmin=0,
            vmax=2,
            cmap="viridis",
        )
        plot_heatmap(
            image_count_table,
            daily_image_count_heatmap_png,
            "Daily Image Count By Hour",
            "Images captured",
            vmin=0,
            cmap="Greys",
        )

    if args.daily_stacked:
        plot_daily_stacked_fractions(hourly_daily_summary, daily_stacked_png)

    print("Saved images-per-hour plot:", images_per_hour_png)
    print("Saved eagle-count plot:", eagle_count_png)
    print("Saved class-fraction plot:", class_fraction_png)
    print("Saved occupancy bars:", occupancy_bars_png)
    if args.daily_heatmaps:
        print("Saved daily eagle-count heatmap:", daily_eagle_count_heatmap_png)
        print("Saved daily image-count heatmap:", daily_image_count_heatmap_png)
    if args.daily_stacked:
        print("Saved daily stacked class fractions:", daily_stacked_png)
    print("Saved hourly summary:", hourly_summary_csv)
    print("Saved daily-hourly summary:", daily_hourly_summary_csv)


if __name__ == "__main__":
    main()
