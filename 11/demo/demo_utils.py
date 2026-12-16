"""Downloads, charts and evidence checks specific to the NYC taxi notebooks."""

from pathlib import Path
from shutil import copyfile
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd

import project_utils as utils

DATA_URL = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"


def data_file(filename):
    """Fetch a missing course file once and keep the source separate from analysis outputs."""
    path = Path("data") / filename
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urlretrieve(f"{DATA_URL}/{filename}", path)
    return path


def checkpoint(filename):
    """Prefer the previous notebook's output, falling back to the published checkpoint."""
    path = Path("output") / filename
    return path if path.exists() else data_file(filename)


def plot_cutoff(jfk, cutoff):
    """Mark the three lags, the past day and the target on the JFK timeline."""
    one_hour = pd.Timedelta(hours=1)
    half_hour = pd.Timedelta(minutes=30)
    stretch = jfk.loc[cutoff - 170 * one_hour : cutoff]
    last_24 = jfk.loc[cutoff - 24 * one_hour : cutoff - one_hour]

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(stretch.index + half_hour, stretch.values, color="gray", label="pickup_count")
    ax.fill_between(last_24.index + half_hour, 0, last_24.values, alpha=0.3, label=f"rolling_mean_24 reads 24 hours, mean {last_24.mean():.1f}")
    for lag in (1, 24, 168):
        lag_hour = cutoff - lag * one_hour
        ax.plot([lag_hour + half_hour], [jfk.loc[lag_hour]], marker="o", markersize=8, linestyle="", label=f"lag_{lag} = {jfk.loc[lag_hour]}")
    ax.plot([cutoff + half_hour], [jfk.loc[cutoff]], marker="x", markersize=10, color="black", linestyle="", label=f"target = {jfk.loc[cutoff]}")
    ax.plot([cutoff, cutoff], [0, stretch.max()], linestyle="--", color="black", label="forecast cutoff")
    ax.set_title("At midnight, the last completed hour at JFK has 297 pickups")
    ax.set_xlabel("Hour, UTC (the cutoff is 05:00 UTC, midnight in New York)")
    ax.set_ylabel("Recorded pickups")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    plt.tight_layout()
    plt.show()


def plot_split_counts(rows_per_day, validation_start, test_start):
    """Show the number of eligible targets without exposing the held out counts."""
    fig, ax = plt.subplots(figsize=(10, 3))
    for name in ("train", "validation", "test"):
        ax.bar(rows_per_day.index, rows_per_day[name], width=1, align="edge", label=name)
    for boundary in (validation_start, test_start):
        ax.axvline(boundary.tz_localize(None), color="black", linestyle="--")
    ax.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01"))
    ax.set_title("Eligible rows per New York day, with boundaries at May 1 and June 1")
    ax.set_ylabel("Eligible rows")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    plt.tight_layout()
    plt.show()


def plot_hourly_errors(june_hours, path):
    """Plot the same hourly errors on the pickup and percentage scales."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    axes[0].plot(june_hours.index, june_hours["weekly_rule_mae"], "--", color="0.4", marker="o", label="Weekly rule")
    axes[0].plot(june_hours.index, june_hours["model_mae"], color="#287271", marker="o", label="Random forest")
    axes[0].set_title("June: both forecasts miss by the fewest pickups overnight")
    axes[0].set_ylabel("June MAE (pickups)")
    axes[0].legend()
    axes[1].plot(june_hours.index, june_hours["weekly_rule_share_pct"], "--", color="0.4", marker="o")
    axes[1].plot(june_hours.index, june_hours["model_share_pct"], color="#287271", marker="o")
    axes[1].set_title("At 03:00, the weekly rule misses by 48% of the mean count and the forest by 37%")
    axes[1].set_ylabel("MAE, percent of mean count")
    axes[1].set_xlabel("Target hour (New York)")
    for ax in axes:
        ax.set_xticks(range(0, 24, 3))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def plot_daily_errors(june_days):
    """Highlight holidays that affect the June benchmark."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(june_days.index.day, june_days["weekly_rule_mae"], "--", color="0.4", marker="o", label="Weekly rule")
    ax.plot(june_days.index.day, june_days["model_mae"], color="#287271", marker="o", label="Random forest")
    ax.annotate("June 5: the weekly rule reads\nMemorial Day, May 29", xy=(5, june_days["weekly_rule_mae"].iloc[4]),
                xytext=(7, 70), arrowprops=dict(arrowstyle="->"))
    ax.annotate("June 19: Juneteenth", xy=(19, june_days["weekly_rule_mae"].iloc[18]),
                xytext=(20.5, 62), arrowprops=dict(arrowstyle="->"))
    ax.set_title("The weekly rule misses most on a holiday and one week after a holiday")
    ax.set_xlabel("Day of June 2023 (New York)")
    ax.set_ylabel("MAE (pickups per zone-hour)")
    ax.legend()
    plt.tight_layout()
    plt.show()


def check_evidence(output_dir):
    """Check the saved forecast files before displaying the worked report."""
    files = [
        "04_validation_predictions.parquet", "04_validation_metrics.csv", "04_model_spec.csv",
        "04_permutation_importance.csv", "04_test_predictions.parquet", "04_test_metrics.csv",
        "04_zone_metrics.csv", "04_hourly_error.png", "04_final_results.png",
    ]
    status = utils.check_files([output_dir / name for name in files])
    problems = status[status["status"] != "Readable"]
    if not problems.empty:
        raise ValueError(f"Rerun the steps that saved these files:\n{problems.to_string(index=False)}")
    for split in ("validation", "test"):
        predictions = pd.read_parquet(output_dir / f"04_{split}_predictions.parquet")
        metrics = pd.read_csv(output_dir / f"04_{split}_metrics.csv").set_index("model")
        assert predictions["row_id"].is_unique and not predictions.isna().any().any(), split
        for label, column in [("weekly_baseline", "baseline_prediction"), ("selected_model", "model_prediction")]:
            assert metrics.loc[label, "n"] == len(predictions), f"Check the {split} row counts."
            mae = (predictions[column] - predictions["actual"]).abs().mean()
            assert abs(mae - metrics.loc[label, "mae"]) < 1e-6, f"Check the {split} MAE for {label}."
    print(f"Verified {len(files)} evidence files. Both MAEs match the saved predictions in each period.")


def prepare_brief(output_dir):
    """Place the taxi example beside its figures, preserving any edits to the local copy."""
    for filename in ("01_release_exploration.png", "03_patterns.png", "04_dispatch_brief.md"):
        if not (output_dir / filename).exists():
            copyfile(data_file(filename), output_dir / filename)
    return output_dir / "04_dispatch_brief.md"
