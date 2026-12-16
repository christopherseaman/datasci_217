"""Downloads, charts and evidence checks specific to the NYC taxi notebooks."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from urllib.request import urlretrieve

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import project_utils as utils

DATA_URL = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
MANIFEST_SHA256 = "c97af7dec1b6b99ecb6a4660b645c3e1af71033aa3a4009dddea642c55ea0fc9"
LAGUARDIA_SHA256 = "ea2c2c78d05b4a6532a2cb8ddac376df9b5499f667e1be52a96f7dcd69f036e5"
MODEL_TABLE_SHA256 = "20339db0d49dc3ce14cd8bd85a3facf46597b2b64c0b993acfe8acb114e08eb2"


def data_file(filename):
    """Fetch a missing course file once and keep the source separate from analysis outputs."""
    path = Path("data") / filename
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urlretrieve(f"{DATA_URL}/{filename}", path)
    return path


def _verify(path, checks):
    """Count matching values or identify the first difference in a course file."""
    for label, (observed, expected) in checks.items():
        if observed != expected:
            raise ValueError(
                f"{path} has {label} {observed}, expected {expected}. "
                f"Rename {path} and rerun from the top to download a fresh copy."
            )
    return len(checks)


def _verify_file(path, sha256, byte_size=None):
    checks = {}
    if byte_size is not None:
        checks["byte size"] = (path.stat().st_size, byte_size)
    checks["SHA-256"] = (hashlib.sha256(path.read_bytes()).hexdigest(), sha256)
    return _verify(path, checks)


def load_verified_release(manifest_path):
    """Verify the taxi release before returning its manifest, trips and hourly counts."""
    passed = _verify_file(manifest_path, MANIFEST_SHA256)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = {}
    for key, artifact in manifest["artifacts"].items():
        paths[key] = data_file(artifact["filename"])
        passed += _verify_file(paths[key], artifact["sha256"], artifact["byte_size"])

    events = pd.read_parquet(paths["sample"])
    counts = pd.read_parquet(paths["panel"])
    for name, path, frame in [("sample", paths["sample"], events), ("counts", paths["panel"], counts)]:
        passed += _verify(path, {
            "row count": (len(frame), manifest[f"{name}_rows"]),
            "column names": (list(frame.columns), manifest[f"{name}_columns"]),
        })
    print(f"{passed} checks passed for {manifest['release_id']}.")
    return manifest, events, counts


def load_laguardia_trips():
    """Verify the separate January 6 extract before loading all LaGuardia trips."""
    path = data_file("yellow_taxi_2023_01_06_laguardia_trips.parquet")
    _verify_file(path, LAGUARDIA_SHA256)
    return pd.read_parquet(path)


def checkpoint(filename):
    """Prefer the previous notebook's output, falling back to the published checkpoint."""
    path = Path("output") / filename
    if path.exists():
        return path
    path = data_file(filename)
    if filename == "02_model_table.parquet":
        _verify_file(path, MODEL_TABLE_SHA256)
    return path


def plot_cutoff(jfk, cutoff):
    """Return the JFK history and the two hours on either side of the cutoff."""
    hour = pd.Timedelta(hours=1)
    history = jfk.loc[cutoff - 168 * hour : cutoff - hour]
    last_day = history.loc[cutoff - 24 * hour :]
    fig, (week, detail) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=[2, 1], layout="constrained")
    week.plot(history.index + hour / 2, history, color="0.55")
    week.axvspan(cutoff - 24 * hour, cutoff, color="#d4ebe6", zorder=0,
                 label=f"Last 24 hours, mean {last_day.mean():.1f}")
    for lag, color in [(168, "#744a91"), (24, "#276499"), (1, "#17675f")]:
        start = cutoff - lag * hour
        week.plot(start + hour / 2, jfk.loc[start], "o", color=color, markersize=8,
                  label=f"lag_{lag} = {jfk.loc[start]}")
    week.set(title="JFK pickups known at the cutoff", ylabel="Recorded pickups", xlabel="Date in UTC")
    week.xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz="UTC"))
    week.set_ylim(0, history.max() * 1.3)
    week.legend(loc="upper center", ncols=2, frameon=False)

    # One hour is too narrow on the weekly scale to separate the input and the outcome.
    bars = detail.bar([0, 1], [jfk.loc[cutoff - hour], jfk.loc[cutoff]], width=0.65,
                      color=["#17675f", "#ae5025"])
    detail.bar_label(bars, padding=4, fontsize=12)
    detail.axvline(0.5, color="black", linestyle="--")
    detail.set_xticks([0, 1], [f"{cutoff - hour:%H:%M} to {cutoff:%H:%M}\nlag_1",
                               f"{cutoff:%H:%M} to {cutoff + hour:%H:%M}\ntarget"])
    local = cutoff.tz_convert("America/New_York")
    detail.set(title=f"{local:%H:%M} in New York ({cutoff:%H:%M} UTC)",
               xlabel=f"{cutoff:%B %d} in UTC", ylabel="Recorded pickups")
    detail.margins(y=0.16)
    return fig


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
