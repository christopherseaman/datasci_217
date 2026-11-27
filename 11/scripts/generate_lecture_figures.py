"""Render the training figures for Lecture 11 into ../media/.

Both figures use Demo 2's hourly history and Demo 3's training cutoff.
The error-by-hour figure comes from running Demo 4. Copy its
output/04_mae_by_hour.png to media/taxi_hourly_errors.png.

Run from the repository root:
    uv run --project 11/demo python 11/scripts/generate_lecture_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

LECTURE_DIR = Path(__file__).resolve().parents[1]
PANEL = LECTURE_DIR / "demo" / "data" / "yellow_taxi_2023_h1_zone_hour_counts.parquet"


def training_rows():
    """Demo 3's training rows: past-only lags, sorted by target hour then zone."""
    table = pd.read_parquet(PANEL).sort_values(["pickup_zone_id", "target_hour_utc"]).copy()
    local = table["target_hour_utc"].dt.tz_convert("America/New_York")
    table["hour_of_day"] = local.dt.hour
    table["day_of_week"] = local.dt.dayofweek
    grouped = table.groupby("pickup_zone_id", sort=False)["pickup_count"]
    for lag in (1, 24, 168):
        table[f"lag_{lag}"] = grouped.shift(lag)
    table = table.dropna(subset=["lag_168"]).sort_values(["target_hour_utc", "pickup_zone_id"])
    train = table[table["target_hour_utc"] < pd.Timestamp("2023-05-01", tz="America/New_York")]
    return train.reset_index(drop=True)


def taxi_pairplot(train):
    cols = ["pickup_count", "lag_1", "lag_24", "lag_168"]
    sample = train[cols].sample(2000, random_state=217)
    corr = sample.corr().round(2)
    print(corr)
    assert corr.loc["pickup_count", "lag_168"] == 0.94
    assert corr.loc["pickup_count", "lag_1"] == 0.91
    assert corr.loc["pickup_count", "lag_24"] == 0.88
    sample.columns = ["Pickups", "1 hour earlier", "24 hours earlier", "168 hours earlier"]
    grid = sns.pairplot(sample, corner=True, height=1.9, plot_kws={"s": 8, "alpha": 0.4})
    grid.figure.savefig(LECTURE_DIR / "media" / "taxi_pairplot.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(grid.figure)
    print("wrote taxi_pairplot.png")


def weekly_pattern(train):
    means = train.pivot_table(index="day_of_week", columns="hour_of_day", values="pickup_count")
    means.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert means.stack().idxmax() == ("Thu", 18)
    assert round(means.loc["Thu", 18], 1) == 344.1
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    sns.heatmap(means, cmap="viridis", ax=ax, cbar_kws={"label": "Mean pickups per zone-hour"})
    ax.set(title="When do pickups peak in the 12 study zones?", xlabel="Target hour in New York", ylabel="")
    ax.tick_params(axis="both", labelrotation=0)
    fig.savefig(LECTURE_DIR / "media" / "taxi_weekly_pattern.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    train = training_rows()
    assert len(train) == 32_532
    taxi_pairplot(train)
    weekly_pattern(train)
