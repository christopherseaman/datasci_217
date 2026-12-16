"""Render the project diagram and taxi figures for Lecture 11 into ../media/.

The taxi figures repeat demo steps using checkpoint files in ../demo/data.
The asserts hold each chart to the numbers the demos print.

Run from the repository root:
    uv run --project 11/demo python 11/scripts/generate_lecture_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

LECTURE_DIR = Path(__file__).resolve().parents[1]
DATA = LECTURE_DIR / "demo" / "data"
MODEL_TABLE = DATA / "02_model_table.parquet"
NEW_YORK = "America/New_York"
TEAL, GRAY = "#287271", "0.6"
FEATURES = [
    "pickup_zone_id", "lag_1", "lag_24", "lag_168", "rolling_mean_24",
    "rolling_mean_168", "target_hour_sin", "target_hour_cos", "is_weekend",
]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, filename):
    fig.savefig(LECTURE_DIR / "media" / filename, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", filename)


def project_workflow():
    """Keep the two revision paths on the training side of the test boundary."""
    fig, ax = plt.subplots(figsize=(12, 4.4))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(-1.5, 10.5), ylim=(-0.8, 3.6))
    ax.set_axis_off()
    steps = [
        (0, 2, "Question", "Target and benchmark"),
        (3, 2, "Coverage", "Who and when?"),
        (6, 2, "Clean and log", "Which values changed?"),
        (9, 2, "Grid and features", "What was known?"),
        (9, 0, "Explore training rows", "Which patterns recur?"),
        (6, 0, "Validate and freeze", "Which model to keep?"),
        (3, 0, "Test once", "Same rows, both forecasts"),
        (0, 0, "Report", "How much and where?"),
    ]
    for i, (x, y, title, detail) in enumerate(steps, 1):
        fill, ink = ("#e4f2ef", "#155f58") if i <= 6 else ("#e2eff9", "#1d4a69")
        ax.add_patch(FancyBboxPatch((x - 1.23, y - 0.52), 2.46, 1.04, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=fill, edgecolor=ink))
        ax.text(x, y + 0.14, f"{i}. {title}", ha="center", va="center", color=ink, weight="bold", fontsize=12)
        ax.text(x, y - 0.16, detail, ha="center", va="center", fontsize=10, color="#223746")
        if i < len(steps):
            nx, ny = steps[i][:2]
            dx, dy = (nx - x) * 0.42, (ny - y) * 0.28
            offset = 0.7 if dy else 0  # Leave room for the feedback arrow.
            ax.annotate("", (nx - dx + offset, ny - dy), (x + dx + offset, y + dy),
                        arrowprops={"arrowstyle": "-|>", "lw": 1.6, "color": "#223746"})
    for x, y, end, label in [(3, 2.56, 2.56, "Missing places? Narrow the question."),
                             (9, 0.56, 1.44, "Suspect values? Recheck the rules.")]:
        ax.plot([x, x, x - 3], [y, y + 0.38, y + 0.38], "--", color="#98501f")
        ax.annotate("", (x - 3, end), (x - 3, y + 0.38),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": "#98501f"})
        ax.text(x - 1.5, y + 0.47, label, ha="center", va="bottom", color="#88441a", fontsize=11)
    save(fig, "project_workflow.png")


def training_rows(table):
    """Demo 3's training rows: eligible rows with targets before local May 1."""
    table = table[table["model_eligible"]].rename(columns={"hour": "hour_of_day"})
    train = table[table["target_hour_utc"] < pd.Timestamp("2023-05-01", tz=NEW_YORK)]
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
    grid.figure.suptitle("Training rows: the count 168 hours earlier tracks the target most closely (r = 0.94)", y=1.02)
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
    ax.set(title="Training rows: pickups peak on Thursday at 18:00 and are lowest before 06:00", xlabel="Target hour in New York", ylabel="")
    ax.tick_params(axis="both", labelrotation=0)
    save(fig, "taxi_weekly_pattern.png")


def coverage(table):
    zone_names = pd.read_csv(DATA / "taxi_zone_lookup.csv").set_index("LocationID")["Zone"]
    absent = (~table["source_observed"]).groupby(table["pickup_zone_id"]).sum().sort_values()
    hours = table["target_hour_utc"].nunique()
    assert hours == 4_343 and absent.loc[138] == 247 and absent.drop(138).max() == 43
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh(zone_names.loc[absent.index], absent, color=[TEAL if zone == 138 else GRAY for zone in absent.index])
    ax.bar_label(ax.containers[0], padding=3)
    fig.suptitle("LaGuardia has 247 hours with no recorded pickups")
    ax.set(xlabel="Hours without a counts row out of 4,343 hours, January to June 2023")
    save(fig, "taxi_coverage.png")


def cutoff_picture(table):
    """Demo 2, step 4: the week of JFK counts before one forecast cutoff."""
    jfk = table[table["pickup_zone_id"] == 132].set_index("target_hour_utc")["pickup_count"]
    cutoff = pd.Timestamp("2023-01-08", tz=NEW_YORK).tz_convert("UTC")
    hour, half = pd.Timedelta(hours=1), pd.Timedelta(minutes=30)
    stretch = jfk.loc[cutoff - 170 * hour : cutoff]
    last_24 = jfk.loc[cutoff - 24 * hour : cutoff - hour]
    lags = {lag: int(jfk.loc[cutoff - lag * hour]) for lag in (1, 24, 168)}
    assert lags == {1: 297, 24: 113, 168: 258} and jfk.loc[cutoff] == 194 and round(last_24.mean(), 1) == 214.9
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.plot(stretch.index + half, stretch.values, color=GRAY, label="Recorded pickups")
    ax.fill_between(last_24.index + half, 0, last_24.values, alpha=0.3, color=TEAL,
                    label=f"24-hour window, mean {last_24.mean():.1f}")
    for lag, count in lags.items():
        ax.plot([cutoff - lag * hour + half], [count], "o", markersize=9, label=f"lag_{lag} = {count}")
    ax.plot([cutoff + half], [jfk.loc[cutoff]], "x", color="black", markersize=11, markeredgewidth=2.5,
            label=f"target = {jfk.loc[cutoff]}")
    ax.axvline(cutoff, linestyle="--", color="black", label="forecast cutoff")
    ax.set(title="At midnight, the last completed hour at JFK has 297 pickups",
           xlabel="Hour, UTC (the cutoff is 05:00 UTC on January 8, midnight in New York)", ylabel="Pickups")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    save(fig, "taxi_cutoff.png")


def split_timeline(table):
    summary = pd.read_csv(DATA / "03_split_summary.csv").set_index("split")
    assert summary["n_rows"].tolist() == [32_532, 8_928, 8_640]
    targets = table.loc[table["model_eligible"], "target_hour_utc"]
    local_days = targets.dt.tz_convert(NEW_YORK).dt.tz_localize(None).dt.floor("D")
    daily = local_days.value_counts().sort_index()
    assert daily.loc["2023-03-12"] == 276 and daily.max() == 288
    spans = [
        ("2023-01-08", "2023-05-01", "#8ab6d6", "train", "explore and fit"),
        ("2023-05-01", "2023-06-01", "#f2c14e", "validation", "choose and freeze"),
        ("2023-06-01", "2023-07-01", "#e07a5f", "test", "score once"),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.bar(daily.index, daily.values, width=1, align="edge", color="0.35")
    top = daily.max() * 1.45
    ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-08"), color="0.93", linewidth=0)
    for start, end, color, split, purpose in spans:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        count = daily[(daily.index >= start) & (daily.index < end)].sum()
        assert count == summary.loc[split, "n_rows"]
        label = f"{split.title()}\n{count:,} rows\n{purpose}"
        ax.axvspan(start, end, color=color, alpha=0.45, linewidth=0)
        ax.text(start + (end - start) / 2, top * 0.97, label, ha="center", va="top", fontsize=10)
    ax.text(pd.Timestamp("2023-01-04 12:00"), top * 0.97, "history only", rotation=90, ha="center", va="top", fontsize=10)
    ax.annotate("March 12 has 23 hours", xy=(pd.Timestamp("2023-03-12 12:00"), 276),
                xytext=(pd.Timestamp("2023-02-15"), 170), color="white",
                arrowprops={"arrowstyle": "->", "color": "white"})
    ax.set(title="Each eligible target hour contributes one row per zone",
           xlabel="Target day (New York)", ylabel="Eligible rows per day, 12 zones", yticks=[0, 96, 192, 288],
           ylim=(0, top), xlim=(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01")))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig, "taxi_split_timeline.png")


def load_split(name):
    X = pd.read_parquet(DATA / f"03_X_{name}.parquet")
    y = pd.read_parquet(DATA / f"03_y_{name}.parquet")
    assert X["row_id"].tolist() == y["row_id"].tolist()
    return X, y["pickup_count"]


def build_pipeline(model):
    """Demo 4's pipeline: one-hot zone, imputed and scaled numeric inputs."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([("zone", categorical, FEATURES[:1]), ("numeric", numeric, FEATURES[1:])])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def forest():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=217, n_jobs=1)


def validation_candidates(X_train, y_train, X_validation, y_validation):
    candidates = {
        "ridge_alpha_0.1": Ridge(alpha=0.1, random_state=217), "ridge_alpha_10": Ridge(alpha=10.0, random_state=217),
        "ridge_alpha_1000": Ridge(alpha=1000.0, random_state=217), "random_forest": forest(),
    }
    may_mae = {"weekly_baseline": mean_absolute_error(y_validation, X_validation["lag_168"])}
    for name, model in candidates.items():
        fitted = build_pipeline(model).fit(X_train[FEATURES], y_train)
        may_mae[name] = mean_absolute_error(y_validation, np.maximum(fitted.predict(X_validation[FEATURES]), 0))
    may_mae = pd.Series(may_mae)
    print(may_mae.round(3))
    assert may_mae.round(3).tolist() == [29.437, 24.035, 24.036, 24.282, 21.911]
    labels = ["Weekly rule (same hour last week)", "Ridge, alpha 0.1", "Ridge, alpha 10", "Ridge, alpha 1000", "Random forest"]
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.barh(labels, may_mae, color=[GRAY] * 4 + [TEAL])
    ax.bar_label(ax.containers[0], fmt="%.1f", padding=3)
    ax.invert_yaxis()
    fig.suptitle("May: the random forest misses by 7.5 fewer pickups than the weekly rule")
    ax.set(xlabel="May MAE (pickups per zone-hour), 8,928 rows", xlim=(0, 33))
    save(fig, "taxi_validation_candidates.png")


def june_forecasts(X_train, y_train, X_validation, y_validation):
    """Demo 4, step 5: refit the frozen forest on January to May and forecast June once."""
    X_test, y_test = load_split("test")
    pipeline = build_pipeline(forest()).fit(pd.concat([X_train, X_validation])[FEATURES], pd.concat([y_train, y_validation]))
    june = X_test[["pickup_zone_id", "target_hour_utc"]].copy()
    june["actual"] = y_test
    june["weekly_rule"] = X_test["lag_168"]
    june["forest"] = np.maximum(pipeline.predict(X_test[FEATURES]), 0)
    june["local_time"] = june["target_hour_utc"].dt.tz_convert(NEW_YORK).dt.tz_localize(None)
    for name in ("weekly_rule", "forest"):
        june[f"{name}_miss"] = (june[name] - june["actual"]).abs()
    assert june[["weekly_rule_miss", "forest_miss"]].mean().round(3).tolist() == [32.285, 22.216]
    return june


def hourly_error(june):
    hours = june.groupby(june["local_time"].dt.hour).agg(
        mean_count=("actual", "mean"), weekly_rule=("weekly_rule_miss", "mean"), forest=("forest_miss", "mean"))
    hours["share"] = 100 * hours["forest"] / hours["mean_count"]
    hours["weekly_share"] = 100 * hours["weekly_rule"] / hours["mean_count"]
    print(hours.round(1))
    assert hours["share"].nlargest(6).index.sort_values().tolist() == [0, 1, 2, 3, 4, 5]
    assert hours.loc[4, ["mean_count", "forest", "share"]].round(1).tolist() == [12.4, 3.9, 31.2]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, layout="constrained")
    axes[0].plot(hours.index, hours["weekly_rule"], "--o", color="0.4", label="Weekly rule")
    axes[0].plot(hours.index, hours["forest"], "-o", color=TEAL, label="Random forest")
    axes[0].set(title="June: both forecasts miss by the fewest pickups overnight", ylabel="MAE (pickups)")
    axes[0].legend(frameon=False)
    axes[1].plot(hours.index, hours["weekly_share"], "--o", color="0.4")
    axes[1].plot(hours.index, hours["share"], "-o", color=TEAL)
    axes[1].set(title="At 03:00, those errors reach 48% and 37% of the mean count",
                ylabel="MAE as a percent\nof the mean count", xlabel="Target hour (New York)", xticks=range(0, 24, 3))
    save(fig, "taxi_hourly_error.png")


def jfk_week(june):
    week = june[june["pickup_zone_id"] == 132].iloc[:168]
    assert week[["weekly_rule_miss", "forest_miss"]].mean().round(1).tolist() == [47.7, 38.6]
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.plot(week["local_time"], week["actual"], color="black", label="Recorded")
    ax.plot(week["local_time"], week["weekly_rule"], "--", color="0.5", label="Weekly rule")
    ax.plot(week["local_time"], week["forest"], color=TEAL, label="Random forest")
    ax.set(title="JFK, June 1 to 7: on June 5 the weekly rule repeats Memorial Day's evening peak",
           xlabel="Target hour (New York)", ylabel="Pickups", ylim=(-20, 800))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    ax.legend(frameon=False, ncols=3, loc="upper left")
    save(fig, "taxi_final_results.png")


if __name__ == "__main__":
    project_workflow()
    table = pd.read_parquet(MODEL_TABLE)
    coverage(table)
    cutoff_picture(table)
    train = training_rows(table)
    assert len(train) == 32_532
    taxi_pairplot(train)
    weekly_pattern(train)
    split_timeline(table)
    splits = [*load_split("train"), *load_split("validation")]
    validation_candidates(*splits)
    june = june_forecasts(*splits)
    hourly_error(june)
    jfk_week(june)
