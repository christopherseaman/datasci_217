---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Demo 3: Check the weekly pattern and split by target time

Does the weekly rule capture the differences between zones and hours? Use training counts to check the pattern before saving matching predictors and outcomes for each period.

Run the cells from top to bottom. Pause at the lag correlations (step 3), midnight differences by zone (4) and split boundaries (5).

## 1. Which rows can guide our choices?

Use the checked table from Demo 2 when it is available. In a fresh runtime, download the course copy. Keep the `model_eligible` rows, which have a full week of history. January through April are for exploration and fitting, so `train` holds targets before local May 1. Write the boundary as local midnight and compare it with the UTC target times.

```python
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

lecture_url = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11"
for source in ["demo/demo_utils.py", "assignment/project_utils.py"]:
    filename = Path(source).name
    if not Path(filename).exists():
        urlretrieve(f"{lecture_url}/{source}", filename)

import project_utils as utils
from demo_utils import checkpoint, plot_split_counts

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
model_path = checkpoint("02_model_table.parquet")
if model_path.parent == Path("data"):
    model_table_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert model_table_hash == "20339db0d49dc3ce14cd8bd85a3facf46597b2b64c0b993acfe8acb114e08eb2", "Course checkpoint differs from the release. Rename the cached file and rerun, or run Demo 2."
model_table = pd.read_parquet(model_path)
assert str(model_table["target_hour_utc"].dt.tz) == "UTC"
eligible = model_table.loc[model_table["model_eligible"]].copy()
assert not eligible.duplicated(["pickup_zone_id", "target_hour_utc"]).any()

timezone = "America/New_York"
validation_start = pd.Timestamp("2023-05-01", tz=timezone)
train = eligible.loc[eligible["target_hour_utc"] < validation_start].copy()
print("Read", model_path)
print(f"{len(model_table):,} table rows, {len(eligible):,} eligible, {len(train):,} training")
```

**Expect:** `52,116 table rows, 50,100 eligible, 32,532 training`. Every summary and figure in steps 2 to 4 uses `train` only. Step 5 counts May and June rows without plotting their pickup values.

## 2. How do counts vary by zone and month?

Group the training rows by zone and local month. Count every eligible hour, including hours with zero recorded pickups. Calculate the mean, standard deviation, minimum and maximum across those same hours.

```python
monthly_zone_summary = train.groupby(["pickup_zone_id", "month"], as_index=False).agg(
    n_hours=("pickup_count", "size"),
    mean_pickup_count=("pickup_count", "mean"),
    std_pickup_count=("pickup_count", "std"),
    min_pickup_count=("pickup_count", "min"),
    max_pickup_count=("pickup_count", "max"),
)
monthly_zone_summary.to_csv(output_dir / "03_monthly_zone_summary.csv", index=False)
print(len(monthly_zone_summary), "rows")
display(monthly_zone_summary.loc[monthly_zone_summary["pickup_zone_id"].isin([132, 161])].round(1))

monthly_means = monthly_zone_summary.pivot(index="pickup_zone_id", columns="month", values="mean_pickup_count")
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(monthly_means, annot=True, fmt=".1f", cmap="viridis", ax=ax,
            cbar_kws={"label": "Mean pickups per hour"})
utils.label_panel(ax, "Zones differ more than months do", "Training month", "Zone ID")
ax.tick_params(axis="y", rotation=0)
plt.tight_layout()
plt.show()
```

**Expect:** `48 rows` and a heatmap with one row per zone and one column per training month. JFK Airport (132) averages 207.6 pickups per hour in January and 240.8 in April. January has 576 rows per zone because the first eligible hour is January 8. For training periods spanning multiple years, group by local year and month together.

Zone-month means span 119.2 to 240.8 pickups per hour. No zone moves more than 44.2 between months. The zone ID therefore stays a model input, and recent counts can carry the slower monthly drift.

## 3. Which earlier count tracks the target?

Compute correlations on all eligible training rows. Sample 2,000 rows only for the pairplot so the points stay readable.

```python
cols = ["pickup_count", "lag_1", "lag_24", "lag_168"]
correlations = train[cols].corr()
correlations.to_csv(output_dir / "03_correlations.csv", index=True, index_label="feature")
display(correlations.round(2))
sample = train[cols].sample(2000, random_state=217)
sns.pairplot(sample, corner=True, plot_kws={"s": 8, "alpha": 0.4})
plt.show()
```

**Expect:** the training correlations with `pickup_count` are 0.91 for `lag_1`, 0.89 for `lag_24` and 0.94 for `lag_168`. The narrowest diagonal band belongs to the weekly lag. That makes the weekly rule a credible benchmark. Its May errors will show how much room remains for improvement.

## 4. What weekly pattern should a forecast carry?

Average the training counts by weekday and local hour with `pivot_table`, then save the heatmap.

```python
weekly_cycle = train.pivot_table(
    index="day_of_week", columns="hour", values="pickup_count", aggfunc="mean"
)
weekly_cycle.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ax = sns.heatmap(weekly_cycle, cmap="viridis")
ax.set(title="Mean pickups per zone-hour, training rows", xlabel="local hour", ylabel="")
plt.savefig(output_dir / "03_patterns.png", dpi=150, bbox_inches="tight")
plt.show()
day, hour = weekly_cycle.stack().idxmax()
print(f"Busiest cell: {day} {hour:02d}:00, {weekly_cycle.max().max():.1f} mean pickups")
```

**Expect:** `Busiest cell: Thu 18:00, 344.1 mean pickups`. Weekend counts look higher than weekdays after midnight and lower during the morning rush.

### Does the weekend increase apply to every zone?

Start with the average midnight count across all 12 zones. A single weekend adjustment would assume the same change everywhere.

```python
midnight = train[train["hour"] == 0]
overall = midnight.groupby("is_weekend")["pickup_count"].mean()
display(overall.round(1))
print(f"Weekend difference across all zones: {overall.loc[1] - overall.loc[0]:.1f} pickups")
```

**Expect:** averages of 63.7 on weekdays and 102.8 on weekends. Before adding 39.2 pickups to every zone, check how often the direction changes.

```python
midnight_means = midnight.pivot_table(index="pickup_zone_id", columns="is_weekend", values="pickup_count")
midnight_means.columns = ["Weekday", "Weekend"]
change = midnight_means["Weekend"] - midnight_means["Weekday"]
display(midnight_means.loc[[132, 161]].round(1))

ax = change.sort_values().plot.barh(figsize=(7, 4), color="#287271")
ax.axvline(0, color="black", linewidth=1)
utils.label_panel(ax, "Weekend midnight counts fall at both airports",
                  "Weekend mean minus weekday mean (pickups)", "Zone ID")
plt.tight_layout()
plt.show()
```

**Expect:** JFK (132) falls from 215.2 to 180.7, while Midtown Center (161) rises from 54.0 to 94.7. Both airport bars point left. The other ten point right.

Keep Ridge as the simple candidate. Add a forest because it can learn different weekend effects by zone and hour. Use the same May rows to find out whether that flexibility improves the forecast.

## 5. Which hours test the choice?

May is for comparing forecasts. June is for one final evaluation. Assign rows by the hour being predicted, using local midnight boundaries and comparing them with the UTC timestamps.

```python
test_start = pd.Timestamp("2023-06-01", tz=timezone)
target_time = eligible["target_hour_utc"]
masks = {
    "train": target_time < validation_start,
    "validation": (target_time >= validation_start) & (target_time < test_start),
    "test": target_time >= test_start,
}
for name, mask in masks.items():
    eligible.loc[mask, "split"] = name
assert eligible["split"].notna().all()
display(eligible["split"].value_counts())

local_day = target_time.dt.tz_convert(timezone).dt.tz_localize(None).dt.floor("D")
rows_per_day = eligible.groupby([local_day, "split"]).size().unstack()
plot_split_counts(rows_per_day, validation_start, test_start)
print("First eligible day:", rows_per_day.index.min().date(), "| rows on a 24-hour day:", int(rows_per_day.max().max()))
```

**Expect:** 32,532 training rows, 8,928 validation rows in May, and 8,640 test rows in June. Only row counts appear for May and June. The bars start on January 8 because targets from January 1 to 7 lack a full week of history. Dashed lines mark the boundaries at local midnight on May 1 and June 1. The short bar on March 12 is the 23-hour day when clocks move forward. Then `First eligible day: 2023-01-08 | rows on a 24-hour day: 288`, 12 zones times 24 hours.

## 6. Save matching X and y

Read the feature list from Demo 2’s manifest so both notebooks use the same predictors. Sort each split by target hour, then zone. Save X and y from the same sorted rows so their `row_id` values line up. X holds three identifiers and the nine features from Demo 2's manifest; y holds `row_id` and the target.

```python
TARGET = "pickup_count"
manifest = pd.read_csv(checkpoint("02_feature_manifest.csv"))
FEATURES = manifest["feature_name"].tolist()
ID_COLUMNS = ["row_id", "pickup_zone_id", "target_hour_utc"]
X_COLUMNS = ID_COLUMNS + FEATURES[1:]
Y_COLUMNS = ["row_id", TARGET]

splits = {}
for name in masks:
    rows = eligible.loc[eligible["split"] == name].sort_values(["target_hour_utc", "pickup_zone_id"])
    rows[X_COLUMNS].to_parquet(output_dir / f"03_X_{name}.parquet", index=False)
    rows[Y_COLUMNS].to_parquet(output_dir / f"03_y_{name}.parquet", index=False)
    X = pd.read_parquet(output_dir / f"03_X_{name}.parquet")
    y = pd.read_parquet(output_dir / f"03_y_{name}.parquet")
    assert X["row_id"].tolist() == y["row_id"].tolist()
    assert X[FEATURES].notna().all().all()
    splits[name] = rows
    print(name, X.shape, y.shape)
display(splits["train"][X_COLUMNS].head(3))
```

**Expect:** `train (32532, 11) (32532, 2)`, `validation (8928, 11) (8928, 2)` and `test (8640, 11) (8640, 2)`. The first three training rows are zones 132, 138 and 142 at `2023-01-08 05:00` UTC, local midnight on January 8.

The last assertion checks that eligible taxi rows have all nine predictors. On the Chicago final, keep rows with observed air temperatures at both the cutoff and target hours, even when other predictors are missing.

## 7. What does each split cover?

Record each split's row count, first and last target hour, and feature count.

```python
summary_rows = []
for name, rows in splits.items():
    summary_rows.append({
        "split": name,
        "n_rows": len(rows),
        "target_start": rows["target_hour_utc"].min(),
        "target_end": rows["target_hour_utc"].max(),
        "n_features": len(FEATURES),
    })
split_summary = pd.DataFrame(summary_rows)
split_summary.to_csv(output_dir / "03_split_summary.csv", index=False)
display(split_summary)
assert split_summary["n_rows"].sum() == len(eligible)
```

**Expect:** three rows with 9 features each. Training targets run from `2023-01-08 05:00` to `2023-05-01 03:00` UTC, validation to `2023-06-01 03:00`, and test to `2023-07-01 03:00`. The first validation hour follows the last training hour. The test period starts immediately after validation.

## Independent practice: Should dispatch exclude unusually busy hours?

Flag training counts above the upper fence, Q3 plus 1.5 times the interquartile range.

```python
q1 = train["pickup_count"].quantile(0.25)
q3 = train["pickup_count"].quantile(0.75)
upper_fence = q3 + 1.5 * (q3 - q1)
high = train["pickup_count"] > upper_fence
print(f"Q1 {q1:.0f}, Q3 {q3:.0f}, upper fence {upper_fence:.1f}")
print(f"Rows above the fence: {high.sum()} ({high.mean():.1%})")
display(train.loc[high, "pickup_zone_id"].value_counts().head(3))

ax = train["pickup_count"].plot.hist(bins=50)
ax.axvline(upper_fence, color="black", linestyle="--")
ax.set(title="Pickups per zone-hour, training rows", xlabel="pickup_count", ylabel="rows")
plt.show()
```

**Expect:**

- `Q1 45, Q3 238, upper fence 527.5`, then `Rows above the fence: 123 (0.4%)`.
- A count table led by zone 161 (Midtown Center) with 96 rows, then 132 with 11.
- A histogram with a tall bar near 0 (overnight hours), a second hump near 200, and a long right tail past the dashed fence.

Zone 161 accounts for 96 of the 123 flagged rows. Check the source or operating context before changing high counts. This pass keeps the busy hours because a large count alone gives no evidence of a recording error.
