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

# Demo 3: Decide what the next-hour forecast can use

The dispatch planning team needs a pickup forecast for each zone as each target hour begins. Explore earlier pickup counts to check dispatch's weekly rule, then set aside later hours and save matching model inputs.

Run the cells from top to bottom.

```python
# If Colab asks to restart after installation, restart and run the notebook from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 pyarrow==25.0.0 matplotlib==3.11.1 seaborn==0.13.2
```

## 1. Which rows can guide our choices?

Use the checked table from Demo 2 when it is available. In a fresh runtime, download the course copy. Keep the `model_eligible` rows, which have a full week of history. January through April are for exploration and fitting, so `train` holds targets before local May 1. Write the boundary as local midnight and compare it with the UTC target times.

```python
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

base_url = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
model_path = output_dir / "02_model_table.parquet"
if not model_path.exists():
    model_path = Path("data") / model_path.name
    model_path.parent.mkdir(exist_ok=True)
    if not model_path.exists():
        urlretrieve(f"{base_url}/{model_path.name}", model_path)

model_table_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
if model_path.parent == Path("data"):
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

**Expect:** `52,116 table rows, 50,100 eligible, 32,532 training`. Every summary and figure in steps 2 to 4 uses `train` only. May and June rows stay unopened until step 5.

## 2. How do counts vary by zone and month?

Group the training rows by zone and local month. Summarize `pickup_count` with its count, mean, standard deviation, minimum and maximum, then save the table.

```python
monthly_zone_summary = train.groupby(["pickup_zone_id", "month"], as_index=False).agg(
    n_observed=("pickup_count", "count"),
    mean_pickup_count=("pickup_count", "mean"),
    std_pickup_count=("pickup_count", "std"),
    min_pickup_count=("pickup_count", "min"),
    max_pickup_count=("pickup_count", "max"),
)
monthly_zone_summary.to_csv(output_dir / "03_monthly_zone_summary.csv", index=False)
print(len(monthly_zone_summary), "rows")
display(monthly_zone_summary.loc[monthly_zone_summary["pickup_zone_id"].isin([132, 161])].round(1))

monthly_means = monthly_zone_summary.pivot(index="month", columns="pickup_zone_id", values="mean_pickup_count")
ax = monthly_means.plot(marker="o", figsize=(8, 4))
ax.set_title("Zones differ more than months do")
ax.set_xlabel("Training month")
ax.set_ylabel("Mean pickups per hour")
ax.set_xticks([1, 2, 3, 4])
ax.legend(title="Zone ID", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
plt.tight_layout()
plt.show()
```

**Expect:** `48 rows`, one per zone and training month. JFK Airport (132) averages 207.6 pickups per hour in January and 240.8 in April. January has 576 rows per zone because the first eligible hour is January 8. The final groups by station, local year and month, because its training period spans two years.

Zone-month means span 119.2 to 240.8 pickups per hour. No zone moves more than 44.2 between months. The zone ID therefore stays a model input, and recent counts can carry the slower monthly drift.

### Check unusually busy hours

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

## 3. Which earlier count tracks the target?

Draw 2,000 training rows so the pairplot stays readable. Compute their correlation matrix with `.corr()` and save it with its row labels as the first column.

```python
cols = ["pickup_count", "lag_1", "lag_24", "lag_168"]
sample = train[cols].sample(2000, random_state=217)
correlations = sample.corr()
correlations.to_csv(output_dir / "03_correlations.csv", index=True, index_label="feature")
display(correlations.round(2))
sns.pairplot(sample, corner=True, plot_kws={"s": 8, "alpha": 0.4})
plt.show()
```

**Expect:** a 4-by-4 correlation table where `pickup_count` correlates 0.91 with `lag_1`, 0.88 with `lag_24`, and 0.94 with `lag_168`. The corner pairplot's scatter plots are straight diagonal bands. The week-old count tracks the target most closely. That supports dispatch's weekly rule as the benchmark: predict the count from 168 elapsed hours earlier. Correlation suggests candidates. May errors will show whether using more features helps. The final correlates seven current weather readings, and its benchmark is the current temperature.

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

**Expect:** a 7-by-24 heatmap, dark before 06:00 every day and brightest on weekday evenings. Saturday and Sunday are brighter than weekdays from 00:00 to 03:00 and darker from 07:00 to 09:00. Then `Busiest cell: Thu 18:00, 344.1 mean pickups`. The `is_weekend` flag lets a model shift the forecast up or down by a fixed amount on weekends. The week-old count carries hour-by-hour differences between weekdays and weekends. The final draws monthly and local-hour temperature lines with matplotlib.

### Compare midnight counts at JFK and Midtown

Dispatch wants to know whether midnight pickup counts look similar at JFK Airport (132) and Midtown Center (161) on weekdays and weekends.

```python
midnight = train.loc[(train["hour"] == 0) & train["pickup_zone_id"].isin([132, 161])]
midnight_counts = midnight.groupby(["pickup_zone_id", "is_weekend"], as_index=False).agg(
    n_hours=("pickup_count", "count"),
    mean_pickup_count=("pickup_count", "mean"),
)
display(midnight_counts.round(1))

midnight_means = midnight_counts.pivot(index="pickup_zone_id", columns="is_weekend", values="mean_pickup_count")
ax = midnight_means.plot.bar(figsize=(6, 3.5))
ax.tick_params(axis="x", rotation=0)
ax.set_title("At midnight, weekends lower JFK's count and raise Midtown Center's")
ax.set_xlabel("Zone ID")
ax.set_ylabel("Mean pickups at 00:00")
plt.tight_layout()
plt.show()
```

**Expect:** four rows over 80 weekday and 33 weekend midnights per zone. JFK averages 215.2 pickups on weekdays and 180.7 on weekends. Midtown Center averages 54.0 and 94.7. The paired bars move in opposite directions, so one fixed weekend shift cannot fit both zones. Demo 4 compares a linear model with a model that can shift each zone separately.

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
fig, ax = plt.subplots(figsize=(10, 3))
for name in masks:
    ax.bar(rows_per_day.index, rows_per_day[name], width=1, label=name)
for boundary in (validation_start, test_start):
    ax.axvline(boundary.tz_localize(None), color="black", linestyle="--")
ax.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01"))
ax.set_title("Eligible rows per New York day, with boundaries at May 1 and June 1")
ax.set_ylabel("Eligible rows")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
plt.tight_layout()
plt.show()
print("First eligible day:", rows_per_day.index.min().date(), "| rows on a 24-hour day:", int(rows_per_day.max().max()))
```

**Expect:** 32,532 training rows, 8,928 validation rows in May, and 8,640 test rows in June. Only row counts appear for May and June. The bars start on January 8 because targets from January 1 to 7 lack a full week of history. Dashed lines mark the boundaries at local midnight on May 1 and June 1. The short bar on March 12 is the 23-hour day when clocks move forward. Then `First eligible day: 2023-01-08 | rows on a 24-hour day: 288`, 12 zones times 24 hours.

## 6. Save matching X and y

Sort each split by target hour, then zone. Save X and y from the same sorted rows so their `row_id` values line up. X holds three identifiers and the nine features from Demo 2's manifest; y holds `row_id` and the target.

```python
TARGET = "pickup_count"
FEATURES = [
    "pickup_zone_id", "lag_1", "lag_24", "lag_168", "rolling_mean_24",
    "rolling_mean_168", "target_hour_sin", "target_hour_cos", "is_weekend",
]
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
display(X.head(3))
```

**Expect:** `train (32532, 11) (32532, 2)`, `validation (8928, 11) (8928, 2)` and `test (8640, 11) (8640, 2)`. The first three test rows are zones 132, 138 and 142 at `2023-06-01 04:00` UTC, local midnight on June 1. The final keeps rows with missing weather predictors, and its pipeline's imputer fills them.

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

**Expect:** three rows with 9 features each. Training targets run from `2023-01-08 05:00` to `2023-05-01 03:00` UTC, validation to `2023-06-01 03:00`, and test to `2023-07-01 03:00`. Demo 4 reads these files.
