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

The dispatch planning team needs a pickup forecast for each zone as each target hour begins. Decide what the forecast can know, set aside later hours, and use earlier pickup counts to choose a benchmark.

Run the cells from top to bottom.

```python
# If Colab asks to restart after installation, restart and run the notebook from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 pyarrow==25.0.0 matplotlib==3.11.1 seaborn==0.13.2
```

## 1. Open the model table

Use the checked table from Demo 2 when it is available. In a fresh runtime, download the course copy made from the verified panel.

```python
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

model_path = Path("output/02_model_table.parquet")
if not model_path.exists():
    model_path = Path("data") / model_path.name
    model_path.parent.mkdir(exist_ok=True)
    if not model_path.exists():
        base_url = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
        urlretrieve(f"{base_url}/{model_path.name}", model_path)

model_table_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
if model_path.parent == Path("data"):
    assert model_table_hash == "c547e6c1c609abb84d348f29917f5d6264c65572e91c959127e2f5c9addb8b18", "Course checkpoint differs from the release. Rename the cached file and rerun, or run Demo 2."
model_table = pd.read_parquet(model_path)
grain = ["pickup_zone_id", "target_hour_utc"]
assert len(model_table) == 50100 and not model_table.duplicated(grain).any()
assert str(model_table["target_hour_utc"].dt.tz) == "UTC"
print("Read", model_path)
print(f"{len(model_table):,} model rows")
```

**Expect:** 50,100 rows at one row per zone and target hour.

## 2. Which hours can guide our choices?

January through April are for exploration and fitting. May is for comparing forecasts. June is for one final evaluation. Assign rows by the hour being predicted, using local midnight boundaries and comparing them with the UTC timestamps.

```python
timezone = "America/New_York"
boundaries = {"validation_start": "2023-05-01", "test_start": "2023-06-01"}
validation_start = pd.Timestamp(boundaries["validation_start"], tz=timezone)
test_start = pd.Timestamp(boundaries["test_start"], tz=timezone)
target_time = model_table["target_hour_utc"]
masks = {
    "train": target_time < validation_start,
    "validation": (target_time >= validation_start) & (target_time < test_start),
    "test": target_time >= test_start,
}
train = model_table.loc[masks["train"]].copy()
split_summary = pd.DataFrame({
    "rows": {name: int(mask.sum()) for name, mask in masks.items()},
    "first_local": {
        name: model_table.loc[mask, "target_hour_local"].min() for name, mask in masks.items()
    },
    "last_local": {
        name: model_table.loc[mask, "target_hour_local"].max() for name, mask in masks.items()
    },
})
display(split_summary)

assert split_summary["rows"].sum() == len(model_table)
assert split_summary.loc["train", "last_local"] < split_summary.loc["validation", "first_local"]
assert split_summary.loc["validation", "last_local"] < split_summary.loc["test", "first_local"]
```

**Expect:** 32,532 training rows from January 8 through April 30, 8,928 validation rows in May, and 8,640 test rows in June. Only timestamp coverage and row counts appear for May and June.

## 3. What is known when dispatch needs the forecast?

Issue each forecast at the start of target hour _t_. The zone and local calendar fields are known then. The latest completed count covers _t−1_, and the count for _t_ becomes the label when _t_ ends. This exercise assumes each count becomes available immediately at the end of its hour.

| Columns | Available at the cutoff |
| --- | --- |
| Zone, hour, weekday, month, weekend flag | Known from the target's location and calendar |
| Lags 1, 24, and 168 | Counts from completed hours |
| Rolling means over 24 and 168 hours | Windows ending at the previous completed hour |
| Current `pickup_count` | Label available one hour after issuance |

With delayed reporting, move history back far enough for the counts to be available. The same delay applies to training labels: the last April target ends at the first May forecast cutoff, so a delay would exclude it from that fit.

```python
TARGET = "pickup_count"
FEATURES = [
    "pickup_zone_id", "hour_of_day", "day_of_week", "month", "is_weekend",
    "lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168",
]
assert TARGET not in FEATURES
assert "target_hour_utc" not in FEATURES and "target_hour_local" not in FEATURES
assert train[TARGET].notna().all()
display(train[FEATURES].isna().sum().rename("missing_train").to_frame())
```

**Expect:** zero missing values for all ten eligible training features.

## 4. An EDA pass on training rows

The table checks established the grain and completeness. Use only `train` to examine the count distribution, identify repeatable patterns, and choose what to carry into validation.

### Check unusually busy hours

```python
import matplotlib.pyplot as plt
import seaborn as sns

q1, q3 = train["pickup_count"].quantile([0.25, 0.75])
upper_fence = q3 + 1.5 * (q3 - q1)
high = train["pickup_count"] > upper_fence
print(f"Q1 {q1:.0f}, Q3 {q3:.0f}, upper fence {upper_fence:.1f}")
print(f"Rows above the fence: {high.sum()} ({high.mean():.1%})")
display(train.loc[high, "pickup_zone_id"].value_counts().head(3))

ax = train["pickup_count"].hist(bins=50)
ax.axvline(upper_fence, color="black", linestyle="--")
ax.set(title="Pickups per zone-hour, training rows", xlabel="pickup_count", ylabel="rows")
plt.show()
```

**Expect:**

- `Q1 45, Q3 238, upper fence 527.5`, then `Rows above the fence: 123 (0.4%)`.
- A count table led by zone 161 (Midtown Center) with 96 rows, then 132 with 11.
- A histogram with a tall bar near 0 (overnight hours), a second hump near 200, and a long right tail past the dashed fence.

Zone 161 accounts for 96 of the 123 flagged rows. Check the source or operating context before changing high counts. This pass keeps the busy hours because a large count alone gives no evidence of a recording error.

### Compare the target with earlier counts

```python
cols = ["pickup_count", "lag_1", "lag_24", "lag_168"]
sample = train[cols].sample(2000, random_state=217)
display(sample.corr().round(2))
sns.pairplot(sample, corner=True, plot_kws={"s": 8, "alpha": 0.4})
plt.show()
```

**Expect:** a 4-by-4 correlation table where `pickup_count` correlates 0.91 with `lag_1`, 0.88 with `lag_24`, and 0.94 with `lag_168`, then a corner pairplot whose scatter plots are straight diagonal bands. The week-old count tracks the target most closely in this sample. That gives dispatch a simple benchmark: predict the count from 168 elapsed hours earlier. Correlation suggests candidates. May errors will show whether using more features helps.

### Compare weekdays and weekends

`cbar_kws` labels the color bar.

```python
weekly_cycle = train.pivot_table(
    index="day_of_week", columns="hour_of_day", values="pickup_count", aggfunc="mean"
)
weekly_cycle.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ax = sns.heatmap(weekly_cycle, cmap="viridis", cbar_kws={"label": "mean pickups"})
ax.set(title="Mean pickups per zone-hour, training rows", xlabel="local hour", ylabel="")
plt.show()
day, hour = weekly_cycle.stack().idxmax()
print(f"Busiest cell: {day} {hour:02d}:00, {weekly_cycle.max().max():.1f} mean pickups")
```

**Expect:** a 7-by-24 heatmap, dark before 06:00 every day and brightest on weekday evenings; Saturday and Sunday are brighter than weekdays from 00:00 to 03:00 and darker from 07:00 to 09:00. Then `Busiest cell: Thu 18:00, 344.1 mean pickups`. The `is_weekend` flag lets Ridge shift the forecast up or down by a fixed amount on weekends. The week-old count carries hour-by-hour differences between weekdays and weekends.

### Check hourly and zone differences

```python
train_hour_pattern = train.groupby("hour_of_day", as_index=False).agg(
    mean_pickups=("pickup_count", "mean"),
    median_pickups=("pickup_count", "median"),
)
train_zone_pattern = train.groupby("pickup_zone_id", as_index=False).agg(
    mean_pickups=("pickup_count", "mean"),
    total_pickups=("pickup_count", "sum"),
)

display(train_hour_pattern.round(1))
display(train_zone_pattern.sort_values("mean_pickups", ascending=False).round(1))
```

**Expect:** training counts average about 10.0 pickups per zone-hour at 04:00 and 293.2 at 18:00. JFK Airport averages 219.4 across hours, compared with 124.6 in zone 239. The zone category lets Ridge fit a different level for each zone. Numeric hour, weekday, and month each add a linear adjustment. The hour adjustment alone cannot rise during the day and fall at night. Past counts carry those daily rises and falls.

## 5. Record the comparison before fitting

Carry the calendar and past-count features into one Ridge pipeline. Ridge shrinks the fitted coefficients, which is useful when lags and rolling means carry related information. Use the preset `alpha=10.0` for both fits. Compare it with the weekly baseline using **mean absolute error (MAE)**, the average size of a miss in pickups per zone-hour. Lower May MAE determines the recommendation, with the weekly baseline preferred on a tie. Report **root mean squared error (RMSE)** alongside MAE because it gives large misses more weight.

```python
split_manifest = {
    "model_table_sha256": model_table_hash,
    "grain": grain,
    "target": TARGET,
    "timezone": timezone,
    "boundaries": boundaries,
    "cutoff": "start of target hour",
    "label_available_after_hours": 1,
    "features": FEATURES,
    "baseline": "lag_168_baseline",
    "candidate": "ridge_pipeline",
    "ridge_alpha": 10.0,
    "primary_metric": "MAE",
    "secondary_metric": "RMSE",
    "tie_break": "lag_168_baseline",
    "rows": split_summary["rows"].to_dict(),
}
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
manifest_path = output_dir / "03_split_manifest.json"
manifest_path.write_text(json.dumps(split_manifest, indent=2))
print("Saved", manifest_path)
print(json.dumps(split_manifest["rows"]))
```

**Expect:** `output/03_split_manifest.json` records the evaluation policy and counts: 32,532 training, 8,928 validation, and 8,640 test rows.

### Independent practice

Dispatch wants to know whether midnight pickup counts look similar at JFK Airport and Midtown Center. Use only training rows to compare their weekday and weekend counts at that hour.
