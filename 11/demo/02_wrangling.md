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

# Demo 2: Choose what the dispatcher can use before the next hour

The dispatch planning team needs one forecast per zone for the hour about to start. Its current rule, the same hour last week, becomes the `lag_168` column here. Use the verified full counts from Demo 1. Check the hourly grid first so a one-row shift moves back one hour.

Run the cells from top to bottom.

```python
# If Colab asks for a restart, restart and rerun from the top.
%pip install -q --no-warn-conflicts numpy==2.3.3 pandas==3.0.5 pyarrow==25.0.0 matplotlib==3.11.1
```

This supplied cell downloads Demo 1's zone-hour counts when `data/` lacks the file.

```python
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_RAW = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
counts_path = data_dir / "yellow_taxi_2023_h1_zone_hour_counts.parquet"
if not counts_path.exists():
    urlretrieve(f"{REPO_RAW}/{counts_path.name}", counts_path)
```

## 1. Load the counts that will supply the target

Demo 1 checked this file against the manifest's hash. It holds one row per zone-hour with at least one pickup.

```python
counts = pd.read_parquet(counts_path).sort_values(["target_hour_utc", "pickup_zone_id"]).reset_index(drop=True)
display(counts.head())
```

**Expect:** the first hour starts at 05:00 UTC on January 1, which is midnight in New York. Zone 132, JFK Airport, has 258 recorded pickups in that hour.

## 2. Which zone-hours have no source row?

A **complete panel** has one row for every zone at every elapsed hour. Cross-join the 12 zones with the UTC hours from local midnight January 1 up to local midnight July 1. Left-merge the counts onto that grid with `indicator=True`. A `left_only` row has no source row, so `source_observed` is false there.

```python
start = pd.Timestamp("2023-01-01", tz="America/New_York").tz_convert("UTC")
end = pd.Timestamp("2023-07-01", tz="America/New_York").tz_convert("UTC")
hours = pd.DataFrame({"target_hour_utc": pd.date_range(start, end, freq="h", inclusive="left")})
zones = counts[["pickup_zone_id"]].drop_duplicates()
expected = zones.merge(hours, how="cross")

panel = expected.merge(
    counts, on=["pickup_zone_id", "target_hour_utc"], how="left",
    validate="one_to_one", indicator=True,
)
panel["source_observed"] = panel["_merge"] == "both"
display(panel["_merge"].value_counts())
panel = panel.drop(columns="_merge")

local = panel["target_hour_utc"].dt.tz_convert("America/New_York")
panel["hour"] = local.dt.hour
panel["day_of_week"] = local.dt.dayofweek
panel["month"] = local.dt.month
panel = panel.sort_values(["target_hour_utc", "pickup_zone_id"]).reset_index(drop=True)
display(pd.DataFrame(
    {"count": [len(hours), len(panel), int((~panel["source_observed"]).sum())]},
    index=["elapsed hours in the window", "expected zone-hours", "zone-hours without a source row"],
))
display(panel.head())
```

**Expect:** 52,116 zone-hours, 375 without a source row. There are 4,343 elapsed hours, one fewer than 181 × 24 because clocks sprang forward on March 12. Use UTC to step through elapsed hours and New York time for `hour`, `day_of_week` (Monday 0), and `month`.

LaGuardia Airport (138) holds 247 of the 375 absent hours. Plot where they fall in the local day, above the mean count in the hours that do have a row.

```python
laguardia = panel[panel["pickup_zone_id"] == 138]
absent_by_hour = laguardia[~laguardia["source_observed"]]["hour"].value_counts().sort_index()
mean_by_hour = laguardia.groupby("hour")["pickup_count"].mean()

fig, axes = plt.subplots(2, 1, figsize=(9, 6))
axes[0].bar(absent_by_hour.index, absent_by_hour.values)
axes[0].set_title("All 247 absent LaGuardia hours start between 01:00 and 06:00")
axes[0].set_ylabel("Hours without a source row")
axes[1].plot(mean_by_hour.index, mean_by_hour.values, marker="o")
axes[1].set_title("LaGuardia records its fewest pickups in those hours")
axes[1].set_ylabel("Mean pickups when a row exists")
axes[1].set_xlabel("Hour of day, New York time")
for ax in axes:
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 3))
plt.tight_layout()
plt.show()
display(pd.DataFrame({"absent_hours": absent_by_hour, "mean_pickups_when_present": mean_by_hour.round(1)}).dropna().astype({"absent_hours": "int64"}))
```

**Expect:** six bars, from 01:00 to 06:00, with 77 absent hours at 02:00 and 79 at 03:00. When a row exists, LaGuardia averages 3.2 pickups at 03:00 and 2.5 at 04:00. Its afternoon hours average over 200.

## 3. How long do empty stretches last?

A **gap run** is one or more consecutive hours without a source row in one zone. `cumsum()` of `source_observed` stays flat through a gap, so it numbers the runs. A gap-free zone gets 0 from `fillna` after the left merge.

```python
panel = panel.sort_values(["pickup_zone_id", "target_hour_utc"])
panel["run_id"] = panel.groupby("pickup_zone_id")["source_observed"].cumsum()
gaps = panel[~panel["source_observed"]]
runs = gaps.groupby(["pickup_zone_id", "run_id"]).size().rename("gap_hours").reset_index()
run_stats = runs.groupby("pickup_zone_id")["gap_hours"].agg(["count", "max"]).reset_index()
run_stats = run_stats.rename(columns={"count": "gap_runs", "max": "longest_gap_hours"})

panel_summary = panel.groupby("pickup_zone_id").agg(
    expected_hours=("source_observed", "size"),
    observed_hours=("source_observed", "sum"),
).reset_index()
panel_summary["missing_hours"] = panel_summary["expected_hours"] - panel_summary["observed_hours"]
panel_summary = panel_summary.merge(run_stats, on="pickup_zone_id", how="left", validate="one_to_one")
panel_summary = panel_summary.fillna({"gap_runs": 0, "longest_gap_hours": 0})
panel_summary = panel_summary.astype({"gap_runs": "int64", "longest_gap_hours": "int64"})
display(panel_summary)

run_lengths = runs["gap_hours"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(run_lengths.index.astype("string"), run_lengths.values)
ax.set_title("208 of 282 gap runs last one hour and none lasts more than four")
ax.set_xlabel("Consecutive hours without a source row")
ax.set_ylabel("Gap runs, 12 zones")
plt.tight_layout()
plt.show()
```

**Expect:** 12 rows. LaGuardia Airport (138) misses 247 hours in 165 runs, the longest 4 hours. Penn Station (186) has no gap. The bars count 208, 59, 11, and 4 runs of one to four hours.

The release counts every qualifying trip, so an absent hour means zero recorded pickups. Both plots fit that reading: the absent hours are short and fall where pickups are fewest. Fill the count with 0 and keep `source_observed`. A provider outage could also leave an empty hour, and a complete grid cannot detect that outage. For Chicago beach weather, an empty station-hour stays missing, since 0 °C is a real reading.

```python
panel["pickup_count"] = panel["pickup_count"].fillna(0).astype("int64")
panel = panel.drop(columns="run_id")
print("Zone-hours with 0 pickups:", int((panel["pickup_count"] == 0).sum()))
```

**Expect:** 375 zone-hours with 0 pickups.

## 4. What can dispatch use at the cutoff?

At local midnight on January 8, the team predicts JFK Airport's pickups from midnight to 01:00. Midnight is the **forecast cutoff**, the instant the prediction uses to decide which data are available. The count for 23:00 to midnight can serve as a predictor if the operational feed provides the completed count at midnight. This exercise assumes immediate availability. The monthly TLC release provides historical counts and cannot verify that assumption. If counts arrive late, use hours whose counts have arrived by the cutoff.

The taxi table is indexed by **target hour**, the start of the interval being predicted. The current row's `pickup_count` is the target. Within each zone, use `shift(1)` for the preceding completed hour. Shift before rolling so the 24-hour average ends at that same hour. The 24-hour and 168-hour lags use elapsed hours, which can cross a daylight-saving change. The target's local weekday and hour come from the calendar, so the dispatcher already knows both. Lecture 10's cycle formula places 23:00 beside midnight.

Draw the week before that cutoff. Each count sits at the middle of its hour, so the cutoff falls between the last completed hour and the target.

```python
jfk = panel[panel["pickup_zone_id"] == 132].set_index("target_hour_utc")["pickup_count"]
cutoff = pd.Timestamp("2023-01-08", tz="America/New_York").tz_convert("UTC")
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
ax.set_title("Every feature reads JFK counts that end before the cutoff")
ax.set_xlabel("Hour, UTC (the cutoff is 05:00 UTC, midnight in New York)")
ax.set_ylabel("Recorded pickups")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
plt.tight_layout()
plt.show()
```

**Expect:** the dashed cutoff sits at 05:00 UTC on January 8. Three dots mark `lag_1` = 297, `lag_24` = 113, and `lag_168` = 258, all left of the cutoff. The shaded 24 hours average 214.9 and end at the `lag_1` hour. The target, 194, is the only marked count right of the cutoff. The `lag_168` dot is the weekly rule's forecast for this hour.

Keep every row. `model_eligible` is true when all five history features are present. `row_id` joins the zone id and the UTC hour into one key.

```python
table = panel.sort_values(["pickup_zone_id", "target_hour_utc"]).copy()
grouped = table.groupby("pickup_zone_id")["pickup_count"]
for lag in (1, 24, 168):
    table[f"lag_{lag}"] = grouped.shift(lag)
for window in (24, 168):
    table[f"rolling_mean_{window}"] = grouped.transform(
        lambda values: values.shift(1).rolling(window, min_periods=window).mean()
    )
table["target_hour_sin"] = np.sin(2 * np.pi * table["hour"] / 24)
table["target_hour_cos"] = np.cos(2 * np.pi * table["hour"] / 24)
table["is_weekend"] = (table["day_of_week"] >= 5).astype("int64")

history_columns = ["lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168"]
table["model_eligible"] = ~table[history_columns].isna().any(axis=1)
table["row_id"] = (
    table["pickup_zone_id"].astype("string") + "_" + table["target_hour_utc"].dt.strftime("%Y%m%d%H")
)

FEATURES = ["pickup_zone_id"] + history_columns + ["target_hour_sin", "target_hour_cos", "is_weekend"]
model_table = table[[
    "row_id", "pickup_zone_id", "target_hour_utc", "pickup_count", "source_observed",
    "model_eligible", "hour", "day_of_week", "month",
] + FEATURES[1:]].sort_values(["target_hour_utc", "pickup_zone_id"]).reset_index(drop=True)
assert model_table["row_id"].nunique() == len(model_table)

model_path = output_dir / "02_model_table.parquet"
model_table.to_parquet(model_path, index=False)
display(model_table[model_table["model_eligible"]].head())
print("Saved", len(model_table), "rows to", model_path, "| eligible rows:", int(model_table["model_eligible"].sum()))
```

**Expect:** 52,116 rows saved, 50,100 eligible. The first 168 hours of each zone lack a week-old count. The first eligible target hour is Sunday, January 8 at local midnight.

## 5. What does each feature read?

A **feature manifest** lists the hours each feature reads, relative to the cutoff. The cutoff starts the target hour, so the last completed hour is offset -1. Zone and calendar features read 0 and 0.

```python
feature_manifest = pd.DataFrame({
    "feature_name": FEATURES,
    "source": [
        "zone of the forecast", "pickup count 1 hour before the target hour",
        "pickup count 24 hours before the target hour", "pickup count 168 hours before the target hour",
        "mean pickup count over the 24 completed hours", "mean pickup count over the 168 completed hours",
        "target hour in New York time", "target hour in New York time",
        "target weekday in New York time",
    ],
    "earliest_offset_hours": [0, -1, -24, -168, -24, -168, 0, 0, 0],
    "latest_offset_hours": [0, -1, -24, -168, -1, -1, 0, 0, 0],
    "role": ["categorical"] + ["numeric"] * 8,
})
assert (feature_manifest["latest_offset_hours"] <= 0).all()
feature_manifest.to_csv(output_dir / "02_feature_manifest.csv", index=False)
display(feature_manifest)
```

**Expect:** 9 rows, one categorical. No `latest_offset_hours` is above 0.

## 6. Check one JFK forecast by hand

Find the model table's row for the plotted cutoff. Recompute each input from the panel values in the picture. The midnight count arrives after the target hour ends, so it scores the forecast.

```python
example = model_table[(model_table["pickup_zone_id"] == 132) & (model_table["target_hour_utc"] == cutoff)].iloc[0]
check = pd.DataFrame({
    "model table": [
        example["lag_1"], example["lag_24"], example["lag_168"],
        round(example["rolling_mean_24"], 3), example["pickup_count"],
    ],
    "recomputed from panel": [
        jfk.loc[cutoff - one_hour], jfk.loc[cutoff - 24 * one_hour], jfk.loc[cutoff - 168 * one_hour],
        round(last_24.mean(), 3), jfk.loc[cutoff],
    ],
}, index=["lag_1", "lag_24", "lag_168", "rolling_mean_24", "target"])
display(check)
assert len(last_24) == 24 and (check["model table"] == check["recomputed from panel"]).all()
```

**Expect:** five rows whose two columns agree: 297, 113, 258, 214.917, and target 194. The `.loc` slice includes both endpoints, so the 24-hour mean ends at 297. The manifest gives `rolling_mean_24` offsets -24 and -1.

The Chicago weather table starts from the cutoff reading. If the cutoff is 23:00, the 23:00 temperature can be a predictor and `shift(-1)` supplies the midnight target. Weather eligibility depends on the cutoff and target readings only, and the unshifted 24-hour mean reads offsets -23 to 0. A weather row marks an instant when the reading is available. A taxi row marks the start of an interval whose count takes an hour to accumulate.
