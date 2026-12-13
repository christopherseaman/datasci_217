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

The dispatch planning team needs one forecast per zone for the hour about to start. Use the verified full counts from Demo 1. Check the hourly grid first so a one-row shift moves back one hour.

Run the cells from top to bottom.

```python
# If Colab asks for a restart, restart and rerun from the top.
%pip install -q --no-warn-conflicts numpy==2.3.3 pandas==3.0.5 pyarrow==25.0.0
```

This supplied cell downloads Demo 1's zone-hour counts when `data/` lacks the file.

```python
from pathlib import Path
from urllib.request import urlretrieve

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
```

**Expect:** 12 rows. LaGuardia Airport (138) misses 247 hours in 165 runs, the longest 4 hours. Penn Station (186) has no gap.

The release counts every qualifying trip, so an absent hour means zero recorded pickups. Fill the count with 0 and keep `source_observed`. A provider outage could also leave an empty hour, and a complete grid cannot detect that outage. For Chicago beach weather, an empty station-hour stays missing, since 0 °C is a real reading.

```python
panel["pickup_count"] = panel["pickup_count"].fillna(0).astype("int64")
panel = panel.drop(columns="run_id")
print("Zone-hours with 0 pickups:", int((panel["pickup_count"] == 0).sum()))
```

**Expect:** 375 zone-hours with 0 pickups.

## 4. What can dispatch use at the cutoff?

At local midnight on January 8, the team predicts JFK Airport's pickups from midnight to 01:00. Midnight is the **forecast cutoff**, the instant the prediction uses to decide which data are available. The count for 23:00 to midnight can serve as a predictor if the operational feed provides the completed count at midnight. This exercise assumes immediate availability. The monthly TLC release provides historical counts and cannot verify that assumption. If counts arrive late, use hours whose counts have arrived by the cutoff.

The taxi table is indexed by **target hour**, the start of the interval being predicted. The current row's `pickup_count` is the target. Within each zone, use `shift(1)` for the preceding completed hour. Shift before rolling so the 24-hour average ends at that same hour. The 24-hour and 168-hour lags use elapsed hours, which can cross a daylight-saving change. The target's local weekday and hour come from the calendar, so the dispatcher already knows both. Lecture 10's cycle formula places 23:00 beside midnight.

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
print("Saved", len(model_table), "rows to", model_path)
print("Eligible rows:", f"{int(model_table['model_eligible'].sum()):,}")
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
manifest_path = output_dir / "02_feature_manifest.csv"
feature_manifest.to_csv(manifest_path, index=False)
display(feature_manifest)
```

**Expect:** 9 rows, one categorical. No `latest_offset_hours` is above 0.

## 6. Check one JFK forecast by hand

Read the three hours around the cutoff. Recompute the model inputs from the complete panel. The midnight count becomes available after the target interval ends, so it serves as the target for scoring.

```python
zone_panel = (
    panel[panel["pickup_zone_id"] == 132].set_index("target_hour_utc").sort_index()
)
example = model_table[(model_table["pickup_zone_id"] == 132) & model_table["model_eligible"]].iloc[0]
target_hour = example["target_hour_utc"]
one_hour = pd.Timedelta(hours=1)

previous_count = zone_panel.loc[target_hour - one_hour, "pickup_count"]
past_24 = zone_panel.loc[target_hour - 24 * one_hour : target_hour - one_hour, "pickup_count"]
near_cutoff = zone_panel.loc[
    target_hour - 2 * one_hour : target_hour, ["hour", "pickup_count"]
].copy()
near_cutoff["role"] = ["history", "lag_1", "target"]
display(near_cutoff)
display(pd.DataFrame({
    "model table": [example["lag_1"], round(example["rolling_mean_24"], 3)],
    "recomputed from panel": [previous_count, round(past_24.mean(), 3)],
}, index=["lag_1", "rolling_mean_24"]))
display(feature_manifest[feature_manifest["feature_name"].isin(["lag_1", "rolling_mean_24"])])

assert len(past_24) == 24
assert example["pickup_count"] == zone_panel.loc[target_hour, "pickup_count"]
assert example["lag_1"] == previous_count
assert round(example["rolling_mean_24"], 6) == round(past_24.mean(), 6)
```

**Expect:** the 22:00, 23:00, and 00:00 New York rows have 414, 297, and 194 pickups. The model uses 297 as `lag_1` and scores its prediction against 194. The prior 24 hours average 214.917. The `.loc` slice includes both endpoints, so the last included count is 297. The manifest gives `rolling_mean_24` offsets -24 and -1.

The Chicago weather table starts from the cutoff reading. If the cutoff is 23:00, the 23:00 temperature can be a predictor and `shift(-1)` supplies the midnight target. Weather eligibility depends on the cutoff and target readings only, and the unshifted 24-hour mean reads offsets -23 to 0. A weather row marks an instant when the reading is available. A taxi row marks the start of an interval whose count takes an hour to accumulate.
