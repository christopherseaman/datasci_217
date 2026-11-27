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

The dispatch planning team needs one forecast per zone for the hour about to start. Use the verified full counts from Demo 1. Check the hourly grid first so a one-row shift really moves back one hour.

Run the cells from top to bottom.

```python
# If Colab asks for a restart, restart and rerun from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 pyarrow==25.0.0
```

This notebook reads two of Demo 1's release files: the manifest and the zone-hour panel. This supplied cell keeps any file already in `data/` and downloads the rest.

```python
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

REPO_RAW = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
for filename in ["demo_release_manifest.json", "yellow_taxi_2023_h1_zone_hour_counts.parquet"]:
    path = data_dir / filename
    if not path.exists():
        urlretrieve(f"{REPO_RAW}/{filename}", path)
```

## 1. Load the counts that will supply the target

Check the panel against the hash the manifest records, as Demo 1 did.

```python
manifest_path = data_dir / "demo_release_manifest.json"
published_manifest_sha256 = "558c28a8ab5a16769ac6ef9d170e7bd7f4ae4ef5d2a9e2b11fd2fb84d79b2c9d"
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == published_manifest_sha256, "The manifest changed: rename it in data/ and rerun from the top"
with open(manifest_path) as file:
    manifest = json.load(file)
panel_path = data_dir / manifest["artifacts"]["panel"]["filename"]
panel_sha256 = hashlib.sha256(panel_path.read_bytes()).hexdigest()
assert panel_sha256 == manifest["artifacts"]["panel"]["sha256"], "The panel changed: rename it in data/ and rerun"

panel = pd.read_parquet(panel_path).sort_values(["target_hour_utc", "pickup_zone_id"]).reset_index(drop=True)
display(panel.head())
```

**Expect:** the first hour starts at 05:00 UTC on January 1, which is midnight in New York. Zone 132, JFK Airport, has 258 recorded pickups in that hour.

## 2. Decide what an empty hour means

A **complete panel** has one row for every zone at every elapsed hour. Cross-join the 12 zones with the UTC hours from local midnight January 1 up to local midnight July 1. Compare both sets of keys with an outer merge. A `left_only` row marks a missing zone-hour. A `right_only` row marks an unexpected one.

```python
start = pd.Timestamp("2023-01-01", tz="America/New_York").tz_convert("UTC")
end = pd.Timestamp("2023-07-01", tz="America/New_York").tz_convert("UTC")
hours = pd.DataFrame({"target_hour_utc": pd.date_range(start, end, freq="h", inclusive="left")})
zones = pd.DataFrame({"pickup_zone_id": manifest["top_zone_selection"]["zone_ids"]})
expected = zones.merge(hours, how="cross")

coverage = expected.merge(
    panel, on=["pickup_zone_id", "target_hour_utc"], how="outer",
    validate="one_to_one", indicator=True,
)
display(pd.DataFrame({
    "count": {
        "elapsed hours in the window": len(hours),
        "expected zone-hours": len(expected),
        "panel zone-hours with 0 pickups": int((panel["pickup_count"] == 0).sum()),
    }
}))
display(coverage["_merge"].value_counts().to_frame())

assert (coverage["_merge"] == "both").all()
assert panel["pickup_count"].notna().all() and panel["pickup_count"].ge(0).all()
```

**Expect:** all 52,116 zone-hours match. There are 4,343 elapsed hours, one fewer than 181 × 24 because clocks sprang forward on March 12. Use UTC to step through elapsed hours and New York time to describe the local schedule.

The builder assigned zero to 375 zone-hours with no qualifying trips in the source. Zero means no recorded pickups under the release rules. A provider outage could also leave an empty hour, and a complete grid cannot detect that outage. For Chicago beach weather, an empty station-hour stays missing. Set `source_observed` to false and leave temperature missing, since 0 °C is a real reading.

## 3. Align the target with information available at dispatch time

At local midnight on January 8, the team predicts JFK Airport's pickups from midnight to 01:00. Midnight is the **forecast cutoff**, the instant the prediction uses to decide which data are available. The count for 23:00 to midnight can serve as a predictor if the operational feed provides the completed count at midnight. This exercise assumes immediate availability. The monthly TLC release provides historical counts and cannot verify that assumption. If counts arrive late, use hours whose counts have arrived by the cutoff.

The taxi table is indexed by **target hour**, the start of the interval being predicted. The current row's `pickup_count` is the target. Within each zone, use `shift(1)` for the preceding completed hour. Shift before rolling so the 24-hour average ends at that same hour. The 24-hour and 168-hour lags use elapsed hours, which can cross a daylight-saving change. The target's local weekday and hour come from the calendar, so the dispatcher already knows both.

```python
def build_model_table(panel):
    table = panel.sort_values(["pickup_zone_id", "target_hour_utc"]).copy()
    local = table["target_hour_utc"].dt.tz_convert("America/New_York")
    table["target_hour_local"] = local
    table["hour_of_day"] = local.dt.hour
    table["day_of_week"] = local.dt.dayofweek
    table["month"] = local.dt.month
    table["is_weekend"] = (local.dt.dayofweek >= 5).astype("int8")

    grouped = table.groupby("pickup_zone_id")["pickup_count"]
    for lag in (1, 24, 168):
        table[f"lag_{lag}"] = grouped.shift(lag)
    for window in (24, 168):
        table[f"rolling_mean_{window}"] = grouped.transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).mean()
        )

    history_columns = ["lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168"]
    return table.dropna(subset=history_columns).sort_values(
        ["target_hour_utc", "pickup_zone_id"]
    ).reset_index(drop=True)

model_table = build_model_table(panel)
display(model_table.head())
print("Rows after dropping incomplete history:", f"{len(model_table):,}")
```

**Expect:** 50,100 rows after dropping the first 168 hours of each zone, which lack a week-old count. The first retained target hour is Sunday, January 8 at local midnight.

## 4. Check what one JFK forecast can read

Read the three hours around the cutoff. Recompute the model inputs from the verified panel. The midnight count becomes available after the target interval ends, so it serves as the label for scoring.

```python
zone_panel = (
    panel[panel["pickup_zone_id"] == 132].set_index("target_hour_utc").sort_index()
)
example = model_table[model_table["pickup_zone_id"] == 132].iloc[0]
target_hour = example["target_hour_utc"]
one_hour = pd.Timedelta(hours=1)

previous_count = zone_panel.loc[target_hour - one_hour, "pickup_count"]
past_24 = zone_panel.loc[target_hour - 24 * one_hour : target_hour - one_hour, "pickup_count"]
near_cutoff = zone_panel.loc[
    target_hour - 2 * one_hour : target_hour, ["target_hour_local", "pickup_count"]
].copy()
near_cutoff["role"] = ["history", "lag_1", "target"]
display(near_cutoff)
display(pd.DataFrame({
    "model table": [example["lag_1"], round(example["rolling_mean_24"], 3)],
    "recomputed from panel": [previous_count, round(past_24.mean(), 3)],
}, index=["lag_1", "rolling_mean_24"]))

assert len(past_24) == 24
assert example["pickup_count"] == zone_panel.loc[target_hour, "pickup_count"]
assert example["lag_1"] == previous_count
assert round(example["rolling_mean_24"], 6) == round(past_24.mean(), 6)
```

**Expect:** the 22:00, 23:00, and 00:00 New York rows have 414, 297, and 194 pickups. The model uses 297 as `lag_1` and scores its prediction against 194. The prior 24 hours average 214.917. The `.loc` slice includes both endpoints, so the last included count is 297.

The Chicago weather table starts from the cutoff reading. If the cutoff is 23:00, the 23:00 temperature can be a predictor and `shift(-1)` supplies the midnight target. A weather row marks an instant when the reading is available. A taxi row marks the start of an interval whose count takes an hour to accumulate.

## 5. Save the rows for training and evaluation

Parquet keeps the UTC key and the New York calendar fields. Demo 3 uses this table to reserve later targets for validation and testing. In a fresh runtime it reads the published copy of this checkpoint.

```python
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
model_path = output_dir / "02_model_table.parquet"
model_table.to_parquet(model_path, index=False)
print("Saved", len(model_table), "rows to", model_path)
```

**Expect:** `Saved 50100 rows to output/02_model_table.parquet`.
