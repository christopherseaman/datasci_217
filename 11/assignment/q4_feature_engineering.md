---
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Q4: Feature Engineering

**12 points**

Each Q3 row marks a cutoff. Predict the temperature one elapsed hour later using only measurements available by that cutoff.

## 4.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

from pathlib import Path

import numpy as np
import pandas as pd

PANEL_PATH = Path("output/q3_hourly_panel.csv")
SOURCE_TIMEZONE = "America/Chicago"

panel = pd.read_csv(PANEL_PATH)
panel["measurement_timestamp_utc"] = pd.to_datetime(panel["measurement_timestamp_utc"], utc=True)
panel = panel.sort_values(["station_name", "measurement_timestamp_utc"])
```

## 4.2 Forecast Rows and Features

Follow the [Q4 column rules](assignment.md#q4-feature-engineering). Group by station before each `shift` and `rolling` (Lecture 09). Use an unshifted window covering the cutoff and 23 preceding rows. With `min_periods=1`, the mean uses any available readings in that window.

Apply sine and cosine to Lecture 10's angle `2 * np.pi * value / cycle_length`. Use 360 for cutoff wind direction and 24 for the target's Chicago hour. For the target's Chicago day of year, subtract 1 and use 366 every year.

```python
FEATURE_COLUMNS = [
    "row_id", "station_name", "cutoff_timestamp_utc", "target_timestamp_utc",
    "target_air_temperature_c", "model_eligible", "air_temperature_c_t",
    "relative_humidity_pct_t", "interval_rain_mm_t", "wind_speed_mps_t",
    "maximum_wind_speed_mps_t", "barometric_pressure_hpa_t",
    "solar_radiation_w_m2_t", "wind_direction_sin_t", "wind_direction_cos_t",
    "air_temperature_lag_1h_c", "air_temperature_lag_24h_c",
    "air_temperature_lag_168h_c", "air_temperature_mean_past_24h_c",
    "air_temperature_change_1h_c", "target_hour_sin", "target_hour_cos",
    "target_day_of_year_sin", "target_day_of_year_cos",
]

# TODO: Build the next-hour target and every fixed feature within station.
# TODO: Mark eligibility, build row_id, select FEATURE_COLUMNS, sort by cutoff then station,
# and save output/q4_features.csv without dropping ineligible rows.
```

> **Checkpoint: `output/q4_features.csv`**
> First line `row_id,station_name,cutoff_timestamp_utc,target_timestamp_utc,target_air_temperature_c,model_eligible,air_temperature_c_t,relative_humidity_pct_t,interval_rain_mm_t,wind_speed_mps_t,maximum_wind_speed_mps_t,barometric_pressure_hpa_t,solar_radiation_w_m2_t,wind_direction_sin_t,wind_direction_cos_t,air_temperature_lag_1h_c,air_temperature_lag_24h_c,air_temperature_lag_168h_c,air_temperature_mean_past_24h_c,air_temperature_change_1h_c,target_hour_sin,target_hour_cos,target_day_of_year_sin,target_day_of_year_cos`; the same line count as `q3_hourly_panel.csv`.

## 4.3 Feature Manifest

Adapt Demo 2, step 5. Describe each predictor's `source` and record its earliest and latest offsets in hours from the cutoff. Offset 0 marks the cutoff and `-1` marks the previous hour. Station and target calendar features use 0 for both offsets. Give `station_name` the `categorical` role and all other predictors the `numeric` role.

```python
MANIFEST_COLUMNS = [
    "feature_name", "source", "earliest_offset_hours",
    "latest_offset_hours", "role",
]

# TODO: Build the manifest in fixed-predictor order and save output/q4_feature_manifest.csv.
```

> **Checkpoint: `output/q4_feature_manifest.csv`**
> First line `feature_name,source,earliest_offset_hours,latest_offset_hours,role`; 20 lines.

## 4.4 Timing Checks

Print one station's rows around a gap. Compare one lag and one target with the corresponding Q3 panel temperatures.

```python
# TODO: Print a few rows that show one exact lag, one exact next-hour target, and the manifest offsets.
# TODO: Assert that row_id is unique and every manifest latest_offset_hours is at most 0.
```

## Check Your Work

- [ ] Each station starts with missing lags and ends with a missing target.
- [ ] Eligibility requires only the cutoff temperature and the temperature one hour later.
- [ ] Each `row_id` uses the station name and UTC cutoff hour.
- [ ] The manifest lists exactly the 19 fixed predictors.

```python
display(utils.check_files([
    "output/q4_features.csv",
    "output/q4_feature_manifest.csv",
]))
```

Next: [`q5_pattern_analysis.ipynb`](q5_pattern_analysis.ipynb)
