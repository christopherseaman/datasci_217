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

# Q3: Data Wrangling

**10 points**

One row per station per hour keeps gaps visible and gives each Q4 lag an exact duration.

## 3.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path("output/q2_cleaned_observations.csv")
OUTPUT_DIR = Path("output")
SOURCE_TIMEZONE = "America/Chicago"
STATIONS = ["Foster Weather Station", "Oak Street Weather Station"]
SENSOR_COLUMNS = [
    "air_temperature_c", "wet_bulb_temperature_c", "relative_humidity_pct",
    "rain_intensity_mm_per_hour", "interval_rain_mm", "total_rain_mm",
    "precipitation_type_code", "wind_direction_deg", "wind_speed_mps",
    "maximum_wind_speed_mps", "barometric_pressure_hpa",
    "solar_radiation_w_m2", "battery_voltage_v",
]

clean = pd.read_csv(INPUT_PATH)
clean["measurement_timestamp_utc"] = pd.to_datetime(clean["measurement_timestamp_utc"], utc=True)
```

## 3.2 Complete Hourly Panel

Convert both Chicago midnights (January 1, 2022 and January 1, 2025) to UTC. Build the hours with `pd.date_range(..., freq="h", inclusive="left")`. Cross both stations with those hours (`how="cross"`, Lecture 06). Use `indicator=True` in the left join to identify source rows, even when temperature is missing.

```python
PANEL_COLUMNS = [
    "station_name", "measurement_timestamp_utc", *SENSOR_COLUMNS,
    "source_observed", "hour", "day_of_week", "month",
]

# TODO: Build the station-by-hour grid, join the cleaned rows, and add the local calendar columns.
# TODO: Assert the panel has 2 times your Q1 expected_hours rows and no repeated station_name and measurement_timestamp_utc pair.
# TODO: Sort by UTC time, then station, and save output/q3_hourly_panel.csv.
```

> **Checkpoint: `output/q3_hourly_panel.csv`**
> First line `station_name,measurement_timestamp_utc,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,rain_intensity_mm_per_hour,interval_rain_mm,total_rain_mm,precipitation_type_code,wind_direction_deg,wind_speed_mps,maximum_wind_speed_mps,barometric_pressure_hpa,solar_radiation_w_m2,battery_voltage_v,source_observed,hour,day_of_week,month`; 2 times the `expected_hours` in your `q1_station_coverage.csv`, plus the header.

## 3.3 Gap Summary

A gap run spans consecutive hours without a source row at one station. Adapt Lecture 09's "Count Gap Runs per Patient" by grouping on station. The running count of observed hours (`cumsum()`) stays constant throughout each gap.

```python
SUMMARY_COLUMNS = [
    "station_name", "expected_hours", "observed_hours", "missing_hours",
    "gap_runs", "longest_gap_hours",
]

# TODO: Summarize each station's panel coverage and gap runs.
# TODO: Save output/q3_panel_summary.csv, one row per station.
```

> **Checkpoint: `output/q3_panel_summary.csv`**
> First line `station_name,expected_hours,observed_hours,missing_hours,gap_runs,longest_gap_hours`; 3 lines.

## Check Your Work

- [ ] Each station's observed and missing hours match Q1.
- [ ] All 13 sensor values stay missing where `source_observed` is False.
- [ ] `hour`, `day_of_week` and `month` use Chicago time.
- [ ] Each station's longest gap fits within its total missing hours.

```python
display(utils.check_files([
    "output/q3_hourly_panel.csv",
    "output/q3_panel_summary.csv",
]))
```

Next: [`q4_feature_engineering.ipynb`](q4_feature_engineering.ipynb)
