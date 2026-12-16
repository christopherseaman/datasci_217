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

# Q2: Data Cleaning

**10 points**

Keep valid temperatures even when the same station reports invalid humidity.

## 2.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA_PATH = Path("data/chicago_beach_sensors_2022_2024.csv")
MANIFEST_PATH = Path("data/release_manifest.json")
OUTPUT_DIR = Path("output")
SOURCE_TIMEZONE = "America/Chicago"

raw = pd.read_csv(DATA_PATH)
with MANIFEST_PATH.open(encoding="utf-8") as handle:
    manifest = json.load(handle)
RELEASE_COLUMNS = manifest["columns"]
SENSOR_COLUMNS = RELEASE_COLUMNS[2:]
```

## 2.2 Valid Station-Time Keys

Parse the Chicago timestamps and localize with `ambiguous="NaT"` and `nonexistent="NaT"`. Reject only unknown stations or `NaT` times. Here, the repeated autumn hour makes some timestamps ambiguous. Convert the remaining times to UTC.

```python
# TODO: Localize, reject invalid keys, and add measurement_timestamp_utc to the kept rows.
```

## 2.3 Sensor Rules

Convert unreadable values to missing with `pd.to_numeric(..., errors="coerce")`. Apply the [13 sensor rules](assignment.md#q2-data-cleaning) using Lecture 05's "Validation rules" card and Demo 1, step 6. Count each rule's changes before replacing invalid values with missing data.

Solar readings outside `-20` to 1500 become missing. Only readings from `-20` up to but excluding 0 become 0.

```python
OUTPUT_COLUMNS = RELEASE_COLUMNS + ["measurement_timestamp_utc"]

# TODO: Apply each sensor rule and record how many values it changed.
# TODO: Sort by UTC time, then station, and save output/q2_cleaned_observations.csv.
```

> **Checkpoint: `output/q2_cleaned_observations.csv`**
> First line `station_name,measurement_timestamp,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,rain_intensity_mm_per_hour,interval_rain_mm,total_rain_mm,precipitation_type_code,wind_direction_deg,wind_speed_mps,maximum_wind_speed_mps,barometric_pressure_hpa,solar_radiation_w_m2,battery_voltage_v,measurement_timestamp_utc`; the 50,895 release rows less your `rows_rejected` count, plus the header.

## 2.4 Audit and Missingness

Give each `rule` a short, unique description. For `result`, use `rows_rejected` for invalid keys, `set_missing` for each sensor and `set_to_zero` for the solar correction. Count changes in `affected_values`, including zero for unchanged rules. Exclude values already missing.

Calculate each sensor's missing percentage using that station's cleaned row count.

```python
AUDIT_COLUMNS = ["rule", "affected_values", "result"]
MISSINGNESS_COLUMNS = ["station_name", "column_name", "missing_count", "missing_pct"]

# TODO: Save output/q2_cleaning_audit.csv, one row per rule.
# TODO: Save output/q2_missingness.csv, one row per station and sensor column.
```

> **Checkpoint: `output/q2_cleaning_audit.csv`**
> First line `rule,affected_values,result`; 16 lines.

> **Checkpoint: `output/q2_missingness.csv`**
> First line `station_name,column_name,missing_count,missing_pct`; 27 lines.

## Check Your Work

- [ ] Cleaned rows plus rejected rows equal the release total.
- [ ] Sensor rules never remove rows, fill gaps, interpolate or clip values.
- [ ] The audit includes all 15 rules, even those with zero changes.

```python
display(utils.check_files([
    "output/q2_cleaned_observations.csv",
    "output/q2_cleaning_audit.csv",
    "output/q2_missingness.csv",
]))
```

Next: [`q3_data_wrangling.ipynb`](q3_data_wrangling.ipynb)
