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

Which observations can you keep? Choose how to apply and verify the [data quality standards](assignment.md#q2-data-cleaning).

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

Keep each row whose station belongs to the release and whose Chicago time identifies exactly one UTC instant. Account for every excluded row in the audit.

```python
# TODO: Identify valid station and time pairs and record measurement_timestamp_utc.
```

## 2.3 Sensor Rules

Each retained row keeps its valid measurements and original gaps. Invalid readings become missing. The solar correction is the only exception. The [sensor table](assignment.md#q2-data-cleaning) gives the limits for all 13 fields.

```python
OUTPUT_COLUMNS = RELEASE_COLUMNS + ["measurement_timestamp_utc"]

# TODO: Clean the sensor fields and verify the results against the limits.
# TODO: Sort by UTC time, then station, and save output/q2_cleaned_observations.csv.
```

> **Checkpoint: `output/q2_cleaned_observations.csv`**
> First line `station_name,measurement_timestamp,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,rain_intensity_mm_per_hour,interval_rain_mm,total_rain_mm,precipitation_type_code,wind_direction_deg,wind_speed_mps,maximum_wind_speed_mps,barometric_pressure_hpa,solar_radiation_w_m2,battery_voltage_v,measurement_timestamp_utc`; the 50,895 release rows less your `rows_rejected` count, plus the header.

## 2.4 Audit and Missingness

The audit counts what changed. The missingness table counts everything missing after cleaning, including earlier gaps. Use each station’s retained rows as its denominator.

```python
AUDIT_COLUMNS = ["rule", "affected_values", "result"]
MISSINGNESS_COLUMNS = ["station_name", "column_name", "missing_count", "missing_pct"]

# TODO: Save output/q2_cleaning_audit.csv with your rule descriptions and Q2's result labels.
# TODO: Save output/q2_missingness.csv, one row per station and sensor column.
```

> **Checkpoint: `output/q2_cleaning_audit.csv`**
> First line `rule,affected_values,result`; 16 lines.

> **Checkpoint: `output/q2_missingness.csv`**
> First line `station_name,column_name,missing_count,missing_pct`; 27 lines.

## Check Your Work

- [ ] Cleaned rows plus rejected rows equal the release total.
- [ ] Each sensor meets its limits without losing valid readings in other fields.
- [ ] The audit excludes existing gaps from the number of new missing values.
- [ ] The audit includes all 15 rules, even those with zero changes.

```python
display(utils.check_files([
    "output/q2_cleaned_observations.csv",
    "output/q2_cleaning_audit.csv",
    "output/q2_missingness.csv",
]))
```

Next: [`q3_data_wrangling.ipynb`](q3_data_wrangling.ipynb)
