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

# Q5: Pattern Analysis

**5 points**

Which temperature patterns could guide a forecast? Restrict all three outputs to eligible Q4 rows with targets before January 1, 2024 in Chicago.

## 5.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SOURCE_TIMEZONE = "America/Chicago"
features = pd.read_csv("output/q4_features.csv")
for column in ["cutoff_timestamp_utc", "target_timestamp_utc"]:
    features[column] = pd.to_datetime(features[column], utc=True)

# TODO: Create training_rows: eligible rows whose target is before local 2024-01-01.
```

## 5.2 Monthly Station Summary

Group training targets by station, Chicago year and month. Count target values in `n_observed` and use pandas' default `.std()` for `std_air_temperature_c`.

```python
SUMMARY_COLUMNS = [
    "station_name", "year", "month", "n_observed",
    "mean_air_temperature_c", "std_air_temperature_c",
    "min_air_temperature_c", "max_air_temperature_c",
]

# TODO: Aggregate and save output/q5_monthly_station_summary.csv.
```

> **Checkpoint: `output/q5_monthly_station_summary.csv`**
> First line `station_name,year,month,n_observed,mean_air_temperature_c,std_air_temperature_c,min_air_temperature_c,max_air_temperature_c`; 49 lines.

## 5.3 Current-Predictor Correlations

Use `.corr()` for Pearson correlations among the seven predictors (Lecture 07). A strong association alone cannot establish whether a predictor improves forecasts.

```python
CORRELATION_FEATURES = [
    "air_temperature_c_t", "relative_humidity_pct_t", "interval_rain_mm_t",
    "wind_speed_mps_t", "maximum_wind_speed_mps_t",
    "barometric_pressure_hpa_t", "solar_radiation_w_m2_t",
]

# TODO: Save the matrix to output/q5_correlations.csv with its row labels in a first column named feature.
```

> **Checkpoint: `output/q5_correlations.csv`**
> First line `feature,air_temperature_c_t,relative_humidity_pct_t,interval_rain_mm_t,wind_speed_mps_t,maximum_wind_speed_mps_t,barometric_pressure_hpa_t,solar_radiation_w_m2_t`; 8 lines.

## 5.4 Pattern Figure

Show both monthly and hourly patterns in one labeled figure using Chicago target times. Demo 1, step 4 shows the optional `utils.figure_grid` and `utils.label_panel` helpers. Keep the monthly or hourly values handy for Q9.

```python
# TODO: Save the figure with plt.savefig("output/q5_patterns.png").
```

> **Checkpoint: `output/q5_patterns.png`**
> A PNG image.

## Check Your Work

- [ ] The monthly counts sum to the number of eligible training rows.
- [ ] The correlation matrix has the same seven predictors on both axes.
- [ ] Both plots show training targets with titles, axis labels and units.

```python
display(utils.check_files([
    "output/q5_monthly_station_summary.csv",
    "output/q5_correlations.csv",
    "output/q5_patterns.png",
]))
```

Next: [`q6_modeling_preparation.ipynb`](q6_modeling_preparation.ipynb)
