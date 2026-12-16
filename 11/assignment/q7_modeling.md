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

# Q7: Modeling

**12 points**

Which candidate does validation favor? Keep Q6 test files closed until Q8, even if persistence wins.

## 7.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

X_train = pd.read_csv("output/q6_X_train.csv")
X_validation = pd.read_csv("output/q6_X_validation.csv")
y_train = pd.read_csv("output/q6_y_train.csv")
y_validation = pd.read_csv("output/q6_y_validation.csv")

FEATURE_COLUMNS = [
    "station_name", "air_temperature_c_t", "relative_humidity_pct_t",
    "interval_rain_mm_t", "wind_speed_mps_t", "maximum_wind_speed_mps_t",
    "barometric_pressure_hpa_t", "solar_radiation_w_m2_t",
    "wind_direction_sin_t", "wind_direction_cos_t",
    "air_temperature_lag_1h_c", "air_temperature_lag_24h_c",
    "air_temperature_lag_168h_c", "air_temperature_mean_past_24h_c",
    "air_temperature_change_1h_c", "target_hour_sin", "target_hour_cos",
    "target_day_of_year_sin", "target_day_of_year_cos",
]
CATEGORICAL_FEATURES = ["station_name"]
NUMERIC_FEATURES = FEATURE_COLUMNS[1:]
```

## 7.2 Pipeline and Model Choice

1. Check that each X and y pair has matching `row_id` values. Use only `target_air_temperature_c` as the outcome.
2. Adapt [Lecture 10’s “A Pipeline with Mixed Columns”](https://github.com/christopherseaman/datasci_217/blob/main/10/README.md). Inside the `Pipeline`, use a `ColumnTransformer` to encode stations with `OneHotEncoder` and fill numeric gaps with training medians.
3. Choose candidates from the supplied scikit-learn version, such as Ridge or a random forest. Use `get_params()` to check support for `random_state=217` and `n_jobs=1`. Set each supported parameter.
4. Compare validation MAE as in [Lecture 10 Demo 2](https://github.com/christopherseaman/datasci_217/blob/main/10/demo/demo2_sklearn_prediction.md). Explain your choice in a Markdown cell below the table.

```python
# TODO: Import and configure at least two candidates (two regressors or two settings).
# TODO: Build the preprocessing and Pipeline, and fit each candidate on training rows.
# TODO: Display one table of validation MAE for each candidate and for persistence.
```

## 7.3 Validation Predictions and Metrics

Persistence repeats `air_temperature_c_t`. Score both forecasts on identical validation rows using unrounded predictions for MAE, RMSE and R2.

```python
PREDICTION_COLUMNS = [
    "row_id", "station_name", "target_timestamp_utc", "actual",
    "persistence_prediction", "model_prediction",
]
METRIC_COLUMNS = ["model", "mae", "rmse", "r2", "n"]

# TODO: Save output/q7_validation_predictions.csv and output/q7_validation_metrics.csv
# (model values persistence_baseline and student_model).
```

> **Checkpoint: `output/q7_validation_predictions.csv`**
> First line `row_id,station_name,target_timestamp_utc,actual,persistence_prediction,model_prediction`; the same line count as `q6_X_validation.csv`.

> **Checkpoint: `output/q7_validation_metrics.csv`**
> First line `model,mae,rmse,r2,n`; 3 lines.

## 7.4 Frozen Specification and Permutation Importance

Record only the chosen regressor's module, class and settings. For example, `from sklearn.linear_model import Ridge` gives `sklearn.linear_model` and `Ridge`. Save `get_params(deep=False)` with `json.dumps()` (Lectures 10 and 07). The regressor must accept those settings after `json.loads()` in Q8.

Run `permutation_importance` on the fitted pipeline with the 19 validation predictors and target. Use `scoring="neg_mean_absolute_error"`, `n_repeats=10` and `random_state=217`. Save `result.importances_mean` and `result.importances_std` in the matching MAE columns. A positive `mean_mae_increase` indicates that shuffling the predictor raised MAE.

```python
SPEC_COLUMNS = [
    "estimator_module", "estimator_class", "parameters_json",
    "feature_columns", "random_state",
]
IMPORTANCE_COLUMNS = ["feature", "mean_mae_increase", "std_mae_increase"]

# TODO: Save the one-row output/q7_model_spec.csv (feature_columns joined with "|", random_state 217).
# TODO: Save output/q7_permutation_importance.csv, one row per fixed predictor.
```

> **Checkpoint: `output/q7_model_spec.csv`**
> First line `estimator_module,estimator_class,parameters_json,feature_columns,random_state`; 2 lines.

> **Checkpoint: `output/q7_permutation_importance.csv`**
> First line `feature,mean_mae_increase,std_mae_increase`; 20 lines.

## Check Your Work

- [ ] Only training rows contributed to preprocessing and fitting.
- [ ] The MAE table includes persistence and at least two fitted candidates.
- [ ] The saved settings match the choice explained in section 7.2.
- [ ] Importance covers all 19 original predictors, including `station_name` once.

```python
display(utils.check_files([
    "output/q7_validation_predictions.csv",
    "output/q7_validation_metrics.csv",
    "output/q7_model_spec.csv",
    "output/q7_permutation_importance.csv",
]))
```

Next: [`q8_results.ipynb`](q8_results.ipynb)
