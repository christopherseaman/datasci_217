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

Choose at least two candidates. You can compare different regressors or different settings of one regressor. Persistence is an additional benchmark. Keep the test files closed until Q8.

## 7.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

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

Check that X and y agree on `row_id`. Each candidate predicts `target_air_temperature_c` from the 19 fixed predictors.

Follow the [shared rules](assignment.md#shared-rules) for preprocessing and settings. Fit each full pipeline on training rows only. Use the same validation rows for every comparison.

In a Markdown cell below the comparison, use the validation MAEs to justify your choice of fitted candidate. Keep that choice for Q8 even if persistence has the lowest MAE.

```python
# TODO: Configure and fit your candidates using the required preprocessing.
# TODO: Display one table identifying each candidate and persistence with their validation MAEs.
```

## 7.3 Validation Predictions and Metrics

The comparison of all candidates stays in section 7.2. Save only persistence and the selected candidate. Use unrounded predictions for MAE, RMSE and R2.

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

The [model specification](assignment.md#q7-modeling) lets Q8 rebuild your selected regressor. `utils.save_model_spec(path, model, feature_columns)` accepts the pipeline you chose in section 7.2 or its final regressor.

Use `permutation_importance` on the selected pipeline with the validation rows and Q7’s scoring settings. Report the mean and standard deviation of the MAE increase for each original predictor.

```python
SPEC_COLUMNS = [
    "estimator_module", "estimator_class", "parameters_json",
    "feature_columns", "random_state",
]
IMPORTANCE_COLUMNS = ["feature", "mean_mae_increase", "std_mae_increase"]

# TODO: Save output/q7_model_spec.csv with utils.save_model_spec.
# Pass your selected candidate and FEATURE_COLUMNS in the original predictor order.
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
