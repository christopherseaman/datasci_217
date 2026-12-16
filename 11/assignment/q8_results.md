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

# Q8: Results

**11 points**

Does the Q7 comparison hold from July through December 2024? Keep the chosen model and preprocessing fixed throughout this evaluation.

## 8.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

model_spec = pd.read_csv("output/q7_model_spec.csv").iloc[0]
parameters = json.loads(model_spec["parameters_json"])
validation_predictions = pd.read_csv("output/q7_validation_predictions.csv")
print(model_spec["estimator_class"], parameters)

# TODO: Load the Q6 train and validation X and y files and check that their row_id values line up.
```

## 8.2 Refit and Test Once

Import the Q7 regressor and restore its saved parameters. Recover the predictor order from `feature_columns` with `.split("|")` (Demo 4, step 5). Refit the same pipeline on training and validation rows combined with `pd.concat`.

After fitting, check the test `row_id` values and predict once. Calculate `model_error` as prediction minus actual temperature.

```python
TEST_PREDICTION_COLUMNS = [
    "row_id", "station_name", "target_timestamp_utc", "actual",
    "persistence_prediction", "model_prediction", "model_error",
    "model_absolute_error",
]
METRIC_COLUMNS = ["model", "mae", "rmse", "r2", "n"]

# TODO: Rebuild and refit the frozen pipeline without changing the Q7 choice.
# TODO: Load and align the test X and y files after fitting.
# TODO: Save output/q8_test_predictions.csv and output/q8_test_metrics.csv.
```

> **Checkpoint: `output/q8_test_predictions.csv`**
> First line `row_id,station_name,target_timestamp_utc,actual,persistence_prediction,model_prediction,model_error,model_absolute_error`; the same line count as `q6_X_test.csv`.

> **Checkpoint: `output/q8_test_metrics.csv`**
> First line `model,mae,rmse,r2,n`; 3 lines.

## 8.3 Station Metrics

Use `groupby` (Lecture 08) to score both forecasts on each station's test rows, as in Demo 4, step 6.

```python
STATION_METRIC_COLUMNS = ["model", "station_name", "n", "mae", "rmse", "r2"]

# TODO: Save output/q8_station_metrics.csv, one row per model and station.
```

> **Checkpoint: `output/q8_station_metrics.csv`**
> First line `model,station_name,n,mae,rmse,r2`; 5 lines.

## 8.4 Final Visualizations

In one figure, compare both forecasts on validation, then show actual and predicted test temperatures. In the third panel, plot both forecasts' MAE by Chicago target month, July through December 2024.

Demo 1, step 4 shows the optional `utils.figure_grid` and `utils.label_panel` helpers.

```python
# TODO: Save the figure with plt.savefig("output/q8_final_visualizations.png").
```

> **Checkpoint: `output/q8_final_visualizations.png`**
> A PNG image.

## Check Your Work

- [ ] The final fit used only training and validation rows with Q7 settings.
- [ ] Both forecasts use the same test rows for MAE, RMSE and R2.
- [ ] For each forecast, station counts sum to the overall test count.
- [ ] All three panels have titles, axis labels and units.

```python
display(utils.check_files([
    "output/q8_test_predictions.csv",
    "output/q8_test_metrics.csv",
    "output/q8_station_metrics.csv",
    "output/q8_final_visualizations.png",
]))
```

Next: [`q9_writeup.ipynb`](q9_writeup.ipynb)
