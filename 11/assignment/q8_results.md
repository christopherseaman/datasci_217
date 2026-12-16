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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

regressor, FEATURE_COLUMNS = utils.load_model_spec("output/q7_model_spec.csv")
validation_predictions = pd.read_csv("output/q7_validation_predictions.csv")
print(regressor)
print(FEATURE_COLUMNS)

# TODO: Load the Q6 train and validation X and y files and check that their row_id values line up.
```

## 8.2 Refit and Test Once

The setup cell returns a fresh, unfitted `regressor` with your Q7 settings. Rebuild the pipeline with the same preprocessing steps you chose in Q7. Use the saved `FEATURE_COLUMNS` order when fitting and predicting.

After fitting, check the test `row_id` values and predict once. Calculate `model_error` as prediction minus actual temperature.

```python
TEST_PREDICTION_COLUMNS = [
    "row_id", "station_name", "target_timestamp_utc", "actual",
    "persistence_prediction", "model_prediction", "model_error",
    "model_absolute_error",
]
METRIC_COLUMNS = ["model", "mae", "rmse", "r2", "n"]

# TODO: Fit the full Q7 pipeline on training and validation rows together.
# TODO: Load and align the test X and y files after fitting.
# TODO: Save output/q8_test_predictions.csv and output/q8_test_metrics.csv.
```

> **Checkpoint: `output/q8_test_predictions.csv`**
> First line `row_id,station_name,target_timestamp_utc,actual,persistence_prediction,model_prediction,model_error,model_absolute_error`; the same line count as `q6_X_test.csv`.

> **Checkpoint: `output/q8_test_metrics.csv`**
> First line `model,mae,rmse,r2,n`; 3 lines.

## 8.3 Station Metrics

Compare both forecasts on each station’s test rows using the same metrics as the overall comparison.

```python
STATION_METRIC_COLUMNS = ["model", "station_name", "n", "mae", "rmse", "r2"]

# TODO: Save output/q8_station_metrics.csv, one row per model and station.
```

> **Checkpoint: `output/q8_station_metrics.csv`**
> First line `model,station_name,n,mae,rmse,r2`; 5 lines.

## 8.4 Final Visualizations

Choose the charts and layout for one figure. Include these three views.

- Compare the selected model with persistence on validation.
- Show predicted and recorded temperatures on the test rows.
- Compare both forecasts’ MAE by Chicago target month from July through December 2024.

```python
# TODO: Save your labeled figure to output/q8_final_visualizations.png.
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
