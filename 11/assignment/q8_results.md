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

Your Q7 regressor, its settings, and the feature list are frozen. Rebuild the same pipeline, fit it on train plus validation, and evaluate the July to December 2024 test period once. The test results describe the final model; they are not another chance to tune it.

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

Import the same regressor class as in Q7 and recreate it with the saved parameters. Put it in the same preprocessing pipeline and fit it on train plus validation (`pd.concat`). Then load the test X and y files, check that their `row_id` values line up, and predict the test rows once.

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

Compute both models' metrics within each station over the same test rows (`groupby`, Lecture 08; Lecture 11 Demo 4, step 6).

```python
STATION_METRIC_COLUMNS = ["model", "station_name", "n", "mae", "rmse", "r2"]

# TODO: Save output/q8_station_metrics.csv, one row per model and station.
```

> **Checkpoint: `output/q8_station_metrics.csv`**
> First line `model,station_name,n,mae,rmse,r2`; 5 lines.

## 8.4 Final Visualizations

Create one readable multi-panel figure: a validation comparison of the baseline and the model, a test actual-versus-predicted view, and error by test month. The third view shows both forecasts' mean absolute error for each Chicago calendar month, July through December 2024.

For optional layout help, adapt `utils.figure_grid(rows, cols)` and `utils.label_panel(ax, title, xlabel, ylabel)` from Demo 1, step 4. Choose the plots, titles and units yourself.

```python
# TODO: Save the figure with plt.savefig("output/q8_final_visualizations.png").
```

> **Checkpoint: `output/q8_final_visualizations.png`**
> A PNG image.

## Check Your Work

- [ ] The Q7 regressor, settings, and feature list stayed the same.
- [ ] The final fit used train plus validation only.
- [ ] The test rows were predicted once, and both models' metrics use the same rows.
- [ ] Overall and station metrics include MAE, RMSE, and R2.
- [ ] The figure has all three views, with titles and labeled axes.

```python
display(utils.check_files([
    "output/q8_test_predictions.csv",
    "output/q8_test_metrics.csv",
    "output/q8_station_metrics.csv",
    "output/q8_final_visualizations.png",
]))
```

Next: [`q9_writeup.ipynb`](q9_writeup.ipynb)
