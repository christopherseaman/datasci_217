---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Demo 4: Decide what dispatch can rely on

The dispatch planning team wants to know whether modeling recorded yellow taxi pickups improves on last week's count. Use May to choose the recommendation, then use June to measure its performance and locate the largest misses.

Run the cells from top to bottom.

```python
# If Colab asks to restart after installation, restart and run the notebook from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 pyarrow==25.0.0 numpy==2.3.3 matplotlib==3.11.1 scikit-learn==1.9.0
```

## 1. Open the training and validation files

Use the matching X and y files from Demo 3. A fresh runtime can download the course copies. The June test files stay unopened until step 5.

```python
import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

base_url = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

TARGET = "pickup_count"
FEATURES = [
    "pickup_zone_id", "lag_1", "lag_24", "lag_168", "rolling_mean_24",
    "rolling_mean_168", "target_hour_sin", "target_hour_cos", "is_weekend",
]
ID_COLUMNS = ["row_id", "pickup_zone_id", "target_hour_utc"]

def find(filename):
    path = output_dir / filename
    if not path.exists():
        path = Path("data") / filename
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urlretrieve(f"{base_url}/{filename}", path)
    print("Read", path)
    return path

def load_split(name):
    X = pd.read_parquet(find(f"03_X_{name}.parquet"))
    y = pd.read_parquet(find(f"03_y_{name}.parquet"))
    assert X["row_id"].tolist() == y["row_id"].tolist(), "Rerun Demo 3 to save matching X and y files."
    assert X["target_hour_utc"].dt.tz is not None
    return X, y[TARGET]

X_train, y_train = load_split("train")
X_validation, y_validation = load_split("validation")
print(f"train {X_train.shape}, validation {X_validation.shape}")
```

**Expect:** `train (32532, 11), validation (8928, 11)`. Each X file holds three identifiers and nine features, with `pickup_zone_id` counted in both.

## 2. Does a pipeline improve on the weekly rule in May?

Freeze the comparison before reading validation scores. May **mean absolute error (MAE)**, the average size of a miss in pickups per zone-hour, decides the recommendation. A tie keeps the weekly rule. Report **root mean squared error (RMSE)** alongside MAE because it gives large misses more weight.

The weekly rule predicts the count from 168 elapsed hours earlier. The Ridge candidate combines the zone, local calendar, lags, and rolling means. Ridge shrinks the fitted coefficients, which is useful when lags and rolling means carry related information. Use the preset `alpha=10.0` for both fits.

- **Zone:** One-hot encode each zone ID as its own 0/1 column.
- **Calendar and counts:** Past counts carry daily and weekly patterns. The hour's sine and cosine place 23:00 next to midnight. The weekend flag adds a separate shift. Scale the numeric inputs so Ridge's penalty applies on a common scale.
- **Missing values:** Fit the imputers inside the pipeline, along with the encoder and scaler. This release's eligible features are complete.
- **Predictions:** Clip negative pipeline values to zero because pickup counts cannot be negative. A forecast of degrees Celsius gets no floor.

```python
CATEGORICAL = ["pickup_zone_id"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]
BASELINE = "weekly_baseline"
CANDIDATE = "ridge_pipeline"

def build_pipeline(model):
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("zone", categorical_pipeline, CATEGORICAL),
        ("numeric", numeric_pipeline, NUMERIC),
    ])
    return Pipeline([("preprocess", preprocessor), ("model", model)])

model = Ridge(alpha=10.0, random_state=217)
ridge_pipeline = build_pipeline(model)
ridge_pipeline.fit(X_train[FEATURES], y_train)

raw_validation = ridge_pipeline.predict(X_validation[FEATURES])
baseline_validation = X_validation["lag_168"]
model_validation = np.maximum(raw_validation, 0)
baseline_mae = mean_absolute_error(y_validation, baseline_validation)
model_mae = mean_absolute_error(y_validation, model_validation)
selected = CANDIDATE if model_mae < baseline_mae else BASELINE
print(f"Negative pipeline forecasts clipped to zero: {(raw_validation < 0).sum()}")
print(f"May MAE: {BASELINE} {baseline_mae:.1f}, {CANDIDATE} {model_mae:.1f}")
print("Frozen recommendation:", selected)
```

**Expect:** `Negative pipeline forecasts clipped to zero: 226`, then `May MAE: weekly_baseline 29.4, ridge_pipeline 24.0` and `Frozen recommendation: ridge_pipeline`.

## 3. How close is each May forecast? MAE, RMSE and R2

Save both forecasts beside the recorded count for every May row. Score both with `mean_absolute_error`, the square root of `mean_squared_error`, and `r2_score`.

```python
PREDICTION_COLUMNS = ID_COLUMNS + ["actual", "baseline_prediction", "model_prediction"]
METRIC_COLUMNS = ["model", "mae", "rmse", "r2", "n"]

def metrics_for(predictions):
    rows = []
    for name, column in [(BASELINE, "baseline_prediction"), (CANDIDATE, "model_prediction")]:
        rows.append({
            "model": name,
            "mae": mean_absolute_error(predictions["actual"], predictions[column]),
            "rmse": np.sqrt(mean_squared_error(predictions["actual"], predictions[column])),
            "r2": r2_score(predictions["actual"], predictions[column]),
            "n": len(predictions),
        })
    return pd.DataFrame(rows)[METRIC_COLUMNS]

validation_predictions = X_validation[ID_COLUMNS].copy()
validation_predictions["actual"] = y_validation
validation_predictions["baseline_prediction"] = baseline_validation
validation_predictions["model_prediction"] = model_validation
validation_metrics = metrics_for(validation_predictions)

validation_predictions[PREDICTION_COLUMNS].to_parquet(output_dir / "04_validation_predictions.parquet", index=False)
validation_metrics.to_csv(output_dir / "04_validation_metrics.csv", index=False)
display(validation_metrics.round(3))
```

**Expect:** two rows over 8,928 May zone-hours. The weekly rule scores MAE 29.437, RMSE 46.378 and R2 0.876. Ridge scores 24.036, 35.667 and 0.927.

## 4. What is frozen, and which inputs did Ridge rely on in May?

Record the model's module, class, settings and features in one row before opening June. `json.dumps` stores `get_params(deep=False)` in one CSV cell.

```python
spec = pd.DataFrame([{
    "estimator_module": "sklearn.linear_model",
    "estimator_class": "Ridge",
    "parameters_json": json.dumps(model.get_params(deep=False)),
    "feature_columns": "|".join(FEATURES),
    "random_state": 217,
}])
spec.to_csv(output_dir / "04_model_spec.csv", index=False)
print(spec.loc[0, "parameters_json"])
```

**Expect:** one JSON string that starts `{"alpha": 10.0` and includes `"random_state": 217`.

Dispatch asks which inputs drove the May result. Shuffle one validation feature at a time and score the pipeline fitted on January through April. A larger increase in MAE means the forecast relied more on that input.

```python
result = permutation_importance(ridge_pipeline, X_validation[FEATURES], y_validation,
                                scoring="neg_mean_absolute_error", n_repeats=10, random_state=217)
importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_mae_increase": result.importances_mean,
    "std_mae_increase": result.importances_std,
})
importance.to_csv(output_dir / "04_permutation_importance.csv", index=False)
display(importance.sort_values("mean_mae_increase", ascending=False).round(2))
```

**Expect:** nine rows. Shuffling `lag_168` increases May MAE by 45.26 pickups per zone-hour (standard deviation 0.42). `lag_1` follows at 35.69 and `lag_24` at 14.58.

Related measurements can substitute for one another, so this ranking describes how the fitted pipeline uses the available inputs. Use the diagnostic to explain the May comparison. Keep the features and model settings frozen for June.

## 5. How well does the frozen forecast work in June? Refit once

Rebuild Ridge from the saved row and refit the same pipeline on January through May. The last May target ends at the first June cutoff. This historical exercise allows zero delay for reporting and refitting at that boundary. Dispatch would need an earlier fitting cutoff to allow processing time.

Open the June files and score both forecasts once on the same rows. With each successive forecast, completed June hours can supply past counts. The pipeline settings and recommendation use only January through May targets.

```python
saved_spec = pd.read_csv(output_dir / "04_model_spec.csv").iloc[0]
assert saved_spec["feature_columns"].split("|") == FEATURES
params = json.loads(saved_spec["parameters_json"])
final_model = Ridge(alpha=params["alpha"], random_state=params["random_state"])
final_pipeline = build_pipeline(final_model)
final_pipeline.fit(pd.concat([X_train, X_validation], ignore_index=True)[FEATURES],
                   pd.concat([y_train, y_validation], ignore_index=True))

X_test, y_test = load_split("test")
raw_test = final_pipeline.predict(X_test[FEATURES])
test_predictions = X_test[ID_COLUMNS].copy()
test_predictions["actual"] = y_test
test_predictions["baseline_prediction"] = X_test["lag_168"]
test_predictions["model_prediction"] = np.maximum(raw_test, 0)
test_predictions["model_error"] = test_predictions["model_prediction"] - test_predictions["actual"]
test_predictions["model_absolute_error"] = test_predictions["model_error"].abs()
test_metrics = metrics_for(test_predictions)

test_predictions.to_parquet(output_dir / "04_test_predictions.parquet", index=False)
test_metrics.to_csv(output_dir / "04_test_metrics.csv", index=False)
print(f"Negative pipeline forecasts clipped to zero: {(raw_test < 0).sum()}")
print(f"Mean June model_error: {test_predictions['model_error'].mean():.2f}")
display(test_metrics.round(3))
```

**Expect:** `Negative pipeline forecasts clipped to zero: 131` and `Mean June model_error: 0.09`. Across 8,640 June zone-hours, Ridge scores MAE 24.504, RMSE 36.601 and R2 0.915. The weekly rule scores 32.285, 50.224 and 0.839.

## 6. Where are June misses largest? Metrics by zone

Compute both forecasts' metrics within each zone over the same test rows.

```python
ZONE_METRIC_COLUMNS = ["model", "pickup_zone_id", "n", "mae", "rmse", "r2"]

zone_tables = []
for zone in sorted(test_predictions["pickup_zone_id"].unique()):
    zone_table = metrics_for(test_predictions[test_predictions["pickup_zone_id"] == zone])
    zone_table["pickup_zone_id"] = zone
    zone_tables.append(zone_table)
zone_metrics = pd.concat(zone_tables, ignore_index=True)[ZONE_METRIC_COLUMNS]
zone_metrics = zone_metrics.sort_values(["model", "pickup_zone_id"]).reset_index(drop=True)
zone_metrics.to_csv(output_dir / "04_zone_metrics.csv", index=False)

zone_mae = zone_metrics.pivot(index="pickup_zone_id", columns="model", values="mae")
display(zone_mae.sort_values(CANDIDATE, ascending=False).round(1))
print("Zones where Ridge has the lower MAE:", (zone_mae[CANDIDATE] < zone_mae[BASELINE]).sum(), "of", len(zone_mae))
```

**Expect:** JFK (132) and LaGuardia (138) have the largest Ridge MAEs at 36.2 and 33.7 across 720 hours each. The weekly rule misses by 43.1 at JFK and 40.3 at LaGuardia. Then `Zones where Ridge has the lower MAE: 12 of 12`.

### Find the local hours with the largest June misses

Dispatch asks at which New York hours June misses are largest.

```python
hourly = test_predictions[["target_hour_utc", "model_absolute_error"]].copy()
hourly["local_hour"] = hourly["target_hour_utc"].dt.tz_convert("America/New_York").dt.hour
hourly_error = hourly.groupby("local_hour", as_index=False).agg(
    n_rows=("model_absolute_error", "count"),
    mean_absolute_error=("model_absolute_error", "mean"),
)
display(hourly_error.sort_values("mean_absolute_error", ascending=False).head(5).round(1))
```

**Expect:** five rows of 360 zone-hours each. Ridge misses by 40.0 pickups on average at 18:00 and 21:00, then 39.0 at 22:00, 35.0 at 20:00 and 34.5 at 19:00.

### Does the result hold in each June week?

One test month is one draw, so score each Monday-start New York week as its own test period without refitting.

```python
weekly = test_predictions[["target_hour_utc", "model_absolute_error"]].copy()
weekly["baseline_absolute_error"] = (test_predictions["baseline_prediction"] - test_predictions["actual"]).abs()
weekly["local_hour"] = weekly["target_hour_utc"].dt.tz_convert("America/New_York")
weekly["local_date"] = weekly["local_hour"].dt.strftime("%Y-%m-%d")
weekly_error = weekly.set_index("local_hour").resample("W").agg(
    first_local_date=("local_date", "min"),
    n_rows=("model_absolute_error", "count"),
    weekly_rule_mae=("baseline_absolute_error", "mean"),
    ridge_mae=("model_absolute_error", "mean"),
).reset_index(drop=True)
display(weekly_error.round(1))
print("Weeks where Ridge has the lower MAE:",
      (weekly_error["ridge_mae"] < weekly_error["weekly_rule_mae"]).sum(), "of", len(weekly_error))
```

**Expect:** five rows, starting June 1, 5, 12, 19 and 26. The first week holds 1,152 zone-hours (4 days) and the last 1,440 (5 days). Ridge MAE ranges from 22.6 to 26.9 across weeks, and the weekly rule's from 26.6 to 36.1. The weekly rule's MAE is largest in the weeks starting June 1 and June 5, because its 168-hour lag reads Memorial Day weekend (May 26 to 29). Then `Weeks where Ridge has the lower MAE: 5 of 5`.

## 7. What should the report show? One three-panel figure

Show the May comparison, one June week at JFK, and the June error distribution.

```python
jfk_week = test_predictions[test_predictions["pickup_zone_id"] == 132].iloc[:168]
jfk_hour = jfk_week["target_hour_utc"].dt.tz_convert("America/New_York")

figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].bar(["Weekly rule", "Ridge"], validation_metrics["mae"], color=["0.6", "#287271"])
axes[0].set(title="May validation: average miss", xlabel="Forecast", ylabel="MAE (pickups per zone-hour)")

axes[1].plot(jfk_hour, jfk_week["actual"], label="Recorded", color="black")
axes[1].plot(jfk_hour, jfk_week["baseline_prediction"], "--", label="Weekly rule")
axes[1].plot(jfk_hour, jfk_week["model_prediction"], ":", label="Ridge")
axes[1].set(title="June test: JFK pickups, June 1 to 7", xlabel="Target hour (New York)", ylabel="Pickups")
axes[1].tick_params(axis="x", rotation=30)
axes[1].legend()

axes[2].hist(test_predictions["model_error"], bins=60, color="#326493")
axes[2].set(title="June test: Ridge errors", xlabel="Forecast minus recorded pickups", ylabel="Zone-hours")
figure.tight_layout()
figure.savefig(output_dir / "04_final_results.png", dpi=150)
plt.show()
```

**Expect:** three panels in one row.

- The May bars stand at 29.4 for the weekly rule and 24.0 for Ridge.
- Both forecasts follow JFK's overnight lows. Both miss the June 4 evening peak of nearly 700 pickups.
- The error histogram peaks near zero. Its tails reach 252 pickups below the recorded count and 190 above.

### Check that each reported error has supporting rows

Assert that the saved predictions, metrics and files agree before writing the report.

```python
assert test_predictions["row_id"].is_unique and len(test_predictions) == len(X_test)
assert test_predictions.isna().sum().sum() == 0
assert validation_metrics["n"].nunique() == 1 and test_metrics["n"].nunique() == 1
assert len(zone_metrics) == 24 and (zone_metrics.groupby("model")["n"].sum() == len(X_test)).all()
ridge_test = test_metrics.set_index("model").loc[CANDIDATE]
assert round(ridge_test["mae"], 6) == round(test_predictions["model_absolute_error"].mean(), 6)
saved_files = [
    "04_validation_predictions.parquet", "04_validation_metrics.csv", "04_model_spec.csv",
    "04_permutation_importance.csv", "04_test_predictions.parquet", "04_test_metrics.csv",
    "04_zone_metrics.csv", "04_final_results.png",
]
for filename in saved_files:
    assert (output_dir / filename).stat().st_size > 0

print(f"Final checks passed: {CANDIDATE} test MAE={ridge_test['mae']:.3f}, "
      f"RMSE={ridge_test['rmse']:.3f}; {len(saved_files)} evidence files saved.")
```

**Expect:** `Final checks passed: ridge_pipeline test MAE=24.504, RMSE=36.601; 8 evidence files saved.` The zone metrics can feed the optional map.

Before reporting, restart the runtime and run all four notebooks in order from an empty `output/` folder. The same line should print.

## 8. What can dispatch conclude?

Write a report that can travel with its figures. Give the answer first, then show the data, training patterns, forecast design, results, and limitations.

```python
from IPython.display import Markdown, display

for filename in ("01_release_exploration.png", "03_patterns.png"):
    if not (output_dir / filename).exists():
        urlretrieve(f"{base_url}/{filename}", output_dir / filename)

model_names = {BASELINE: "Weekly rule", CANDIDATE: "Ridge"}
june_mae = test_metrics.set_index("model")["mae"]
top_input = importance.sort_values("mean_mae_increase", ascending=False).iloc[0]

panel_rows = pd.read_parquet(find("02_model_table.parquet"), columns=["pickup_zone_id", "source_observed"])
laguardia_pct = 100 * panel_rows.loc[panel_rows["pickup_zone_id"] == 138, "source_observed"].mean()
absent_hours = (~panel_rows["source_observed"]).sum()
rows_rejected, values_set_missing = 16_658, 246  # Demo 1's counts, for a runtime without its audit file
audit_path = output_dir / "01_cleaning_audit.csv"
if audit_path.exists():
    audit_totals = pd.read_csv(audit_path).groupby("result")["affected_values"].sum()
    rows_rejected, values_set_missing = audit_totals["rows_rejected"], audit_totals["set_missing"]

metrics_rows = ["| Evaluation set | Model | MAE | RMSE | R2 | n |",
                "| --- | --- | --- | --- | --- | --- |"]
for label, metrics in [("Validation", validation_metrics), ("Test", test_metrics)]:
    for i in range(len(metrics)):
        row = metrics.iloc[i]
        metrics_rows.append(f"| {label} | {model_names[row['model']]} | {row['mae']:.3f} | "
                            f"{row['rmse']:.3f} | {row['r2']:.3f} | {row['n']} |")
metrics_markdown = "\n".join(metrics_rows)

brief = f"""# June dispatch forecast

## Executive Summary

May's validation selected {model_names[selected]}. In June, Ridge missed by {june_mae[CANDIDATE]:.1f}
pickups per zone-hour on average, versus {june_mae[BASELINE]:.1f} for the weekly rule.

## Data and Cleaning

The course release aggregates NYC Yellow Taxi trip records from six TLC files into elapsed hours.
All 9 release checks passed. The release excludes unusable local timestamps and keeps the 12 zones
ranked busiest in the January file. In the 30,000-row cleaning sample, the zone rule rejected
{rows_rejected:,} rows and the passenger rule set {values_set_missing:,} counts to missing.
LaGuardia has a source row for {laguardia_pct:.1f} percent of its hours, the lowest coverage of the
12 zones. The {absent_hours:,} zone-hours without a source row count as 0 reported pickups.

![Release exploration](01_release_exploration.png)

## Patterns

Training counts were highest on Thursday at 18:00, at 344.1 mean pickups per zone-hour. Weekend
counts were higher than weekday counts after midnight. The count from 168 hours earlier preserves
that weekly schedule except on holidays and in the week after them (Memorial Day, May 29;
Juneteenth, June 19).

![Training patterns](03_patterns.png)

## Forecast Design

Each forecast uses counts from completed hours and the target hour's calendar. January through April
train the pipeline. May MAE selects the recommendation. The final Ridge fit uses January through May.
Both forecasts use the same June rows.

## Model Results

MAE and RMSE are measured in pickups per zone-hour.

{metrics_markdown}

At JFK, Ridge missed by {zone_mae.loc[132, CANDIDATE]:.1f} pickups per zone-hour on average,
versus {zone_mae.loc[132, BASELINE]:.1f} for the weekly rule. Dispatch can start its review with
the airports, where Ridge's average misses are largest. Shuffling `{top_input['feature']}` raised
May MAE by {top_input['mean_mae_increase']:.1f} pickups per zone-hour, the largest increase of any input.

![Final model results](04_final_results.png)

## Limitations

June 2023 supplies one test month for the 12 selected zones. Ridge had the lower MAE in each of its five weeks. The weekly rule's MAE
was largest in the weeks starting June 1 and June 5, when its 168-hour lag read Memorial Day weekend.
The exercise assumes completed counts
arrive in time for each forecast. Trip records omit unmet ride requests and may miss pickups
during feed outages."""
report_path = output_dir / "04_dispatch_brief.md"
report_path.write_text(brief + "\n")
display(Markdown(brief.replace("](0", "](output/0")))
```

Open `output/04_dispatch_brief.md` beside its three figures. The recommendation applies to the places, times and pickup records named in the report.
