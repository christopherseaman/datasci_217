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

## 1. Open the table and the recorded evaluation policy

Use the table and split manifest from Demos 2 and 3. A fresh runtime can download the course copies.

```python
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

base_url = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
paths = {}
for filename in ("02_model_table.parquet", "03_split_manifest.json"):
    path = Path("output") / filename
    if not path.exists():
        path = Path("data") / filename
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urlretrieve(f"{base_url}/{filename}", path)
    paths[filename] = path
    print("Read", path)

policy = json.loads(paths["03_split_manifest.json"].read_text())
table_hash = hashlib.sha256(paths["02_model_table.parquet"].read_bytes()).hexdigest()
assert table_hash == policy["model_table_sha256"], "Rerun Demo 3 using this model table to regenerate its split manifest."
table = pd.read_parquet(paths["02_model_table.parquet"])
FEATURES = policy["features"]
TARGET = policy["target"]
assert policy["grain"] == ["pickup_zone_id", "target_hour_utc"]
assert TARGET == "pickup_count" and TARGET not in FEATURES
assert not table.duplicated(policy["grain"]).any()
assert str(table["target_hour_utc"].dt.tz) == "UTC"

validation_start = pd.Timestamp(policy["boundaries"]["validation_start"], tz=policy["timezone"])
test_start = pd.Timestamp(policy["boundaries"]["test_start"], tz=policy["timezone"])
target_time = table["target_hour_utc"]
train_mask = target_time < validation_start
validation_mask = (target_time >= validation_start) & (target_time < test_start)
test_mask = target_time >= test_start
counts = {"train": int(train_mask.sum()), "validation": int(validation_mask.sum()),
          "test": int(test_mask.sum())}
assert counts == policy["rows"] and sum(counts.values()) == len(table)
assert policy["cutoff"] == "start of target hour"
label_delay = pd.Timedelta(hours=policy["label_available_after_hours"])
assert target_time[train_mask].max() + label_delay <= validation_start
assert target_time[train_mask | validation_mask].max() + label_delay <= test_start
display(pd.Series(counts, name="rows").to_frame())

train = table.loc[train_mask]
validation = table.loc[validation_mask]
```

**Expect:** 32,532 training rows, 8,928 validation rows, and 8,640 test rows. The June count checks coverage; its pickup counts and predictions stay outside the comparison.

## 2. Does the pipeline improve on the weekly rule in May?

Freeze the comparison before reading validation scores. The weekly rule predicts the count from 168 elapsed hours earlier. The Ridge candidate combines the zone, local calendar, lags, and rolling means. May MAE decides the recommendation. RMSE describes larger misses, and an MAE tie favors the weekly rule.

- **Zone:** One-hot encode each zone ID as its own 0/1 column.
- **Calendar and counts:** Past counts carry daily and weekly patterns. Numeric hour, weekday, and month each add a linear adjustment. The weekend flag adds a separate shift. Scale the numeric inputs so Ridge's penalty applies on a common scale.
- **Missing values:** Fit the imputers inside the pipeline, along with the encoder and scaler. This release's eligible features are complete.
- **Predictions:** Clip negative pipeline values to zero because pickup counts cannot be negative.

```python
CATEGORICAL = ["pickup_zone_id"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]
BASELINE = "lag_168_baseline"
CANDIDATE = "ridge_pipeline"
assert policy["baseline"] == policy["tie_break"] == BASELINE
assert policy["candidate"] == CANDIDATE
assert policy["primary_metric"] == "MAE" and policy["secondary_metric"] == "RMSE"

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
model = Ridge(alpha=policy["ridge_alpha"])
ridge_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", model),
])
print(type(model).__name__, model.get_params(deep=False))
print("Features:", ", ".join(FEATURES))
```

**Expect:** Ridge with `alpha=10.0` and the ten features from Demo 3. Reuse this specification for the final fit.

```python
def compare(split, rows):
    actual = rows[TARGET]
    predictions = {
        BASELINE: rows["lag_168"],
        CANDIDATE: np.maximum(ridge_pipeline.predict(rows[FEATURES]), 0),
    }
    scores = pd.DataFrame([
        {
            "split": split,
            "candidate": name,
            "MAE": mean_absolute_error(actual, forecast),
            "RMSE": np.sqrt(mean_squared_error(actual, forecast)),
            "n": len(actual),
        }
        for name, forecast in predictions.items()
    ])
    return predictions, scores

ridge_pipeline.fit(train[FEATURES], train[TARGET])
_, validation_scores = compare("validation", validation)
validation_scores = validation_scores.sort_values("MAE", kind="stable").reset_index(drop=True)
selected_candidate = validation_scores.loc[0, "candidate"]
display(validation_scores.round(1))
print("Frozen recommendation:", selected_candidate)
```

**Expect:** each forecast covers 8,928 May zone-hours. Ridge scores MAE 25.0 and RMSE 36.5, versus 29.4 and 46.4 for the weekly rule. The frozen recommendation is `ridge_pipeline` because it has the lower May MAE.

### Which inputs did Ridge rely on in May?

Dispatch asks which inputs drove the May result. Shuffle one validation feature at a time and score the pipeline fitted on January through April. A larger increase in MAE means the forecast relied more on that input. Use the same nonnegative predictions as the dispatch comparison.

```python
from sklearn.inspection import permutation_importance

def dispatch_score(model, X, y):
    return -mean_absolute_error(y, model.predict(X).clip(min=0))

importance = permutation_importance(ridge_pipeline, validation[FEATURES], validation[TARGET],
                                    scoring=dispatch_score, n_repeats=5, random_state=217)
display(pd.Series(importance.importances_mean, index=FEATURES, name="Increase in May MAE")
        .nlargest(3).round(1))
```

Shuffling the week-old count increases May MAE by 51.6 pickups per zone-hour. The previous hour ranks second. Related measurements can substitute for one another, so this ranking describes how the fitted pipeline uses the available inputs.

Use the diagnostic to explain the May comparison. Keep the features and model settings frozen for June.

## 3. How well does the frozen comparison work in June?

Refit the same pipeline on January through May. The last May target ends at the first June cutoff. This historical exercise allows zero delay for reporting and refitting at that boundary. Dispatch would need an earlier fitting cutoff to allow processing time.

Score both forecasts once on the same June rows. With each successive forecast, completed June hours can supply past counts. The pipeline settings and recommendation use only January through May targets.

```python
development = pd.concat([train, validation], ignore_index=True)
ridge_pipeline.fit(development[FEATURES], development[TARGET])

test = table.loc[test_mask]
test_predictions, test_scores = compare("test", test)
metrics_table = pd.concat([validation_scores, test_scores], ignore_index=True)
metrics_table["selected"] = metrics_table["candidate"] == selected_candidate
display(metrics_table.round(1))
```

**Expect:** 8,640 June zone-hours for each forecast. Test MAE is 25.6 for Ridge and 32.3 for the weekly rule. Test RMSE is 37.8 for Ridge and 50.2 for the weekly rule. The `selected` column records the decision made in May.

## 4. Where should dispatch expect bigger misses?

Compare test errors across zones and local hours. Save the paired baseline and pipeline forecasts for each row, plus summaries of the forecast recommended on May's results.

```python
predictions = test[["pickup_zone_id", "target_hour_utc", "target_hour_local", "hour_of_day", TARGET]]
predictions = predictions.rename(columns={TARGET: "actual"})
for name, values in test_predictions.items():
    predictions[name] = values
predictions["prediction"] = predictions[selected_candidate]
predictions["absolute_error"] = (predictions["actual"] - predictions["prediction"]).abs()
predictions["squared_error"] = (predictions["actual"] - predictions["prediction"]) ** 2

def error_slice(frame, group_column):
    result = frame.groupby(group_column, as_index=False).agg(
        observations=("actual", "size"),
        actual_mean=("actual", "mean"),
        prediction_mean=("prediction", "mean"),
        MAE=("absolute_error", "mean"),
        mean_squared_error=("squared_error", "mean"),
    )
    result["RMSE"] = np.sqrt(result["mean_squared_error"])
    return result.drop(columns="mean_squared_error")

zone_errors = error_slice(predictions, "pickup_zone_id")
hour_errors = error_slice(predictions, "hour_of_day")
display(zone_errors.sort_values("MAE", ascending=False).round(1))
paired_errors = predictions[[BASELINE, CANDIDATE]].sub(predictions["actual"], axis="index")
zone_comparison = paired_errors.abs().groupby(predictions["pickup_zone_id"]).mean()
display(zone_comparison.round(1))

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
predictions.to_parquet(output_dir / "04_test_predictions.parquet", index=False)
metrics_table.to_csv(output_dir / "04_metrics.csv", index=False)
zone_errors.to_csv(output_dir / "04_zone_error_summary.csv", index=False)
hour_errors.to_csv(output_dir / "04_hour_error_summary.csv", index=False)
```

**Expect:** JFK and LaGuardia have the largest Ridge MAEs at 36.5 and 35.5 across 720 hours each. The weekly rule misses by 43.1 at JFK and 40.3 at LaGuardia.

Ridge improves on the weekly rule in every selected zone, including the two airports where errors remain largest.

## 5. What should the report show?

Use both figures to judge the forecast at different scales.

- Where do the two forecasts track the recorded counts at JFK?
- At which hours are the misses largest?

```python
jfk_week = predictions.loc[predictions["pickup_zone_id"].eq(132)].iloc[:168]
figure, axis = plt.subplots(figsize=(11, 4))
axis.plot(jfk_week["target_hour_local"], jfk_week["actual"], label="Recorded", color="black")
axis.plot(jfk_week["target_hour_local"], jfk_week[BASELINE], "--", label="Weekly rule")
axis.plot(jfk_week["target_hour_local"], jfk_week[CANDIDATE], ":", label="Ridge")
axis.set(title="JFK pickup forecasts, June 1 to 7", xlabel="Target hour (New York)", ylabel="Pickups")
axis.xaxis.set_major_locator(mdates.DayLocator(tz=jfk_week["target_hour_local"].dt.tz))
axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz=jfk_week["target_hour_local"].dt.tz))
axis.set_xlim(jfk_week["target_hour_local"].min(), jfk_week["target_hour_local"].max())
axis.legend()
figure.tight_layout()
figure.savefig(output_dir / "04_actual_vs_predicted.png", dpi=150)
plt.show()

figure, (size_ax, bias_ax) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
size_ax.bar(hour_errors["hour_of_day"], hour_errors["MAE"], color="#287271")
size_ax.set(title="How large are June misses, and in which direction?", ylabel="Mean absolute error\n(pickups per zone-hour)")
signed_error = hour_errors["prediction_mean"] - hour_errors["actual_mean"]
bias_ax.bar(hour_errors["hour_of_day"], signed_error, color="#326493")
bias_ax.axhline(0, color="black", linewidth=0.8)
bias_ax.set(xlabel="Local target hour", ylabel="Mean forecast\nminus observed", xticks=range(24))
figure.tight_layout()
figure.savefig(output_dir / "04_mae_by_hour.png", dpi=150)
plt.show()
```

**Expect:**

- Both forecasts follow JFK's overnight lows. Both miss the June 4 evening peak of nearly 700 pickups. The full-month metrics score all 12 zones.
- At 18:00 the average absolute miss reaches 40.8 pickups per zone-hour. The signed error averages −5.3, meaning forecasts tend to be low at that hour.

### Check that each reported error has supporting rows

```python
assert len(predictions) == len(test)
assert not predictions.duplicated(policy["grain"]).any()
assert np.isfinite(predictions[["actual", *test_predictions, "absolute_error"]]).all().all()
assert metrics_table.groupby("split")["n"].nunique().eq(1).all()
assert len(zone_errors) == 12 and len(hour_errors) == 24
selected_test = test_scores[test_scores["candidate"] == selected_candidate].iloc[0]
assert round(selected_test["MAE"], 6) == round(predictions["absolute_error"].mean(), 6)
for filename in [
    "04_test_predictions.parquet", "04_metrics.csv", "04_zone_error_summary.csv",
    "04_hour_error_summary.csv", "04_actual_vs_predicted.png", "04_mae_by_hour.png",
]:
    assert (output_dir / filename).stat().st_size > 0

print(f"Final checks passed: {selected_candidate} test MAE={selected_test['MAE']:.3f}, "
      f"RMSE={selected_test['RMSE']:.3f}; six evidence files saved.")
```

**Expect:** `Final checks passed: ridge_pipeline test MAE=25.588, RMSE=37.801; six evidence files saved.` The zone summary can feed the optional map.


## 6. What can dispatch conclude?

Write a report that can travel with its figures. Give the answer first, then show the data, training patterns, forecast design, results, and limitations.

```python
from IPython.display import Markdown, display

june_mae = test_scores.set_index("candidate")["MAE"]
model_names = {BASELINE: "Weekly rule", CANDIDATE: "Ridge"}
recommended = model_names[selected_candidate]
evening_mae = hour_errors.set_index("hour_of_day").loc[18, "MAE"]

metrics_rows = ["| Evaluation set | Model | MAE | RMSE | Zone-hours |",
                "| --- | --- | --- | --- | --- |"]
for result in metrics_table.itertuples(index=False):
    metrics_rows.append(
        f"| {result.split.title()} | {model_names[result.candidate]} | "
        f"{result.MAE:.1f} | {result.RMSE:.1f} | {result.n:,} |"
    )
metrics_markdown = "\n".join(metrics_rows)

brief = f"""# June dispatch forecast

## Executive Summary

May's validation selected {recommended}. In June, Ridge missed by {june_mae[CANDIDATE]:.1f}
pickups per zone-hour on average, versus {june_mae[BASELINE]:.1f} for the weekly rule.

## Data and Cleaning

The course release aggregates NYC Yellow Taxi trip records from six TLC files into elapsed hours.
It excludes unusable local timestamps and keeps the 12 zones ranked busiest in the January file.
An empty zone-hour counts as zero reported pickups.

## Patterns

Training counts averaged about 293 pickups per zone-hour at 18:00 and 10 at 04:00. Weekend counts
were higher than weekday counts after midnight. The count from 168 hours earlier preserves that
weekly schedule except across a clock change. Shuffling the week-old count raised May MAE by about
52 pickups per zone-hour, the largest increase of any input.

## Forecast Design

Each forecast uses counts from completed hours and the target hour's calendar. January through April
train the pipeline. May MAE selects the recommendation. The final Ridge fit uses January through May.
Both forecasts use the same June rows.

## Model Results

MAE and RMSE are measured in pickups per zone-hour.

{metrics_markdown}

At JFK, Ridge missed by {zone_comparison.loc[132, CANDIDATE]:.1f} pickups per zone-hour on average,
versus {zone_comparison.loc[132, BASELINE]:.1f} for the weekly rule. The recommended forecast
missed by {evening_mae:.1f} on average at 18:00. Dispatch can start its review with the airports
and the evening forecasts.

![Recorded counts and both forecasts at JFK, June 1 to 7](04_actual_vs_predicted.png)

![Average error size and direction by local hour](04_mae_by_hour.png)

## Limitations

June 2023 supplies one test month for the 12 selected zones. The exercise assumes completed counts
arrive in time for each forecast. Trip records omit unmet ride requests and may miss pickups
during feed outages."""
report_path = output_dir / "04_dispatch_brief.md"
report_path.write_text(brief + "\n")
display(Markdown(brief.replace("](04_", "](output/04_")))
```

Open `output/04_dispatch_brief.md` beside its two figures. The recommendation applies to the places, times and pickup records named in the report.
