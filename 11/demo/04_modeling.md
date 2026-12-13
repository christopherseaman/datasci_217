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

The dispatch planning team asks whether a model should replace its weekly rule, the same hour last week. May chooses one of three options: keep the weekly rule, switch to the model, or switch only where the gain is clear. June measures that choice once and shows where neither forecast is close enough to plan from.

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
from sklearn.ensemble import RandomForestRegressor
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
zone_names = pd.read_csv(find("taxi_zone_lookup.csv")).set_index("LocationID")["Zone"]
print(f"train {X_train.shape}, validation {X_validation.shape}")
```

**Expect:** `train (32532, 11), validation (8928, 11)`. Each X file holds three identifiers and nine features, with `pickup_zone_id` counted in both.

## 2. Does any candidate improve on the weekly rule in May?

Demo 1 fixed the rule: May **mean absolute error (MAE)** decides, in pickups per zone-hour. Its two thresholds apply before any validation score is read.

- **Tie:** A gap under 1 pickup per zone-hour keeps the weekly rule, because dispatch sends whole taxis.
- **Reliance:** An average miss above 25 percent of the mean count is too large to plan from.

Compare five candidates on the same May rows, as Lecture 10's model selection steps do.

- **Weekly rule:** The count from 168 elapsed hours earlier.
- **Ridge:** A linear model at `alpha` 0.1, 10 and 1000. A larger `alpha` shrinks the coefficients more, which helps when lags and rolling means carry related information.
- **Random forest:** 100 trees with at least 3 rows per leaf. Trees can learn a different weekend shift for each zone.

One pipeline prepares the inputs for every candidate.

- **Zone:** One-hot encode each zone ID as its own 0/1 column.
- **Calendar and counts:** Past counts carry daily and weekly patterns. The hour's sine and cosine place 23:00 next to midnight. Scale the numeric inputs so Ridge's penalty applies on a common scale.
- **Missing values:** Fit the imputers inside the pipeline, along with the encoder and scaler.
- **Predictions:** Clip negative forecasts to zero because pickup counts cannot be negative. A forecast of degrees Celsius gets no floor.

```python
CATEGORICAL = ["pickup_zone_id"]
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]
BASELINE = "weekly_baseline"
CANDIDATE = "selected_model"
TIE = 1.0        # pickups per zone-hour
RELY_SHARE = 25  # percent of the mean count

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

candidates = {
    "ridge_alpha_0.1": Ridge(alpha=0.1),
    "ridge_alpha_10": Ridge(alpha=10.0),
    "ridge_alpha_1000": Ridge(alpha=1000.0),
    "random_forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=217),
}
for name, X in [("train", X_train), ("validation", X_validation)]:
    print(f"Values the imputers fill in {name}: {X[FEATURES].isna().sum().sum()}")

fitted = {}
may_forecasts = {BASELINE: X_validation["lag_168"]}
may_mae = {BASELINE: mean_absolute_error(y_validation, X_validation["lag_168"])}
clipped = {BASELINE: 0}
for name, model in candidates.items():
    fitted[name] = build_pipeline(model).fit(X_train[FEATURES], y_train)
    raw = fitted[name].predict(X_validation[FEATURES])
    clipped[name] = (raw < 0).sum()
    may_forecasts[name] = np.maximum(raw, 0)
    may_mae[name] = mean_absolute_error(y_validation, may_forecasts[name])
comparison = pd.DataFrame({"may_mae": pd.Series(may_mae), "clipped_to_zero": pd.Series(clipped)})
display(comparison.round(3))
```

**Expect:** `Values the imputers fill in train: 0` and the same for validation. The final's imputer fills real gaps in its weather readings. Then five rows after the forest fits, which takes several seconds.

- `weekly_baseline` 29.437
- `ridge_alpha_0.1` 24.035, with 231 forecasts clipped to zero
- `ridge_alpha_10` 24.036, with 226 clipped
- `ridge_alpha_1000` 24.282, with 58 clipped
- `random_forest` 21.911, with 0 clipped

Freeze the candidate with the lowest May MAE when it leads the weekly rule by at least the tie gap.

```python
best = comparison.drop(index=BASELINE)["may_mae"].idxmin()
gap = may_mae[BASELINE] - may_mae[best]
selected = best if gap >= TIE else BASELINE

fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(comparison.index, comparison["may_mae"],
        color=["#287271" if name == selected else "0.6" for name in comparison.index])
ax.set_title(f"May: {selected} misses by {gap:.1f} fewer pickups than the weekly rule")
ax.set_xlabel("May MAE (pickups per zone-hour)")
plt.tight_layout()
plt.show()
print(f"Frozen model: {selected}, {gap:.1f} pickups under the weekly rule (tie gap {TIE})")
```

**Expect:** five bars with `random_forest` shortest, then `Frozen model: random_forest, 7.5 pickups under the weekly rule (tie gap 1.0)`. The three Ridge bars differ by 0.25 pickups, so `alpha` matters little here. The forest leads the best Ridge by 2.1.

## 3. How close is each May forecast? MAE, RMSE and R2

Save the weekly rule's forecast and the frozen model's forecast beside the recorded count for every May row. Score both with `mean_absolute_error`, the square root of `mean_squared_error`, and `r2_score`. **Root mean squared error (RMSE)** gives large misses more weight.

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
validation_predictions["baseline_prediction"] = may_forecasts[BASELINE]
validation_predictions["model_prediction"] = may_forecasts[selected]
validation_metrics = metrics_for(validation_predictions)

validation_predictions[PREDICTION_COLUMNS].to_parquet(output_dir / "04_validation_predictions.parquet", index=False)
validation_metrics.to_csv(output_dir / "04_validation_metrics.csv", index=False)
display(validation_metrics.round(3))
```

**Expect:** two rows over 8,928 May zone-hours. The weekly rule scores MAE 29.437, RMSE 46.378 and R2 0.876. The forest, saved as `selected_model`, scores 21.911, 33.280 and 0.936.

### Where is the May gain clear?

Apply the tie gap within each zone and each New York hour. A **gain** is the weekly rule's MAE minus the model's MAE on the same rows. `slice_table` also reports the model's MAE as a share of the mean count.

```python
def add_errors(predictions):
    rows = predictions.copy()
    rows["local_time"] = rows["target_hour_utc"].dt.tz_convert("America/New_York")
    rows["local_hour"] = rows["local_time"].dt.hour
    rows["baseline_absolute_error"] = (rows["baseline_prediction"] - rows["actual"]).abs()
    rows["model_absolute_error"] = (rows["model_prediction"] - rows["actual"]).abs()
    return rows

def slice_table(groups):
    table = groups.agg(
        n=("actual", "count"),
        mean_count=("actual", "mean"),
        weekly_rule_mae=("baseline_absolute_error", "mean"),
        model_mae=("model_absolute_error", "mean"),
    )
    table["model_share_pct"] = 100 * table["model_mae"] / table["mean_count"]
    table["gain"] = table["weekly_rule_mae"] - table["model_mae"]
    return table

may_rows = add_errors(validation_predictions)
may_zones = slice_table(may_rows.groupby("pickup_zone_id"))
may_hours = slice_table(may_rows.groupby("local_hour"))
tied_zones = may_zones.index[may_zones["gain"] < TIE].tolist()
tied_hours = may_hours.index[may_hours["gain"] < TIE].tolist()

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.bar(may_hours.index, may_hours["gain"], color="#287271")
ax.axhline(TIE, linestyle="--", color="black", label="tie gap, 1 pickup")
ax.set_title("May: the gain clears the tie gap at 22 of 24 hours")
ax.set_xlabel("Target hour (New York)")
ax.set_ylabel("Weekly rule MAE minus model MAE")
ax.set_xticks(range(0, 24, 3))
ax.legend()
plt.tight_layout()
plt.show()

display(may_zones.sort_values("gain").head(3).round(1))
display(may_hours.sort_values("gain").head(3).round(1))
if selected == BASELINE:
    option = "Keep the weekly rule"
elif tied_zones or tied_hours:
    option = "Switch only where the gain is clear"
else:
    option = "Switch to the model"
print(f"Tied zones: {tied_zones}. Tied hours: {tied_hours}.")
print("Frozen recommendation:", option)
```

**Expect:** the bars stand above the dashed tie line at every hour except 03:00 and 07:00. Then two three-row tables and two printed lines.

- **Zones:** The smallest gains are 4.8 pickups in zone 230, 5.1 in zone 142 and 5.2 in zone 170. All 12 zones clear the tie gap.
- **Hours:** The gain is 0.6 at 03:00 and 0.9 at 07:00, over 372 zone-hours each. Both are ties. 04:00 clears the gap at 1.1.
- **Printed:** `Tied zones: []. Tied hours: [3, 7].` and `Frozen recommendation: Switch only where the gain is clear`.

The rule keeps the weekly rule at 03:00 and 07:00 and switches everywhere else. June cannot change this choice.

## 4. What is frozen, and which inputs did the forest rely on in May?

Record the model's module, class, settings and features in one row before opening June. `json.dumps` stores `get_params(deep=False)` in one CSV cell.

```python
assert selected == "random_forest", "Another candidate won: record its module and class below."
model = candidates[selected]
spec = pd.DataFrame([{
    "estimator_module": "sklearn.ensemble",
    "estimator_class": "RandomForestRegressor",
    "parameters_json": json.dumps(model.get_params(deep=False)),
    "feature_columns": "|".join(FEATURES),
    "random_state": 217,
}])
spec.to_csv(output_dir / "04_model_spec.csv", index=False)
print(spec.loc[0, "parameters_json"])
```

**Expect:** one JSON string that includes `"min_samples_leaf": 3`, `"n_estimators": 100` and `"random_state": 217`.

Dispatch asks which inputs drove the May result. Shuffle one validation feature at a time and score the pipeline fitted on January through April. A larger increase in MAE means the forecast relied more on that input.

```python
result = permutation_importance(fitted[selected], X_validation[FEATURES], y_validation,
                                scoring="neg_mean_absolute_error", n_repeats=10, random_state=217)
importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_mae_increase": result.importances_mean,
    "std_mae_increase": result.importances_std,
})
importance.to_csv(output_dir / "04_permutation_importance.csv", index=False)
display(importance.sort_values("mean_mae_increase", ascending=False).round(2))
ranked = importance.sort_values("mean_mae_increase")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(ranked["feature"], ranked["mean_mae_increase"], color="#287271")
ax.set_title("The forest relies most on last week's count and the last hour's count")
ax.set_xlabel("Increase in May MAE when the input is shuffled")
plt.tight_layout()
plt.show()
```

**Expect:** nine rows and nine bars. Shuffling `lag_168` increases May MAE by 49.51 pickups per zone-hour (standard deviation 0.49). `lag_1` follows at 38.53. `target_hour_cos` and `lag_24` add 6.12 and 6.06, and each remaining input adds under 1.2.

Related measurements can substitute for one another, so this ranking describes how the fitted pipeline uses the available inputs. Use the diagnostic to explain the May comparison. Keep the features and model settings frozen for June.

## 5. How well does the frozen forecast work in June? Refit once

Rebuild the forest from the saved row and refit the same pipeline on January through May. The last May target ends at the first June cutoff. This historical exercise allows zero delay for reporting and refitting at that boundary. Dispatch would need an earlier fitting cutoff to allow processing time.

Open the June files and score both forecasts once on the same rows. With each successive forecast, completed June hours can supply past counts. The pipeline settings and recommendation use only January through May targets.

```python
saved_spec = pd.read_csv(output_dir / "04_model_spec.csv").iloc[0]
assert saved_spec["feature_columns"].split("|") == FEATURES
params = json.loads(saved_spec["parameters_json"])
final_model = RandomForestRegressor(n_estimators=params["n_estimators"],
                                    min_samples_leaf=params["min_samples_leaf"],
                                    random_state=params["random_state"])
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
print(f"Values the imputers fill in test: {X_test[FEATURES].isna().sum().sum()}")
print(f"Mean June model_error: {test_predictions['model_error'].mean():.2f}")
display(test_metrics.round(3))
```

**Expect:** `Values the imputers fill in test: 0` and `Mean June model_error: 0.06`. Across 8,640 June zone-hours, the forest scores MAE 22.216, RMSE 33.808 and R2 0.927. The weekly rule scores 32.285, 50.224 and 0.839. June repeats May's order, with a gap of 10.1 pickups.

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

june_rows = add_errors(test_predictions)
june_zones = slice_table(june_rows.groupby("pickup_zone_id"))
june_zones["zone"] = zone_names
june_zones = june_zones.set_index("zone")
display(june_zones.sort_values("model_mae", ascending=False).round(1))

bars = june_zones.sort_values("model_mae")[["weekly_rule_mae", "model_mae"]]
ax = bars.plot.barh(color=["0.6", "#287271"], figsize=(8, 5))
ax.set_title("June: the forest has the lower MAE in all 12 zones, and airports miss most")
ax.set_xlabel("June MAE (pickups per zone-hour)")
ax.set_ylabel("")
plt.tight_layout()
plt.show()
```

**Expect:** 12 rows of 720 zone-hours and 12 pairs of bars, with the forest's bar shorter in every pair.

- **Largest misses:** JFK Airport at 34.2 pickups and LaGuardia Airport at 32.1. The weekly rule misses by 43.1 and 40.3 there.
- **Share of the mean count:** LaGuardia is highest at 19.3 percent, and Murray Hill lowest at 10.9. No zone passes the 25 percent limit.
- **Gain:** From 7.3 pickups at Murray Hill and Upper West Side South to 15.7 at Upper East Side South.

### Find the local hours where June misses are large

Dispatch asks at which New York hours it can plan from the forecast. Compare the miss in pickups with the miss as a share of the mean count.

```python
june_hours = slice_table(june_rows.groupby("local_hour"))
low_trust = june_hours.index[june_hours["model_share_pct"] > RELY_SHARE].tolist()
display(june_hours.round(1))

fig, axes = plt.subplots(2, 1, figsize=(9, 6))
axes[0].plot(june_hours.index, june_hours["weekly_rule_mae"], "--", color="0.4", marker="o", label="Weekly rule")
axes[0].plot(june_hours.index, june_hours["model_mae"], color="#287271", marker="o", label="Random forest")
axes[0].set_title("June: both forecasts miss by the fewest pickups overnight")
axes[0].set_ylabel("June MAE (pickups)")
axes[0].legend()
axes[1].plot(june_hours.index, june_hours["model_share_pct"], color="#287271", marker="o")
axes[1].axhline(RELY_SHARE, linestyle="--", color="black", label="reliance limit, 25 percent")
axes[1].set_title("Overnight, that small miss is a quarter to a third of the mean count")
axes[1].set_ylabel("Forest MAE, percent of mean count")
axes[1].set_xlabel("Target hour (New York)")
axes[1].legend()
for ax in axes:
    ax.set_xticks(range(0, 24, 3))
plt.tight_layout()
plt.savefig(output_dir / "04_hourly_error.png", dpi=150)
plt.show()
print("Hours above the reliance limit:", low_trust)
```

**Expect:** 24 rows of 360 zone-hours each, two panels, then `Hours above the reliance limit: [0, 1, 2, 3, 4, 5]`.

- **Pickups:** The forest's MAE is lowest at 04:00, 3.9 pickups, and highest at 22:00, 38.6. Its line sits below the weekly rule's at all 24 hours.
- **Share:** At 04:00 the mean count is 12.4, so 3.9 pickups is 31.2 percent. The share peaks at 37.3 percent at 03:00 and stays at 18.0 percent or less from 06:00 on.
- **Gain:** The largest gain is 23.0 pickups at 18:00. From 02:00 to 06:00 the gain is 2.0 pickups or less.

A miss of 4 pickups sounds small until the zone expects 12. Dispatch should plan from neither forecast between 00:00 and 05:59.

### Does the result hold in each June week?

One test month is one draw, so score each New York week as its own test period without refitting. Then score each day to see which dates move the weekly numbers.

```python
june_weeks = slice_table(june_rows.set_index("local_time").resample("W"))
june_days = slice_table(june_rows.set_index("local_time").resample("D"))
display(june_weeks.round(1))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(june_days.index.day, june_days["weekly_rule_mae"], "--", color="0.4", marker="o", label="Weekly rule")
ax.plot(june_days.index.day, june_days["model_mae"], color="#287271", marker="o", label="Random forest")
ax.annotate("June 5: the weekly rule reads\nMemorial Day, May 29", xy=(5, june_days["weekly_rule_mae"].iloc[4]),
            xytext=(7, 70), arrowprops=dict(arrowstyle="->"))
ax.annotate("June 19: Juneteenth", xy=(19, june_days["weekly_rule_mae"].iloc[18]),
            xytext=(20.5, 62), arrowprops=dict(arrowstyle="->"))
ax.set_title("The weekly rule misses most on a holiday and one week after a holiday")
ax.set_xlabel("Day of June 2023 (New York)")
ax.set_ylabel("MAE (pickups per zone-hour)")
ax.legend()
plt.tight_layout()
plt.show()
print("Weeks where the forest has the lower MAE:", (june_weeks["gain"] > 0).sum(), "of", len(june_weeks))
print("Days where the forest has the lower MAE:", (june_days["gain"] > 0).sum(), "of", len(june_days))
```

**Expect:** five rows for the weeks ending June 4, 11, 18 and 25 and July 2. The first holds 1,152 zone-hours (4 days) and the last 1,440 (5 days). Then one line per forecast and two printed counts.

- **Weeks:** The forest's MAE ranges from 20.1 to 24.3 and the weekly rule's from 26.6 to 36.1. `Weeks where the forest has the lower MAE: 5 of 5`.
- **Days:** The weekly rule peaks at 76.4 on June 5, when its 168-hour lag reads Memorial Day. The forest misses by 36.4 that day, its largest daily MAE. On Juneteenth the weekly rule misses by 52.9 and the forest by 21.8. `Days where the forest has the lower MAE: 30 of 30`.
- **One week later:** On June 26 the weekly rule reads Juneteenth and misses by 42.6.

Every June week except the one ending June 18 holds a day whose lag reads Memorial Day weekend or Juneteenth, or the holiday itself. That week has the smallest gain, 5.4 pickups.

## 7. What should the report show? One week at JFK

Show both forecasts against the recorded count for one zone and one week. JFK has the largest June MAE, and June 1 to 7 includes the day that reads Memorial Day.

```python
jfk_week = june_rows[june_rows["pickup_zone_id"] == 132].iloc[:168]

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(jfk_week["local_time"], jfk_week["actual"], color="black", label="Recorded")
ax.plot(jfk_week["local_time"], jfk_week["baseline_prediction"], "--", color="0.5", label="Weekly rule")
ax.plot(jfk_week["local_time"], jfk_week["model_prediction"], color="#287271", label="Random forest")
ax.set_title("JFK, June 1 to 7: on June 5 the weekly rule repeats Memorial Day's evening peak")
ax.set_xlabel("Target hour (New York)")
ax.set_ylabel("Pickups")
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / "04_final_results.png", dpi=150)
plt.show()
print(jfk_week[["baseline_absolute_error", "model_absolute_error"]].mean().round(1))
```

**Expect:** three lines over seven days. Both forecasts follow JFK's overnight lows and both miss the June 4 evening peak of nearly 700 pickups. At 22:00 on June 5 the weekly rule forecasts 655 pickups and 493 are recorded. Over the week the weekly rule misses by 47.7 pickups per hour and the forest by 38.6. The final combines its three views in one multi-panel figure.

### How are June errors spread?

Compare the two forecasts' errors, forecast minus recorded count, in the same bins.

```python
baseline_error = june_rows["baseline_prediction"] - june_rows["actual"]
bins = np.arange(-300, 301, 10)

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(baseline_error, bins=bins, color="0.6", label="Weekly rule")
ax.hist(june_rows["model_error"], bins=bins, color="#287271", alpha=0.6, label="Random forest")
ax.set_title("June: more forest forecasts land near the recorded count")
ax.set_xlabel("Forecast minus recorded pickups")
ax.set_ylabel("June zone-hours")
ax.legend()
plt.tight_layout()
plt.show()
print(f"Within 25 pickups: weekly rule {(baseline_error.abs() <= 25).mean():.0%}, "
      f"forest {(june_rows['model_absolute_error'] <= 25).mean():.0%}")
print(f"Forest errors run from {june_rows['model_error'].min():.0f} to {june_rows['model_error'].max():.0f}")
```

**Expect:** two overlaid histograms centered on zero, the forest's taller in the middle and thinner in the tails. Then `Within 25 pickups: weekly rule 59%, forest 69%` and `Forest errors run from -269 to 207`.

### Check that each reported error has supporting rows

Assert that the saved predictions, metrics and files agree before writing the report.

```python
assert test_predictions["row_id"].is_unique and len(test_predictions) == len(X_test)
assert test_predictions.isna().sum().sum() == 0
assert validation_metrics["n"].nunique() == 1 and test_metrics["n"].nunique() == 1
assert len(zone_metrics) == 24 and (zone_metrics.groupby("model")["n"].sum() == len(X_test)).all()
model_test = test_metrics.set_index("model").loc[CANDIDATE]
assert round(model_test["mae"], 6) == round(test_predictions["model_absolute_error"].mean(), 6)
saved_files = [
    "04_validation_predictions.parquet", "04_validation_metrics.csv", "04_model_spec.csv",
    "04_permutation_importance.csv", "04_test_predictions.parquet", "04_test_metrics.csv",
    "04_zone_metrics.csv", "04_hourly_error.png", "04_final_results.png",
]
for filename in saved_files:
    assert (output_dir / filename).stat().st_size > 0

print(f"Final checks passed: {selected} test MAE={model_test['mae']:.3f}, "
      f"RMSE={model_test['rmse']:.3f}; {len(saved_files)} evidence files saved.")
```

**Expect:** `Final checks passed: random_forest test MAE=22.216, RMSE=33.808; 9 evidence files saved.` The zone metrics can feed the optional map.

Before reporting, restart the runtime and run all four notebooks in order from an empty `output/` folder. The same line should print.

## 8. What can dispatch conclude?

Write the summary sentence the evidence supports.

- **Unsupported:** "The model predicts taxi demand accurately, so dispatch should use it across New York." It gives no error, month or zone. The records count pickups, which leave out unmet requests.
- **Supported:** "Switch only where the gain is clear. In June 2023 the forest missed by 22.2 recorded pickups per zone-hour across 12 zones, and the weekly rule by 32.3."

Pair each limitation with the step that produced it.

- **12 zones, the busiest in the January file:** Demo 1, step 3.
- **Recorded pickups only:** Demo 1, step 8.
- **Absent hours counted as 0:** Demo 2, steps 2 and 3.
- **Ties at 03:00 and 07:00 rest on 372 May rows each:** Step 3. June's gains there were 1.3 and 5.4 pickups.
- **Importance shows what the forest read, not what causes pickups:** Step 4.
- **Zero delay between a completed hour and the next forecast:** Step 5.
- **Overnight misses above 25 percent of the mean count:** Step 6.
- **One test month, with a holiday effect in four of five weeks:** Step 6.

Write a report that can travel with its figures. Give the recommendation first, then show the data, training patterns, forecast design, results, and limitations.

```python
from IPython.display import Markdown, display

for filename in ("01_release_exploration.png", "03_patterns.png"):
    if not (output_dir / filename).exists():
        urlretrieve(f"{base_url}/{filename}", output_dir / filename)

model_names = {BASELINE: "Weekly rule", CANDIDATE: "Random forest"}
june_mae = test_metrics.set_index("model")["mae"]
top_input = importance.sort_values("mean_mae_increase", ascending=False).iloc[0]
worst_zone = june_zones["model_mae"].idxmax()
kept = " and ".join([zone_names[zone] for zone in tied_zones] + [f"{hour:02d}:00" for hour in tied_hours])
assert low_trust == list(range(low_trust[0], low_trust[-1] + 1)), "List the hours above the limit one by one."
low_trust_share = june_hours.loc[low_trust, "model_share_pct"]
panel_rows = pd.read_parquet(find("02_model_table.parquet"), columns=["pickup_zone_id", "source_observed"])
laguardia_pct = 100 * panel_rows.loc[panel_rows["pickup_zone_id"] == 138, "source_observed"].mean()

metrics_rows = []
for label, metrics in [("Validation", validation_metrics), ("Test", test_metrics)]:
    for i in range(len(metrics)):
        row = metrics.iloc[i]
        metrics_rows.append(f"| {label} | {model_names[row['model']]} | {row['mae']:.3f} | "
                            f"{row['rmse']:.3f} | {row['r2']:.3f} | {row['n']} |")
metrics_markdown = "\n".join(metrics_rows)

brief = f"""# June dispatch forecast

## Executive Summary

{option}. May's rule picks the random forest in {len(may_zones) - len(tied_zones)} of 12 zones
and {len(may_hours) - len(tied_hours)} of 24 local hours. The weekly rule stays at {kept}, where May's
gain was under 1 pickup per zone-hour. In June the forest missed by {june_mae[CANDIDATE]:.1f} pickups
per zone-hour and the weekly rule by {june_mae[BASELINE]:.1f}. Plan from neither forecast from
{low_trust[0]:02d}:00 to {low_trust[-1]:02d}:59, when the forest's miss is {low_trust_share.min():.0f}
to {low_trust_share.max():.0f} percent of the mean count.

## Data and Cleaning

The course release aggregates NYC Yellow Taxi trip records from six TLC files into elapsed hours.
All 9 release checks passed. The release excludes unusable local timestamps and keeps the 12 zones
ranked busiest in the January file. In the 30,000-row cleaning sample, the zone rule rejected
16,658 rows and the passenger rule set 246 counts to missing. LaGuardia has a source row for
{laguardia_pct:.1f} percent of its hours, the lowest coverage of the 12 zones. The
{(~panel_rows["source_observed"]).sum():,} zone-hours without a source row count as 0 reported pickups.

![Release exploration](01_release_exploration.png)

## Patterns

Training counts were highest on Thursday at 18:00, at 344.1 mean pickups per zone-hour. Weekend
counts were higher than weekday counts after midnight. The count from 168 hours earlier preserves
that weekly schedule except on holidays and in the week after them (Memorial Day, May 29;
Juneteenth, June 19).

![Training patterns](03_patterns.png)

## Forecast Design

Each forecast uses counts from completed hours and the target hour's calendar. January through April
train five candidates. May MAE selects the recommendation, and a gap under 1 pickup is a tie. The
final forest fit uses January through May. Both forecasts use the same June rows.

## Model Results

MAE and RMSE are measured in pickups per zone-hour.

| Evaluation set | Model | MAE | RMSE | R2 | n |
| --- | --- | --- | --- | --- | --- |
{metrics_markdown}

The forest had the lower June MAE in {(june_zones["gain"] > 0).sum()} of 12 zones and
{(june_hours["gain"] > 0).sum()} of 24 hours. Its largest zone miss was {june_zones["model_mae"].max():.1f}
pickups at {worst_zone}, {june_zones.loc[worst_zone, "model_share_pct"]:.0f} percent of that zone's
mean count. Shuffling `{top_input['feature']}` raised May MAE by {top_input['mean_mae_increase']:.1f}
pickups per zone-hour, the largest increase of any input.

![June error by local hour](04_hourly_error.png)

![Final model results](04_final_results.png)

## Limitations

June 2023 supplies one test month for the 12 selected zones. The forest had the lower MAE in
{(june_weeks["gain"] > 0).sum()} of its {len(june_weeks)} weeks and {(june_days["gain"] > 0).sum()} of its
{len(june_days)} days. The weekly rule's largest daily misses fell on June 5, which reads Memorial Day,
and June 19, Juneteenth. One month cannot show other seasons or other holidays. The exercise assumes
completed counts arrive in time for each forecast. Trip records omit unmet ride requests and may
miss pickups during feed outages."""
report_path = output_dir / "04_dispatch_brief.md"
report_path.write_text(brief + "\n")
display(Markdown(brief.replace("](0", "](output/0")))
```

Open `output/04_dispatch_brief.md` beside its four figures. The recommendation applies to the places, times and pickup records named in the report.
