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

# Demo 4: Which forecast is more accurate, by how much, and where?

Dispatch wants the size of the difference between the weekly rule and the selected model. May chooses the model. June tests both forecasts on the same hours.

In class, run every cell from top to bottom.

## 1. Open the training and validation files

The supplied loader checks that the row IDs in X and y match, then returns only the target column from y. It uses Demo 3’s files when available and downloads the course copies otherwise. Keep the June test files closed until step 4.

```python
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

lecture_url = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11"
for source in ["demo/demo_utils.py", "assignment/project_utils.py"]:
    filename = Path(source).name
    if not Path(filename).exists():
        urlretrieve(f"{lecture_url}/{source}", filename)

import project_utils as utils
from demo_utils import checkpoint, data_file, plot_hourly_errors, plot_daily_errors, check_evidence, prepare_brief

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
TARGET = "pickup_count"
manifest = pd.read_csv(checkpoint("02_feature_manifest.csv"))
FEATURES = manifest["feature_name"].tolist()
ID_COLUMNS = ["row_id", "pickup_zone_id", "target_hour_utc"]

def load_split(name):
    X = pd.read_parquet(checkpoint(f"03_X_{name}.parquet"))
    y = pd.read_parquet(checkpoint(f"03_y_{name}.parquet"))
    assert X["row_id"].tolist() == y["row_id"].tolist(), "Rerun Demo 3 to save matching X and y files."
    assert X["target_hour_utc"].dt.tz is not None
    return X, y[TARGET]

X_train, y_train = load_split("train")
X_validation, y_validation = load_split("validation")
zone_names = pd.read_csv(data_file("taxi_zone_lookup.csv")).set_index("LocationID")["Zone"]
print(f"train {X_train.shape}, validation {X_validation.shape}")
```

**Expect:** `train (32532, 11), validation (8928, 11)`. Each X file holds three identifiers and nine features, with `pickup_zone_id` counted in both.

## 2. Which candidate should advance from May?

Choose the fitted candidate with the lowest May **mean absolute error (MAE)**. Compare it with the weekly rule even if the rule wins.

- **Baseline:** Repeat the count from 168 elapsed hours earlier.
- **Ridge:** Compare `alpha` values of 0.1 and 1000. The larger penalty shrinks coefficients more.
- **Random forest:** Weekend patterns differed by zone. Trees can learn different weekend adjustments by zone and hour.

Fit each pipeline on training rows only. Encode the zone, fill missing values and scale numeric inputs so Ridge applies its penalty on a common scale. Clip negative pickup forecasts to zero. Temperatures in Celsius can fall below zero.

```python
CATEGORICAL = manifest.loc[manifest["role"] == "categorical", "feature_name"].tolist()
NUMERIC = [name for name in FEATURES if name not in CATEGORICAL]
BASELINE = "weekly_baseline"
CANDIDATE = "selected_model"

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
    "ridge_alpha_0.1": Ridge(alpha=0.1, random_state=217),
    "ridge_alpha_1000": Ridge(alpha=1000.0, random_state=217),
    "random_forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=217, n_jobs=1),
}
for name, X in [("train", X_train), ("validation", X_validation)]:
    print(f"Values the imputers fill in {name}: {X[FEATURES].isna().sum().sum()}")

fitted = {}
may_forecasts = {BASELINE: X_validation["lag_168"]}
clipped = {BASELINE: 0}
for name, model in candidates.items():
    fitted[name] = build_pipeline(model).fit(X_train[FEATURES], y_train)
    raw = fitted[name].predict(X_validation[FEATURES])
    clipped[name] = (raw < 0).sum()
    may_forecasts[name] = np.maximum(raw, 0)
```

**Expect:** no training or validation inputs need imputation. The Chicago weather data have gaps even on eligible rows.

Score all forecasts once on the same May hours. **Root mean squared error (RMSE)** gives large misses more weight. MAE determines the choice.

```python
def metrics_for(actual, forecasts):
    rows = []
    for name, predicted in forecasts.items():
        rows.append({
            "model": name,
            "mae": mean_absolute_error(actual, predicted),
            "rmse": np.sqrt(mean_squared_error(actual, predicted)),
            "r2": r2_score(actual, predicted),
            "n": len(actual),
        })
    return pd.DataFrame(rows).set_index("model")

comparison = metrics_for(y_validation, may_forecasts)
display(comparison.assign(clipped_to_zero=pd.Series(clipped)).round(3))
selected = comparison.drop(index=BASELINE)["mae"].idxmin()
gap = comparison.loc[BASELINE, "mae"] - comparison.loc[selected, "mae"]

fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(["Weekly rule", "Ridge 0.1", "Ridge 1000", "Random forest"], comparison["mae"],
        color=["#287271" if name == selected else "0.6" for name in comparison.index])
ax.set_title(f"May MAE falls by {gap:.1f} pickups compared with the weekly rule")
ax.set_xlabel("May MAE (pickups per zone-hour)")
plt.tight_layout()
plt.show()
```

**Expect:** four rows with 8,928 forecasts each. The two Ridge settings score 24.035 and 24.282 MAE. The forest scores 21.911 against the weekly rule’s 29.437. Changing model families helped more than changing the Ridge penalty.

Keep the comparison in the notebook. Save the baseline and winner with the predictions behind their scores. The name `selected_model` identifies the winner in both periods.

```python
validation_predictions = X_validation[ID_COLUMNS].copy()
validation_predictions["actual"] = y_validation
validation_predictions["baseline_prediction"] = may_forecasts[BASELINE]
validation_predictions["model_prediction"] = may_forecasts[selected]
validation_metrics = comparison.loc[[BASELINE, selected]].rename(index={selected: CANDIDATE})

validation_predictions.to_parquet(output_dir / "04_validation_predictions.parquet", index=False)
validation_metrics.reset_index().to_csv(output_dir / "04_validation_metrics.csv", index=False)
print("Saved validation rows:", len(validation_predictions), "| metrics:", len(validation_metrics))
```

**Expect:** 8,928 prediction rows and two rows of metrics.

## 3. What stays fixed, and which inputs mattered?

Save the winner’s settings and predictor order before opening June. `save_model_spec` takes the fitted pipeline and records its final regressor. The CSV excludes the fitted trees and preprocessing.

```python
assert selected == "random_forest", "Check the May rows and settings before using the worked report."
spec_path = output_dir / "04_model_spec.csv"
utils.save_model_spec(spec_path, fitted[selected], FEATURES)
display(pd.read_csv(spec_path).T.rename(columns={0: "Saved value"}))
```

**Expect:** the five fields in `output/04_model_spec.csv` identify `RandomForestRegressor`, its settings, predictor order and project seed 217.

Shuffle each input on the May rows using the fitted pipeline. A larger increase in MAE indicates greater reliance on that input.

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

**Expect:** shuffling `lag_168` increases MAE by 49.51 pickups and `lag_1` by 38.53. Related inputs can substitute for each other. Use the ranking to explain the choice while keeping it fixed for June.

## 4. How well does the frozen forecast work in June?

`load_model_spec` returns a fresh regressor and the ordered predictors. Rebuild the same preprocessing and refit once on January through May.

The last May hour ends at the first June cutoff. Using all of May assumes immediate reporting, selection and fitting. A live service needs an earlier fitting deadline. Completed June hours can supply later forecasts without refitting.

```python
final_model, saved_features = utils.load_model_spec(spec_path)
assert saved_features == FEATURES
print(final_model)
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

def score_both(rows):
    return metrics_for(rows["actual"], {
        BASELINE: rows["baseline_prediction"],
        CANDIDATE: rows["model_prediction"],
    }).reset_index()

test_metrics = score_both(test_predictions)

test_predictions.to_parquet(output_dir / "04_test_predictions.parquet", index=False)
test_metrics.to_csv(output_dir / "04_test_metrics.csv", index=False)
print(f"Values the imputers fill in test: {X_test[FEATURES].isna().sum().sum()}")
print(f"Mean June model_error: {test_predictions['model_error'].mean():.2f}")
display(test_metrics.round(3))
```

**Expect:** `Values the imputers fill in test: 0` and `Mean June model_error: 0.06`. Across 8,640 June zone-hours, the forest scores MAE 22.216, RMSE 33.808 and R2 0.927. The weekly rule scores 32.285, 50.224 and 0.839. June repeats May's order, with a gap of 10.1 pickups.

## 5. Where and when do the forecasts miss most?

Reuse the June predictions for every comparison. A **gain** is the weekly rule’s MAE minus the forest’s MAE on the same rows.

- **Zone**: Which places have the largest errors in pickups?
- **Local hour**: When is the error large relative to the mean count?
- **Week**: Does the advantage hold throughout June?

### Compare the 12 zones

`score_both` calculates the same metrics for each zone. `slice_table` compares the gain and both errors relative to typical volume.

```python
ZONE_METRIC_COLUMNS = ["model", "pickup_zone_id", "n", "mae", "rmse", "r2"]

june_rows = test_predictions.copy()
june_rows["local_time"] = june_rows["target_hour_utc"].dt.tz_convert("America/New_York")
june_rows["local_hour"] = june_rows["local_time"].dt.hour
june_rows["baseline_absolute_error"] = (june_rows["baseline_prediction"] - june_rows["actual"]).abs()

def slice_table(groups):
    table = groups.agg(
        n=("actual", "count"),
        mean_count=("actual", "mean"),
        weekly_rule_mae=("baseline_absolute_error", "mean"),
        model_mae=("model_absolute_error", "mean"),
    )
    for name in ("weekly_rule", "model"):
        table[f"{name}_share_pct"] = 100 * table[f"{name}_mae"] / table["mean_count"]
    table["gain"] = table["weekly_rule_mae"] - table["model_mae"]
    return table

zone_tables = []
for zone, rows in test_predictions.groupby("pickup_zone_id"):
    zone_table = score_both(rows)
    zone_table["pickup_zone_id"] = zone
    zone_tables.append(zone_table)
zone_metrics = pd.concat(zone_tables, ignore_index=True)[ZONE_METRIC_COLUMNS]
zone_metrics = zone_metrics.sort_values(["model", "pickup_zone_id"]).reset_index(drop=True)
zone_metrics.to_csv(output_dir / "04_zone_metrics.csv", index=False)

june_zones = slice_table(june_rows.groupby("pickup_zone_id"))
june_zones["zone"] = zone_names
june_zones = june_zones.set_index("zone")
display(june_zones.sort_values("model_mae", ascending=False).round(1))

bars = june_zones.sort_values("model_mae")[["weekly_rule_mae", "model_mae"]]
ax = bars.plot.barh(color=["0.6", "#287271"], figsize=(8, 5))
ax.set_title("The forest has lower June MAE in all 12 zones")
ax.set_xlabel("June MAE (pickups per zone-hour)")
ax.set_ylabel("")
ax.legend(["Weekly rule", "Random forest"])
plt.tight_layout()
plt.show()
```

**Expect:** 12 rows of 720 zone-hours and 12 pairs of bars, with the forest's bar shorter in every pair.

- **Largest misses:** JFK Airport at 34.2 pickups and LaGuardia Airport at 32.1. The weekly rule misses by 43.1 and 40.3 there.
- **Share of the mean count:** LaGuardia is highest at 19.3 percent, and Murray Hill lowest at 10.9.
- **Gain:** From 7.3 pickups at Murray Hill and Upper West Side South to 15.7 at Upper East Side South.

### Find the local hours where June misses are large

Dispatch asks at which New York hours the misses are largest. Compare the miss in pickups with the miss as a share of the mean count.

```python
june_hours = slice_table(june_rows.groupby("local_hour"))
largest_share = june_hours["model_share_pct"].nlargest(6).index.sort_values().tolist()
display(june_hours.round(1))

plot_hourly_errors(june_hours, output_dir / "04_hourly_error.png")
print("Six hours with the largest share:", largest_share)
```

**Expect:** 24 rows of 360 zone-hours each, two panels, then `Six hours with the largest share: [0, 1, 2, 3, 4, 5]`.

- **Pickups:** The forest's MAE is lowest at 04:00, 3.9 pickups, and highest at 22:00, 38.6. Its line sits below the weekly rule's at all 24 hours.
- **Share:** At 04:00 the mean count is 12.4, so 3.9 pickups is 31.2 percent. The share peaks at 37.3 percent at 03:00 and stays at 18.0 percent or less from 06:00 on.
- **Gain:** The largest gain is 23.0 pickups at 18:00. At 04:00 the gain is 1.1 pickups.

Would reducing MAE by 23 pickups at 18:00 change how dispatch staffs a shift? That depends on how many extra pickups the shift can handle.

### Does the result hold in each June week?

Use the local target time for calendar weeks. Show the number of observations alongside each error so partial weeks are visible.

```python
june_weeks = slice_table(june_rows.set_index("local_time").resample("W"))
display(june_weeks.round(1))
weekly_mae = june_weeks[["weekly_rule_mae", "model_mae"]]
ax = weekly_mae.plot.bar(color=["0.6", "#287271"], rot=0, figsize=(8, 4))
ax.set_xticklabels(june_weeks.index.strftime("%b %d"))
ax.set(xlabel="Week ending (New York)", ylabel="MAE (pickups per zone per hour)",
       title="Both forecasts scored on the same June hours")
ax.legend(["Weekly rule", "Random forest"])
plt.tight_layout()
plt.show()
print("Weeks where the forest has the lower MAE:", (june_weeks["gain"] > 0).sum(), "of", len(june_weeks))
```

**Expect:** the forest has lower MAE in all five weeks. The first covers four days (1,152 rows), the last five (1,440 rows). The label July 2 marks the week ending Sunday. Only June hours contribute.

## 6. Which errors deserve a closer look?

A weekly average can hide a difficult day. Rank local dates by the weekly rule’s MAE across all zones.

```python
june_days = slice_table(june_rows.set_index("local_time").resample("D"))
display(june_days.nlargest(5, "weekly_rule_mae").round(1))
plot_daily_errors(june_days)
print("Days where the forest has the lower MAE:", (june_days["gain"] > 0).sum(), "of", len(june_days))
```

**Expect:** the forest has lower MAE on all 30 days. June 5 has the largest weekly rule MAE, 76.4 pickups. The weekly rule looks back to Memorial Day.

JFK had the largest forest MAE across June. Look at the first week there to see how both forecasts handled June 5.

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

**Expect:** at 22:00 on June 5, the weekly rule repeats Memorial Day’s 655 pickups against 493 recorded. Both forecasts also miss the June 4 evening peak. Testing a holiday predictor would require a fresh evaluation period.

### How are June errors spread?

Dispatch receives the forecast when the hour starts and learns the count when it ends. Does the forest tend to predict too few pickups when it forecasts a busy hour? Compare zone-hours with at least 400 recorded pickups and those with at least 400 forecast pickups.

```python
baseline_error = june_rows["baseline_prediction"] - june_rows["actual"]
largest_error = max(baseline_error.abs().max(), june_rows["model_absolute_error"].max())
limit = 10 * np.ceil(largest_error / 10)
bins = np.arange(-limit, limit + 10, 10)

top = june_rows["actual"].max()

fig, axes = utils.figure_grid(1, 2, figsize=(13, 4))
axes[0].scatter(june_rows["actual"], june_rows["model_prediction"], s=4, alpha=0.2, color="#287271")
axes[0].plot([0, top], [0, top], color="black", linewidth=1, label="Exact forecast")
axes[0].axvline(400, color="#994719", linestyle="--", label="400 recorded")
axes[0].axhline(400, color="#284d85", linestyle=":", label="400 forecast")
utils.label_panel(axes[0], "Which hours qualify as busy?",
                  "Recorded pickups", "Forest forecast")
axes[0].legend()
ax = axes[1]
ax.hist(baseline_error, bins=bins, color="0.6", label="Weekly rule")
ax.hist(june_rows["model_error"], bins=bins, color="#287271", alpha=0.6, label="Random forest")
utils.label_panel(ax, "June: more forest forecasts land near the recorded count",
                  "Forecast minus recorded pickups", "June zone-hours")
ax.legend()
plt.tight_layout()
plt.show()
for column in ["actual", "model_prediction"]:
    errors = june_rows.loc[june_rows[column] >= 400, "model_error"]
    print(f"{column} >= 400: {len(errors)} rows, {(errors < 0).mean():.0%} low, mean error {errors.mean():.1f} pickups")
print(f"Within 25 pickups: weekly rule {(baseline_error.abs() <= 25).mean():.0%}, "
      f"forest {(june_rows['model_absolute_error'] <= 25).mean():.0%}")
print(f"Forest errors run from {june_rows['model_error'].min():.0f} to {june_rows['model_error'].max():.0f}")
```

**Expect:**

- **Recorded pickups:** Of the 439 zone-hours with at least 400 pickups, 73% of forecasts fall below the diagonal. Mean error is −35.3 pickups.
- **Forecast pickups:** Of the 372 zone-hours with forecasts of at least 400 pickups, 48% fall below the diagonal. Mean error is −1.8 pickups. Dispatch can identify this group at the cutoff.
- **Histograms:** Each includes all 8,640 June rows. The forest lands within 25 pickups on 69% of them, the weekly rule on 59%. Forest errors range from -269 to 207.

### Check that each reported error has supporting rows

Verify the row counts and recompute both MAEs from the saved predictions.

```python
assert test_predictions["row_id"].is_unique and len(test_predictions) == len(X_test)
assert len(zone_metrics) == 24 and (zone_metrics.groupby("model")["n"].sum() == len(X_test)).all()
check_evidence(output_dir)
```

**Expect:** `Verified 9 evidence files. Both MAEs match the saved predictions in each period.`

## 7. What can dispatch conclude?

Start with the result a planner can use. Format the saved scores as a Markdown table with `utils.metrics_table`. The optional `model_names` argument gives dispatch familiar labels. Calculate the difference from the unrounded scores.

```python
table = utils.metrics_table(
    "output/04_validation_metrics.csv", "output/04_test_metrics.csv",
    model_names={BASELINE: "Weekly rule", CANDIDATE: "Random forest"},
)
print(table)
june_mae = test_metrics.set_index("model")["mae"]
print(f"June reduction in MAE: {june_mae[BASELINE] - june_mae[CANDIDATE]:.1f} pickups per zone per hour")
```

**Expect:** four rows and a reduction of 10.1 pickups per zone per hour. The hourly table in step 5 shows how much that average hides.

- **Scope** the finding to the 12 zones and the June test period.
- **Compare** the gain at 18:00 with the gain during the early morning.
- **Qualify** the result. The records omit unmet requests, and the timing assumes immediate access to completed counts.

### Hand over a reproducible analysis

Open the completed example and compare its four rows with the Markdown above. The preview reads the saved report and displays its figures in place. Each figure should support the claim beside it.

```python
report_path = prepare_brief(output_dir)
utils.preview_report(report_path)
```

**Expect:** `output/04_dispatch_brief.md` and four figures in the same folder. The helper keeps any existing report edits. If you change an analysis, revise the written claims and numbers yourself.

For a handoff, include the release identifier, environment files, notebooks in run order, `demo_utils.py` and `project_utils.py`. Restart each kernel and run the four notebooks in order in a fresh folder. Check the report against the rebuilt tables and open the figures from the copy you plan to share.
