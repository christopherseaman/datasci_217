---
jupyter:
  jupytext:
    notebook_metadata_filter: language_info
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
  language_info:
    name: python
    version: 3.13
---

# Demo 2: Which Forecast Should Go on the Weekly CO₂ Bulletin?

Dr. Kim's methods group is testing a weekly bulletin forecast using the Mauna Loa atmospheric carbon dioxide (CO₂) series packaged with statsmodels. Concentrations are measured in parts per million (ppm). The group's starting rule repeats this week's measurement.

- Measure how far three simple rules miss next week's observation.
- Compare those rules with regressions that use recent measurements and the time of year.
- Choose one forecast using 1990 through 1995, then measure its error from 1996 onward.

Run the cells from top to bottom.

```python
# If Colab asks for a restart, restart the runtime and rerun from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 statsmodels==0.14.6 scikit-learn==1.9.0 matplotlib==3.11.1
```

## Core walkthrough

### 1. Which Saturdays can the bulletin forecast and score?

For this exercise, assume each weekly measurement becomes available on its dated Saturday. Keep missing weeks on the calendar until the targets are aligned. Shifting a table with those weeks already removed could pair a reading with an observation two weeks later.

Sine and cosine of the day of year place late December next to early January, so a linear model can follow the yearly CO₂ cycle.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.datasets import co2

weekly = co2.load_pandas().data.asfreq("W-SAT")
weekly["previous"] = weekly["co2"].shift(1)
weekly["four_week"] = weekly["co2"].rolling(4, min_periods=1).mean()
weekly["next_co2"] = weekly["co2"].shift(-1)
weekly["target_date"] = weekly.index + pd.Timedelta(weeks=1)

# The bulletin knows next Saturday's calendar date when it issues the forecast.
phase = 2 * np.pi * (weekly["target_date"].dt.dayofyear - 1) / 365.25
weekly["season_sin"] = np.sin(phase)
weekly["season_cos"] = np.cos(phase)
weekly = weekly.dropna(subset=["co2", "next_co2"])

train = weekly[weekly["target_date"] < "1990-01-01"]
valid = weekly[weekly["target_date"].between("1990-01-01", "1995-12-31")]
test = weekly[weekly["target_date"] >= "1996-01-01"]
assert train["target_date"].max() <= valid.index.min()
assert valid["target_date"].max() <= test.index.min()
features = ["co2", "previous", "season_sin", "season_cos"]
display(pd.Series({"training": len(train), "validation": len(valid), "test": len(test)}, name="weeks"))
display(pd.DataFrame({
    "last label available": [train["target_date"].max(), valid["target_date"].max()],
    "first forecast": [valid.index.min(), test.index.min()],
}, index=["Fit candidates", "Freeze winner"]))
```

There are 1,576 training weeks, 313 validation weeks and 313 test weeks with both observations available. The last training label arrives on December 30, 1989, the day of the first validation forecast. The last validation label arrives on December 30, 1995, the day of the first test forecast. Each reading arrives before the bulletin uses it.

### 2. How much does knowing this week's reading help?

The **training mean** predicts the same concentration every week. **Persistence** predicts the current concentration again. A third rule averages the available measurements from the most recent four calendar weeks. Score every prediction against the same 313 observed targets using **mean absolute error (MAE)**, the average size of a miss in ppm.

```python
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mean_model = DummyRegressor().fit(train[features], train["next_co2"])
validation_predictions = {
    "Training mean": mean_model.predict(valid[features]),
    "Persistence": valid["co2"],
    "Four-week mean": valid["four_week"],
}

def validation_scores(predictions):
    actual = valid["next_co2"]
    return pd.DataFrame({
        name: {"MAE": mean_absolute_error(actual, forecast),
               "RMSE": np.sqrt(mean_squared_error(actual, forecast)),
               "R²": r2_score(actual, forecast)}
        for name, forecast in predictions.items()
    }).T.sort_values("MAE")

display(validation_scores(validation_predictions).round(3))

weekly_change = train["next_co2"] - train["co2"]
by_month = weekly_change.groupby(train["target_date"].dt.month).mean()
ax = by_month.plot.bar(color="steelblue", rot=0)
ax.axhline(0, color="black", linewidth=0.8)
ax.set(xlabel="Month of target week", ylabel="Mean weekly change (ppm)",
       title="When does persistence miss in the same direction? Training years")
plt.show()
```

Persistence misses by 0.441 ppm on average. In the training years CO₂ rises from October through May and falls from June through September. In August, repeating the current reading overshoots by 0.49 ppm on average. The training mean misses by 25.397 ppm on validation because the older years had lower concentrations.

### 3. Do fitted forecasts improve on persistence?

A linear regression combines this week's reading, last week's reading and two calendar features. Sine and cosine place the target date on an annual cycle so late December sits near early January. **Ridge** and **Lasso** limit coefficient sizes. A stronger Lasso penalty can set a coefficient to exactly zero, which drops that feature.

The previous week's measurement is missing from 23 training rows. Each pipeline learns its replacement median and scaling factors from training rows alone. Choose the smallest validation MAE before opening the test results.

```python
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

fitted = {"Training mean": mean_model}
for name, regression in {"Linear": LinearRegression(), "Ridge": Ridge(alpha=1),
                         "Lasso": Lasso(alpha=0.05)}.items():
    pipeline = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()), ("model", regression)])
    fitted[name] = pipeline.fit(train[features], train["next_co2"])
    validation_predictions[name] = pipeline.predict(valid[features])

scores = validation_scores(validation_predictions)
winner = scores["MAE"].idxmin()
display(scores.round(3))
print("Frozen choice:", winner)
display(pd.DataFrame({name: fitted[name].named_steps["model"].coef_
                      for name in ["Linear", "Ridge", "Lasso"]}, index=features).round(3))
```

Ridge misses by 0.377 ppm on average, just ahead of ordinary linear regression at 0.379 ppm. The coefficients are in ppm per standard deviation of each feature. All three models put most weight on `co2` (10.8 to 11.2). Lasso shrinks the `previous` weight from 0.117 to 0.001, close to zero but not exactly zero at `alpha=0.05`. Keep Ridge’s coefficients and settings fixed for the final test.

### 4. Does the selected forecast hold up after 1995?

- Compare validation errors in ppm for every candidate except the training mean, whose 25 ppm error would flatten the scale. The winner is blue.
- Keep that forecast fixed and measure its error once on the later test weeks, the orange bar.

```python
rule_inputs = {"Persistence": "co2", "Four-week mean": "four_week"}
if winner in rule_inputs:
    test_prediction = test[rule_inputs[winner]]
else:
    test_prediction = fitted[winner].predict(test[features])
test_mae = mean_absolute_error(test["next_co2"], test_prediction)

errors = scores["MAE"].drop("Training mean")
colors = ["tab:blue" if name == winner else "lightgray" for name in errors.index] + ["tab:orange"]
errors.index = [f"{name} (chosen)" if name == winner else name for name in errors.index]
errors.loc[f"{winner} (test)"] = test_mae
ax = errors.plot.barh(color=colors, figsize=(7, 3.5))
ax.invert_yaxis()
ax.bar_label(ax.containers[0], fmt="%.3f", padding=3)
ax.set(xlabel="Mean absolute error (ppm)", xlim=(0, errors.max() * 1.2),
       title=f"Validation candidates ({len(valid)} weeks) and the frozen forecast on {len(test)} test weeks")
plt.show()
```

Expect Ridge to miss by about 0.33 ppm on the 313 test weeks. Report this error for the frozen forecast. The tiny validation gap between Ridge and linear regression gives little reason to expect one will always win.

## Independent practice

### 1. Would the seasonal forecast have worked in earlier years? (time-ordered cross-validation)

Compare three seven-year evaluation periods inside the original training dates. Use date boundaries because missing measurements make observation counts uneven. Each period fits its own imputer, scaler and regression on labels already available when forecasting begins. `clone` copies the pipeline's settings without its fitted values, and `pd.DateOffset(years=7)` moves a date forward seven calendar years.

```python
from sklearn.base import clone

fold_results = []
for year in [1969, 1976, 1983]:
    start = pd.Timestamp(year=year, month=1, day=1)
    end = start + pd.DateOffset(years=7)
    future = train[(train["target_date"] >= start) & (train["target_date"] < end)]
    first_forecast = future.index.min()
    past = train[(train["target_date"] < start) & (train["target_date"] <= first_forecast)]
    assert past["target_date"].max() <= first_forecast
    model = clone(fitted["Ridge"]).fit(past[features], past["next_co2"])
    forecast = model.predict(future[features])
    fold_results.append({"first forecast": future.index.min().date(),
                         "Ridge MAE": mean_absolute_error(future["next_co2"], forecast),
                         "Persistence MAE": mean_absolute_error(future["next_co2"], future["co2"])})
display(pd.DataFrame(fold_results).round(3))
```

Ridge misses by 0.328, 0.333, and 0.336 ppm across the three periods. Persistence misses by 0.370, 0.395, and 0.392 ppm on the same weeks.

### 2. Which measurements does the forecast rely on?

**Permutation importance** shuffles one validation feature at a time. A larger increase in MAE indicates more reliance on that feature. Shuffling breaks the natural link between adjacent readings, so these numbers describe the fitted model's behavior.

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(fitted["Ridge"], valid[features], valid["next_co2"],
                                    scoring="neg_mean_absolute_error", random_state=42)
reliance = pd.Series(importance.importances_mean, index=features)
ax = reliance.sort_values().plot.barh(title="Which input raises Ridge error most when shuffled?")
ax.set_xlabel("Increase in validation MAE (ppm)")
plt.show()
plt.close()
```

Shuffling `co2` raises validation MAE by about 2.94 ppm. Each other feature adds less than 0.11 ppm.

### 3. When does the forecast miss high or low?

Subtract the frozen choice's validation prediction from the observed concentration. A positive residual means the forecast was too low.

```python
residual = valid["next_co2"] - validation_predictions[winner]
ax = residual.set_axis(valid["target_date"]).plot(figsize=(9, 3), title=f"{winner} validation residuals")
ax.axhline(0, color="black", linewidth=1)
ax.set(xlabel="Target week", ylabel="Observed minus forecast (ppm)")
plt.show()
plt.close()
display(residual.agg(["min", "mean", "max"]).round(3))
```

Residuals run from about -1.62 to 1.66 ppm with a mean near 0.01.

### 4. How strong should the Lasso penalty be?

Refit the Lasso pipeline with `alpha` set to 0.01, 0.05 and 0.2. `clone(...).set_params(model__alpha=...)` changes one setting inside the pipeline. Report validation MAE and how many of the four coefficients are exactly zero.

```python
sweep = {}
for alpha in [0.01, 0.05, 0.2]:
    lasso = clone(fitted["Lasso"]).set_params(model__alpha=alpha).fit(train[features], train["next_co2"])
    sweep[alpha] = {"validation MAE": mean_absolute_error(valid["next_co2"], lasso.predict(valid[features])),
                    "zero coefficients": int((lasso.named_steps["model"].coef_ == 0).sum())}
display(pd.DataFrame.from_dict(sweep, orient="index").rename_axis("alpha").round(3))
```

Expect MAE of 0.381 ppm at 0.01 and 0.403 ppm at 0.05, with no zero coefficients. At 0.2, Lasso zeroes three of the four coefficients and keeps only `co2`, and MAE rises to 0.608 ppm.

### 5. Do named seasons work as well as the annual cycle?

Replace sine and cosine with a categorical `season` column built from the target month. A `ColumnTransformer` sends the two readings through median imputation and scaling, and the season through one-hot encoding. `handle_unknown="ignore"` turns a season absent from training into all zeros.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

seasons = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}

def with_season(rows):
    return rows.assign(season=rows["target_date"].dt.month.map(seasons).astype("category"))

prepare = ColumnTransformer([
    ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
     ["co2", "previous"]),
    ("season", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["season"]),
])
season_model = Pipeline([("prepare", prepare), ("model", Ridge(alpha=1))])
season_model.fit(with_season(train), train["next_co2"])
season_mae = mean_absolute_error(valid["next_co2"], season_model.predict(with_season(valid)))
display(pd.Series({"Ridge, sine and cosine": scores.loc["Ridge", "MAE"], "Ridge, four seasons": season_mae},
                  name="validation MAE (ppm)").round(3))
```

Expect the four-season Ridge to miss by 0.381 ppm, against 0.377 ppm for sine and cosine. Four flat seasons lose the gradual change within each season.

## Optional extension: Save the bulletin forecast

Prerequisite: BONUS.md, Model Serialization.

Save the fitted winner with its input names. A rule winner needs only its input column. Reload the bundle and compare forecasts on the validation rows.

```python
import joblib

bundle = {"name": winner, "features": features, "model": fitted.get(winner),
          "rule_column": rule_inputs.get(winner), "trained_through": train["target_date"].max()}
joblib.dump(bundle, "co2_forecast.joblib")
loaded = joblib.load("co2_forecast.joblib")
if loaded["rule_column"] is None:
    restored = loaded["model"].predict(valid[loaded["features"]])
else:
    restored = valid[loaded["rule_column"]]
print("Reloaded forecasts match:", np.allclose(restored, validation_predictions[winner]))
```

Expect `Reloaded forecasts match: True`.
