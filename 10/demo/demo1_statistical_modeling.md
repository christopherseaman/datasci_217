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

# Demo 1: What Can a Fitted Line Explain, and What Would It Take to Forecast?

Dr. Kim is preparing a methods workshop for the population health team. Use a diabetes cohort to estimate how one-year progression differs with baseline BMI. Then use the Mauna Loa observatory record to show how a forecast can be tested against future measurements.

Run the cells from top to bottom.

```python
# If Colab requests a restart, restart the runtime and rerun from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 scikit-learn==1.9.0 statsmodels==0.14.6 matplotlib==3.11.1
```

## Core walkthrough

### 1. What did the diabetes study measure?

- Load scikit-learn's diabetes study, one baseline record per patient. The outcome measures disease progression one year later, in study-score points.
- Request original measurements with `scaled=False` so one BMI unit means 1 kg/m². The source codes sex as 1 or 2. Keep those codes as categories.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.datasets import load_diabetes

study = load_diabetes(as_frame=True, scaled=False).frame.rename(columns={"target": "progression"})
display(study[["age", "sex", "bmi", "progression"]].head())
```

The first patient was 59 at baseline, had BMI 32.1 kg/m², and scored 151 one year later.

### 2. Which patients enter the comparison?

- Count available values and inspect ranges for the outcome and each predictor.
- Plot the raw scores before adjusting for age or sex.

```python
columns = ["age", "sex", "bmi", "progression"]
display(study[columns].describe().round(1))
ax = study.plot.scatter(x="bmi", y="progression", alpha=0.45)
ax.set(xlabel="Baseline BMI (kg/m²)", ylabel="One-year progression (points)")
plt.show()
```

All four columns have 442 observations. Scores vary considerably even among patients with similar BMI.

### 3. How does progression vary with BMI at the same age and sex?

- Fit **ordinary least squares (OLS)**, which chooses coefficients that minimize the sum of squared residuals.
- Check `nobs` against the source row count. Formula models can omit rows with a missing outcome or predictor.

```python
formula = "progression ~ age + bmi + C(sex)"
results = smf.ols(formula, data=study).fit()
display(pd.Series({"study rows": len(study), "fitted rows": int(results.nobs)}))
print("R-squared:", round(results.rsquared, 3))
```

The model uses all 442 patients. Its predictors explain 35.1% of the variation in observed progression scores.

### 4. How large is the BMI association?

- Put estimates beside their 95% confidence intervals and p-values.
- Read the BMI slope in score points per kg/m², holding age and recorded sex fixed.

```python
coefficients = results.conf_int().set_axis(["lower_95", "upper_95"], axis=1)
coefficients.insert(0, "estimate", results.params)
coefficients["p_value"] = results.pvalues
display(coefficients)
```

A one-unit higher baseline BMI corresponds to 9.99 more progression points on average (95% confidence interval 8.64 to 11.34). This observational comparison cannot establish the effect of changing a patient's weight.

### 5. How uncertain is one patient's score?

- Use the first patient's baseline measurements as an example profile.
- Compare the interval for the mean at that profile with the prediction interval for a single patient.

```python
profile = study.iloc[[0]][["age", "sex", "bmi"]]
intervals = results.get_prediction(profile).summary_frame(alpha=0.05)
display(intervals.round(1))
```

The fitted mean is 212.8 points. The 95% mean interval spans 201.5 to 224.1 points. The individual prediction interval spans 89.8 to 335.8 because patients with the same predictors still differ.

### 6. Where does the fitted line miss?

- Plot each residual (observed minus fitted score) against its fitted value. Check for curvature or a change in spread around zero.
- Divide the fitted scores into four equally populated groups with `qcut`. Compare the typical miss and its spread across groups.

```python
diagnostics = pd.DataFrame({"fitted": results.fittedvalues, "residual": results.resid})
ax = diagnostics.plot.scatter(x="fitted", y="residual", alpha=0.5)
ax.axhline(0, color="gray", linestyle="--")
ax.set(xlabel="Fitted progression (points)", ylabel="Residual (observed minus fitted)")
plt.show()

bands = pd.qcut(diagnostics["fitted"], 4)
display(diagnostics.groupby(bands, observed=True)["residual"].agg(["size", "mean", "std"]).round(1))
```

Residual standard deviation rises from 49.3 points in the lowest fitted group to 67.4 in the highest. Unequal residual spread makes a single estimate of individual uncertainty less reliable across the fitted range.

### 7. What counts as a one-week forecast?

The BMI intervals describe a fit to patients with known outcomes. To judge a forecast, the team needs observations that arrive _after_ each prediction. At Mauna Loa the target is atmospheric carbon dioxide (CO₂), in parts per million (ppm), exactly seven days ahead. Assume each reading became available on its recorded date.

Audit each candidate by when its value becomes available. Use hours relative to the forecast. Zero means the reading is already available when the forecast runs.

```python
availability = pd.DataFrame({
    "candidate": ["previous Saturday's CO₂", "today's CO₂", "next Saturday's CO₂"],
    "hours_after_forecast": [-168, 0, 168],
})
availability["available"] = availability["hours_after_forecast"] <= 0
display(availability)
```

Next Saturday's measurement is the target. Only the first two measurements can serve as features.

- Restore the Saturday calendar before shifting the series. Dropping gaps first could pair readings several weeks apart.
- Inspect the missing weeks against the available readings.

```python
co2 = sm.datasets.co2.load_pandas().data["co2"].asfreq("W-SAT")
display(pd.Series({"calendar weeks": len(co2), "missing observations": co2.isna().sum()}))
ax = co2.iloc[:104].plot(marker=".", ylabel="Atmospheric CO₂ (ppm)", title="First two years at Mauna Loa")
plt.show()
```

The record spans 2,284 Saturdays, including 59 without a reading. Gaps in the line identify weeks without a measurement.

### 8. Which readings exist when the forecast runs?

- Use today's recorded value as a **persistence forecast** (repeat the latest observation). A second baseline averages available observations from the four calendar weeks ending today.
- Shift the outcome back one row to pair today's features with next Saturday's measurement. Exclude rows missing today's or next Saturday's observation.

```python
weekly = pd.DataFrame({
    "current": co2,
    "trailing_mean": co2.rolling(4, min_periods=1).mean(),
    "next_week": co2.shift(-1),
    "target_date": co2.index + pd.Timedelta(weeks=1),
}).dropna()
weekly.index.name = "prediction_date"
display(weekly.head())
```

On March 29, 1958, both baselines predict 316.1 ppm. The April 5 measurement, 317.3 ppm, becomes the label for that forecast.

### 9. Which labels could the analyst use at the first validation forecast?

- Split by target date. Train on targets before 1990, validate on 1990 through 1995, and reserve targets from 1996 onward for testing.
- Keep only training labels available by the first validation prediction. Compare the last validation label date with the first test forecast date before using validation to choose a model.

```python
train = weekly[weekly["target_date"] < "1990-01-01"]
valid = weekly[weekly["target_date"].between("1990-01-01", "1995-12-31")]
test = weekly[weekly["target_date"] >= "1996-01-01"]
first_validation = valid.index.min()
fit_rows = train[train["target_date"] <= first_validation]
first_test = test.index.min()
assert fit_rows["target_date"].max() <= first_validation
assert valid["target_date"].max() <= first_test

parts = {"fit": fit_rows, "validation": valid, "test": test}
display(pd.DataFrame({
    role: {"rows": len(part), "first target": part["target_date"].min().date(),
           "last target": part["target_date"].max().date()}
    for role, part in parts.items()
}).T)
display(pd.Series({"first validation forecast": first_validation.date(),
                   "first test forecast": first_test.date()}))
```

The split gives 1,576 fit rows, 313 validation rows, and 313 held-out test rows. The first validation forecast runs on December 30, 1989. All training labels were available by then. That day's reading supplies both the last training label and the current value for the first validation forecast. The final validation label arrives on December 30, 1995, before the team issues its first test forecast later that same day.

## Independent practice

### Which formulas describe the same patients?

- Reproduce the BMI slope with `sm.OLS`. The array interface needs an intercept and a separate indicator for sex code 2.
- Compare a straight line in age with a squared term, a log transform, and an interaction. A smaller AIC favors a model after accounting for the number of coefficients.

```python
X = sm.add_constant(study[["age", "bmi"]].assign(sex_2=(study["sex"] == 2).astype(int)))
array_fit = sm.OLS(study["progression"], X).fit()
print("Array BMI slope:", round(array_fit.params["bmi"], 2))
forms = [formula, formula + " + I(age ** 2)", "progression ~ np.log(age) + bmi + C(sex)",
         "progression ~ age + bmi * C(sex) + age:bmi"]
display(pd.Series({form: smf.ols(form, study).fit().aic for form in forms}, name="AIC").round(1))
```

The array fit reproduces the 9.99-point BMI slope. Adding the age curve lowers AIC from 4911.3 to 4909.1. The interaction has the lowest AIC, 4905.0.

### How sensitive is the BMI interval to the sampled patients?

- Draw 500 samples of 442 patients with replacement. Refit the same model for each sample.
- Compare the middle 95% of the resulting BMI slopes with the interval in step 4. Use a normal quantile plot to inspect the residual distribution separately.

```python
rng = np.random.default_rng(0)
slopes = []
for _ in range(500):
    rows = rng.integers(len(study), size=len(study))
    slopes.append(sm.OLS(study["progression"].iloc[rows], X.iloc[rows]).fit().params["bmi"])
display(pd.Series(np.percentile(slopes, [2.5, 97.5]), index=["lower_95", "upper_95"]).round(2))
sm.qqplot(results.resid, line="s")
plt.show()
```

The bootstrap interval runs from 8.70 to 11.24 points per BMI unit. A point far from the reference line represents a residual more extreme or less extreme than the normal model predicts at that rank.

### How hard are the weekly baselines to beat?

- Calculate **mean absolute error (MAE)**, the mean absolute difference between forecast and observation, on identical validation dates.
- Compare a fitted OLS forecast with the two baselines. Leave the test period for the final evaluation.

```python
forecast = smf.ols("next_week ~ current + trailing_mean", data=fit_rows).fit()
predictions = valid[["current", "trailing_mean"]].assign(ols=forecast.predict(valid))
display(predictions.sub(valid["next_week"], axis="index").abs().mean().round(2).rename("validation MAE (ppm)"))
```

Persistence misses by 0.44 ppm on average, the trailing mean by 0.72 ppm, and OLS by 0.43 ppm.

## Optional extension: What changes when each unit appears 20 times?

Prerequisite: BONUS.md, Mixed Effects Models.

The diabetes study has one record per patient. For a repeated-measures example, use the bundled Grunfeld investment study. It follows the same 11 firms annually from 1935 through 1954.

- Fit annual investment against market value and capital stock. Give each firm a **random intercept**, its own baseline investment level around the overall intercept.
- Compare the shared slopes with those from an OLS model that pools all firm-years.

```python
firms = sm.datasets.grunfeld.load_pandas().data
investment = "invest ~ value + capital"
pooled = smf.ols(investment, data=firms).fit()
mixed = smf.mixedlm(investment, data=firms, groups=firms["firm"]).fit()
display(pd.DataFrame({"pooled OLS": pooled.params, "firm intercepts": mixed.fe_params}).round(3))
```

The mixed model estimates a shared capital slope of 0.308 after allowing firms to differ in their baseline investment.
