---
notion:
  title_line: "# From Statistics to Deep Learning: The Modern Modeling Landscape"
  role: lecture
  status: mapped
  page_id: "2b0d9fdd-1a1a-80f4-9871-ff3a726e57c3"
  url: "https://app.notion.com/p/2b0d9fdd1a1a80f49871ff3a726e57c3"
---

# From Statistics to Deep Learning: The Modern Modeling Landscape

See [BONUS.md](BONUS.md) for the optional extensions.

**Live notebooks in Colab:** [Demo 1: Diabetes associations and CO₂ forecast design](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo1_statistical_modeling.ipynb) · [Demo 2: Comparing CO₂ forecasts](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo2_sklearn_prediction.ipynb) · [Demo 3: Comparing biopsy classifiers](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo3_trees_boosting_networks.ipynb)

**Run locally:**

```shell
curl -fsSL https://raw.githubusercontent.com/christopherseaman/datasci_217/main/10/demo/setup_demo.sh | sh
```

![xkcd 1838: Machine Learning. Stirring the pile of linear algebra until the answers look right is not the same as checking them.](media/xkcd_1838.png)

<callout icon="🧭" color="blue_bg">
	# This Lecture
	## Covers
	- **Statistical inference**: interpret an adjusted association, its uncertainty, and the residuals behind it.
	- **Forecast design**: identify available predictors and labels at each forecast cutoff.
	- **Model selection**: choose a baseline and measure, compare candidates on validation rows, and freeze one for testing.
	- **Classification**: turn scores into decisions with a threshold and count misses and false alarms in a confusion matrix.
	- **Flexible models**: compare trees, ensembles, and a neural network with logistic regression on the same validation rows.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 12.1 to 12.4.
	## Enables
	- Estimate the association between BMI and disease progression in diabetes records with `statsmodels`.
	- Split weekly CO₂ forecasts by target time and check which labels were available.
	- Compare predictions with persistence on the same CO₂ validation weeks.
	- Read a confusion matrix to count the misses and false alarms at a given threshold.
	- Compare logistic regression, a forest, XGBoost, and Keras by recall at a fixed review capacity.
</callout>

![Choosing a statistical test by outcome and exposure](media/Flowchart_WST.jpg)

<pdf src="media/statistical-tests.pdf">What statistical test should I do?</pdf>

# From the Trenches

[Nature: lifting weights reduces muscle loss from obesity drugs](https://www.nature.com/articles/d41586-026-03751-3)

[Micromorts: how likely is this to kill you? Sourced death risks for flights, jobs, sports, and surgery](https://hugo0.com/micromorts)

[Advent of Code 2026: daily programming puzzles through December](https://adventofcode.com)

# What Is a Model?

A **model** relates inputs to an outcome. A line through countries’ smoking and lung cancer rates describes countries. A forecast for one patient needs evidence from comparable patients.

| Question | Example | Judge it by |
| --- | --- | --- |
| **Inference**: how are the variables related? | Is body mass index (BMI) associated with systolic blood pressure (SBP) among patients of the same age, and how sure are we? | Coefficients, their uncertainty, and the model's assumptions |
| **Prediction**: what will the outcome be? | What will this patient's SBP be at the next visit? | Error on held-out observations representing the intended use |

![Tufte, _The Visual Display of Quantitative Information_, p. 47: male lung-cancer deaths per million in 1950 against cigarettes per person in 1930 for 11 countries, with a fitted line and r = 0.73 ± 0.30.](media/tufte_lung_cancer_cigarettes.png)

## The Modeling Landscape

Choose the model by the outcome you measured and how the rows were collected.

### Reference Card: Which Model for Which Outcome

| Outcome or design | Model family | What it estimates |
| --- | --- | --- |
| Numeric measurement, such as SBP | **Linear regression** | Mean SBP at a given age and BMI |
| Binary outcome, such as readmission | **Logistic regression** | Probability of readmission |
| Event count over time | **Poisson regression** | Visits per patient-year |
| Repeated readings from each patient | **Mixed effects models** or **generalized estimating equations (GEE)** | Associations that account for correlated readings from one patient |
| Time until an event | **Kaplan-Meier curves** or **Cox regression** | Share still event-free over time, or how event rates compare |

"But why male models?" Derek Zoolander had a different modeling question.

# Statistical Modeling with `statsmodels`

**Linear regression** estimates a numeric outcome from a weighted sum of predictors. In the simulated clinic records, `statsmodels` estimates how average SBP differs with BMI among patients of the same age.

## Linear Regression by Least Squares

- **Fitted value**: estimated average SBP at this patient’s age and BMI.
- **Intercept**: fitted SBP when age and BMI both equal zero.
- **Coefficient**: fitted difference in SBP per unit of one predictor, holding the others fixed.
- **Residual**: observed minus fitted SBP. **Ordinary least squares (OLS)** minimizes the sum of squared residuals.

![The dashes are vertical: OLS measures each miss straight up or down (`observed y - fitted y`), not as the shortest distance from the point to the line.](media/ols_residuals.png)

## Formulas and Arrays

`statsmodels` supports formulas and arrays. In a **Patsy** formula, `~` means "is modeled by" and `+` adds another predictor.

### Reference Card: `statsmodels` Essentials

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `smf.ols('sbp ~ age + bmi', data=df)` | Build a formula-based OLS model with an intercept (`import statsmodels.formula.api as smf`). | Unfitted model |
| `sm.OLS(y, sm.add_constant(X))` | Build an array-based OLS model; `sm.add_constant(X)` adds the intercept column (`import statsmodels.api as sm`). | Unfitted model |
| `C(column)` in a formula | Treat a column as categorical: each level except the reference gets a coefficient. | Extra coefficient rows |
| `np.log(age)`, `I(bmi ** 2)`, `age * bmi` in a formula | Transform or combine columns. `age * bmi` adds both columns and their product (`age:bmi`), so one slope can depend on the other. | Extra coefficient rows |
| `model.fit()` | Estimate the coefficients. | Results object |
| `results.summary()` | Print coefficients, uncertainty, fit statistics, and diagnostics. | Formatted text table |

![The clinic fit's full `results.summary()` printout, with the parts this lecture reads boxed in color among fit statistics and diagnostics it skips.](media/ols_summary.png)

### Reference Card: OLS Results

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `results.params` | Fitted intercept and coefficients by term. | Series |
| `results.rsquared` | Share of the outcome's variation the model explains (0 to 1). | Float |
| `results.predict(new_rows)` | Fitted values for new rows with the same columns. | Series |
| `results.nobs` | Number of rows used. | Float |

### Code Snippet: OLS with the Formula API

`clinic` holds 60 simulated patients' `age`, `bmi`, and `sbp`, generated with true slopes of 0.5 mmHg per year of age and 0.8 mmHg per kg/m² of BMI.

```python
results = smf.ols('sbp ~ age + bmi', data=clinic).fit()
display(results.params)
```

| Term | Coefficient (rounded) |
| --- | --- |
| Intercept | 75.21 |
| age | 0.66 |
| bmi | 1.19 |

<callout icon="⚠️" color="yellow_bg">
	## Check `results.nobs` after every fit
	`statsmodels` silently drops rows with a missing value in the formula's columns. Compare `results.nobs` with `len(clinic)`.
</callout>

The BMI coefficient estimates 1.19 mmHg higher average SBP per BMI unit among patients of the same age. **Association** describes how variables vary together. **Causation** asks what would happen under an intervention, such as lowering BMI. Patients of the same age can differ in other ways that affect SBP.

![xkcd 552: Correlation. "Correlation doesn't imply causation, but it does waggle its eyebrows suggestively and gesture furtively while mouthing 'look over there'."](media/xkcd_552.png)

## Uncertainty in the Coefficients

How much might the BMI estimate change in another sample of patients?

- **Standard error**: estimated sample-to-sample variation in the fitted coefficient.
- **95% confidence interval**: a range computed so that about 95% of such intervals, across repeated samples, cover the true coefficient.
- **P-value**: how often an estimate at least this extreme would occur if the true slope were zero.
- **Statistical power**: probability of detecting an effect of a specified size. Small studies can miss meaningful effects.
- **Multiple comparisons**: with 20 tests of true-zero effects, at least one gives p < 0.05 about 64% of the time. **Bonferroni** and **Holm** adjust for the number of tests.

Draw 60 patients **with replacement**, refit, and keep the BMI coefficient. Repeat: the middle 95% of the refitted coefficients is a **bootstrap percentile interval**.

![The dashed lines enclose the middle 95% of 1,000 refitted BMI coefficients. The orange line shows the interval from the original OLS fit.](media/bootstrap_interval.png)

### Reference Card: OLS Uncertainty

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `results.bse` | Standard error of each coefficient. | Series indexed by term |
| `results.conf_int(alpha=0.05)` | Lower and upper 95% bounds. | DataFrame with columns `0` and `1` |
| `results.pvalues` | p-value for each coefficient, testing "the true coefficient is 0". | Series |
| `multipletests(pvalues, method='holm')` | Adjust several p-values together; `'bonferroni'` also works (`from statsmodels.stats.multitest import multipletests`). | Tuple: reject flags, adjusted p-values, ... |
| `TTestIndPower().solve_power(effect_size=0.5, alpha=0.05, power=0.8)` | Patients needed per group to detect a half-SD difference 80% of the time (`statsmodels.stats.power`). | `63.8` |

### Code Snippet: Coefficient Uncertainty

```python
display(results.bse, results.conf_int(), results.pvalues)
```

| Term | Standard error (rounded) | CI lower (`0`, rounded) | CI upper (`1`, rounded) | P-value (rounded) |
| --- | --- | --- | --- | --- |
| Intercept | 10.18 | 54.83 | 95.59 | 0.0000 |
| age | 0.09 | 0.48 | 0.84 | 0.0000 |
| bmi | 0.34 | 0.52 | 1.86 | 0.0008 |

- `age` row: holding BMI fixed, each extra year is associated with about 0.66 mmHg higher fitted SBP (95% CI 0.48 to 0.84).
- A p-value printed as 0.0000 is below 0.00005, not exactly 0.

### Code Snippet: Bootstrap Percentile Bounds

`clinic.sample(frac=1, replace=True)` draws one sample of 60 rows with replacement. `bmi_slopes` holds the 1,000 refitted coefficients in the histogram.

```python
np.percentile(bmi_slopes, [2.5, 97.5]).round(2)
```

The bootstrap interval is 0.50 to 1.75 mmHg per BMI unit. The original OLS interval is 0.52 to 1.86.

![xkcd 882: Significant. Test twenty jelly-bean colors at p < 0.05 and one of them will look significant by chance.](media/xkcd_882.png)

## Checking Residuals

OLS intervals assume independent errors with constant spread around the correct mean. Small samples also assume normal errors. A **residuals-versus-fitted plot** reveals two common problems:

- Shapeless cloud around zero: encouraging.
- Curve: the straight-line form is wrong.
- Funnel: the spread is not constant.
- Repeated readings from one patient can violate independence even with a shapeless cloud.

![Two residuals-versus-fitted plots. Left: the clinic fit's residuals scatter without pattern around a dashed zero line. Right: a straight line fitted to curved data leaves a U-shaped pattern.](media/ols_residuals_vs_fitted.png)

A **Q-Q plot** compares ordered residuals with normal-distribution quantiles. Roughly straight points support normality. Bending tails suggest skew or extreme errors.

![Two Q-Q plots from `sm.qqplot(results.resid, line='s')`. Left: the clinic fit's residuals follow the line. Right: right-skewed residuals sit flat at the bottom and bend up at the top.](media/ols_qq.png)

![Anscombe's quartet: four datasets share one fitted line, y = 3.00 + 0.50x, and R² = 0.67, but only plots show that II curves, III has one point far off the line, and IV rests on a single point.](media/anscombe_quartet.png)

### Reference Card: Residual Diagnostics

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `results.fittedvalues` / `results.resid` | One fitted value and one residual (observed minus fitted) per row. | Series |
| `ax.scatter(results.fittedvalues, results.resid)`, `ax.axhline(0, color='gray', linestyle='--')` | Residuals-versus-fitted plot with a reference line at 0. | Points and a line drawn on `ax` |
| `sm.qqplot(results.resid, line='s', ax=ax)` | Q-Q plot of the residuals. `line='s'` adds the reference line. | Figure |

### Code Snippet: Residuals Versus Fitted Values

```python
ax.scatter(results.fittedvalues, results.resid)
ax.axhline(0)
```

A U shape suggests another term, such as a **squared age term**, `I(age ** 2)`, or a **log**, `np.log(age)`. An **interaction**, `age * bmi`, lets the age slope change with BMI.

![xkcd 539: Boyfriend. One clear outlier on a box plot makes a statistically significant other.](media/xkcd_539.png)

## Intervals for New Patients

For a fixed age and BMI, the OLS fit gives two intervals.

- **Mean-response interval**: estimates the average SBP of 55-year-olds with BMI 30.
- **Prediction interval**: estimates a range for one new patient's SBP at that age and BMI. Person-to-person variation widens it.

![At age 55 the mean-response band (blue) is far narrower than the prediction band (orange): the BMI 30 patient's 147.2 has a mean interval of 144.3 to 150.2 and a prediction interval of 131.4 to 163.0.](media/ols_intervals.png)

### Reference Card: OLS Prediction Intervals

| Method | Purpose & arguments | Typical output |
| --- | --- | --- |
| `results.get_prediction(new_rows).summary_frame(alpha=0.05)` | Intervals for new rows: `mean`, `mean_ci_lower`, `mean_ci_upper` (mean response) and `obs_ci_lower`, `obs_ci_upper` (individual prediction). | DataFrame |

### Code Snippet: A New-Patient Interval

`new_patient` has one row with age 55 and BMI 30.

```python
display(results.get_prediction(new_patient).summary_frame(alpha=0.05))
```

The values below are rounded to one decimal place.

|  | mean | mean_se | mean_ci_lower | mean_ci_upper | obs_ci_lower | obs_ci_upper |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 147.2 | 1.5 | 144.3 | 150.2 | 131.4 | 163.0 |

# Prediction: Features, Targets, and Honest Splits

The 131.4 to 163.0 mmHg prediction interval has never been checked against a patient outside the fit. To forecast next-visit SBP, check which measurements will be available when the forecast runs.

## Feature Availability

- **Features** (`X`): input columns such as age, BMI, and today’s SBP.
- **Target** (`y`): the outcome to predict. **Target time** is when it is measured.
- **Prediction unit**: what receives one prediction, such as a visit. **Prediction time** is when that prediction is made.
- **Leakage**: using information unavailable at prediction time, such as a result reported after discharge.

At visit end, use only features where `hours_after_visit <= 0`. A lab drawn during the visit can still arrive too late.

![Candidate features placed by when they become known: age and sbp_today by the end of the visit (keep), a1c_result 24 hours later (leakage), and the target, sbp_next_visit, 168 hours later.](media/leakage_timeline.png)

![xkcd 2169: Predictive Models. Autocomplete trained on other users' messages gives away the secret meeting; models leak information in ways nobody planned.](media/xkcd_2169.png)

## Training, Validation, and Test Rows

To estimate performance honestly, give rows three roles:

- **Training set**: fits the model.
- **Validation set**: compares candidate models and settings.
- **Test set**: opened once, after the choice is frozen, to report final performance.

**Overfitting** occurs when extra flexibility captures details peculiar to the training rows. A flexible model earns its added complexity when it improves the chosen measure on new rows.

- **Variance**: sensitivity to the training sample. Overfitting resembles memorizing practice-exam answers: practice scores rise while new questions remain difficult.
- **Underfitting** (high **bias**): the model misses a pattern even in training. Compare both errors before adding flexibility.

![Curves fit to 30 diabetes patients' progression against BMI and scored on 402 others in the same BMI range: degree 0 underfits (train mean absolute error, MAE, 64, validation 68), degree 1 fits (52, 53), and degree 10 overfits (45, 82).](media/overfit_polynomial.png)

- Independent rows with no time order: split at random (`train_test_split`, in the next topic).
- A model that will predict the _future_: split into chronological blocks of target times.

<callout icon="⚠️" color="yellow_bg">
	## Split on the target time, not the visit date
	Assign each row by when its **target** is measured: the Feb 8 visit predicts SBP measured on Feb 15, so it belongs to validation. Splitting on the visit date puts outcomes from the validation weeks into training.
</callout>

Fit only on labels available by the first validation forecast. Choose the winner only with labels available by the first test forecast.

![Home SBP forecasts for 30 patients. Of 120 training labels, 91 arrive by the first validation forecast on Feb 2 at 01:58. Of 60 validation labels, 31 arrive by the first test forecast on Feb 16 at 00:04. Open circles mark the 29 late labels at each cutoff.](media/target_time_split.png)

### Reference Card: Splitting on Target Time

- `df['visit_date'] + pd.Timedelta(days=7)`: Target time when the forecast horizon is exactly seven days.
- `df[df['target_date'] < cutoff]`, `df[(df['target_date'] >= start) & (df['target_date'] < end)]`: Rows whose target falls before a cutoff, or inside one period.
- `df['target_utc'] < pd.Timestamp('2024-01-01', tz='America/Chicago')`: Compare UTC target times with Chicago midnight (06:00 UTC on January 1).
- `train[train['target_date'] <= first_validation_forecast]`: Fit only on labels available by the first validation forecast. If a label arrives after measurement, compare its arrival time instead.

### Code Snippet: A Chronological Split

The timeline’s validation period covers target times from February 9 up to February 23. Each label arrives at its target time.

```python
valid = readings[readings['target_time'].between('2026-02-09', '2026-02-23', inclusive='left')]
selection = valid[valid['target_time'] <= first_test_forecast]
len(valid), len(selection)  # (60, 31)
```

Only 31 of the 60 validation outcomes were known when the first test forecast was due.

![xkcd 1122: Electoral Precedent. Each rule fits every past election until the next one breaks it, like an overfit model meeting new rows.](media/xkcd_1122.png)

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo1_statistical_modeling.ipynb)

# scikit-learn: One Pattern for Every Model

A scikit-learn **estimator** learns from training features `X` and outcomes `y` with `fit()`. Like a lab analyzer calibrated against known standards, the fitted model can then take new samples. Pass only their features to `predict()`.

## Fitting and Predicting

`LinearRegression` fits the same least-squares line as `statsmodels`. Its estimator omits standard errors, p-values, and residual diagnostics.

![`LinearRegression().fit()` on the 45 training patients learns sbp = 80.9 + 0.59 * age + 1.09 * bmi; `predict()` then gives 3 new patients 153.3, 136.1, and 149.2 mmHg from age and BMI alone.](media/estimator_pattern.png)

### Reference Card: The Estimator Workflow

| Function / method | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `train_test_split(X, y, test_size=0.2, random_state=42)` | Split independent rows at random (`sklearn.model_selection`). Call it twice for train, validation, and test. Use `stratify=y` to preserve class proportions in a classification split. | `X_train, X_test, y_train, y_test` |
| `model.fit(X, y)` | Learn parameters from features and targets. | The fitted estimator (`model`) |
| `model.predict(X)` | Generate predictions for new rows. | NumPy array |

## Baselines

A **baseline** gives candidates a prediction to beat. The training mean is a baseline for patient SBP. **Persistence** predicts the last known measurement again, such as this week's CO₂ for next week.

### Reference Card: Baselines

- `DummyRegressor(strategy='mean')`: Predict the training mean for every row.
- `df.groupby('patient_id')['sbp'].shift(1)`: Each patient's previous reading in time order, `NaN` on their first row.

![xkcd 2899: Goodhart's Law. A metric that becomes a target stops measuring anything, so choose the metric before comparing models and never tune against the test score.](media/xkcd_2899.png)

## Measuring Prediction Error

A **metric** measures the error that matters for the task. Compare the baseline and candidates on the same validation rows. Validation residuals show the direction and size of the misses.

![A linear model's predictions for 89 validation diabetes patients: left, predicted against actual, flatter than the dashed perfect line; right, residuals centered 14.2 points above 0.](media/validation_diagnostics.png)

### Reference Card: `sklearn.metrics`

| Metric | Question it answers | Function | Typical output |
| --- | --- | --- | --- |
| **MAE** (mean absolute error) | Average size of a miss | `mean_absolute_error(y_true, y_pred)` | Target units (mmHg); 0 is perfect |
| **RMSE** (root mean squared error) | Like MAE, but big misses count extra | `np.sqrt(mean_squared_error(y_true, y_pred))` | Target units; always >= MAE |
| **R²** | How much better than predicting the mean of these rows? | `r2_score(y_true, y_pred)` | 1 is perfect; 0 ties the mean; **negative is worse than the mean** |

### Code Snippet: Comparing on Validation Rows

The mean baseline and the fitted `LinearRegression`, `model`, predict SBP for the same 15 validation patients in `X_valid`.

```python
baseline = DummyRegressor(strategy='mean').fit(X_train, y_train)
mean_absolute_error(y_valid, baseline.predict(X_valid))  # 11.73 mmHg, rounded
mean_absolute_error(y_valid, model.predict(X_valid))  # 7.20 mmHg, rounded
```

## Cyclic Time Features

- A linear model gives the hour number one slope, so midnight and 23:00 sit 23 apart. On a clock they are neighbors.
- Sine and cosine put both hours on a clock face, preserving their spacing across midnight.

![Hours 0, 1, 12, and 23: as plain numbers 23 and 0 sit 23 apart; on the (hour_cos, hour_sin) circle, 23, 0, and 1 are neighbors 0.26 apart and 12 sits opposite.](media/cyclic_hours.png)

### Reference Card: Cyclic Time Features

| Expression | Purpose & arguments | Typical output |
| --- | --- | --- |
| `df['timestamp'].dt.hour` | Hour of day from a datetime column; `.dt.dayofyear` for the yearly cycle in the last row. | Integer Series |
| `np.sin(2 * np.pi * df['hour'] / 24)` | The hour's height on the clock face; `np.pi` is the constant π, and `np.sin()` works column-wise like `np.sqrt()`. | Float Series, -1 to 1 |
| `np.cos(2 * np.pi * df['hour'] / 24)` | Its side-to-side position. Pair it with the sine: either column alone gives two different hours the same value. | Float Series, -1 to 1 |
| `2 * np.pi * (df['dayofyear'] - 1) / 365.25` | Approximate the annual cycle with 365.25 days. Subtract 1 so January 1 starts at angle zero. | Float Series |

## Linear Models for Prediction

- **Regularization**: a penalty that shrinks coefficients and can reduce overfitting when features are many or correlated. It treats every coefficient alike, so scale features first (`StandardScaler`, below).
- **Ridge** (L2) penalizes the sum of squared coefficients.
- **Lasso** (L1) penalizes the sum of absolute values, which can set some fitted contributions to exactly zero.
- `alpha` sets the penalty's strength, trading variance for bias. Choose it on validation rows.

![Coefficients for 10 diabetes features on 264 scaled training patients as alpha grows: Ridge shrinks their overall size without setting any to exactly 0, and Lasso sets some to exactly 0, keeping 7 of 10 at alpha 2.](media/ridge_lasso_paths.png)

### Reference Card: Linear Estimators

| Class / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `LinearRegression()` | Fit an unregularized linear prediction model (`from sklearn.linear_model import LinearRegression, Ridge, Lasso`). | Estimator |
| `Ridge(alpha=...)` | Fit a linear model with an L2 coefficient penalty; larger `alpha` shrinks more. | Estimator |
| `Lasso(alpha=...)` | Fit a linear model with an L1 penalty that may set coefficients to zero. | Estimator |
| `model.coef_` / `model.intercept_` | Read fitted slopes and intercept after `.fit(...)`. | Array / float |

## Pipelines

- Fit preprocessing on the same training rows as the model.
- **Transformer**: a step that changes input columns. For example, `StandardScaler` subtracts each training mean and divides by the training standard deviation.
- **Pipeline**: bundles transformers and a model into one estimator:

```text
X_train --fit-->     [StandardScaler -> LinearRegression]   (learns scaling + coefficients)
X_valid --predict--> [same fitted steps]  --> predictions
```

### Reference Card: Pipelines

- `Pipeline([...])`: Chains named steps (`sklearn.pipeline`). During `fit()`, each transformer learns from training rows. During `predict()`, each transformer reuses what it learned.
- `pipeline.named_steps['model'].coef_`: Read the model step’s fitted coefficients.
- `ColumnTransformer([(name, steps, columns), ...])`: Sends different columns to different preprocessing steps (`from sklearn.compose import ColumnTransformer`).
- `SimpleImputer(strategy='median')`: Fills missing numbers with the training median; `strategy='most_frequent'` fills categories (`from sklearn.impute import SimpleImputer`).
- `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`: One 0/1 column per training category; an unseen category becomes all zeros instead of an error (`from sklearn.preprocessing import OneHotEncoder`).

### Code Snippet: A Linear Pipeline

```python
pipeline = Pipeline([('scale', StandardScaler()), ('model', LinearRegression())])
pipeline.fit(X_train, y_train).predict(X_valid[:3]).round(1)  # [153.3, 136.1, 149.2] mmHg
```

![`display(model)` in Jupyter draws the fitted mixed-column model: 2 numeric features pass SimpleImputer and StandardScaler, 1 categorical feature passes SimpleImputer and OneHotEncoder to become 2, and all 4 feed Ridge.](media/sklearn_pipeline_diagram.png)

### Code Snippet: Variation with Mixed Numeric and Categorical Columns

`numeric` fills missing values with the training median and scales the columns. `categorical` fills missing sites with the training mode and encodes the two known sites.

```python
preprocess = ColumnTransformer([('numeric', numeric, ['age', 'ldl']),
                                ('categorical', categorical, ['site'])])
model = Pipeline([('preprocess', preprocess), ('model', Ridge())])
model.fit(clinic_train, clinic_sbp).predict(clinic_valid).shape  # (2,), one SBP prediction per patient
```

## Cross-Validation

One validation group gives one estimate of error. **Cross-validation** fits a fresh model for each split, called a **fold**, then averages the validation scores.

For 12 weekly forecasts, each fold trains on earlier weeks. The one-row gap, a week here, lets the last training label arrive before validation starts.

| Fold | Fit on weeks | Gap week | Score on weeks |
| --- | --- | --- | --- |
| 1 | 1 to 2 | 3 | 4 to 6 |
| 2 | 1 to 5 | 6 | 7 to 9 |
| 3 | 1 to 8 | 9 | 10 to 12 |

### Reference Card: Choosing a Splitter

Import splitters and `cross_val_score` from `sklearn.model_selection`. Pass the splitter as `cv=`.

- `KFold(n_splits=5, shuffle=True, random_state=42)`: Independent rows, one per patient; `cv=5` uses an unshuffled `KFold` for regressors.
- `StratifiedKFold(...)`: Same arguments, for a yes/no target; each fold keeps the overall readmission rate. `cv=5` uses it for classifiers.
- `GroupKFold(n_splits=5)`, with `groups=df['patient_id']` in `cross_val_score`: Several rows per patient; each patient stays in one fold, so the score describes new patients.
- `TimeSeriesSplit(n_splits=3)`: Sort equally spaced forecasts by prediction time. Fit on earlier rows in each split.

`cross_val_score(model, X, y, cv=splitter, scoring=...)` fits a fresh copy for each split and returns one score per split.

### Code Snippet: Cross-Validation Over Time

`dev` has one row per week, and each row predicts the following week’s SBP. `gap` counts rows, so `gap=1` is one week here.

```python
dev = dev.sort_values('visit_date')
cv = TimeSeriesSplit(n_splits=3, gap=1)
scores = cross_val_score(LinearRegression(), dev[['sbp_today']], dev['sbp_next_visit'],
                         cv=cv, scoring='neg_mean_absolute_error')
-scores  # one MAE per validation fold, in mmHg
```

`dev` contains only training and validation weeks. scikit-learn negates MAE because its scorers treat larger scores as better.

## Permutation Importance: What Does the Model Rely On?

**Permutation importance** measures how much a fitted model relies on one feature. Scramble one lab value across patient charts, keep the other columns in place, then measure the increase in validation error. Correlated features can substitute for each other, hiding reliance on either one. A large increase describes the model's behavior, not the effect of changing a patient's lab value.

![Shuffling bmi or ltg raises a Lasso's validation MAE by about 10.5 points, bp by 3.79, and hdl by 2.90; age, ldl, and tch add 0.00 because the Lasso set them to 0.](media/permutation_importance.png)

### Reference Card: `permutation_importance`

`permutation_importance(estimator, X, y, scoring=..., n_repeats=10, random_state=...)` shuffles each column of `X` `n_repeats` times and records how much the score drops (`from sklearn.inspection import permutation_importance`).

Returns an object whose `importances_mean` and `importances_std` hold one value per column.

### Code Snippet: Permutation Importance on Validation Rows

```python
result = permutation_importance(pipeline, X_valid, y_valid, scoring='neg_mean_absolute_error',
                                n_repeats=10, random_state=42)
result.importances_mean.round(2)  # [4.32, 1.31] mmHg for age and BMI
```

## Freeze, Then Test Once

- **Freeze** the features, preprocessing, and settings of the winner validation picks.
- Keep the training fit or refit with the same settings on eligible training and validation rows. For forecasts, both selection and refitting use labels available by the first test prediction.
- Score the test rows once with the chosen metric. Changing the model after reading that score turns the test rows into validation rows.

![Four models predict one-year diabetes progression on the same validation patients. Lasso has the lowest mean absolute error (42.45 points). Its settings are frozen before refitting and scoring the separate test patients (42.84 points).](media/freeze_test_once.png)

### Reference Card: Freezing and the Final Test

- `model.get_params(deep=False)`: The settings the model was created with; record them, and fix any `random_state`.
- `train_valid = pd.concat([train, valid])`: Combine eligible development rows for an optional final fit. For forecasts, include only labels available by the first test prediction.
- `final.fit(train_valid[features], train_valid[target])`: Refit the selected pipeline with the recorded settings.
- `final.predict(test[features])`: Score these predictions once with the chosen measure.

!["I'm not an ambi-turner. I can't turn left. I can't turn right. But I CAN fit, predict, and score!"](media/really_really__really_ridiculously_good_looking.jpg)

# LIVE DEMO!

[Open Demo 2 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo2_sklearn_prediction.ipynb)

# Classification: From Scores to Decisions

A regression forecast above 200 can flag diabetes progression for review. **Classification** predicts the category directly. For a binary outcome, a classifier scores each row for the positive class. The decision rule turns those scores into labels.

## Logistic Regression

**Logistic regression** converts a weighted sum of features to a probability between 0 and 1. At a **threshold** of 0.5, scores of 0.6, 0.9, and 0.8 all receive a positive label. Ranking the same scores puts 0.9 and 0.8 first.

![Logistic regression's S-shaped curve turns a weighted sum of 0.94 into probability 0.72, which is above the 0.5 threshold, so the patient is flagged 1.](media/logistic_threshold.png)

### Reference Card: Logistic Regression

| Class / attribute | Purpose & arguments | Typical output |
| --- | --- | --- |
| `LogisticRegression(max_iter=1000)` | Linear model for yes/no targets (`from sklearn.linear_model import LogisticRegression`); `predict` gives 0/1. `predict_proba(X)` returns one column per class, and `predict_proba(X)[:, 1]` is P(class 1), the probability used for flags and thresholds. | Estimator / 2-D array |
| `model.coef_` / `model.intercept_` | Read the fitted weights and intercept for the score. | 2-D array / 1-element array |

## Measuring Classification Error

A **confusion matrix** counts true positives (TP, correct flags), false positives (FP, false alarms), false negatives (FN, missed cases), and true negatives (TN, correct negatives). Lower thresholds can catch more cases and raise more false alarms. **Recall** is the share of all positives caught. Choose the threshold on validation data.

An **ROC curve** plots recall against the **false-positive rate** (the fraction of negatives flagged) across thresholds. Its area, **ROC AUC**, measures how often a positive outranks a negative. For rare outcomes, also examine **average precision**. **Calibration** asks whether about 30% of patients assigned 30% risk have the outcome.

![Lasso predictions for 89 validation patients as a flag for diabetes progression above 200: TN 55, FP 5, FN 17, TP 12, so recall is 12 / 29 = 0.414 and precision is 12 / 17 = 0.706.](media/confusion_matrix.png)

![A logistic regression flagging progression above 200 on the same 89 patients, at every threshold: the ROC curve passes through threshold 0.5 (recall 0.52) and 0.2 (recall 0.79) for an AUC of 0.850, and the precision-recall curve gives an average precision of 0.753 against 0.326 for a random ranking.](media/roc_pr_curves.png)

For a fixed number of flags, compare recall against a baseline allowed the same number of flags.

### Reference Card: Classification Metrics

| Metric | Question it answers | Function | Typical output |
| --- | --- | --- | --- |
| **Accuracy** | What fraction of predictions were right? (TP + TN) / all | `accuracy_score(y_true, y_pred)` | 0 to 1 |
| **Precision** | Of the patients we flagged, how many were readmitted? TP / (TP + FP) | `precision_score(y_true, y_pred, zero_division=0)` | 0 to 1; `zero_division=0` returns 0 without a warning when nothing is flagged |
| **Recall** | Of the readmitted patients, how many did we flag? TP / (TP + FN) | `recall_score(y_true, y_pred)` | 0 to 1 |
| **ROC AUC** (binary) | How well do scores rank positives above negatives? | `roc_auc_score(y_true, y_score)` | 0.5 random, 1 perfect. Use probabilities or decision scores for a finer ranking than 0/1 flags. |
| **Average precision** | How precise is the list, averaged over recall levels? | `average_precision_score(y_true, probability)` | 0 to 1; random scores the positive rate |
| Confusion matrix | How many of each outcome? | `confusion_matrix(y_true, y_pred)` | 2x2 array `[[TN, FP], [FN, TP]]` |

### Code Snippet: Accuracy Hides Missed Readmissions

```python
confusion_matrix(readmitted, flagged)  # [[4, 1], [2, 1]]
```

Accuracy is 5/8, identical to predicting nobody returns. The flag catches 1/3 of readmissions. Precision is 1/2 because one of two flagged patients returned.

![xkcd 534: Genetic Algorithms. A score can improve while an unmeasured consequence gets much worse; include the costs that matter.](media/xkcd_534.png)

# Trees and Forests

An additive logistic model gives blood pressure the same weight at every age. A tree can learn a different blood pressure cutoff for each BMI group.

- **Decision tree**: predicts by asking yes/no questions, such as a blood pressure cutoff after a BMI split. A final group, or **leaf**, predicts its training outcomes’ mean for regression. For classification it estimates class probabilities from training proportions and predicts the most common class.
- A few different training patients can shift the cutoffs.

![A depth-3 regression tree for diabetes progression first asks bmi <= 27.2, then splits on BMI and BP but never age; leaf means run from 101.5 to 268.5, and one leaf holds a single patient.](media/decision_tree.png)

## From One Tree to a Forest

- **Random forest**: averages trees fitted to bootstrap samples. For classification, each split considers a random subset of features and the forest averages the trees’ class probabilities.
- **Ensemble**: several models combined into one prediction. Averaging trees reduces sensitivity to any one training sample.
- Forests capture curves and interactions without scaling. Encode categorical text columns before fitting.

![Decision tree: one model, one prediction. Random forest: trees trained in parallel, predictions averaged. XGBoost: trees trained in sequence, each fit to the previous error.](media/trees.webp)

### Reference Card: Random Forests

- `RandomForestClassifier(n_estimators=100, min_samples_leaf=3)`: Build 100 trees with at least three training rows per leaf. `RandomForestRegressor` predicts a numeric outcome.
- `n_jobs=-1`: Build trees on all CPU cores at once.
- `forest.feature_importances_`: Each feature’s share of the reduction in **impurity** (how mixed the training labels are). Correlated features can divide the credit.

### Code Snippet: Random-Forest Classification

The forest and logistic regression use 30 cell-nucleus measurements, 341 training biopsies and the same 114 validation biopsies. Stratifying by diagnosis keeps 37% malignant in each split. Malignancy is coded as 1.

```python
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print(round(accuracy_score(y_valid, model.predict(X_valid)), 4))  # 0.9737: 111 of 114

importance = pd.Series(model.feature_importances_, index=X_train.columns, name='importance')
display(importance.nlargest(1).round(3))
```

The most influential split variable is `worst concave points` (importance 0.140). Correlated measurements such as area and perimeter can divide the credit.

![xkcd 1885: Ensemble Model. Many slightly different runs give a spread of outcomes, like a forest's trees fit on resampled rows, though some members are stranger than others.](media/xkcd_1885.png)

# Gradient Boosting: Correcting Earlier Predictions

A forest averages trees fitted independently. **Gradient boosting** builds trees in sequence. Each new tree learns a correction to the current ensemble's predictions.

## How Boosting Learns

- **Hyperparameter**: a setting you choose before fitting, such as the number of trees, depth, or learning rate; the model does not learn it.
- **Learning rate**: fraction of each new tree’s correction added to the current prediction.
- **Loss functions** measure the error fitting tries to reduce. For classification, log loss penalizes confident wrong probabilities.

| Current prediction | New tree’s correction | Learning rate | Updated prediction |
| ---: | ---: | ---: | ---: |
| 5.0 | +0.4 | 0.1 | 5.04 |
| 7.0 | −0.1 | 0.1 | 6.99 |

![Depth-1 boosted trees with learning rate 0.1 move from the mean, 152.1, toward the BMI trend in small steps: training MAE is 64.1 after 1 tree, 56.5 after 10, and 50.1 after 100.](media/boosting_stages.png)

## `XGBoost` Basics

- **XGBoost** (Extreme Gradient Boosting): fits boosted trees through the scikit-learn estimator interface.
- **Early stopping**: ends training when validation performance stops improving.

![XGBoost's validation log loss on biopsy data is lowest after 55 trees (0.1168). Training stops after 65 trees of a 500-tree budget. The plot numbers rounds starting at 0.](media/xgboost_early_stopping.png)

### Reference Card: XGBoost

- `XGBClassifier(early_stopping_rounds=10)`: Allow ten rounds without improvement. Use `XGBRegressor` for a numeric outcome.
- `model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])`: Monitor the validation loss after each new tree.
- `model.evals_result()['validation_0']['logloss']`: Return the loss values plotted above.
- `model.best_iteration`: The round with the lowest validation loss, counting from 0.

### Reference Card: XGBoost Hyperparameters

| Parameter | What it controls | Starting choice and tradeoff |
| --- | --- | --- |
| `n_estimators` | Boosting rounds | Try 50 to 200; more rounds give more opportunity to fit and overfit |
| `max_depth` | Depth of each tree | Try 3 to 6; deeper trees capture more complexity and can memorize |
| `learning_rate` | Share of each tree's correction added | Try 0.01 to 0.3; smaller steps usually need more rounds |
| `subsample` | Fraction of training rows each tree sees | Try 0.8 to 1.0; sampling can reduce overfitting, but too few rows lose signal |
| `colsample_bytree` | Fraction of features each tree sees | Try 0.8 to 1.0; sampling makes trees less alike, but can omit useful features |

### Code Snippet: XGBoost with Early Stopping

```python
model = XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.1,
                      subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=10, random_state=42)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
print(model.best_iteration + 1)  # 55 trees at the lowest validation loss
```

![It's all about family: a boosted ensemble is a family of trees, each one covering for the last one's mistakes](media/fast_furious_family.jpg)

# Neural Networks for Classification

- Logistic regression learns one weighted combination of the inputs. A **neural network** can learn several combinations in a **layer** and combine their outputs in another layer.
- Each **neuron** adds up weighted inputs and an intercept. An **activation function** bends that relationship so the network can learn patterns one linear score misses.
- “Deep” refers to multiple layers. Learning new features from earlier layers is called **representation learning**.

## How a Network Learns

- **ReLU**: keeps positive values and turns negatives into 0.
- **Sigmoid**: maps a number to a score between 0 and 1. Here the score estimates the probability of malignancy.
- **Hidden layers**: the layers between the input and the output; every unit feeds every unit in the next layer.

![The biopsy network: 30 measurements feed 64 ReLU units, then 32 ReLU units, then one sigmoid unit that outputs P(malignant); right, the two activation functions.](media/neural_network.png)

- Training repeats one loop: predict, measure the loss (`binary_crossentropy` for yes/no targets), and let the **optimizer** (such as Adam) nudge every weight to reduce it.
- **Epoch**: one pass through the training rows, processed in **batches** of, say, 32.

If training loss keeps falling after validation loss rises, later epochs are overfitting.

![A 64-32 network's training loss keeps falling, while its validation loss bottoms out at 0.0726 at epoch 20 and creeps up to 0.0903 by epoch 50.](media/keras_loss_curves.png)

## `TensorFlow`/`Keras`: The High-Level Approach

- **Keras** (`tf.keras`): TensorFlow's high-level interface: stack layers, `compile()` with a loss and an optimizer, then `fit()` and `predict()` much like `scikit-learn`.

### Reference Card: `tf.keras`

| Method / class | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `import tensorflow as tf`, `from tensorflow import keras` | Load TensorFlow and its Keras interface under the names this card uses. | `tf`, `keras` |
| `keras.utils.set_random_seed(42)` | Seed Python, NumPy, and TensorFlow at once; pair it with `tf.config.experimental.enable_op_determinism()` to repeat a run in the same software and hardware environment. | None |
| `keras.Sequential([...])` | Build a linear stack of layers. | Keras model |
| `keras.layers.Input(shape=(n_features,))` | Declare the input width as the first item in `Sequential`. | Input placeholder |
| `keras.layers.Dense(units, activation=...)` | Add a fully connected layer. | Layer |
| `model.count_params()` | Total number of weights. | Integer |
| `model.compile(optimizer, loss, metrics)` | Configure optimization, loss, and reported metrics. | None; configures the model in place |
| `model.fit(X_train, y_train, epochs=..., batch_size=..., validation_data=(X_valid, y_valid))` | Train for epochs, reporting validation loss and metrics after each. | `History` object |
| `history.history` | Per-epoch values such as `loss`, `val_loss`, `accuracy`, `val_accuracy`. | dict of lists |
| `model.predict(X)` | Generate predictions; with a sigmoid output these are estimated probabilities, so `(model.predict(X) > 0.5).astype(int).flatten()` gives 0/1 labels. | NumPy array |

### Code Snippet: A Small Keras Classifier

The 30 biopsy measurements use training means and standard deviations. This network learns two hidden layers before estimating one probability per biopsy.

```python
model = keras.Sequential([
    keras.layers.Input(shape=(30,)),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid'),
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.count_params()  # 4,097 trainable weights and intercepts
```

![At a 0.5 cutoff on the 114 validation biopsies used in the classifier snippets, logistic regression, the forest, and the 64-32 network each classify 111 correctly, and early-stopped XGBoost 108. The majority-class baseline gets 71 right.](media/model_comparison.png)

![xkcd 2173: Trained a Neural Net. Do the task by hand and you can technically say you trained a neural net to do it.](media/xkcd_2173.png)

# Comparing Model Families

A teaching lab has 38 review slots and wants as many malignant cases as possible in them. On a separate validation split of 114 cases, give each method 38 slots and count how many of the 43 malignant cases it catches.

| Ranking | Malignant cases in the first 38 | Malignant cases left for later |
| --- | ---: | ---: |
| Largest mean radius first | 35 | 8 |
| Logistic regression | 38 | 5 |
| Forest, XGBoost or Keras | 38 each | 5 each |

Logistic regression fills all 38 slots with malignant cases. The other fitted rankings tie with it at 38, so the lab freezes the simplest, logistic regression, for testing.

![xkcd 2400: Statistics. When the data are good enough, the answer is obvious without any statistics; better data settles what no model choice can.](media/xkcd_2400.png)

# LIVE DEMO!

[Open Demo 3 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo3_trees_boosting_networks.ipynb)
