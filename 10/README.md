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

![xkcd 1838: Machine Learning. Stirring the pile until the answers look right is not checking them.](media/xkcd_1838.png)

<callout icon="🧭" color="blue_bg">
	# This Lecture
	## Covers
	- **Choosing a tool**: match the question and the data to `statsmodels`, `scikit-learn`, boosting, or deep learning.
	- **Statistical modeling**: fit OLS with `statsmodels` and read its coefficients, intervals, and residuals.
	- **Honest evaluation**: keep leakage out, split on target time, compare candidates on validation rows, and test once.
	- **Machine learning with `scikit-learn`**: baselines, pipelines, regularization, and classification metrics.
	- **Flexible models**: random forests, XGBoost, and a Keras network, compared on shared cross-validation folds.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 12.1 to 12.4.
	## Enables
	- Estimate the association between BMI and disease progression in diabetes records with `statsmodels`.
	- Split weekly CO₂ forecasts by target time and check which labels were available.
	- Compare predictions with persistence on the same CO₂ validation weeks.
	- Read a confusion matrix to count the misses and false alarms at a given threshold.
	- Compare logistic regression, a forest, and XGBoost on the same cross-validation folds.
</callout>

![Choosing a statistical test by outcome and exposure](media/Flowchart_WST.jpg)

<pdf src="media/statistical-tests.pdf">What statistical test should I do?</pdf>

# From the Trenches

[Nature: lifting weights reduces muscle loss from obesity drugs](https://www.nature.com/articles/d41586-026-03751-3)

[Micromorts: how likely is this to kill you? Sourced death risks for flights, jobs, sports, and surgery](https://hugo0.com/micromorts)

[Advent of Code 2026: daily programming puzzles through December](https://adventofcode.com)

# The Modeling Ecosystem

A **model** relates inputs to an outcome. A line through countries’ smoking and lung cancer rates describes countries. A forecast for one patient needs evidence from comparable patients.

| Question | Example | Judge it by |
| --- | --- | --- |
| **Inference**: how are the variables related? | Is body mass index (BMI) associated with systolic blood pressure (SBP) at the same age? | Coefficients and their uncertainty |
| **Prediction**: what will the outcome be? | What will this patient's SBP be next visit? | Error on held-out rows |

![Tufte, _The Visual Display of Quantitative Information_, p. 47: lung-cancer deaths against cigarettes per person in 11 countries.](media/tufte_lung_cancer_cigarettes.png)

## Choosing a Tool

| Tool | Use it when | Example |
| --- | --- | --- |
| `statsmodels` | The question is inference: coefficients, intervals, p-values | SBP difference per BMI unit at the same age |
| `scikit-learn` | The question is prediction from a table; one `fit`/`predict` pattern covers every model | Next week's CO₂ reading |
| `XGBoost` | Tabular data with curves and interactions, where accuracy matters most | Which biopsies are malignant |
| `TensorFlow`/`Keras` | Images, text, audio, or millions of rows | Reading chest X-rays |

![Flexible models tend to predict better and explain less.](media/interpretability_tradeoff.webp)

```mermaid
flowchart TD
    A[What is the question?] --> B{Need coefficients<br/>with uncertainty?}
    B -->|Yes| C[statsmodels]
    B -->|No| D{What kind of data?}
    D -->|Images, text, audio| E[Deep learning<br/>TensorFlow/Keras, PyTorch]
    D -->|Table of rows| F{How much data?}
    F -->|Thousands of rows| G[scikit-learn<br/>linear models, random forest]
    F -->|Large, or accuracy first| H[XGBoost<br/>LightGBM, CatBoost]
```

Start with the simplest model that answers the question. Add flexibility only when it improves the score on rows the model has not seen.

# Statistical Modeling with `statsmodels`

`statsmodels` fits models for inference: coefficients with standard errors, confidence intervals, p-values, and diagnostics. **Linear regression** estimates a numeric outcome from a weighted sum of predictors. In the simulated clinic records, it estimates how average SBP differs with BMI among patients of the same age.

> _But why male models?_ - Derek Zoolander

## Linear Regression by Least Squares

- **Fitted value**: estimated average SBP at this patient’s age and BMI.
- **Intercept**: fitted SBP when age and BMI both equal zero.
- **Coefficient**: fitted difference in SBP per unit of one predictor, holding the others fixed.
- **Residual**: observed minus fitted SBP. **Ordinary least squares (OLS)** minimizes the sum of squared residuals.

![OLS measures each miss vertically, as observed minus fitted.](media/ols_residuals.png)

### Reference Card: `statsmodels`

- `import statsmodels.formula.api as smf`: The formula interface; `import statsmodels.api as sm` is the array interface.
- `smf.ols('sbp ~ age + bmi', data=df)`: OLS from a **formula**, where `~` means "is modeled by" and `+` adds a predictor; includes an intercept.
- `sm.OLS(y, sm.add_constant(X))`: The same model from arrays; `add_constant` adds the intercept.
- `C(site)`: In a formula, treat a column as categorical, with one coefficient per non-reference level.
- `I(age ** 2)`, `np.log(age)`, `age * bmi`: In a formula, a squared term, a log, or an interaction (`age`, `bmi`, and `age:bmi`).
- `smf.ols(...).fit()`: Estimate the coefficients and return a results object.

### Reference Card: OLS Results

`results = smf.ols('sbp ~ age + bmi', data=clinic).fit()` holds everything the fit estimated:

- `results.summary()`: Coefficients, uncertainty, and fit statistics in one printed table.
- `results.params`: Intercept and coefficients by term.
- `results.bse`: Standard error of each coefficient.
- `results.conf_int(alpha=0.05)`: 95% confidence bounds in columns `0` and `1`.
- `results.pvalues`: p-value testing "this coefficient is 0".
- `results.rsquared`: Share of the outcome's variation explained, 0 to 1.
- `results.nobs`: Number of rows used.
- `results.fittedvalues`, `results.resid`: Fitted value and residual for each row.

![The clinic fit's `results.summary()`, with the parts this lecture reads boxed.](media/ols_summary.png)

### Code Snippet: OLS with the Formula API

`clinic` holds 60 simulated patients' `age`, `bmi`, and `sbp`, generated with true slopes of 0.5 mmHg per year of age and 0.8 mmHg per kg/m² of BMI.

```python
results = smf.ols('sbp ~ age + bmi', data=clinic).fit()
results.params.round(2)
```

```text
Intercept    75.21
age           0.66
bmi           1.19
dtype: float64
```

<callout icon="⚠️" color="yellow_bg">
	## Check `results.nobs` after every fit
	`statsmodels` silently drops rows with a missing value in the formula's columns. Compare `results.nobs` with `len(clinic)`.
</callout>

The BMI coefficient estimates 1.19 mmHg higher average SBP per BMI unit among patients of the same age. **Association** describes how variables vary together. **Causation** asks what would happen under an intervention, such as lowering BMI. Patients of the same age can differ in other ways that affect SBP.

![xkcd 552: Correlation. Correlation does not imply causation, but it waggles its eyebrows suggestively.](media/xkcd_552.png)

## Uncertainty in the Coefficients

How much might the BMI estimate change in another sample of patients?

- **Standard error**: estimated sample-to-sample variation in the fitted coefficient.
- **95% confidence interval**: a range computed so that about 95% of such intervals, across repeated samples, cover the true coefficient.
- **P-value**: how often an estimate at least this extreme would occur if the true slope were zero.
- **Multiple comparisons**: with 20 tests of true-zero effects, at least one gives p < 0.05 about 64% of the time.

### Code Snippet: Coefficient Uncertainty

```python
results.conf_int().round(2)
```

```text
               0      1
Intercept  54.83  95.59
age         0.48   0.84
bmi         0.52   1.86
```

Holding BMI fixed, each extra year of age is associated with about 0.66 mmHg higher fitted SBP, 95% CI 0.48 to 0.84.

![xkcd 882: Significant. Test twenty jelly-bean colors and one looks significant by chance.](media/xkcd_882.png)

## Residuals

OLS intervals assume the residuals are independent with constant spread around zero. A **residuals-versus-fitted plot**, `results.fittedvalues` against `results.resid`, checks this:

- Shapeless cloud around zero: encouraging.
- Curve: the straight-line form is wrong; try `I(age ** 2)` or `np.log(age)`.
- Funnel: the spread is not constant, so the intervals are approximate.
- Repeated readings from one patient can violate independence even with a shapeless cloud.

![Residuals versus fitted values: a shapeless cloud (left) and a missed curve (right).](media/ols_residuals_vs_fitted.png)

## Prediction Intervals

A fitted model also gives intervals for a new patient's age and BMI:

- **Mean-response interval**: estimates the average SBP of all 55-year-olds with BMI 30.
- **Prediction interval**: estimates a range for one new patient's SBP. Person-to-person variation makes it much wider.

![The prediction band is far wider than the mean-response band.](media/ols_intervals.png)

### Code Snippet: A New-Patient Interval

`new_patient` has one row with age 55 and BMI 30. In the result, `mean_ci_*` is the mean-response interval and `obs_ci_*` is the prediction interval.

```python
results.get_prediction(new_patient).summary_frame(alpha=0.05).round(1)
```

|  | mean | mean_se | mean_ci_lower | mean_ci_upper | obs_ci_lower | obs_ci_upper |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 147.2 | 1.5 | 144.3 | 150.2 | 131.4 | 163.0 |

## Other Statistical Models

### Reference Card: Which Model for Which Outcome

- `smf.logit('readmitted ~ age + bmi', data=df)`: **Logistic regression** for a 0/1 outcome such as readmission.
- `smf.poisson('visits ~ age', data=df)`: **Poisson regression** for event counts, such as visits per year.
- `smf.mixedlm('sbp ~ age', data=df, groups=df['patient_id'])`: **Mixed effects model** for repeated readings from each patient; `smf.gee(...)` fits **generalized estimating equations (GEE)**.
- `KaplanMeierFitter()`, `CoxPHFitter()` from `lifelines`: **Survival analysis** for time until an event.
- `ARIMA(series, order=(1, 0, 0))` from `statsmodels.tsa.arima.model`: **Time series** model where each value depends on earlier ones.

A statistical model beats machine learning when:

- The answer must be a coefficient with a confidence interval or p-value.
- Subject knowledge fixes the model's form.
- The sample is small.
- The question is a hypothesis test rather than a forecast.

# Honest Evaluation

A model's error on the rows it was fitted to understates its error on new rows. Honest evaluation holds rows back, uses only information available when each prediction is made, and opens the final test rows once.

## Training, Validation, and Test Rows

- **Training set**: fits the model.
- **Validation set**: compares candidate models and settings.
- **Test set**: opened once, after the choice is frozen, to report final performance.

**Overfitting** occurs when extra flexibility captures details peculiar to the training rows, like memorizing practice-exam answers: practice scores rise while new questions remain difficult. **Underfitting** misses a pattern even in training.

![Degree 0 underfits, degree 1 fits, and degree 10 overfits the training patients.](media/overfit_polynomial.png)

## Feature Availability

- **Features** (`X`): input columns such as age, BMI, and today’s SBP.
- **Target** (`y`): the outcome to predict. **Target time** is when it is measured.
- **Prediction time**: when the prediction is made, such as the end of a visit.
- **Leakage**: using information unavailable at prediction time, such as a result reported after discharge.

At visit end, use only features where `hours_after_visit <= 0`. A lab drawn during the visit can still arrive too late.

![Candidate features placed by when they become known.](media/leakage_timeline.png)

![xkcd 2169: Predictive Models. Autocomplete leaks the secret meeting; models leak in unplanned ways.](media/xkcd_2169.png)

## Splitting on Target Time

- Independent rows with no time order: split at random (`train_test_split`, in the next topic).
- A model that will predict the _future_: split into chronological blocks of target times.

<callout icon="⚠️" color="yellow_bg">
	## Split on the target time
	Assign each row by when its **target** is measured: the Feb 8 visit predicts SBP measured on Feb 15, so it belongs to validation. Splitting on the visit date puts outcomes from the validation weeks into training.
</callout>

Fit only on labels available by the first validation forecast. Choose the winner only with labels available by the first test forecast.

![Which training and validation labels arrive before each forecast cutoff.](media/target_time_split.png)

### Reference Card: Splitting on Target Time

- `df['visit_date'] + pd.Timedelta(days=7)`: Target time when the forecast horizon is exactly seven days.
- `df[df['target_date'] < cutoff]`: Rows whose target falls before a cutoff; combine two conditions with `&` for one period.
- `df['target_utc'] < pd.Timestamp('2024-01-01', tz='America/Chicago')`: Compare UTC targets with a local midnight; pandas compares the instants.
- `train[train['target_date'] <= first_validation_forecast]`: Keep labels available by the first validation forecast.

### Code Snippet: A Chronological Split

The validation period covers target times from February 9 up to February 23. Each label arrives at its target time.

```python
valid = readings[readings['target_time'].between('2026-02-09', '2026-02-23', inclusive='left')]
selection = valid[valid['target_time'] <= first_test_forecast]
len(valid), len(selection)  # (60, 31)
```

Only 31 of the 60 validation outcomes were known when the first test forecast was due.

![xkcd 1122: Electoral Precedent. Every rule fits past elections until the next one breaks it.](media/xkcd_1122.png)

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo1_statistical_modeling.ipynb)

# Machine Learning with `scikit-learn`

A scikit-learn **estimator** learns from training features `X` and outcomes `y` with `fit()`. Like a lab analyzer calibrated against known standards, the fitted model can then take new samples: pass only their features to `predict()`. Every model in this lecture, from linear regression to XGBoost, follows this pattern.

## Fitting and Predicting

`LinearRegression` fits the same least-squares line as `statsmodels` on the same rows, without standard errors or p-values.

```mermaid
flowchart LR
    A[Split rows] --> B[Fit pipeline on training rows]
    B --> C[Predict validation rows]
    C --> D[Score with the chosen metric]
    D -->|Try another setting| B
    D -->|Winner chosen| E[Freeze, then score test rows once]
```

![`fit()` learns coefficients from training patients; `predict()` applies them to new ones.](media/estimator_pattern.png)

### Reference Card: The Estimator Workflow

- `train_test_split(X, y, test_size=0.2, random_state=42)`: Random split of independent rows (`sklearn.model_selection`); call twice for three parts; `stratify=y` keeps class shares.
- `model.fit(X, y)`: Learn from features and targets; returns the fitted model.
- `model.predict(X)`: Predictions for new rows, as a NumPy array.

## Baselines and Error Metrics

A **baseline** gives candidates a prediction to beat. The training mean is a baseline for patient SBP. **Persistence** predicts the last known measurement again, such as this week's CO₂ for next week. A **metric** measures the error that matters for the task, on the same validation rows for every candidate.

![A linear model's validation predictions (left) and residuals (right); the dotted line marks their mean.](media/validation_diagnostics.png)

### Reference Card: Baselines and Metrics

- `DummyRegressor(strategy='mean')`: Predict the training mean for every row (`sklearn.dummy`).
- `df.groupby('patient_id')['sbp'].shift(1)`: Each patient's previous reading, `NaN` on their first row.
- `mean_absolute_error(y_true, y_pred)`: **MAE**, the average size of a miss, in target units.
- `np.sqrt(mean_squared_error(y_true, y_pred))`: **RMSE**; large misses count extra, so it is at least the MAE.
- `r2_score(y_true, y_pred)`: **R²**; 1 is perfect, 0 ties the mean of these rows, negative is worse.

![xkcd 2899: Goodhart's Law. A metric that becomes a target stops measuring anything.](media/xkcd_2899.png)

## Cyclic Time Features

- A linear model gives the hour number one slope, so midnight and 23:00 sit 23 apart. On a clock they are neighbors.
- Sine and cosine put both hours on a clock face, preserving their spacing across midnight.

![On the clock circle, hours 23 and 0 are neighbors.](media/cyclic_hours.png)

### Reference Card: Cyclic Time Features

- `np.sin(2 * np.pi * df['hour'] / 24)`, `np.cos(...)`: Position on the clock face, each from -1 to 1; use both.
- `2 * np.pi * value / cycle_length`: The angle for any cycle: 24 for hours, 360 for compass degrees, 365.25 or 366 for the day of the year minus 1.

## Pipelines

- Fit preprocessing on the same training rows as the model.
- **Transformer**: a step that changes input columns. For example, `StandardScaler` subtracts each training mean and divides by the training standard deviation.
- **Pipeline**: bundles transformers and a model into one estimator.

![`display(model)` draws the numeric and categorical branches feeding Ridge.](media/sklearn_pipeline_diagram.png)

### Reference Card: Pipelines

- `Pipeline([('scale', StandardScaler()), ('model', LinearRegression())])`: Named steps (`sklearn.pipeline`); transformers learn in `fit()` and reuse it in `predict()`.
- `SimpleImputer(strategy='median')`: Fill missing numbers with the training median; `'most_frequent'` for categories (`sklearn.impute`).
- `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`: One 0/1 column per category; unseen ones become all zeros.
- `ColumnTransformer([('numeric', numeric_steps, ['age', 'ldl']), ('categorical', categorical_steps, ['site'])])`: Different preprocessing per column group (`sklearn.compose`).
- `pipeline.named_steps['model'].coef_`: The model step’s fitted coefficients.

### Code Snippet: A Pipeline with Mixed Columns

`clinic_train` holds 45 clinic patients with blanks in `ldl` and `site`. `numeric` fills missing values with the training median and scales the columns. `categorical` fills missing sites with the training mode and encodes the two known sites.

```python
preprocess = ColumnTransformer([('numeric', numeric, ['age', 'ldl']),
                                ('categorical', categorical, ['site'])])
model = Pipeline([('preprocess', preprocess), ('model', Ridge())])
model.fit(clinic_train, clinic_train['sbp']).predict(clinic_valid).round(1)  # [152.2, 137.1] mmHg
```

## Regularization: Ridge and Lasso

- **Regularization**: a penalty that shrinks coefficients and can reduce overfitting when features are many or correlated. Scale features first, since the penalty treats every coefficient alike.
- **Ridge** (L2) penalizes the sum of squared coefficients.
- **Lasso** (L1) penalizes the sum of absolute values, which can set some coefficients to exactly zero.
- `alpha` sets the penalty's strength. Choose it on validation rows.

![As alpha grows, Ridge shrinks every coefficient and Lasso sets some to 0.](media/ridge_lasso_paths.png)

### Reference Card: Linear Estimators

- `LinearRegression()`: Unpenalized linear model (`sklearn.linear_model`).
- `Ridge(alpha=1.0)`, `Lasso(alpha=1.0)`: L2 or L1 penalty; larger `alpha` shrinks more.
- `model.coef_`, `model.intercept_`: Fitted slopes and intercept.

## Choosing and Freezing a Model

1. Choose the metric before seeing any results.
2. Fit every candidate on the same training rows and score it on the same validation rows.
3. **Freeze** the winner's features, preprocessing, and settings; `model.get_params(deep=False)` lists the settings.
4. Optionally refit with those settings on training plus validation rows. For forecasts, use only labels available by the first test prediction.
5. Score the test rows once. Changing the model after reading that score turns the test rows into validation rows.

![Compare on validation, freeze the winner, then score the test patients once.](media/freeze_test_once.png)

### Code Snippet: Comparing on Validation Rows

`models` maps four names to diabetes-progression candidates: a mean baseline and scaled linear, Ridge, and Lasso pipelines. All four see the same 264 training and 89 validation patients.

```python
valid_mae = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    valid_mae[name] = mean_absolute_error(y_valid, model.predict(X_valid))
pd.Series(valid_mae).round(2)
```

```text
mean baseline        64.13
linear regression    42.94
ridge (alpha=10)     42.62
lasso (alpha=2)      42.45
dtype: float64
```

The Lasso wins. Refit on training and validation rows, it scores an MAE of 42.84 on the 89 test patients.

## Cross-Validation

One validation split gives one score per model, and a different split could reorder them. **Cross-validation** divides the development rows (training plus validation) into k **folds**. It fits a fresh model k times, holding each fold out once, and reports a mean and spread. Use the same splitter for every candidate.

### Reference Card: Cross-Validation

Import these from `sklearn.model_selection`.

- `KFold(n_splits=5, shuffle=True, random_state=42)`: Five folds of independent rows.
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`: Each fold keeps the class rate.
- `GroupKFold(n_splits=5)`, with `groups=df['patient_id']`: Keeps each patient's rows in one fold.
- `TimeSeriesSplit(n_splits=3, gap=1)`: Rows sorted by time; each fold fits on earlier rows only.
- `cross_val_score(model, X, y, cv=splitter, scoring='neg_mean_absolute_error')`: One score per fold; scikit-learn negates errors so that larger is better.

### Code Snippet: Cross-Validated Comparison

The same four candidates, scored on five folds of the 353 development patients.

```python
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scores = {name: -cross_val_score(model, X_dev, y_dev, cv=cv, scoring='neg_mean_absolute_error')
          for name, model in models.items()}
pd.DataFrame(scores).agg(['mean', 'std']).T.round(2)
```

```text
                    mean   std
mean baseline      66.87  6.30
linear regression  45.05  1.98
ridge (alpha=10)   45.06  2.18
lasso (alpha=2)    45.39  2.35
```

The single split favored the Lasso. Across five folds, the three linear models differ by less than one fold-to-fold standard deviation.

## Permutation Importance

**Permutation importance** measures what a fitted model relies on. It scrambles one feature across rows, keeps the others in place, and measures how much validation error rises. It describes the fitted model's behavior. It does not estimate what changing a patient's lab value would do. Correlated features can stand in for each other and hide reliance on either one.

![How much validation MAE rises when each feature is shuffled.](media/permutation_importance.png)

### Reference Card: `permutation_importance`

- `permutation_importance(model, X_valid, y_valid, scoring='neg_mean_absolute_error', n_repeats=10, random_state=42)`: Returns `importances_mean`, one value per column (`sklearn.inspection`).

!["I'm not an ambi-turner. I can't turn left. I can't turn right. But I CAN fit, predict, and score!"](media/really_really__really_ridiculously_good_looking.jpg)

# LIVE DEMO!

[Open Demo 2 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo2_sklearn_prediction.ipynb)

# Classification: From Scores to Decisions

A regression forecast above 200 can flag diabetes progression for review. **Classification** predicts the category directly. For a binary outcome, a classifier scores each row for the positive class, and a decision rule turns those scores into labels.

## Logistic Regression

**Logistic regression** converts a weighted sum of features to a probability between 0 and 1. At a **threshold** of 0.5, scores of 0.6, 0.9, and 0.8 all receive a positive label. Ranking the same scores puts 0.9 and 0.8 first.

![The S-curve turns a weighted sum into a probability; the 0.5 threshold flags it.](media/logistic_threshold.png)

### Reference Card: Logistic Regression

- `LogisticRegression(max_iter=1000)`: Linear model for 0/1 targets (`sklearn.linear_model`); `predict()` gives 0/1 at a 0.5 threshold.
- `model.predict_proba(X)[:, 1]`: Probability of class 1, to compare with your own threshold.

## Measuring Classification Error

A **confusion matrix** counts true positives (TP, correct flags), false positives (FP, false alarms), false negatives (FN, missed cases), and true negatives (TN, correct negatives). Lower thresholds catch more cases and raise more false alarms. **Recall** is the share of all positives caught. **Precision** is the share of flags that are positive. Choose the threshold on validation rows.

An **ROC curve** plots recall against the **false-positive rate** (the fraction of negatives flagged) across thresholds. Its area, **ROC AUC**, measures how often a positive outranks a negative. For rare outcomes, also examine **average precision**.

![Confusion matrix for flagging progression above 200 in 89 validation patients.](media/confusion_matrix.png)

![ROC and precision-recall curves for the same 89 patients across thresholds.](media/roc_pr_curves.png)

### Reference Card: Classification Metrics

Import these from `sklearn.metrics`. Pass the true labels first.

- `confusion_matrix(y_true, y_pred)`: 2x2 array `[[TN, FP], [FN, TP]]`.
- `accuracy_score(y_true, y_pred)`: **Accuracy**, (TP + TN) / all.
- `precision_score(y_true, y_pred, zero_division=0)`: TP / (TP + FP); 0 when nothing is flagged.
- `recall_score(y_true, y_pred)`: TP / (TP + FN).
- `classification_report(y_true, y_pred)`: Precision, recall, and **F1** (their harmonic mean) for each class.
- `roc_auc_score(y_true, y_score)`: 0.5 is random, 1 is perfect; pass probabilities from `predict_proba`.
- `average_precision_score(y_true, y_score)`: 0 to 1; random scores equal the positive rate.

### Code Snippet: Accuracy Hides Missed Readmissions

```python
confusion_matrix(readmitted, flagged)  # [[4, 1], [2, 1]]
```

Accuracy is 5/8, identical to predicting nobody returns. The flag catches 1/3 of readmissions. Precision is 1/2 because one of two flagged patients returned.

![xkcd 534: Genetic Algorithms. A score can improve while an unmeasured cost gets worse.](media/xkcd_534.png)

# Trees and Forests

An additive logistic model gives blood pressure the same weight in every BMI group. A tree can learn a different blood pressure cutoff for each BMI group.

- **Decision tree**: predicts by asking yes/no questions, such as a blood pressure cutoff after a BMI split. A final group, or **leaf**, predicts its training rows' mean for regression or their class proportions for classification.
- A few different training patients can shift the cutoffs.

![A depth-3 regression tree for diabetes progression.](media/decision_tree.png)

## From One Tree to a Forest

- **Random forest**: averages trees fitted to bootstrap samples (rows drawn with replacement). Each split considers a random subset of features.
- **Ensemble**: several models combined into one prediction. Averaging trees reduces sensitivity to any one training sample.
- Forests capture curves and interactions without scaling. Encode text categories before fitting.

![One tree, a forest of averaged trees, and XGBoost's trees fit in sequence.](media/trees.webp)

### Reference Card: Random Forests

- `RandomForestClassifier(n_estimators=100, min_samples_leaf=3)`: 100 trees, at least three rows per leaf; `RandomForestRegressor` for numbers (`sklearn.ensemble`).
- `n_jobs=-1`: Build trees on all CPU cores at once.
- `forest.feature_importances_`: Each feature's share of the drop in **impurity** (how mixed the labels are); correlated features split credit.

### Code Snippet: Random-Forest Classification

The forest uses 30 cell-nucleus measurements from 341 training biopsies and scores 114 validation biopsies. Malignancy is coded as 1.

```python
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
accuracy_score(y_valid, model.predict(X_valid))  # 0.9737: 111 of 114
```

The most influential feature is `worst concave points` (importance 0.140).

## Other Estimators

### Reference Card: Other scikit-learn Estimators

- `SVC(probability=True)`: Support vector machine; finds the widest boundary between classes (`sklearn.svm`).
- `KNeighborsClassifier(n_neighbors=5)`: Predicts from the five most similar training rows (`sklearn.neighbors`).
- `KMeans(n_clusters=3)`: Groups rows into three clusters with no target `y` (**unsupervised**) (`sklearn.cluster`).
- `PCA(n_components=2)`: Compresses many correlated columns into two summary columns (`sklearn.decomposition`).

![xkcd 1885: Ensemble Model. Many slightly different runs, some stranger than others.](media/xkcd_1885.png)

# Gradient Boosting

A forest averages trees fitted independently. **Gradient boosting** builds trees in sequence: each new tree is fitted to the current ensemble's residuals. On tables of numbers and categories, boosted trees are often the most accurate model available.

## How Boosting Learns

- **Hyperparameter**: a setting chosen before fitting, such as the number of trees, depth, or learning rate.
- **Learning rate**: fraction of each new tree’s correction added to the current prediction.
- **Loss function**: the error fitting reduces. For classification, **log loss** penalizes confident wrong probabilities.

| Current prediction | Actual | Residual | New tree’s correction | Learning rate | Updated prediction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0 | 5.5 | +0.5 | +0.4 | 0.1 | 5.04 |
| 7.0 | 6.8 | −0.2 | −0.1 | 0.1 | 6.99 |

![Boosted stumps move from the mean toward the BMI trend in small steps.](media/boosting_stages.png)

## `XGBoost`

**XGBoost** (Extreme Gradient Boosting) fits boosted trees through the scikit-learn estimator pattern. **Early stopping** ends training when validation loss stops improving. `LightGBM` and `CatBoost` work the same way: LightGBM trains faster on large tables, and CatBoost handles text categories directly.

![XGBoost validation log loss by round, with early stopping.](media/xgboost_early_stopping.png)

### Reference Card: XGBoost

- `XGBClassifier(early_stopping_rounds=10)`: Stop after ten rounds without improvement; `XGBRegressor` for numbers.
- `model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])`: Track validation loss after each new tree.
- `model.evals_result()['validation_0']['logloss']`: Validation loss after each round, as plotted above.
- `model.best_iteration`: The round with the lowest validation loss, counting from 0.
- `n_estimators`: Boosting rounds; start at 50 to 200.
- `max_depth`: Depth of each tree; 3 to 6, and deeper trees can memorize.
- `learning_rate`: Share of each correction added; 0.01 to 0.3, and smaller needs more rounds.
- `subsample`, `colsample_bytree`: Share of rows or features each tree sees; 0.8 to 1.0.

### Code Snippet: XGBoost with Early Stopping

```python
model = XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.1,
                      subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=10, random_state=42)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
model.best_iteration + 1  # 55 trees at the lowest validation loss
```

![It's all about family: each boosted tree covers for the last one's mistakes.](media/fast_furious_family.jpg)

# Deep Learning

A **neural network** learns several weighted combinations of the inputs in a **layer**, then combines their outputs in another layer. "Deep" means many layers. Networks lead on images, text, and audio, and on very large datasets. On a table of a few thousand patients, boosted trees usually match them with less tuning.

## How a Network Learns

- **Neuron**: adds up weighted inputs and an intercept, then applies an **activation function** such as **ReLU** (negatives become 0) or **sigmoid** (a probability between 0 and 1).
- **Hidden layers**: the layers between the input and the output.
- **Training**: predict, measure the loss (`binary_crossentropy` for yes/no targets), and let the **optimizer** (such as Adam) nudge every weight to reduce it. One pass through the training rows is an **epoch**.

![The biopsy network's layers (left) and its two activation functions (right).](media/neural_network.png)

![Training loss keeps falling while validation loss turns back up.](media/keras_loss_curves.png)

## `TensorFlow`/`Keras`

**Keras** (`tf.keras`) is TensorFlow's high-level interface: stack layers, `compile()` with a loss and an optimizer, then `fit()` and `predict()`. **PyTorch** builds the same networks with more manual control and is common in research code.

### Reference Card: `tf.keras`

- `from tensorflow import keras`, then `keras.utils.set_random_seed(42)`: Load Keras and seed Python, NumPy, and TensorFlow at once.
- `keras.Sequential([keras.layers.Input(shape=(n_features,)), ...])`: A stack of layers, starting with the input width.
- `keras.layers.Dense(units, activation='relu')`: A fully connected layer.
- `model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])`: Set how training measures and reduces error.
- `model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_valid, y_valid))`: Train; the returned object's `.history` holds per-epoch `loss` and `val_loss`.
- `model.predict(X)`: Probabilities from a sigmoid output; `> 0.5` gives labels.

### Code Snippet: A Small Keras Classifier

The 30 biopsy measurements are scaled with training means and standard deviations.

```python
model = keras.Sequential([
    keras.layers.Input(shape=(30,)),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid'),
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=50, batch_size=32,
                    validation_data=(X_valid, y_valid), verbose=0)
pd.Series(history.history['val_loss']).idxmin() + 1  # 20, the epoch with the lowest validation loss
```

![xkcd 2173: Trained a Neural Net. Do the task by hand and you technically trained a neural net.](media/xkcd_2173.png)

# Comparing Model Families

Compare families the same way as the linear candidates: one metric, chosen first, scored on the same folds for every model. For a ranking of biopsies, **ROC AUC** fits. Cross-validation on the 455 development biopsies shows whether a gap between families exceeds fold-to-fold variation. Keras models are not scikit-learn estimators, so score them on the same validation rows instead.

## Shared Folds for Every Family

### Code Snippet: One Loop over Three Families

`models` maps names to a scaled logistic regression pipeline, a 100-tree random forest, and a 100-round XGBoost classifier.

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
auc = {name: cross_val_score(model, X_dev, y_dev, cv=cv, scoring='roc_auc')
       for name, model in models.items()}
pd.DataFrame(auc).agg(['mean', 'std']).T.round(3)
```

```text
                      mean    std
logistic regression  0.996  0.005
random forest        0.989  0.008
XGBoost              0.994  0.003
```

![ROC AUC on each of five folds; every family ranks malignant biopsies near the top.](media/model_comparison.png)

The three means differ by less than about one fold-to-fold standard deviation. Freeze the simplest, logistic regression, and score the test biopsies once.

![xkcd 2400: Statistics. Good enough data makes the answer obvious without statistics.](media/xkcd_2400.png)

# LIVE DEMO!

[Open Demo 3 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo3_trees_boosting_networks.ipynb)
