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
	- **Choosing a tool**: matching question and data to `statsmodels`, `scikit-learn`, boosting, or deep learning.
	- **Statistical modeling**: regression with OLS with `statsmodels`
	- **Honest evaluation**: avoid leakage, split on target time, and test once.
	- **Machine learning with `scikit-learn`**: baselines, pipelines, regularization, and classification metrics.
	- **Flexible models**: random forests, XGBoost, and Keras, and scikit-learn.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 12.1 to 12.4.; plus a lot more
	## Enables
	- Estimate how an outcome relates to patient characteristics, with uncertainty.
	- Design train, validation, and test splits that keep future information out of a model.
	- Judge a predictive model against a simple baseline using an error metric suited to the task.
	- Set a classification threshold by weighing missed cases against false alarms.
	- Compare model families fairly and choose the simplest one that performs as well.
</callout>

![](media/Flowchart_WST.jpg)

<pdf src="media/statistical-tests.pdf"></pdf>

# From the Trenches

[Nature: lifting weights reduces muscle loss from obesity drugs](https://www.nature.com/articles/d41586-026-03751-3)

[Micromorts: how likely is this to kill you? Sourced death risks for flights, jobs, sports, and surgery](https://hugo0.com/micromorts)

[Advent of Code 2026: daily programming puzzles through December](https://adventofcode.com)

# The Modeling Ecosystem

- **Inference**: statistical models explain how variables relate.
- **Prediction**: machine learning models predict outcomes for new cases.

![Tufte, _The Visual Display of Quantitative Information_, p. 47: lung-cancer deaths against cigarettes per person in 11 countries.](media/tufte_lung_cancer_cigarettes.png)

## Choosing a Tool

- **Statistical inference** (p-values, confidence intervals, hypothesis tests): `statsmodels`.
- **Predictions from tabular data**: `scikit-learn`, starting with a linear model (logistic for yes/no outcomes); `XGBoost` when it beats the simple model.
- **Images, text, or audio**: deep learning with `TensorFlow`/`Keras` or `PyTorch`.

Choose `statsmodels` over machine learning when:

- The answer must be a coefficient with a confidence interval or p-value.
- Subject knowledge fixes the model's form.
- The sample is small.

Flexible models usually predict better and are harder to interpret.

![](media/interpretability_tradeoff.webp)

```mermaid
flowchart LR
    A[What is the question?] --> B{Explain how variables relate?}
    B -->|Yes| C[statsmodels<br/>OLS, logistic, Poisson]
    B -->|No, predict an outcome| D{What kind of data?}
    D -->|Images, text, audio| E[Deep learning<br/>TensorFlow/Keras, PyTorch]
    D -->|Table of rows| F[Baseline, then linear or<br/>logistic regression]
    F --> G[Forest, XGBoost]
    G --> H{Beats the simple model<br/>on validation rows?}
    H -->|No| I[Keep the simple model]
    H -->|Yes| J[Keep the flexible model]
```

Always try the simplest possible models (looking at you, **logistic regression**), then compare more complex ones to see if there are gains to be had.

> Stakeholder: I need machine learning<br>Me: No, you don't.

# Statistical Modeling with `statsmodels`

- `statsmodels` fits models for inference: coefficients with standard errors, confidence intervals, p-values, and diagnostics.
- **Linear regression**: estimates a numeric outcome from a weighted sum of predictors.

> _But why male models?_ - Derek Zoolander

## Linear Regression (OLS)

The examples predict **systolic blood pressure (SBP)** from age and **body mass index (BMI)**.

- **Fitted value**: estimated average SBP at this patient’s age and BMI.
- **Intercept**: fitted SBP when age and BMI both equal zero.
- **Coefficient**: fitted difference in SBP per unit of one predictor, holding the others fixed.
- **Residual**: observed minus fitted SBP.
- **Ordinary least squares (OLS)**: picks the coefficients that minimize the sum of squared residuals.

![](media/ols_residuals.png)

### Reference Card: Fitting OLS

- `smf.ols('sbp ~ age + bmi', data=df)` (`statsmodels.formula.api as smf`): OLS from a **formula**, where `~` means "is modeled by" and `+` adds a predictor; includes an intercept.
- `sm.OLS(y, sm.add_constant(X))` (`statsmodels.api as sm`): The same model from arrays; `add_constant` adds the intercept.
- `C(site)`: In a formula, treat a column as categorical, with one coefficient per non-reference level.
- `I(age ** 2)`: In a formula, a squared term.
- `np.log(age)`: In a formula, a log term.
- `age * bmi`: Both predictors plus their **interaction** `age:bmi`, which lets BMI's slope change with age.

### Reference Card: OLS Results

`results = smf.ols('sbp ~ age + bmi', data=clinic).fit()` holds:

- `results.summary()`: Coefficients, uncertainty, and fit statistics in one printed table.
- `results.params`: Intercept and coefficients by term.
- `results.bse`: Standard error of each coefficient.
- `results.conf_int(alpha=0.05)`: 95% confidence bounds in columns `0` and `1`.
- `results.pvalues`: p-value testing "this coefficient is 0".
- `results.rsquared`: Share of the outcome's variation explained, 0 to 1.
- `results.nobs`: Number of rows used.
- `results.fittedvalues`, `results.resid`: Fitted value and residual for each row.

![](media/ols_summary.png)

### Code Snippet: OLS with the Formula API

- `clinic`: 60 simulated patients.
- True slopes: 0.5 mmHg per year of age, 0.8 mmHg per kg/m² of BMI.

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

At the same age, each BMI unit goes with 1.19 mmHg higher average SBP.

- **Association**: describes the patients as observed.
- **Causation**: lowering BMI would lower SBP.
- Other differences between patients can produce the same coefficient.

![xkcd 552: Correlation. Correlation does not imply causation, but it waggles its eyebrows suggestively.](media/xkcd_552.png)

## Uncertainty in the Coefficients

- **Standard error**: estimated sample-to-sample variation in the fitted coefficient.
- **95% confidence interval**: across repeated samples, about 95% of such intervals cover the true coefficient.
- **P-value**: how often an estimate at least this extreme would occur if the true slope were zero.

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

Holding BMI fixed, each year of age goes with 0.66 mmHg higher fitted SBP (95% CI 0.48 to 0.84).

![xkcd 882: Significant. Test twenty jelly-bean colors and one looks significant by chance.](media/xkcd_882.png)

## Residual Diagnostics

- OLS intervals assume independent residuals with constant spread around zero.
- **Residuals-versus-fitted plot**: `results.resid` against `results.fittedvalues`; checks that assumption.

What the plot shows:

- Shapeless cloud around zero: encouraging.
- Curve: the straight-line form is wrong; try `I(age ** 2)` or `np.log(age)`.
- Funnel: the spread is not constant, so the intervals are approximate.

![](media/ols_residuals_vs_fitted.png)

## Prediction Intervals

- **Mean-response interval**: estimates the average SBP of all 55-year-olds with BMI 30.
- **Prediction interval**: estimates a range for one new patient's SBP. Person-to-person variation makes it much wider.

![](media/ols_intervals.png)

### Code Snippet: A New-Patient Interval

- `new_patient`: one row, age 55, BMI 30.
- `mean_ci_*`: mean-response interval.
- `obs_ci_*`: prediction interval.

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
- `smf.mixedlm('sbp ~ age', data=df, groups=df['patient_id'])`: **Mixed effects model** for repeated readings from each patient.
- `smf.gee('sbp ~ age', 'patient_id', data=df)`: **Generalized estimating equations (GEE)**, population-average effects from repeated readings.

# Honest Evaluation

A model's error on the rows it was fitted to understates its error on new rows.

## Training, Validation, and Test Rows

- **Training set**: fits the model.
- **Validation set**: compares candidate models and settings.
- **Test set**: opened once, after the choice is frozen, to report final performance.

- **Overfitting**: the model learns details peculiar to the training rows, like memorizing practice-exam answers. Practice scores rise; scores on new questions do not.
- **Underfitting**: the model misses a pattern even in the training rows.

![](media/overfit_polynomial.png)

## Data Leakage

- **Features** (`X`): input columns such as age, BMI, and today’s SBP.
- **Target** (`y`): the outcome to predict.
- **Target time**: when the target is measured.
- **Prediction time**: when the prediction is made, such as the end of a visit.
- **Leakage**: using information unavailable at prediction time, such as a result reported after discharge.

- At visit end, keep only features with `hours_after_visit <= 0`.
- A lab drawn during the visit can still arrive after it ends.

![](media/leakage_timeline.png)

![xkcd 2169: Predictive Models. Autocomplete leaks the secret meeting; models leak in unplanned ways.](media/xkcd_2169.png)

## Splitting on Target Time

- Independent rows with no time order: split at random.
- A model that will predict the _future_: split into chronological blocks of target times.

<callout icon="⚠️" color="yellow_bg">
	## Split on the target time
	Assign each row by when its **target** is measured: the Feb 8 visit predicts SBP measured on Feb 15, so it belongs to validation. Splitting on the visit date puts outcomes from the validation weeks into training.
</callout>

- **Label**: a measured target value; it becomes known at its target time.
- Fit only on labels known by the first validation forecast.
- Choose the winner only with labels known by the first test forecast.

![](media/target_time_split.png)

### Reference Card: Splitting on Target Time

- `df['visit_date'] + pd.Timedelta(days=7)`: Target time when the forecast horizon is exactly seven days.
- `df[df['target_date'] < cutoff]`: Rows whose target falls before a cutoff; combine two conditions with `&` for one period.
- `df['target_utc'] < pd.Timestamp('2024-01-01', tz='America/Chicago')`: Compare UTC targets with a local midnight; pandas compares the instants.
- `train[train['target_date'] <= first_validation_forecast]`: Keep labels available by the first validation forecast.

### Code Snippet: A Chronological Split

- Validation targets: February 9 up to February 23.
- Each label arrives at its target time.

```python
in_valid = readings['target_time'].between('2026-02-09', '2026-02-23', inclusive='left')
valid = readings[in_valid]
selection = valid[valid['target_time'] <= first_test_forecast]
len(valid), len(selection)  # (60, 31)
```

Only 31 of the 60 validation outcomes were known when the first test forecast was due.

![xkcd 1122: Electoral Precedent. Every rule fits past elections until the next one breaks it.](media/xkcd_1122.png)

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo1_statistical_modeling.ipynb)

# Machine Learning with `scikit-learn`

- **Estimator**: any scikit-learn model or preparation step. `fit()` learns from training features `X` and outcomes `y`, like calibrating a lab analyzer against known standards.
- Models add `predict()` for new rows, so one model swaps for another.
- Preparation steps add `transform()`, so they chain in a pipeline.

One prediction workflow:

```mermaid
flowchart LR
    A[Fit and predict] --> B[Score against a baseline]
    B --> C[Prepare features in a pipeline]
    C --> D[Add regularization]
    D --> E[Score with cross-validation]
    E --> F[Select a model, test once]
    F --> G[Inspect what the model relies on]
```

## Fitting and Predicting

- `LinearRegression` fits the same least-squares line as `statsmodels` on the same rows, without standard errors or p-values.
- **Loss function**: the error `fit()` minimizes, such as the sum of squared residuals.

![](media/estimator_pattern.png)

### Reference Card: The Estimator Workflow

- `train_test_split(X, y, test_size=0.2, random_state=42)`: Random split of independent rows (`sklearn.model_selection`). Call twice for training, validation, and test.
- `stratify=y`: Keeps each class's share equal across the parts.
- `model.fit(X, y)`: Learn from features and targets; returns the fitted model.
- `model.predict(X)`: Predictions for new rows, as a NumPy array.

## Baselines and Error Metrics

- **Baseline**: a simple prediction every candidate must beat, such as the training mean.
- **Persistence**: a baseline that repeats the last known measurement, such as a patient's previous SBP.
- **Metric**: the error that matters, scored on the same validation rows for every candidate.

![](media/validation_diagnostics.png)

### Reference Card: Baselines and Metrics

- `DummyRegressor(strategy='mean')`: Predict the training mean for every row (`sklearn.dummy`).
- `df.groupby('patient_id')['sbp'].shift(1)`: Persistence, each patient's previous reading, `NaN` on their first row.
- `mean_absolute_error(y_true, y_pred)`: **MAE**, the average size of a miss, in target units.
- `np.sqrt(mean_squared_error(y_true, y_pred))`: **RMSE**; large misses count extra, so it is at least the MAE.
- `r2_score(y_true, y_pred)`: **R²**; 1 is perfect, 0 ties the mean of these rows, negative is worse.

![xkcd 2899: Goodhart's Law. A metric that becomes a target stops measuring anything.](media/xkcd_2899.png)

## Pipelines: Preparing Features

Most models need numeric columns with no blanks. **Preprocessing** gets them there:

- **Imputing**: fill blanks, such as with the training median.
- **Scaling**: subtract each training mean and divide by the training standard deviation (`StandardScaler`).
- **One-hot encoding**: turn a category into one 0/1 column per value.

- **Pipeline**: chains the preprocessing steps and the model.
- `fit()` learns every step from training rows only. `predict()` applies them unchanged to new rows.

![](media/sklearn_pipeline_diagram.png)

### Reference Card: Pipelines

- `Pipeline([('scale', StandardScaler()), ('model', LinearRegression())])`: Named steps, model last (`sklearn.pipeline`).
- `SimpleImputer(strategy='median')`: Fill missing numbers with the training median; `'most_frequent'` for categories (`sklearn.impute`).
- `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`: One 0/1 column per category; unseen ones become all zeros.
- `ColumnTransformer([(name, steps, columns), ...])`: Different preprocessing per column group (`sklearn.compose`).
- `pipeline.named_steps['model'].coef_`: The model step’s fitted coefficients.

### Code Snippet: A Pipeline with Mixed Columns

- `clinic_train`: 45 patients with blanks in `ldl` and `site`.
- `numeric`: imputes, then scales.
- `categorical`: imputes, then one-hot encodes.

```python
preprocess = ColumnTransformer([('numeric', numeric, ['age', 'ldl']),
                                ('categorical', categorical, ['site'])])
model = Pipeline([('preprocess', preprocess), ('model', Ridge())])
model.fit(clinic_train, clinic_train['sbp']).predict(clinic_valid).round(1)  # [152.2, 137.1] mmHg
```

### Cyclic Time Features

Clock and calendar values need one more preparation step within a pipeline.

- A linear model gives the hour one slope, so 23:00 and midnight sit 23 apart.
- Sine and cosine place both hours on a clock face, where they are neighbors.

![](media/cyclic_hours.png)

#### Reference Card: Cyclic Time Features

- `np.sin(2 * np.pi * df['hour'] / 24)`, `np.cos(...)`: Position on the clock face, each from -1 to 1; use both.
- `2 * np.pi * value / cycle_length`: The angle for any cycle.
    - Hours: 24.
    - Compass degrees: 360.
    - Day of the year minus 1: 365.25 or 366.

## Regularization: Ridge and Lasso

- A linear model with many or correlated features can overfit.
- **Regularization**: adds a penalty that shrinks coefficients toward zero. Training fit drops a little; predictions on new rows steady.

- **Ridge** (L2) penalizes the sum of squared coefficients.
- **Lasso** (L1) penalizes the sum of absolute values, which can set some coefficients to exactly zero.
- `alpha`: the penalty's strength, a **hyperparameter** (a setting chosen before fitting); choose it on validation rows.
- Scale features first, since the penalty treats every coefficient alike.

![](media/ridge_lasso_paths.png)

### Reference Card: Regularization

- `Ridge(alpha=1.0)`, `Lasso(alpha=1.0)`: L2 or L1 penalty; larger `alpha` shrinks more.
- `model.coef_`, `model.intercept_`: Fitted slopes and intercept.

## Cross-Validation

One validation split gives one score per model. A different split could favor a different model.

- **Cross-validation**: split the development rows (all but the test set) into k **folds**; fit k times, holding each fold out once.
- Report the mean and spread of the k scores.
- Use one splitter for every candidate.

![](media/cross_validation_holdout.png)

### Reference Card: Cross-Validation

Import these from `sklearn.model_selection`.

- `KFold(n_splits=5, shuffle=True, random_state=42)`: Five folds of independent rows.
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`: Each fold keeps the class rate.
- `TimeSeriesSplit(n_splits=5)`: Chronological folds for forecasts, rows sorted by target time; each fold fits on earlier rows and scores the next block.
- `cross_val_score(model, X, y, cv=splitter, scoring='neg_mean_absolute_error')`: One score per fold; scikit-learn negates errors so that larger is better.

## Model Selection

A fair comparison fixes the metric and the rows, and varies only the model.

1. Define a few candidate models, such as a baseline, Ridge, and Lasso.
2. Choose one metric before seeing any results.
3. Hold out the test set and set it aside.
4. Fix one splitter for every candidate: cross-validation folds, or a single training and validation split.
5. For each fold:
    - Optionally tune hyperparameters such as `alpha`, using only that fold's training rows.
    - Fit each candidate on the fold's training rows.
    - Score each candidate on the fold's held-out rows.
    - Record the score.
6. Pick the best mean score. A gap smaller than the fold-to-fold spread is not a real difference.
7. **Freeze** the winner's features, preprocessing, and settings; `model.named_steps['model'].get_params(deep=False)` lists them.
8. Refit the winner on training plus validation rows. For forecasts, use only labels known by the first test forecast.
9. Score the winner once on the test set. Changing the model afterward turns the test set into another validation set.

![](media/freeze_test_once.png)

### Code Snippet: Comparing Candidates

- `models`: four diabetes-progression candidates, a mean baseline and scaled linear, Ridge, and Lasso pipelines.
- All four use the same 264 training and 89 validation patients.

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

- Lasso has the lowest validation MAE, 42.45.
- After a refit on training plus validation rows, its test MAE is 42.84.

## Model Inspection

**Model inspection** asks which features a fitted model relies on.

- **Permutation importance** (`sklearn.inspection.permutation_importance`): shuffle one feature on validation rows and measure how much error rises.
- **SHAP** (`shap` package): splits one prediction among its features.
- `eli5` and LIME: other per-prediction explanations.
- These tools describe the model. None says what changing a patient's lab value would do.
- Correlated features can stand in for each other and split the credit.

![](media/permutation_importance.png)

## Other Estimators

scikit-learn offers many more estimators, all with the same `fit` pattern:

- `SVC`: support vector machines.
- `KNeighborsClassifier`: nearest neighbors.
- `KMeans`: clustering without a target.
- `PCA`: column compression.

!["I'm not an ambi-turner. I can't turn left. I can't turn right. But I CAN fit, predict, and score!"](media/really_really__really_ridiculously_good_looking.jpg)

# LIVE DEMO!

[Open Demo 2 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo2_sklearn_prediction.ipynb)

# Classification: From Scores to Decisions

- **Classification**: predicts a category, such as readmitted or not.
- A binary classifier scores each row for the positive class (coded 1).

## Logistic Regression

- Logistic regression (as in `smf.logit`): turns a weighted sum of features into a probability between 0 and 1.
- **Log loss**: its loss function, which penalizes confident wrong probabilities.
- **Threshold**: the probability cutoff for a positive label; at 0.5, scores of 0.6, 0.9, and 0.8 are all positive.

![](media/logistic_threshold.png)

### Reference Card: Logistic Regression

- `LogisticRegression(max_iter=1000)`: Linear model for 0/1 targets (`sklearn.linear_model`); `predict()` gives 0/1 at a 0.5 threshold.
- `model.predict_proba(X)[:, 1]`: Probability of class 1.
- `(model.predict_proba(X)[:, 1] >= 0.3).astype(int)`: Labels at a 0.3 threshold.

## Classification Metrics

- **Confusion matrix**: counts four outcomes.
    - **True positive (TP)**: correct flag.
    - **False positive (FP)**: false alarm.
    - **False negative (FN)**: miss.
    - **True negative (TN)**: correct non-flag.
- **Recall**: share of all positives caught.
- **Precision**: share of flags that are positive.
- Lower thresholds catch more cases and raise more false alarms.
- Choose the threshold on validation rows.
- **False-positive rate**: share of negatives flagged.
- **ROC curve**: recall against false-positive rate across all thresholds.
- **ROC AUC**: area under that curve; how often a positive scores above a negative.

![](media/confusion_matrix.png)

![](media/roc_pr_curves.png)

### Reference Card: Classification Metrics

Import these from `sklearn.metrics`. Pass the true labels first.

- `confusion_matrix(y_true, y_pred)`: 2x2 array `[[TN, FP], [FN, TP]]`.
- `accuracy_score(y_true, y_pred)`: **Accuracy**, (TP + TN) / all.
- `precision_score(y_true, y_pred, zero_division=0)`: TP / (TP + FP); 0 when nothing is flagged.
- `recall_score(y_true, y_pred)`: TP / (TP + FN).
- `roc_auc_score(y_true, y_score)`: 0.5 is random, 1 is perfect; pass probabilities from `predict_proba`.

### Code Snippet: Accuracy Hides Missed Readmissions

```python
confusion_matrix(readmitted, flagged)  # [[4, 1], [2, 1]]
```

- Accuracy: 5/8, the same as predicting nobody returns.
- Recall: 1/3 of readmissions caught.
- Precision: 1/2, since one of two flagged patients returned.

![xkcd 534: Genetic Algorithms. A score can improve while an unmeasured cost gets worse.](media/xkcd_534.png)

# Trees and Forests

- Logistic regression without an interaction term gives blood pressure the same weight in every BMI group.
- A tree can learn a different blood pressure cutoff for each BMI group.

- **Decision tree**: asks yes/no questions, such as a blood pressure cutoff after a BMI split.
- **Leaf**: a final group; predicts its training rows' mean or class shares.
- A few different training patients can shift the cutoffs.

![](media/decision_tree.png)

## Random Forests

- **Ensemble**: several models combined into one prediction.
- **Random forest**: an ensemble that averages trees fitted to **bootstrap samples** (rows drawn with replacement).
- Each split considers a random subset of features.
- Averaging many trees reduces how much any one sample moves the cutoffs.
- Forests capture curves and interactions without scaling.
- Encode text categories before fitting.

![](media/trees.webp)

### Reference Card: Random Forests

- `RandomForestClassifier(n_estimators=100, min_samples_leaf=3)`: 100 trees, at least 3 rows per leaf (`sklearn.ensemble`).
- `RandomForestRegressor(...)`: The same, for numeric targets.
- `n_jobs=-1`: Build trees on all CPU cores at once.
- `forest.feature_importances_`: Each feature's share of the drop in **impurity** (how mixed the labels are); correlated features split credit.

### Code Snippet: Random-Forest Classification

- `X_train`: 30 cell-nucleus measurements from 341 training biopsies.
- `y_train`: malignant coded 1.

```python
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
accuracy_score(y_valid, model.predict(X_valid))  # 0.9737: 111 of 114
```

The most influential feature is `worst concave points` (importance 0.140).

![xkcd 1885: Ensemble Model. Many slightly different runs, some stranger than others.](media/xkcd_1885.png)

# Gradient Boosting

## How Boosting Learns

- **Boosting**: builds trees in sequence; each new tree focuses on the rows earlier trees got most wrong.
- **Gradient boosting**: fits each new tree to the current residuals. Misclassified cases, often from the rarer class, get the most attention.
- Each update adds the new tree's correction times the **learning rate**, a hyperparameter from 0 to 1.

![](media/boosting_sequence.png)

| Current prediction | Actual | Residual | New tree’s correction | Learning rate | Updated prediction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0 | 5.5 | +0.5 | +0.4 | 0.1 | 5.04 |
| 7.0 | 6.8 | −0.2 | −0.1 | 0.1 | 6.99 |

![](media/boosting_stages.png)

## `XGBoost`

- **XGBoost**: boosted trees with the scikit-learn `fit`/`predict` pattern.
- **Early stopping**: ends training when validation loss stops improving.
- `LightGBM`: trains faster on large tables.
- `CatBoost`: handles text categories directly.

![](media/xgboost_early_stopping.png)

### Reference Card: XGBoost

- `XGBClassifier(early_stopping_rounds=10)`: Stop after ten rounds without improvement; `XGBRegressor` for numbers.
- `model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])`: Track validation loss after each new tree.
- `model.evals_result()['validation_0']['logloss']`: Validation loss after each round, as plotted above.
- `model.best_iteration`: The round with the lowest validation loss, counting from 0.
- `n_estimators`: Maximum boosting rounds; 50 to 200 without early stopping, higher with it.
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

- **Layer**: a set of weighted combinations of its inputs.
- **Neural network**: layers stacked so each combines the previous layer's outputs.
- **Deep**: many layers.
- Networks lead on images, text, audio, and very large datasets.
- On a table of a few thousand patients, boosted trees usually match them with less tuning.

## How a Network Learns

- **Neuron**: adds up weighted inputs and an intercept, then applies an **activation function**.
    - **ReLU**: negatives become 0.
    - **Sigmoid**: a probability between 0 and 1, as in logistic regression.
- **Hidden layers**: the layers between the input and the output.
- **Training**: predict, measure log loss (Keras calls it `binary_crossentropy`), and adjust every weight to reduce it.
- **Optimizer**: the rule for adjusting weights, such as Adam.
- **Epoch**: one pass through the training rows.

![](media/neural_network.png)

![](media/keras_loss_curves.png)

## `TensorFlow`/`Keras`

- **Keras** (`tf.keras`): TensorFlow's high-level interface. Stack layers, `compile()`, then `fit()` and `predict()`.
- **PyTorch**: builds the same networks with more manual control; common in research code.

### Reference Card: `tf.keras`

- `from tensorflow import keras`, then `keras.utils.set_random_seed(42)`: Load Keras and seed Python, NumPy, and TensorFlow at once.
- `keras.Sequential([keras.layers.Input(shape=(n_features,)), ...])`: A stack of layers, starting with the input width.
- `keras.layers.Dense(units, activation='relu')`: A fully connected layer.
- `model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])`: Set how training measures and reduces error.
- `model.fit(X, y, epochs=50, batch_size=32, validation_data=(X_valid, y_valid))`: Train, updating weights every 32 rows; `.history` holds per-epoch `loss` and `val_loss`.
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

Model Selection's steps apply to every family. Keras models are not scikit-learn estimators, so score them on the validation rows.

## Cross-Validating Three Families

### Code Snippet: One Loop over Three Families

`models` maps names to a scaled logistic pipeline, a 100-tree forest, and 100-round XGBoost; `X_dev` holds 455 biopsies.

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

![](media/model_comparison.png)

- Largest gap between means: 0.007, below the forest's fold-to-fold standard deviation of 0.008.
- Freeze the simplest, logistic regression, and score the test biopsies once.

![xkcd 2400: Statistics. Good enough data makes the answer obvious without statistics.](media/xkcd_2400.png)

# LIVE DEMO!

[Open Demo 3 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo3_trees_boosting_networks.ipynb)
