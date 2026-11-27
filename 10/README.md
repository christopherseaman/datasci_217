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
	- **Flexible models**: compare forests, XGBoost, and a Keras network with a simpler biopsy classifier.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 12.1 to 12.4.
	## Enables
	- Estimate the association between BMI and disease progression in diabetes records with `statsmodels`.
	- Split weekly CO₂ forecasts by target time and check which labels were available.
	- Compare predictions with persistence on the same CO₂ validation weeks.
	- Read a confusion matrix to count missed malignant biopsies and false alarms.
	- Compare forest, XGBoost, and Keras predictions with logistic regression on the same biopsies.
</callout>

# What Is a Model?

A **model** relates inputs to an outcome. A line through countries’ smoking and lung cancer rates describes countries. A forecast for one patient needs evidence from comparable patients.

| Question | Example | Judge it by |
| --- | --- | --- |
| **Inference**: how are the variables related? | Is body mass index (BMI) associated with systolic blood pressure (SBP) among patients of the same age, and how sure are we? | Coefficients, their uncertainty, and the model's assumptions |
| **Prediction**: what will the outcome be? | What will this patient's SBP be at the next visit? | Error on held-out observations representing the intended use |

![Tufte, _The Visual Display of Quantitative Information_, p. 47: male lung-cancer deaths per million in 1950 against cigarettes per person in 1930 for 11 countries, with a fitted line and r = 0.73 ± 0.30.](media/tufte_lung_cancer_cigarettes.png)

## The Modeling Landscape

### Reference Card: Which Model for Which Outcome

| Outcome and rows | Example | Start with | When to use it |
| --- | --- | --- | --- |
| Number, one row per patient | SBP | Linear regression (OLS; Ridge or Lasso for many columns) | Spread is similar around the fitted line |
| Yes/no | 30-day readmission | Logistic regression; forests or boosting as prediction candidates | Each row has a 0/1 outcome |
| Count over follow-up time | ED visits | **Poisson regression** with `log(years followed)` as an **offset**, a term with its coefficient fixed at 1 | Patients are followed for different lengths of time, so the model compares rates per year |
| Repeated measures | Weekly SBP, 20 readings per patient | **Mixed effects** (a random intercept per patient) or **GEE** (average slopes with standard errors that allow for each patient's correlated rows) | OLS would treat 20 readings as 20 independent people, so its intervals come out too narrow |
| Time to event | Days from discharge to readmission | **Kaplan-Meier** curves to describe, **Cox regression** for hazard ratios (`lifelines`) | Some patients are **censored**: follow-up ends before the event, so they count as event-free only up to their last known day |

_"But why male models?" Derek Zoolander had a different modeling question._

# Statistical Modeling with `statsmodels`

**Linear regression** estimates a numeric outcome from a weighted sum of predictors. In the simulated clinic records, `statsmodels` estimates how average SBP differs with BMI among patients of the same age.

## Linear Regression by Least Squares

- **Fitted value**: estimated average SBP at this patient’s age and BMI.
- **Intercept**: fitted SBP when age and BMI both equal zero. That point lies outside the clinic data.
- **Coefficient**: fitted difference in SBP per unit of one predictor, holding the others fixed.
- **Residual**: observed minus fitted SBP. **Ordinary least squares (OLS)** minimizes the sum of squared residuals.
- In `y = β₀ + β₁x₁ + β₂x₂ + ε`, the **error term** ε represents variation around the mean SBP for that age and BMI.

![The dashes are vertical: OLS measures each miss straight up or down (`observed y - fitted y`), not as the shortest distance from the point to the line.](media/ols_residuals.png)

## Formulas and Arrays

`statsmodels` has two interfaces. The formula syntax comes from the **Patsy** library. In a formula, read `~` as "is modeled by" and `+` as "also include this predictor", not arithmetic:

```text
Formula: smf.ols('sbp ~ age + bmi', data=clinic)                         intercept added for you
Array:   sm.OLS(clinic['sbp'], sm.add_constant(clinic[['age', 'bmi']]))  intercept column added by you
```

### Reference Card: `statsmodels` Essentials

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `smf.ols('sbp ~ age + bmi', data=df)` | Build a formula-based OLS model from DataFrame columns (`import statsmodels.formula.api as smf`). | Unfitted model |
| `sm.OLS(y, sm.add_constant(X))` | Build an array-based OLS model; `sm.add_constant(X)` adds the intercept column (`import statsmodels.api as sm`). | Unfitted model |
| `'sbp ~ ' + ' + '.join(predictors)` | Build a formula string from a list of column names. | `'sbp ~ age + bmi'` |
| `C(column)` in a formula | Treat a column as categorical: each level except the reference gets a coefficient, compared with the reference. Like `pd.get_dummies(drop_first=True)`: the dropped level is the reference, since all-level 0/1 columns would duplicate the intercept. | Extra coefficient rows |
| `np.log(age)`, `I(bmi ** 2)`, `age:bmi`, `age * bmi` in a formula | Transform a column inside the formula; `I()` makes `**` ordinary arithmetic. `a:b` adds only the interaction (product) term, so one feature's slope can depend on the other; `a * b` is shorthand for `a + b + a:b`. | Extra coefficient rows named after each term |
| `model.fit()` | Estimate the coefficients. | Results object |
| `results.summary()` | Print coefficients, uncertainty, fit statistics, and diagnostics. | Formatted text table |

![The clinic fit's full `results.summary()` printout, with the parts this lecture reads boxed in color among fit statistics and diagnostics it skips.](media/ols_summary.png)

### Reference Card: OLS Results

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `results.params` | Fitted intercept and coefficients by term. | Series indexed by term (an array only when the inputs are NumPy arrays) |
| `results.rsquared` | Share of the outcome's variation the fitted model explains in these rows (0 to 1). | Float |
| `results.predict(new_rows)` | Fitted values for new rows with the same columns. | Series |
| `results.rsquared_adj`, `results.fvalue` / `results.f_pvalue`, `results.aic` / `results.bic` | Other numbers in the summary header: R² adjusted for the number of predictors; the F-test that all slopes are 0; information criteria for comparing models fit to the same rows (lower is better). | Float |
| `results.nobs` / `results.df_resid` | Rows used, and residual degrees of freedom (rows minus estimated coefficients). | Float |

### Code Snippet: OLS with the Formula API

`clinic` holds 60 simulated patients' `age`, `bmi`, and `sbp`, generated with true slopes of 0.5 mmHg per year of age and 0.8 mmHg per kg/m² of BMI.

```python
results = smf.ols('sbp ~ age + bmi', data=clinic).fit()
display(results.params.round(2).rename('coef'))
```

|  | coef |
| --- | --- |
| Intercept | 75.21 |
| age | 0.66 |
| bmi | 1.19 |

`results.summary()` shows the same numbers under `coef`, beside `std err`, `P>|t|`, and `[0.025 0.975]` (next section), and reports R-squared, 0.536 here.

<callout icon="⚠️" color="yellow_bg">
	## Check `results.nobs` after every fit
	`statsmodels` silently drops rows with a missing value in the formula's columns: blank out three BMIs and the same call fits 57 rows, not 60. Compare `results.nobs` with `len(clinic)`.
</callout>

The BMI coefficient estimates 1.19 mmHg higher average SBP per BMI unit among patients of the same age. **Association** describes how variables vary together. **Causation** asks what would happen under an intervention, such as lowering BMI. Patients of the same age can differ in other ways that affect SBP.

![xkcd 552: Correlation. "Correlation doesn't imply causation, but it does waggle its eyebrows suggestively and gesture furtively while mouthing 'look over there'."](media/xkcd_552.png)

## Uncertainty in the Coefficients

How much might the BMI estimate change in another sample of patients?

- **Standard error**: estimated sample-to-sample variation in the fitted coefficient.
- **95% confidence interval**: across repeated samples under the model assumptions, about 95% of intervals cover the true coefficient.
- **Bootstrap**: draw patients with replacement, refit, and keep the slope. The middle 95% of these slopes gives a percentile interval.
- **P-value**: assuming the true slope is zero and the model holds, the probability of a test statistic at least as extreme as observed.
- **Statistical power**: probability of detecting an effect of a specified size. Small studies can miss meaningful effects.
- **Multiple comparisons**: among 20 independent tests of true-zero effects, at least one yields p < 0.05 about 64% of the time. **Bonferroni** tests at 0.05 divided by the number of tests. **Holm** adjusts the ordered p-values in steps.

![Each refit gives one BMI slope. The dashed lines enclose the middle 95% of slopes, close to the interval from the fitted model in orange.](media/bootstrap_interval.png)

### Reference Card: OLS Uncertainty

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `results.bse` | Standard error of each coefficient. | Series indexed by term |
| `results.conf_int(alpha=0.05)` | Lower and upper 95% bounds. | DataFrame with columns `0` and `1` |
| `df.sample(frac=1, replace=True, random_state=rng)` or `rng.choice(n, size=n)`, `np.percentile(values, [2.5, 97.5])` | One bootstrap resample: as many rows as `df` (or `n` row positions), drawn with replacement; then the percentile bounds of the refit coefficients. | DataFrame; array of 2 bounds |
| `results.pvalues` | p-value for each coefficient, testing "the true coefficient is 0". | Series |
| `multipletests(pvalues, method='holm')` | Adjust several p-values together; `'bonferroni'` also works (`from statsmodels.stats.multitest import multipletests`). | Tuple: reject flags, adjusted p-values, ... |
| `TTestIndPower().solve_power(effect_size=0.5, alpha=0.05, power=0.8)` | Patients needed per group to detect a half-SD difference 80% of the time (`from statsmodels.stats.power import TTestIndPower`). | `63.8` |

### Code Snippet: Coefficient Uncertainty

```python
display(pd.DataFrame({'std_err': results.bse.round(2),
                      'ci_lower': results.conf_int()[0].round(2),
                      'ci_upper': results.conf_int()[1].round(2),
                      'p_value': results.pvalues.round(4)}))
```

|  | std_err | ci_lower | ci_upper | p_value |
| --- | --- | --- | --- | --- |
| Intercept | 10.18 | 54.83 | 95.59 | 0.0000 |
| age | 0.09 | 0.48 | 0.84 | 0.0000 |
| bmi | 0.34 | 0.52 | 1.86 | 0.0008 |

- `age` row: holding BMI fixed, each extra year is associated with about 0.66 mmHg higher fitted SBP (95% CI 0.48 to 0.84).
- Both coefficient intervals contain the slopes used to simulate SBP.
- A p-value printed as 0.0000 is below 0.00005, not exactly 0.

### Code Snippet: A Bootstrap Interval for the BMI Slope

The 1,000 refitted slopes in the histogram are stored in `bmi_slopes`.

```python
np.percentile(bmi_slopes, [2.5, 97.5]).round(2)  # array([0.5 , 1.75])
```

Resampling also gives an interval for a median. Save the median from each draw in place of the slope.

![xkcd 882: Significant. Test twenty jelly-bean colors at p < 0.05 and one of them will look significant by chance.](media/xkcd_882.png)

## Checking Residuals

The default OLS intervals depend on the errors being independent with constant spread around the correct mean. Small-sample intervals also assume normal errors. A **residuals-versus-fitted plot** reveals two common problems:

- Shapeless cloud around zero: encouraging.
- Curve: the straight-line form is wrong.
- Funnel: the spread is not constant.
- Repeated readings from one patient can violate independence even with a shapeless cloud.

![Two residuals-versus-fitted plots. Left: the clinic fit's residuals scatter without pattern around a dashed zero line. Right: a straight line fitted to curved data leaves a U-shaped pattern.](media/ols_residuals_vs_fitted.png)

A **Q-Q plot** compares ordered residuals with normal-distribution quantiles. Roughly straight points support normality. Bending tails suggest skew or unusually extreme errors. A straight Q-Q plot cannot rule out a funnel or repeated patients.

![Two Q-Q plots from `sm.qqplot(results.resid, line='s')`. Left: the clinic fit's residuals follow the line. Right: right-skewed residuals sit flat at the bottom and bend up at the top.](media/ols_qq.png)

![Anscombe's quartet: four datasets share one fitted line, y = 3.00 + 0.50x, and R² = 0.67, but only plots show that II curves, III has one point far off the line, and IV rests on a single point.](media/anscombe_quartet.png)

### Reference Card: Residual Diagnostics

| Method / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `results.fittedvalues` / `results.resid` | One fitted value and one residual (observed minus fitted) per row. | Series |
| `ax.scatter(results.fittedvalues, results.resid)`, `ax.axhline(0, color='gray', linestyle='--')` | Residuals-versus-fitted plot; the reference line sits at 0. | Axes |
| `sm.qqplot(results.resid, line='s', ax=ax)` | Q-Q plot of the residuals; `line='s'` draws the line a normal sample with the same mean and spread would follow. | Figure |

### Code Snippet: Residuals Versus Fitted Values

```python
fig, ax = plt.subplots()
ax.scatter(results.fittedvalues, results.resid)
ax.axhline(0, linestyle='--')
ax.set(xlabel='Fitted SBP (mmHg)', ylabel='Observed minus fitted SBP (mmHg)')
```

The first clinic patient has observed SBP 145.3 and fitted SBP 139.4. The point sits 5.9 mmHg above zero in the left panel.

A pattern in the residuals can indicate that the mean formula needs another term.

- **Log**, `np.log(x)`: the outcome changes more per unit at low predictor values than at high values.
- **Squared term**, `I(x ** 2)`: residuals plotted against `x` curve, such as a U shape.
- **Interaction**, `a * b`: one predictor's slope may depend on another, such as the age slope changing with BMI.

### Code Snippet: Reading an Interaction Coefficient

```python
interaction = smf.ols('sbp ~ age * bmi', data=clinic).fit()
display(interaction.params.round(3).rename('coef'))
```

|  | coef |
| --- | --- |
| Intercept | 64.653 |
| age | 0.881 |
| bmi | 1.569 |
| age:bmi | -0.008 |

The fitted age slope falls by 0.008 mmHg per year for each additional BMI unit: 0.68 at BMI 25 and 0.60 at BMI 35. The interaction p-value is 0.80. The clinic residuals show no clear pattern, so keep the simpler additive fit for this example.

![xkcd 539: Boyfriend. One clear outlier on a box plot makes a statistically significant other.](media/xkcd_539.png)

## Intervals for New Patients

For a fixed age and BMI, the OLS fit gives two intervals.

- **Mean-response interval**: estimates the average SBP of 55-year-olds with BMI 30.
- **Prediction interval**: estimates a range for one new patient's SBP at that age and BMI. Person-to-person variation widens it.

![At age 55 the mean-response band (blue) is far narrower than the prediction band (orange): the BMI 30 patient's 147.2 has a mean interval of 144.3 to 150.2 and a prediction interval of 131.4 to 163.0.](media/ols_intervals.png)

### Reference Card: OLS Prediction Intervals

| Method | Purpose & arguments | Typical output |
| --- | --- | --- |
| `results.get_prediction(new_rows).summary_frame(alpha=0.05)` | Intervals for new rows: `mean`, `mean_ci_lower`, `mean_ci_upper` (mean response) and `obs_ci_lower`, `obs_ci_upper` (individual prediction); `.conf_int(obs=True)` returns only the prediction bounds. | DataFrame |

### Code Snippet: A New-Patient Interval

```python
new_patient = pd.DataFrame({'age': [55], 'bmi': [30.0]})
display(results.get_prediction(new_patient).summary_frame(alpha=0.05).round(1))
```

|  | mean | mean_se | mean_ci_lower | mean_ci_upper | obs_ci_lower | obs_ci_upper |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 147.2 | 1.5 | 144.3 | 150.2 | 131.4 | 163.0 |

# Prediction: Features, Targets, and Honest Splits

To forecast next-visit SBP, check which measurements will be available when the forecast runs. To score forecasts for new patients, hold out each patient’s entire history.

## Feature Availability

- **Features** (`X`): input columns such as age, BMI, and today’s SBP.
- **Target** (`y`): the outcome to predict. **Target time** is when it is measured.
- **Prediction unit**: what receives one prediction, such as a visit. **Prediction time** is when that prediction is made.
- **Leakage**: using information unavailable at prediction time, such as a result reported after discharge.

At visit end, use only features where `hours_after_visit <= 0`. A lab drawn during the visit can still arrive too late.

![Candidate features placed by when they become known: age and sbp_today by the end of the visit (keep), a1c_result 24 hours later (leakage), and the target, sbp_next_visit, 168 hours later.](media/leakage_timeline.png)

![xkcd 2169: Predictive Models. Autocomplete trained on other users' messages gives away the secret meeting; models leak information in ways nobody planned.](media/xkcd_2169.png)

## Cyclic Time Features

- Daily rhythms make hour useful for predicting SBP. Midnight and 23:00 are neighbors, although their hour numbers differ by 23.
- Sine and cosine put both hours on a clock face, preserving their spacing across midnight.

![Hours 0, 1, 12, and 23: as plain numbers 23 and 0 sit 23 apart; on the (hour_cos, hour_sin) circle, 23, 0, and 1 are neighbors 0.26 apart and 12 sits opposite.](media/cyclic_hours.png)

### Reference Card: Cyclic Time Features

| Expression | Purpose & arguments | Typical output |
| --- | --- | --- |
| `df['timestamp'].dt.hour` | Hour of day from a datetime column; `.dt.dayofyear` for the yearly cycle in the last row. | Integer Series |
| `np.sin(2 * np.pi * df['hour'] / 24)` | The hour's height on the clock face; `np.pi` is the constant π, and `np.sin()` works column-wise like `np.sqrt()`. | Float Series, -1 to 1 |
| `np.cos(2 * np.pi * df['hour'] / 24)` | Its side-to-side position. Pair it with the sine: either column alone gives two different hours the same value. | Float Series, -1 to 1 |
| `2 * np.pi * (df['dayofyear'] - 1) / 365.25` | Approximate the annual cycle with 365.25 days. Subtract 1 so January 1 starts at angle zero. | Float Series |

Other choices include hour bands encoded as categories, or tree splits at both ends of the hour range to group night readings.

## Training, Validation, and Test Rows

To estimate performance honestly, give rows three roles:

- **Training set**: fits the model.
- **Validation set**: compares candidate models and settings.
- **Test set**: opened once, after the choice is frozen, to report final performance.

**Overfitting** occurs when extra flexibility captures details peculiar to the training rows. A flexible model earns its added complexity when it improves the chosen measure on new rows.

- **Variance**: sensitivity to the training sample. Overfitting resembles memorizing practice-exam answers: practice scores rise while new questions remain difficult. A changed patient mix can also widen the training-validation gap.
- **Underfitting** (high **bias**): the model misses a pattern even in training. Compare both errors before adding flexibility.

![Curves fit to 30 diabetes patients' progression against BMI and scored on 402 others in the same BMI range: degree 0 underfits (train mean absolute error, MAE, 64, validation 68), degree 1 fits (52, 53), and degree 10 overfits (45, 82).](media/overfit_polynomial.png)

- Independent rows with no time order: split at random (`train_test_split`, in the next topic).
- A model that will predict the _future_: split into chronological blocks of target times.

<callout icon="⚠️" color="yellow_bg">
	## Split on the target time, not the visit date
	Assign each row by when its **target** is measured: the Feb 8 visit predicts SBP measured on Feb 15, so it belongs to validation. Splitting on the visit date puts outcomes from the validation weeks into training.
</callout>

Disjoint target periods are only the first check:

- **Prospective evaluation**: fit with training labels available by the first validation forecast. Choose the winner with validation labels available by the first test forecast. For an optional refit, use only development labels available by that same test cutoff. Use report arrival times when reports lag measurement.
- **Retrospective comparison**: ignoring delayed labels compares historical periods but cannot establish real-time forecast performance.

![Home SBP forecasts for 30 patients. Of 120 training labels, 91 arrive by the first validation forecast on Feb 2 at 01:58. Of 60 validation labels, 31 arrive by the first test forecast on Feb 16 at 00:04. Open circles mark the 29 late labels at each cutoff. The 30 test labels arrive a week later.](media/target_time_split.png)

### Reference Card: Splitting on Target Time

- `df['visit_date'] + pd.Timedelta(days=7)`: Target time when the forecast horizon is exactly seven days. Use the actual measurement timestamp when it varies.
- `df[df['target_date'] < cutoff]`, `df[(df['target_date'] >= start) & (df['target_date'] < end)]`: Rows whose target falls before a cutoff, or inside one period.
- `df['target_utc'] < pd.Timestamp('2024-01-01', tz='America/Chicago')`: Compare aware UTC target times with a local-midnight boundary written in the local zone; pandas compares instants (06:00 UTC here), so nothing needs converting.
- `len(part)`, `part['target_date'].min()`, `part['target_date'].max()`: Each partition's size and target-time range; check before fitting.
- `fit_rows = train[train['target_date'] <= valid['visit_date'].min()]`: Keep only training labels available by the earliest validation prediction; assumes each label arrives at its target time.
- `selection_rows = valid[valid['target_date'] <= test['visit_date'].min()]`: Compare candidates on the same eligible validation rows. Assume each label arrives at its target time.
- `assert fit_rows['target_date'].max() <= valid['visit_date'].min()`: Check the last fitting label against the first validation forecast. Check the last selection label against the first test forecast the same way.

### Code Snippet: A Chronological Split

Ten Sunday visits from January 4 through March 8 each predict the following Sunday's SBP. Assume the measurement arrives before any forecast later that Sunday.

```python
visits['target_date'] = visits['visit_date'] + pd.Timedelta(days=7)

train = visits[visits['target_date'] < '2026-02-15']
valid = visits[(visits['target_date'] >= '2026-02-15') & (visits['target_date'] < '2026-03-01')]
test = visits[visits['target_date'] >= '2026-03-01']

fit_rows = train[train['target_date'] <= valid['visit_date'].min()]
selection_rows = valid[valid['target_date'] <= test['visit_date'].min()]
len(fit_rows), len(selection_rows), len(test)  # (5, 2, 3)
```

The February 8 visit begins validation after receiving the last training label that morning. The February 22 visit begins testing after receiving the last validation label, so both validation rows can inform selection.

![xkcd 1122: Electoral Precedent. Each rule fits every past election until the next one breaks it, like an overfit model meeting new rows.](media/xkcd_1122.png)

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo1_statistical_modeling.ipynb)

# scikit-learn: One Pattern for Every Model

Scikit-learn models can make different predictions for the same patient. Compare them on the same eligible validation rows.

## Choose the Measure and Baseline

A **metric** measures the error that matters for the task. A **baseline** gives candidates a prediction to beat.

| Intended use | Primary measure | Baseline prediction |
| --- | --- | --- |
| Estimate a numeric outcome from one patient record | Mean absolute error (MAE): average absolute miss, in outcome units | Training patients' mean |
| Forecast next week's CO₂ | MAE in parts per million | Persistence: predict the last known measurement again |

## The Estimator Pattern

A scikit-learn **estimator** learns from training features `X` and outcomes `y` with `fit()`. Like a lab analyzer calibrated against known standards, the fitted model can then take new samples. Pass only their features to `predict()`.

![`LinearRegression().fit()` on the 45 training patients learns sbp = 80.9 + 0.59 * age + 1.09 * bmi; `predict()` then gives 3 new patients 153.3, 136.1, and 149.2 mmHg from age and BMI alone.](media/estimator_pattern.png)

### Reference Card: The Estimator Workflow

| Function / method | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `train_test_split(X, y, test_size=0.2, random_state=42)` | Split independent rows at random when they have no time order (`from sklearn.model_selection import train_test_split`); `random_state` makes the split repeat. Call it twice to carve out train, validation, and test. | `X_train, X_test, y_train, y_test` |
| `model.fit(X, y)` | Learn parameters from features and targets. | The fitted estimator (`model`) |
| `model.predict(X)` | Generate predictions for new rows. | NumPy array |
| `model.score(X, y)` | Return the default score (R² for regression, accuracy for classification). | Float |

## Linear Models for Prediction

`LinearRegression` fits the same least-squares line as `statsmodels`. Its estimator omits standard errors, p-values, and residual diagnostics.

- **Regularization**: a penalty that shrinks coefficients and can reduce overfitting when features are many or correlated. It treats every coefficient alike, so scale features first (`StandardScaler`, below).
- **Ridge** (L2) penalizes the sum of squared coefficients.
- **Lasso** (L1) penalizes the sum of absolute values, which can set some fitted contributions to exactly zero. The pipeline still expects every original input column.
- `alpha` sets the penalty's strength, trading variance for bias: near 0 it is plain least squares; very large, predictions approach the training mean. Choose it on validation rows.

![Coefficients for 10 diabetes features on 264 scaled training patients as alpha grows: Ridge shrinks their overall size without setting any to exactly 0 (tc from -51 to about -12 at alpha 10, while correlated ldl flips from 27 to -3), and Lasso sets some to exactly 0, keeping 7 of 10 at alpha 2.](media/ridge_lasso_paths.png)

### Reference Card: Linear Estimators

| Class / attribute | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `LinearRegression()` | Fit an unregularized linear prediction model (`from sklearn.linear_model import LinearRegression, Ridge, Lasso`). | Estimator |
| `Ridge(alpha=...)` | Fit a linear model with an L2 coefficient penalty; larger `alpha` shrinks more. | Estimator |
| `Lasso(alpha=...)` | Fit a linear model with an L1 penalty that may set coefficients to zero. | Estimator |
| `model.coef_` / `model.intercept_` | Read fitted slopes and intercept after `.fit(...)`. | Array / float |

## Baselines and Pipelines

- Fit preprocessing on the same training rows as the model.
- **Transformer**: a step that changes input columns. For example, `StandardScaler` subtracts each training mean and divides by the training standard deviation.
- **Pipeline**: bundles transformers and a model into one estimator:

```text
X_train --fit-->     [StandardScaler -> LinearRegression]   (learns scaling + coefficients)
X_valid --predict--> [same fitted steps]  --> predictions
```

### Reference Card: Baselines and Pipelines

- `DummyRegressor(strategy='mean')`: Predict the training mean for every row.
- `df.groupby('patient_id')['sbp'].shift(1)`: Persistence baseline: each patient's previous reading, `NaN` on their first row.
- `scaler.fit_transform(X_train)` / `scaler.transform(X_valid)`: Learn training means and scales with `StandardScaler()`, then reuse them. Returns an array.
- `Pipeline([('scale', StandardScaler()), ('model', LinearRegression())])`: Chains named steps; the last is the model (`from sklearn.pipeline import Pipeline`).
- `pipeline.fit(X_train, y_train)` / `pipeline.predict(X_valid)`: Fit every step on training rows. Reuse those steps on validation.
- `pipeline.named_steps['model'].coef_`: Read the model step’s fitted coefficients.
- `ColumnTransformer([(name, steps, columns), ...])`: Sends different columns to different preprocessing steps (`from sklearn.compose import ColumnTransformer`).
- `pipeline.named_steps['preprocess'].get_feature_names_out()`: Names of the prepared columns, such as `categorical__clinic_Marina`; use them to label coefficients.
- `SimpleImputer(strategy='median')`: Fills missing numbers with the training median; `strategy='most_frequent'` fills categories (`from sklearn.impute import SimpleImputer`).
- `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`: One 0/1 column per training category; an unseen category becomes all zeros instead of an error (`from sklearn.preprocessing import OneHotEncoder`).

### Code Snippet: A Baseline and a Linear Pipeline

In the clinic example, 45 training patients set the mean and the scaling. The remaining 15 validate both approaches.

```python
features = ['age', 'bmi']
train, valid = clinic.iloc[:45], clinic.iloc[45:]
baseline = DummyRegressor(strategy='mean').fit(train[features], train['sbp'])
pipeline = Pipeline([('scale', StandardScaler()), ('model', LinearRegression())])
pipeline.fit(train[features], train['sbp'])
pipeline.predict(valid[features])[:3].round(1)  # [153.3, 136.1, 149.2]
```

![`display(model)` in Jupyter draws the fitted mixed-column model: 2 numeric features pass SimpleImputer and StandardScaler, 1 categorical feature passes SimpleImputer and OneHotEncoder to become 2, and all 4 feed Ridge.](media/sklearn_pipeline_diagram.png)

### Code Snippet: Variation with Mixed Numeric and Categorical Columns

A clinic table mixes numbers and site names. Route each column through the preparation it needs: fill missing LDL with the training median and encode sites as indicator columns. One of the two validation patients visits an unfamiliar site and gets zeros in the site columns.

```python
numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                        ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
preprocess = ColumnTransformer([('numeric', numeric, ['age', 'ldl']),
                                ('categorical', categorical, ['site'])])
model = Pipeline([('preprocess', preprocess), ('model', Ridge(alpha=1.0))])
model.fit(clinic_train, clinic_sbp)
model.predict(clinic_valid).shape  # (2,), one prediction per validation patient
```

![xkcd 2899: Goodhart's Law. A metric that becomes a target stops measuring anything, so choose the metric before comparing models and never tune against the test score.](media/xkcd_2899.png)

## Measuring Prediction Error

A forecast can improve on the baseline on average and still miss high readings. The validation residuals show the direction and size of the misses.

![A Lasso's predictions for 89 validation diabetes patients: left, predicted against actual, flatter than the dashed perfect line; right, residuals centered 14.2 points above 0.](media/validation_diagnostics.png)

### Reference Card: `sklearn.metrics`

Import these functions from `sklearn.metrics`.

| Metric | Question it answers | Function | Typical output |
| --- | --- | --- | --- |
| **MAE** (mean absolute error) | Average size of a miss | `mean_absolute_error(y_true, y_pred)` | Target units (mmHg); 0 is perfect |
| **RMSE** (root mean squared error) | Like MAE, but big misses count extra | `np.sqrt(mean_squared_error(y_true, y_pred))` | Target units; always >= MAE |
| **R²** | How much better than predicting the mean of these rows? | `r2_score(y_true, y_pred)` | 1 is perfect; 0 ties the mean; **negative is worse than the mean** |

### Code Snippet: Comparing on Validation Rows

Both models predict SBP for the same 15 validation patients.

```python
for name, fitted in [('mean baseline', baseline), ('linear pipeline', pipeline)]:
    print(name, round(mean_absolute_error(valid['sbp'], fitted.predict(valid[features])), 2))
```

```text
mean baseline 11.73
linear pipeline 7.2
```

Using age and BMI reduces the average miss by 4.53 mmHg against the training-mean baseline.

## Cross-Validation

One validation group gives one estimate of error. **Cross-validation** rotates the held-out group and averages the scores, which helps when rows are scarce.

For 12 weekly forecasts, each fold trains on earlier weeks. One week separates fitting from scoring.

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
- `TimeSeriesSplit(n_splits=3)`: Sort equally spaced forecasts by prediction time. Fit on earlier rows in each split. For irregular observations, define equal periods with dates.

`cross_val_score(model, X, y, cv=splitter, scoring=...)` fits a fresh copy for each split and returns one score per split.

### Code Snippet: Cross-Validation Over Time

Each row in `dev` predicts the following week’s SBP. Labels arrive then, so week 2’s label is available in week 3, before scoring starts in week 4.

```python
dev = dev.sort_values('visit_date')
cv = TimeSeriesSplit(n_splits=3, gap=1)
scores = cross_val_score(LinearRegression(), dev[['sbp_today']], dev['sbp_next_visit'],
                         cv=cv, scoring='neg_mean_absolute_error')
-scores  # one MAE per validation fold, in mmHg
```

`dev` contains only training and validation weeks. scikit-learn negates MAE because its scorers treat larger scores as better.

For multiple patients or irregular visits, split on timestamps and keep rows with the same prediction time together. In every fold, fit only on labels that arrived by the first validation prediction. Use report arrival times when labels are delayed.

## Permutation Importance: What Does the Model Rely On?

**Permutation importance** measures how much a fitted model relies on one feature. Scramble one lab value across patient charts, keep the other columns in place, then measure the increase in validation error. Correlated features can substitute for each other, hiding reliance on either one. A large increase describes the model's behavior, not the effect of changing a patient's lab value.

![Shuffling bmi or ltg raises a Lasso's validation MAE by about 10.5 points, bp by 3.79, and hdl by 2.90; age, ldl, and tch add 0.00 because the Lasso set them to 0.](media/permutation_importance.png)

### Reference Card: `permutation_importance`

`permutation_importance(estimator, X, y, scoring=..., n_repeats=10, random_state=...)` shuffles each column of `X` `n_repeats` times and records how much the score drops (`from sklearn.inspection import permutation_importance`).

Returns an object whose `importances_mean` and `importances_std` hold one value per column.

### Code Snippet: Permutation Importance on Validation Rows

```python
result = permutation_importance(
    pipeline, valid[features], valid['sbp'],
    scoring='neg_mean_absolute_error', n_repeats=10, random_state=42,
)
display(pd.Series(result.importances_mean, index=features).round(2))
```

| Feature | Increase in validation MAE (mmHg) |
| --- | --- |
| age | 4.32 |
| bmi | 1.31 |

## Freeze, Then Test Once

- **Freeze** the winner validation picks: features, preprocessing, and settings stop changing.
- Keep the training fit or refit with the same settings on training and validation rows. For forecasts, use only labels available by the first test prediction for both selection and refitting.
- Either way, evaluate on the test rows exactly once and report that number, disappointing or not. Going back to tweak the model would turn the test set into a second validation set.

![Four models predict one-year diabetes progression on the same validation patients. Lasso has the lowest mean absolute error (42.45 points). Its settings are frozen before refitting and scoring the separate test patients (42.84 points).](media/freeze_test_once.png)

### Reference Card: Freezing and the Final Test

- `model.get_params(deep=False)`: The settings the model was created with; record them, and fix any `random_state`.
- `train_valid = pd.concat([train, valid])`: Combine eligible development rows for an optional final fit. For forecasts, include only labels available by the first test prediction.
- `final.fit(train_valid[features], train_valid[target])`: Refit the selected pipeline with the recorded settings.
- `final.predict(test[features])`: Score these predictions once with the chosen measure.

!["I'm not an ambi-turner. I can't turn left. I can't turn right. But I CAN fit, predict, and score!"](media/really_really__really_ridiculously_good_looking.jpg)

# LIVE DEMO!

[Open Demo 2 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo2_sklearn_prediction.ipynb)

# Classification: Scores, Flags, and Review Capacity

A regression forecast above 200 can flag diabetes progression for review. **Classification** learns to predict the category directly.

## Logistic Regression

**Logistic regression** converts a weighted sum of features to a probability between 0 and 1. Rank biopsies by that probability. A **threshold** flags biopsies above the cutoff.

![Logistic regression's S-shaped curve turns a weighted sum of 0.94 into probability 0.72, which is above the 0.5 threshold, so the patient is flagged 1.](media/logistic_threshold.png)

### Reference Card: Logistic Regression

| Class / attribute | Purpose & arguments | Typical output |
| --- | --- | --- |
| `LogisticRegression(max_iter=1000)` | Linear model for yes/no targets (`from sklearn.linear_model import LogisticRegression`); `predict` gives 0/1. `predict_proba(X)` returns one column per class, and `predict_proba(X)[:, 1]` is P(class 1), the probability used for flags and thresholds. | Estimator / 2-D array |
| `model.coef_` / `model.intercept_` | Read the fitted weights and intercept for the score. | 2-D array / 1-element array |

## Measuring Classification Error

A **confusion matrix** counts true positives (TP, correct flags), false positives (FP, false alarms), false negatives (FN, missed cases), and true negatives (TN, correct negatives). Lower thresholds can catch more cases and raise more false alarms. Choose the threshold on validation data. With 100 call slots, compare **recall**, the share of cases caught, among each model’s top 100.

An **ROC curve** plots recall against the **false-positive rate** (the fraction of negatives flagged) across thresholds. Its area, **ROC AUC**, measures how often a positive outranks a negative. For rare outcomes, also examine **average precision**, which summarizes how many flags are correct across recall levels. **Calibration** checks the probabilities themselves: about 30% of patients assigned 30% risk should have the outcome.

![Lasso predictions for 89 validation patients as a flag for diabetes progression above 200: TN 55, FP 5, FN 17, TP 12, so recall is 12 / 29 = 0.414 and precision is 12 / 17 = 0.706.](media/confusion_matrix.png)

![A logistic regression flagging progression above 200 on the same 89 patients, at every threshold: the ROC curve passes through threshold 0.5 (recall 0.52) and 0.2 (recall 0.79) for an AUC of 0.850, and the precision-recall curve gives an average precision of 0.753 against 0.326 for a random ranking.](media/roc_pr_curves.png)

| Intended use | Primary measure | Baseline prediction |
| --- | --- | --- |
| Classify biopsy measurements | Accuracy: fraction of correct labels | Most common training class |
| Flag patients for follow-up | Recall: fraction of actual cases caught at the available call capacity | Existing flag using the same call budget |

### Reference Card: Classification Metrics

Import these measures from `sklearn.metrics`.

| Metric | Question it answers | Function | Typical output |
| --- | --- | --- | --- |
| **Accuracy** | What fraction of predictions were right? (TP + TN) / all | `accuracy_score(y_true, y_pred)` | 0 to 1 |
| **Precision** | Of the patients we flagged, how many were readmitted? TP / (TP + FP) | `precision_score(y_true, y_pred, zero_division=0)` | 0 to 1; `zero_division=0` returns 0 without a warning when nothing is flagged |
| **Recall** | Of the readmitted patients, how many did we flag? TP / (TP + FN) | `recall_score(y_true, y_pred)` | 0 to 1 |
| **ROC AUC** (binary) | How well do scores rank positives above negatives? | `roc_auc_score(y_true, y_score)` | 0.5 random, 1 perfect. Use probabilities or decision scores for a finer ranking than 0/1 flags. |
| **Average precision** | How precise is the list, averaged over recall levels? | `average_precision_score(y_true, probability)` | 0 to 1; random scores the positive rate |
| Confusion matrix | How many of each outcome? | `confusion_matrix(y_true, y_pred)` | 2x2 array `[[TN, FP], [FN, TP]]` |
| Per-class summary | Precision, recall, F1 (one score that balances the two), and support (number of true rows) for each class; `output_dict=True` returns a dict that `pd.DataFrame(...).T` turns into a table | `classification_report(y_true, y_pred)` | Printed table |

### Code Snippet: Accuracy Hides Missed Readmissions

Of eight patients, three were readmitted. This flag catches one, misses two, and raises one false alarm.

```python
actual = [1, 0, 0, 1, 0, 0, 0, 1]
flagged = [1, 0, 0, 0, 0, 1, 0, 0]
confusion_matrix(actual, flagged)  # [[4, 1], [2, 1]]
```

Accuracy is 5/8, identical to predicting nobody returns. The flag catches 1/3 of readmissions. Precision is 1/2 because one of two flagged patients returned.

![xkcd 534: Genetic Algorithms. A score can improve while an unmeasured consequence gets much worse; include the costs that matter.](media/xkcd_534.png)

# Trees and Forests

A tree can ask different questions in each branch, capturing interactions between measurements.

- **Decision tree**: predicts by asking yes/no questions, such as a blood pressure cutoff after a BMI split. A final group, or **leaf**, predicts its training outcomes’ mean for regression. For classification it estimates class probabilities from training proportions and predicts the most common class.
- A few different training patients can shift the cutoffs.

![A depth-3 regression tree for diabetes progression first asks bmi <= 27.2, then splits on BMI and BP but never age; leaf means run from 101.5 to 268.5, and one leaf holds a single patient.](media/decision_tree.png)

## From One Tree to a Forest

- **Random forest**: grows many trees, each on a random resample of the rows, then averages their numeric predictions for regression or class probabilities for classification.
- **Ensemble**: several models combined into one prediction. Averaging trees reduces sensitivity to any one training sample.
- Forests capture curves and interactions without scaling. Encode categorical text columns before fitting.

![Decision tree: one model, one prediction. Random forest: trees trained in parallel, predictions averaged. XGBoost: trees trained in sequence, each fit to the previous error.](media/trees.webp)

### Reference Card: Random Forests

| Class / method | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `train_test_split(..., stratify=y)` | Split a class label so each part keeps the same share of each class; without it a small split can land lopsided. | Same four parts as before |
| `RandomForestClassifier(n_estimators=..., random_state=...)` / `RandomForestRegressor(...)` | Build a classification or regression forest from randomized trees (`from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor`). | Estimator |
| `max_features=...` | How many features each question may choose from. Defaults to the square root of the count for `RandomForestClassifier` but to all of them for `RandomForestRegressor`; fewer features make the trees less alike. | Setting |
| `max_depth=...`, `min_samples_split=...`, `min_samples_leaf=...` | Limit how deep each tree grows, how many rows a question needs before it splits, and the fewest rows a leaf may hold; smaller trees memorize less. | Settings |
| `n_jobs=-1` | Build trees on all CPU cores at once. | Setting |
| `model.feature_importances_` | Read impurity-based feature importance scores (how much each feature's questions reduced error while training). Tree models only, and measured on the training fit; `permutation_importance` measures held-out reliance for any model. | Array; not causal evidence |

### Code Snippet: Random-Forest Classification

Can the forest beat logistic regression’s 111 correct biopsy labels? Both use 30 cell-nucleus measurements, 341 training biopsies and the same 114 validation biopsies. Stratifying by diagnosis keeps 37% malignant in each split. Malignancy is coded as 1.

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

**Gradient boosting** fits each new tree where the current ensemble still makes errors. This makes boosting a candidate when shallow trees capture useful patterns but leave systematic misses.

## How Boosting Learns

- **Hyperparameter**: a setting you choose before fitting, such as the number of trees, depth, or learning rate; the model does not learn it.
- **Learning rate**: fraction of each new tree’s update added to the prediction. At 0.1, an update of 0.4 changes the prediction by 0.04.
- For squared-error regression each tree fits residuals. **Loss functions** measure the error the model tries to reduce during fitting. For classification, log loss penalizes confident wrong probabilities. Boosting follows the gradient of the chosen loss.

| Step | What Happens | Example |
|------|--------------|---------|
| 1 | The ensemble so far predicts | [5.0, 3.0, 7.0] |
| 2 | Compute the next-step targets | Residuals: [0.5, 0.2, -0.2] |
| 3 | A new tree predicts those targets | Fitted updates: [0.4, 0.3, -0.1] |
| 4 | Add the scaled update to the ensemble | With learning rate 0.1: [5.04, 3.03, 6.99] |
| 5 | Recompute targets and repeat | For N rounds, or until validation stops improving |

![Depth-1 boosted trees with learning rate 0.1 move from the mean, 152.1, toward the BMI trend in small steps: training MAE is 64.1 after 1 tree, 56.5 after 10, and 50.1 after 100.](media/boosting_stages.png)

## `XGBoost` Basics

- **XGBoost** (Extreme Gradient Boosting): fits boosted trees through the scikit-learn estimator interface.
- **Early stopping**: ends training when validation performance stops improving.

![XGBoost's validation log loss on biopsy data is lowest after 55 trees (0.1168). Training stops after 65 trees of a 500-tree budget. The plot numbers rounds starting at 0.](media/xgboost_early_stopping.png)

### Reference Card: XGBoost

| Class / parameter | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `xgb.XGBClassifier(...)` | Build a gradient-boosted classifier (`import xgboost as xgb`). | Estimator |
| `xgb.XGBRegressor(...)` | Build a gradient-boosted regressor; accepts `random_state` and `n_jobs` like `scikit-learn` models. | Estimator |
| `model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)` | Fit trees and monitor validation data after each round. | Fitted estimator |
| `early_stopping_rounds=10` (in the constructor) | Stop after validation performance fails to improve for 10 rounds. | Fewer trees |
| `model.evals_result()['validation_0']['logloss']` | Validation loss after each round, for plotting the early-stopping curve. | List of floats |
| `model.best_iteration` / `model.best_score` | After early stopping: the round with the best validation score (counting from 0), and that score. | Integer / float |

### Reference Card: XGBoost Hyperparameters

| Parameter | What it controls | Starting choice and tradeoff |
| --- | --- | --- |
| `n_estimators` | Boosting rounds | Try 50 to 200; more rounds give more opportunity to fit and overfit |
| `max_depth` | Depth of each tree | Try 3 to 6; deeper trees capture more complexity and can memorize |
| `learning_rate` | Share of each tree's correction added | Try 0.01 to 0.3; smaller steps usually need more rounds |
| `subsample` | Fraction of training rows each tree sees | Try 0.8 to 1.0; sampling can reduce overfitting, but too few rows lose signal |
| `colsample_bytree` | Fraction of features each tree sees | Try 0.8 to 1.0; sampling makes trees less alike, but can omit useful features |

### Code Snippet: XGBoost with Early Stopping

Use the forest’s biopsy split to choose how many boosted trees to keep.

```python
model = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.1,
                          subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=10, random_state=42)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
print(model.best_iteration + 1)  # 55 trees at the lowest validation loss
```

![It's all about family: a boosted ensemble is a family of trees, each one covering for the last one's mistakes](media/fast_furious_family.jpg)

# Neural Networks for Biopsy Classification

- A tree splits on one measurement at a time. A **neural network** can learn several weighted combinations of biopsy measurements in a **layer**, then combine their outputs in another layer.
- Each **neuron** adds up weighted inputs and an intercept. An **activation function** bends that relationship so the network can learn patterns one linear score misses.
- “Deep” refers to multiple layers. Learning new features from earlier layers is called **representation learning**.

## How a Network Learns

- **ReLU**: keeps positive values and turns negatives into 0.
- **Sigmoid**: maps a number to a score between 0 and 1. Here the score estimates the probability of malignancy.
- **Hidden layers**: the layers between the input and the output; every unit feeds every unit in the next layer.

![The biopsy network: 30 measurements feed 64 ReLU units, then 32 ReLU units, then one sigmoid unit that outputs P(malignant); right, the two activation functions.](media/neural_network.png)

- Training repeats one loop: predict, measure the loss (`binary_crossentropy` for yes/no targets), and let the **optimizer** (such as Adam) nudge every weight to reduce it.
- **Epoch**: one pass through the training rows, processed in **batches** of, say, 32.

If training loss keeps falling after validation loss rises, later epochs are fitting details that fail to generalize.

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
| `model.summary()` / `model.count_params()` | Print each layer's output shape and parameter count / return the total number of weights. | Printed table / integer |
| `model.compile(optimizer, loss, metrics)` | Configure optimization, loss, and reported metrics. | Configured model |
| `model.fit(X_train, y_train, epochs=..., batch_size=..., validation_data=(X_valid, y_valid))` | Train for epochs, reporting validation loss and metrics after each; `validation_split=0.2` instead holds out the last 20% of the training rows. | `History` object |
| `history.history` | Per-epoch values such as `loss`, `val_loss`, `accuracy`, `val_accuracy`. | dict of lists |
| `model.predict(X)` | Generate predictions; with a sigmoid output these are estimated probabilities, so `(model.predict(X) > 0.5).astype(int).flatten()` gives 0/1 labels. | NumPy array |
| `model.evaluate(X_test, y_test)` | Calculate loss and configured metrics on held-out data. | Scalar or list |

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
model.count_params()  # 4,097 trainable weights and biases
```

![At a 0.5 cutoff on the 114 validation biopsies used in the classifier snippets, logistic regression, the forest, and the 64-32 network each classify 111 correctly. The majority-class baseline gets 71 right.](media/model_comparison.png)

![xkcd 2173: Trained a Neural Net. Do the task by hand and you can technically say you trained a neural net to do it.](media/xkcd_2173.png)

## Comparing Model Families

A teaching lab has 38 review slots and wants as many malignant cases as possible in them. On a separate validation split of 114 cases, give each method 38 slots and count how many of the 43 malignant cases it catches.

| Ranking | Malignant cases in the first 38 | Malignant cases left for later |
| --- | ---: | ---: |
| Largest mean radius first | 35 | 8 |
| Logistic regression | 38 | 5 |
| Forest, XGBoost or Keras | 38 each | 5 each |

Logistic regression fills all 38 slots with malignant cases. The lab freezes it for testing because the other fitted rankings tie at the 38-slot limit.

![xkcd 2400: Statistics. When the data are good enough, the answer is obvious without any statistics; better data settles what no model choice can.](media/xkcd_2400.png)

# LIVE DEMO!

[Open Demo 3 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/10/demo/demo3_trees_boosting_networks.ipynb)
