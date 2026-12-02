---
notion:
  title_line: "# DLC: Advanced Modeling Topics"
  role: bonus
  status: mapped
  page_id: "3d2d9fdd-1a1a-8135-b60c-cf029cc707a7"
  url: "https://app.notion.com/p/3d2d9fdd1a1a8135b60ccf029cc707a7"
---

# DLC: Advanced Modeling Topics

# A Shared Example Cohort

Most snippets on this page model one synthetic cohort: 3,000 discharged patients from five clinics, with a 30-day readmission flag. The columns follow a causal chain, so the models have real structure to find:

- **Age, BMI, and weekly activity minutes** set systolic blood pressure (SBP), with a curved age effect, an age-by-BMI interaction, and a clinic offset.
- **Age and BMI** set hemoglobin A1c.
- **SBP, A1c, and age** set readmission risk, with a jump above an A1c of 7%.

Run this cell once; later snippets reuse `cohort`, `features`, and the train/test split.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(217)
n = 3000
clinics = ['Mission', 'Sunset', 'Richmond', 'Bayview', 'Marina']
clinic = rng.choice(clinics, n)
age = rng.integers(25, 90, n)
active_min = rng.gamma(2.0, 60, n).round()  # weekly minutes of exercise
bmi = (rng.normal(29, 4, n) - 0.01 * active_min).round(1)
clinic_offset = pd.Series([4, 0, -2, 6, -3], index=clinics)[clinic].to_numpy()
sbp = (118 + 0.5 * (age - 50) + 0.008 * (age - 50) ** 2 + 0.8 * (bmi - 28)
       + 0.03 * (age - 50) * (bmi - 28) - 0.03 * active_min
       + clinic_offset + rng.normal(0, 10, n)).round()
a1c = (5.2 + 0.015 * (age - 50) + 0.08 * (bmi - 28) + rng.gamma(1.5, 0.4, n)).round(1)
risk = -2.0 + 0.03 * (sbp - 130) + 0.3 * (a1c - 6) + 1.0 * (a1c > 7) + 0.02 * (age - 60)
readmit_30d = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)

cohort = pd.DataFrame({'clinic': clinic, 'age': age, 'active_min': active_min,
                       'bmi': bmi, 'sbp': sbp, 'a1c': a1c, 'readmit_30d': readmit_30d})
features = ['age', 'active_min', 'bmi', 'sbp', 'a1c']
X_train, X_test, y_train, y_test = train_test_split(
    cohort[features], cohort['readmit_30d'], test_size=0.25,
    stratify=cohort['readmit_30d'], random_state=42)
print(round(cohort['readmit_30d'].mean(), 3))  # 0.133
```

# More scikit-learn Tools

The lecture's main path uses linear models, random forests, and gradient boosting. Once that workflow feels routine, benchmark other candidates whose assumptions fit the task, always against the same baseline, split, and metric:

- Classification: `SVC`, a support vector classifier that looks for the widest possible boundary between classes, beside the lecture's `LogisticRegression`.
- Unsupervised work: `KMeans` for clustering patients into care-need groups and `PCA` for compressing dozens of correlated labs into a few components. Neither uses a target column.
- Selection: `GridSearchCV` for hyperparameter tuning within the training data (examples under Hyperparameter Tuning Strategies below).
- Patient groups in one split: `GroupShuffleSplit(n_splits=1, test_size=0.2)` does for a single train/validation split what `GroupKFold` does for folds; pass `groups=df['patient_id']` to `split(X, y, groups=...)`.
- Delayed targets: `TimeSeriesSplit(gap=n)` leaves `n` rows out between each training block and the block it scores. Choose a gap large enough that every retained label was available at that fold's first prediction cutoff; a row count is not a fixed time delay with irregular visits.

_Let validation evidence decide, not a favorite algorithm. Blue steel is a style, not a model-selection rule._

# Other Boosting Libraries

Beyond `XGBoost`, two other gradient-boosting libraries are common. Neither is part of Lecture 10's recorded environment; add them to the demo folder's environment with `uv add lightgbm catboost` (Lecture 03), or run `%pip install lightgbm catboost` in Colab, before trying them.

## `LightGBM`

- Designed for efficient training and memory use
- A candidate when scale or training speed is an important constraint, such as millions of claims lines

## `CatBoost`

- Provides native mechanisms for categorical features
- A candidate when the table contains important categorical variables, such as clinic, payer, or discharge disposition

_Benchmark them under the same split, measure, and budget. Blue steel, magnum, and le tigre are all amazing, just slightly different, so test them on your data._

# Hyperparameter Tuning Strategies

## Grid Search and Random Search

**Grid search** tries every listed combination of settings; **random search** samples combinations from specified ranges. Each compares cross-validation scores within training data, keeping the final test out of tuning. A larger search costs more fits and gives more chances to select a lucky validation result.

### Reference Card: Grid and Random Search Tools

- `GridSearchCV(model, param_grid, cv=5, scoring='roc_auc')`: Fit every combination in `param_grid`; read `best_params_` and `best_score_`.
- `RandomizedSearchCV(model, param_distributions, n_iter=20, random_state=...)`: Fit `n_iter` sampled combinations; distributions such as `scipy.stats.randint(2, 12)` sample integers.
- `cross_val_score(model, X, y, cv=5, scoring=...)`: Score one fixed setting across folds.

### Code Snippet: Tuning a Readmission Forest

```python
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

param_grid = {
    'n_estimators': [100, 300],
    'max_depth': [3, 5, None],
    'min_samples_leaf': [1, 10, 50],
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid,
                    cv=5, scoring='roc_auc', n_jobs=-1)
grid.fit(X_train, y_train)
print(grid.best_params_)  # {'max_depth': 3, 'min_samples_leaf': 10, 'n_estimators': 100}
print(round(grid.best_score_, 3))  # 0.74

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    {'max_depth': randint(2, 12), 'min_samples_leaf': randint(1, 100)},
    n_iter=20, cv=5, scoring='roc_auc', random_state=42, n_jobs=-1)
search.fit(X_train, y_train)
print(search.best_params_, round(search.best_score_, 3))  # {'max_depth': 3, 'min_samples_leaf': 4} 0.74
```

The grid fit 18 settings and the random search 20; both land at a cross-validated AUC of 0.74. Shallow trees win because the cohort's risk depends on only three columns, with one step at an A1c of 7%.

## Bayesian Optimization

**Bayesian optimization** uses scores from earlier trials to choose promising settings for the next trial. Here it minimizes negative cross-validation AUC, so a smaller objective means a better score; the test rows stay unused.

This optional example requires `scikit-optimize`, which is not part of Lecture 10's recorded core environment. Add it to the demo folder's environment with `uv add scikit-optimize` (Lecture 03), or run `%pip install scikit-optimize` in Colab, before running the example.

### Reference Card: Bayesian Optimization Tools

- `gp_minimize(objective, space, n_calls=20, random_state=...)`: Minimize `objective` with a Gaussian process; `result.x` holds the best settings and `result.fun` the best objective.
- `Integer(low, high, name=...)`, `Real(low, high, prior='log-uniform', name=...)`, `Categorical([...])`: Define the search space.
- `@use_named_args(space)`: Pass each trial's settings to the objective as keyword arguments.

### Code Snippet: Bayesian Search for XGBoost Settings

An XGBoost search can vary `max_depth` to limit each tree’s complexity and pair smaller `learning_rate` values with more boosting rounds (`n_estimators`). Two further settings, `subsample` and `colsample_bytree`, control the fractions of rows and features each tree sees.

```python
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.utils import use_named_args
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

space = [
    Integer(50, 300, name='n_estimators'),
    Real(0.01, 0.3, prior='log-uniform', name='learning_rate'),
    Integer(2, 6, name='max_depth'),
]

@use_named_args(space)
def objective(**params):
    model = XGBClassifier(**params, random_state=42)
    return -cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc').mean()

result = gp_minimize(objective, space, n_calls=20, random_state=42)
print(result.x[0], round(result.x[1], 3), result.x[2])  # 199 0.013 2
print(round(-result.fun, 3))  # 0.74
```

Twenty guided trials reach the same 0.74 as the forest grid. The ceiling comes from the signal in five columns, not from the search method.

# Model Interpretability and Explainability

## SHAP Values

**SHAP values** allocate a model's prediction among its input features relative to a reference prediction. A positive value raises the explained output and a negative one lowers it; the output scale depends on the model and explainer. These explain fitted predictions, not causal effects, and correlated features complicate the allocation.

This optional example requires SHAP, which is not part of Lecture 10's recorded core environment. Add it to the demo folder's environment with `uv add shap` (Lecture 03), or run `%pip install shap` in Colab, before running the example.

### Reference Card: SHAP Tools

- `shap.TreeExplainer(model)`: Create an explainer for a tree-based model.
- `explainer(X)`: Return SHAP values with `.values`, `.base_values`, and feature names.
- `shap.plots.beeswarm(shap_values)`: Show each feature's effect across patients, colored by the feature's value.
- `shap.plots.bar(shap_values)`: Rank features by mean absolute SHAP value.

### Code Snippet: Explaining a Readmission Model

```python
import shap
from xgboost import XGBClassifier

model = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

shap.plots.beeswarm(shap_values)
shap.plots.bar(shap_values)
print(pd.Series(np.abs(shap_values.values).mean(axis=0), index=features)
      .sort_values(ascending=False).round(3))
```

```text
sbp           0.697
a1c           0.166
active_min    0.165
age           0.148
bmi           0.128
dtype: float32
```

SBP ranks first because it carries both its own effect and much of age's (correlation 0.69). The generator gives activity no direct path to readmission: its 0.165 is borrowed through SBP and BMI, a reminder that SHAP explains the model, not the cause.

## Partial Dependence Plots

**Partial dependence** varies one or two features while averaging predictions over the other columns. It shows the fitted response shape, not what changing a patient's feature would cause. Strongly correlated columns can create unrealistic combinations, such as a BMI of 40 paired with a weight of 50 kg when both are inputs.

### Reference Card: Partial Dependence Tools

- `PartialDependenceDisplay.from_estimator(model, X, features, grid_resolution=20)`: Plot one curve per feature name and one heatmap per `(feature, feature)` pair.
- Partial dependence needs float columns; scikit-learn 1.9 raises `ValueError` for integer columns such as `age`, so cast them with `.astype(float)` first.

### Code Snippet: Plotting Readmission Risk Against A1c and SBP

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, random_state=42)
model.fit(X_train, y_train)
PartialDependenceDisplay.from_estimator(
    model, X_train, ['a1c', 'sbp', ('bmi', 'sbp')], grid_resolution=20)
```

Expected output: two line plots and one heatmap. Average predicted risk stays near 0.12 for A1c up to 6.3% and climbs to 0.18 by 7%, where the generator adds its jump. The SBP curve rises from 0.08 to 0.27 between 100 and 145 mmHg. The default grid spans the 5th to 95th percentiles, so the A1c axis stops at 7%.

# More OLS Inference and Diagnostics

## Bootstrap Intervals

Draw the patients **with replacement**, refit, and keep the BMI coefficient. Repeat 1,000 times: the middle 95% of the refitted coefficients is a **bootstrap percentile interval**. It does not rely on the normal-error assumption behind `results.conf_int()`.

![The middle 95% of 1,000 bootstrap BMI coefficients beside the OLS interval.](media/bootstrap_interval.png)

### Code Snippet: Bootstrap Percentile Bounds

`clinic.sample(frac=1, replace=True)` draws one sample of 60 rows with replacement. `bmi_slopes` holds the 1,000 refitted coefficients.

```python
np.percentile(bmi_slopes, [2.5, 97.5]).round(2)  # array([0.5 , 1.75])
```

The bootstrap interval, 0.50 to 1.75 mmHg per BMI unit, is close to the OLS interval, 0.52 to 1.86.

## Normality and Shape

- **Q-Q plot**: compares ordered residuals with normal-distribution quantiles. Roughly straight points support normality; bending tails suggest skew or extreme errors. Small samples need normal errors for exact OLS intervals.
- **Anscombe's quartet**: four datasets with the same fitted line and R². Only a plot tells them apart.

![Q-Q plots: normal residuals follow the line (left), skewed ones bend away (right).](media/ols_qq.png)

![Anscombe's quartet: one fitted line and one R² for four different shapes.](media/anscombe_quartet.png)

## Power and Multiple Comparisons

- **Statistical power**: the probability of detecting an effect of a given size. Small studies can miss meaningful effects.
- **Bonferroni** and **Holm** adjust p-values for the number of tests.

### Reference Card: Power and Adjusted p-values

- `sm.qqplot(results.resid, line='s')`: Q-Q plot with a reference line.
- `multipletests(pvalues, method='holm')`: Reject flags and adjusted p-values; `'bonferroni'` also works (`statsmodels.stats.multitest`).
- `TTestIndPower().solve_power(effect_size=0.5, alpha=0.05, power=0.8)`: Patients per group to detect a half-SD difference, `63.8` (`statsmodels.stats.power`).

# Advanced Statistical Modeling

Choose an inferential model when the question requires interpretable parameters, uncertainty, or hypothesis tests and its design and model assumptions are defensible. Inference quantifies associations under assumptions; prediction estimates performance on new data. Neither alone establishes causation.

## Generalized Linear Models (GLMs)

Linear regression suits a numeric outcome that scatters evenly around the fitted line. **Generalized linear models** keep the same formula interface but change how the outcome is modeled:

- Logistic regression for binary outcomes, such as 30-day readmission
- Poisson regression for counts, such as ED visits (`family=sm.families.Poisson()`).
- Negative binomial regression for counts that vary more than Poisson allows (`family=sm.families.NegativeBinomial()` fixes the extra-variation setting `alpha` at 1; `smf.negativebinomial(formula, data)` estimates it).
- Gamma regression for positive, right-skewed values, such as length of stay or claim cost
- Use when: You need statistical inference for outcomes that are not normal

For either count model, `offset=np.log(df['years'])` accounts for unequal follow-up times. An **offset** has its coefficient fixed at 1, so the model compares visit rates per year.

## Mixed Effects Models

**Mixed effects** combine shared slopes with group-specific variation, such as different baseline SBP across clinics. The example gives each clinic a **random intercept**, allowing rows in the same clinic to share an offset instead of assuming all rows are independent. For weekly SBP readings, a random intercept per patient captures differences in baseline SBP. **Generalized estimating equations (GEE)** estimate average slopes with standard errors that account for correlation among readings from the same patient.

### Reference Card: Mixed Effects Model Tools

- `smf.mixedlm(formula, data, groups=data['clinic'])`: Build a linear mixed model with a random intercept per group.
- `result.fe_params`: Fixed-effect slopes shared by every clinic.
- `result.random_effects`: Each group's estimated offset from the overall intercept.

### Code Snippet: Clinic Offsets in SBP

```python
import statsmodels.formula.api as smf

result = smf.mixedlm('sbp ~ age + bmi + active_min', data=cohort,
                     groups=cohort['clinic']).fit()
print(result.fe_params.round(2))
print(pd.Series({clinic: effect.iloc[0]
                 for clinic, effect in result.random_effects.items()}).round(1))
```

```text
Intercept     62.71
age            0.61
bmi            1.02
active_min    -0.03
dtype: float64
Bayview     5.1
Marina     -4.2
Mission     3.0
Richmond   -2.9
Sunset     -1.0
dtype: float64
```

The generator's clinic offsets, centered, are 5, -4, 3, -3, and -1 mmHg; the model recovers each within 0.3.

## Survival Analysis

A time-to-event outcome, such as days to the first ED visit, is **censored** when a patient's record ends before the event. A censored patient contributes follow-up through their last known day. Dropping them or counting them as event-free beyond that day can bias the estimates. **Kaplan-Meier** estimates the share still event-free at each day. **Cox regression** estimates **hazard ratios**, how much each feature multiplies the event rate.

This optional example requires `lifelines`, which is not part of Lecture 10's recorded core environment. Add it with `uv add lifelines` (Lecture 03), or run `%pip install lifelines` in Colab.

### Reference Card: Survival Tools

- `KaplanMeierFitter().fit(durations, event_observed=events)`: Event-free curve; `events` is 1 for an observed event, 0 for censored (`from lifelines import CoxPHFitter, KaplanMeierFitter`).
- `km.survival_function_at_times([90, 180])`, `km.plot_survival_function()`: Event-free share at given days; the curve with its confidence band.
- `CoxPHFitter().fit(df, duration_col=..., event_col=...)`: Proportional-hazards regression on every other column of `df`.
- `cox.hazard_ratios_`, `cox.summary`: Hazard ratio per feature; coefficients with confidence intervals and p-values.

### Code Snippet: Days to the First ED Visit

The cell adds a simulated time to the first ED visit, faster with higher A1c, and a record end between 30 and 365 days.

```python
from lifelines import CoxPHFitter, KaplanMeierFitter

rng_ed = np.random.default_rng(10)
days_to_visit = rng_ed.exponential(400 / np.exp(0.5 * (cohort['a1c'] - 6)))
followup = rng_ed.uniform(30, 365, n)  # days until the patient's record ends
cohort['ed_days'] = np.minimum(days_to_visit, followup).round(1)
cohort['ed_visit'] = (days_to_visit <= followup).astype(int)
print(round(1 - cohort['ed_visit'].mean(), 3))  # 0.64 had no observed visit

km = KaplanMeierFitter().fit(cohort['ed_days'], event_observed=cohort['ed_visit'])
print(km.survival_function_at_times([90, 180, 365]).round(3))

cox = CoxPHFitter().fit(cohort[['ed_days', 'ed_visit', 'a1c', 'age']],
                        duration_col='ed_days', event_col='ed_visit')
print(cox.hazard_ratios_.round(2))
```

```text
0.64
90     0.805
180    0.644
365    0.422
Name: KM_estimate, dtype: float64
covariate
a1c    1.63
age    1.00
Name: exp(coef), dtype: float64
```

- 64% had no observed visit, but most of them left follow-up early. Kaplan-Meier estimates that only 42% stay visit-free for a full year.
- Each extra point of A1c multiplies the visit rate by 1.63; the simulation used exp(0.5) = 1.65. Age has no effect in the simulation, and its ratio is 1.00.

# Advanced Deep Learning

## Dropout and L2 in Keras

- **Dropout**: randomly masks a fraction of units during training; all units are active when the model predicts. Like L2, it is a regularization choice to validate against a plain network, not a guarantee against overfitting.

![The plain 64-32 network's validation loss turns up after epoch 20, while with dropout and L2 the two curves fall together; both get 111 of 114 validation biopsies right (0.9737).](media/keras_dropout_curves.png)

### Reference Card: Dropout and L2 Layers

| Method / class | Purpose & arguments | Typical output |
| :--- | :--- | :--- |
| `keras.layers.Dropout(0.3)` | During training, randomly zero 30% of the previous layer's outputs. | Layer |
| `Dense(..., kernel_regularizer=keras.regularizers.l2(0.01))` | Add an L2 penalty on that layer's weights (the Ridge idea from the linear-estimator card). The loss Keras reports then includes the penalty, so compare such a network with others on accuracy, not loss. | Layer |

# Other Deep-Learning Frameworks

The lecture uses TensorFlow/Keras for its worked example. That is a teaching choice, not a universal ranking.

## `PyTorch`

`PyTorch` provides an eager, Python-oriented interface used in research and production. It is not part of Lecture 10's recorded environment.

- **PyTorch:** Eager execution and a Python-oriented modeling ecosystem
- **TensorFlow/Keras:** High-level Keras APIs within TensorFlow's broader modeling and deployment ecosystem
- **Both:** Used for research and production; neither role belongs exclusively to one framework
- **Choice:** Depends on required libraries, deployment target, team expertise, maintenance, and measured performance

# Time Series Modeling

When each observation depends on the ones just before it, `statsmodels` offers dedicated time-series tools:

- ARIMA models for forecasting, such as daily ED arrivals or weekly flu-like illness visits
- Seasonal decomposition into trend, weekly cycle, and remainder
- Use when: You have temporal dependencies in your data

# Production Deployment Considerations

## Model Serialization

**Serialization** saves a fitted model so another session can use it. Keep its preprocessing, ordered feature names, and environment versions with it: the same weights with differently scaled or reordered inputs give different predictions.

### Reference Card: Model Serialization Tools

- `joblib.dump(obj, 'readmit_model.joblib')`: Save a fitted scikit-learn object, or a dict holding one with its metadata.
- `joblib.load('readmit_model.joblib')`: Load it back.
- `model.save('model.keras')`: Save a Keras model in the native `.keras` format.
- `model.export('saved_model')`: Export a TensorFlow SavedModel for serving (Keras 3).

### Code Snippet: Packaging a Readmission Pipeline

```python
import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
joblib.dump({
    'pipeline': pipeline,
    'features': features,
    'trained_through': '2025-06-30',
    'sklearn_version': sklearn.__version__,
}, 'readmit_model.joblib')

package = joblib.load('readmit_model.joblib')
new_patient = pd.DataFrame([{'a1c': 7.8, 'sbp': 152, 'bmi': 31.0, 'active_min': 30, 'age': 71}])
print(package['pipeline'].predict_proba(new_patient[package['features']])[:, 1].round(2))  # [0.53]
```

The new patient's columns arrive in a different order; indexing with the saved `features` list restores the training order before scoring.

Pickle/joblib files can execute arbitrary code while loading. Load them only from a trusted, integrity-checked source in a compatible environment; never treat an uploaded or untrusted pickle as data. For Keras, use `keras.models.load_model('model.keras')` for the native format; use the exported SavedModel with a serving/runtime tool rather than passing it to `load_model`.

# Advanced Feature Engineering

## Automated Feature Engineering

**Feature engineering** turns raw records into model inputs. A patient-level model needs one row per patient, so encounter-level rows are aggregated: counts, means, maxima, and distinct types. Each aggregate must use only encounters before the **prediction cutoff**; a later encounter in a feature leaks the future.

### Code Snippet: Encounter Features Before a Cutoff in pandas

```python
patients = pd.DataFrame({'patient_id': ['P01', 'P02', 'P03'], 'birth_year': [1948, 1971, 1990]})
encounters = pd.DataFrame({
    'encounter_id': range(7),
    'patient_id': ['P01', 'P01', 'P01', 'P02', 'P02', 'P03', 'P03'],
    'admit_time': pd.to_datetime(['2025-01-04', '2025-02-11', '2025-03-20', '2025-01-15',
                                  '2025-03-02', '2025-02-08', '2025-04-01']),
    'encounter_type': ['ED', 'inpatient', 'ED', 'clinic', 'ED', 'clinic', 'clinic'],
    'los_days': [0.3, 4.0, 0.4, 0.1, 0.5, 0.1, 0.1],
})

history = encounters[encounters['admit_time'] < pd.Timestamp('2025-03-01')]
display(history.groupby('patient_id').agg(
    n_encounters=('encounter_id', 'count'),
    mean_los=('los_days', 'mean'),
    max_los=('los_days', 'max'),
    n_types=('encounter_type', 'nunique'),
))
```

| patient_id | n_encounters | mean_los | max_los | n_types |
| --- | --- | --- | --- | --- |
| P01 | 2 | 2.15 | 4.0 | 2 |
| P02 | 1 | 0.10 | 0.1 | 1 |
| P03 | 1 | 0.10 | 0.1 | 1 |

The three encounters after March 1 stay out of every feature.

## Polynomial and Interaction Features

**Polynomial features** add powers such as `age²`; **interaction features** add products such as `age * bmi`, letting BMI's contribution to SBP depend on age. Validate this extra flexibility against the plain linear model.

### Reference Card: Polynomial Feature Tools

- `PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)`: Add pairwise products only.
- `PolynomialFeatures(degree=2, include_bias=False)`: Add products and squares.
- `poly.get_feature_names_out()`: Name the generated columns.

### Code Snippet: Reading an Interaction Coefficient

How much does fitted SBP change with BMI at ages 40 and 60?

```python
import statsmodels.formula.api as smf

terms = smf.ols('sbp ~ age * bmi', data=cohort).fit().params
ages = np.array([40, 60])
bmi_slopes = terms['bmi'] + ages * terms['age:bmi']
pd.Series(bmi_slopes, index=ages, name='BMI slope').round(2)
```

| Age (years) | Fitted SBP change per BMI unit (mmHg) |
| --- | --- |
| 40 | 0.63 |
| 60 | 1.26 |

The `age:bmi` coefficient is 0.031. Each additional year of age increases the fitted BMI slope by 0.031 mmHg per BMI unit.

### Code Snippet: Does SBP Need an Age-by-BMI Term?

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

X_vitals = cohort[['age', 'bmi']]
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False).fit(X_vitals)
print(poly.get_feature_names_out())  # ['age' 'bmi' 'age bmi']

candidates = {
    'linear': LinearRegression(),
    'interaction': make_pipeline(PolynomialFeatures(degree=2, interaction_only=True, include_bias=False), LinearRegression()),
    'degree 2': make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression()),
}
for name, model in candidates.items():
    print(name, cross_val_score(model, X_vitals, cohort['sbp'], cv=5, scoring='r2').mean().round(3))
```

```text
linear 0.551
interaction 0.571
degree 2 0.59
```

Each added term raises cross-validated R² because the generator contains both the interaction and the squared age term.
