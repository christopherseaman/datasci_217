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

# Demo 3: Which Specimens Belong in the First Review Batch?

Dr. Kim’s methods group is helping a pathology teaching lab plan its first review session. Students will review every archived breast specimen. For this exercise, one third of the cases fit in the first session. Which ranking brings the most known malignant cases into that session? This exercise uses existing diagnoses to evaluate a teaching queue.

Run the cells from top to bottom.

```python
# Intel Mac users need Colab for TensorFlow. If Colab requests a restart, restart and rerun from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 matplotlib==3.11.1 scikit-learn==1.9.0 xgboost==2.1.4 "tensorflow==2.21.0; sys_platform != 'darwin' or platform_machine != 'x86_64'"
```

## Core walkthrough

### 1. What does the lab know before review?

The Wisconsin Diagnostic Breast Cancer dataset ships with scikit-learn. Each row describes one case. Its 30 measurements summarize cell nuclei in a digitized image of a fine needle aspirate. **Malignant** is the positive outcome we want to find. The source codes malignant as 0 and benign as 1, so reverse that coding before taking a model's probability for class 1.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

archive = load_breast_cancer(as_frame=True)
X = archive.data
y = archive.target.eq(0).astype(int).rename("malignant")
print(dict(enumerate(archive.target_names.tolist())))
X_train, X_hold, y_train, y_hold = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_valid, X_test, y_valid, y_test = train_test_split(
    X_hold, y_hold, test_size=0.5, stratify=y_hold, random_state=42
)
print("Training, validation, test cases:", len(X_train), len(X_valid), len(X_test))

fig, ax = plt.subplots(figsize=(6, 4))
for label, name in [(0, "Benign"), (1, "Malignant")]:
    group = X_train.loc[y_train == label]
    ax.scatter(group["mean radius"], group["mean concavity"], s=15, alpha=0.6, label=name)
ax.set(xlabel="Mean radius", ylabel="Mean concavity", title="Training specimens by archived diagnosis")
ax.legend()
plt.show()
```

Expect 341 training cases, 114 validation cases and 114 test cases. Larger, more concave nuclei appear more often among malignant specimens. The overlapping points leave room for the other measurements to help.

### 2. How many malignant cases fit in the first session?

Set the rule before comparing models. Give each ranking exactly 38 of the 114 validation slots. Choose the highest **recall**, the fraction of all malignant cases in those slots. At fixed capacity, finding one more malignant case also means assigning one fewer benign case to the first session. Break tied scores by original row number. If two approaches catch the same number, take the first in this order. Radius, logistic regression, random forest, XGBoost, Keras.

The lab can rank cases by mean radius without fitting a model. As a separate reference, predicting benign for everyone shows how accuracy can reward a classifier that misses every malignant case.

```python
from sklearn.metrics import confusion_matrix

def first_session(scores, cases):
    ranked = pd.Series(np.asarray(scores), index=cases.index).sort_index()
    selected = ranked.nlargest(len(cases) // 3, keep="first").index
    return cases.index.isin(selected)

def results(truth, selected):
    tn, fp, fn, tp = confusion_matrix(truth, selected, labels=[0, 1]).ravel()
    return {"slots": tp + fp, "malignant first": tp, "malignant later": fn,
            "benign first": fp, "benign later": tn, "recall": tp / (tp + fn),
            "accuracy": (tp + tn) / len(truth)}

always_benign = np.zeros(len(y_valid), dtype=int)
radius = X_valid["mean radius"]
display(pd.DataFrame({"Always benign": results(y_valid, always_benign),
                      "Radius": results(y_valid, first_session(radius, X_valid))}).T.round(3))
```

Expect the always-benign classifier to score 62.3% accuracy while missing all 43 malignant cases. The radius ranking puts 35 malignant cases and three benign cases in the first session.

### 3. Can a weighted score improve on radius alone?

- Fit logistic regression to learn one weight per measurement. Learn the scaling from the training cases.
- Rank the validation cases by their estimated probability of malignancy. Compare the first 38 with the radius rule.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

scale = StandardScaler().fit(X_train)
train = scale.transform(X_train)
valid = scale.transform(X_valid)

logistic = LogisticRegression(max_iter=1000).fit(train, y_train)
logistic_scores = logistic.predict_proba(valid)[:, 1]
display(pd.Series(results(y_valid, first_session(logistic_scores, X_valid))).round(3))
```

Logistic regression puts 38 malignant specimens in 38 slots, three more than the radius rule. This is the most any ranking can catch at this capacity. A more flexible model can still rank different specimens first.

### 4. What does a 0.5 cutoff flag?

A **cutoff** turns each probability into a yes or no flag. **Precision** is the fraction of flagged cases that are malignant. Compare the default 0.5 cutoff with a lower 0.2 cutoff.

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score

cutoff_results = {}
for cutoff in [0.5, 0.2]:
    flagged = (logistic_scores >= cutoff).astype(int)
    display(pd.DataFrame(confusion_matrix(y_valid, flagged), index=["benign", "malignant"],
                         columns=[f"below {cutoff}", f"flagged at {cutoff}"]))
    cutoff_results[cutoff] = {"flagged": flagged.sum(), "accuracy": accuracy_score(y_valid, flagged),
                              "precision": precision_score(y_valid, flagged, zero_division=0),
                              "recall": recall_score(y_valid, flagged)}
display(pd.DataFrame.from_dict(cutoff_results, orient="index").rename_axis("cutoff").round(3))
```

At 0.5, logistic regression flags 40 cases. All 40 are malignant (precision 1.000), three malignant cases fall below the cutoff (recall 0.930), and accuracy is 0.974. At 0.2, it flags 44 cases and catches all 43 malignant ones (recall 1.000), at the cost of one benign flag (precision 0.977, accuracy 0.991). Both cutoffs flag more than the 38 first-session slots, so the next steps rank cases by score and fill the slots in order.

### 5. Do trees or a network earn a place ahead of logistic regression?

- A forest averages trees fitted to different samples of cases and features. XGBoost adds trees that correct earlier errors.
- Stop boosting after 15 rounds without lower validation log loss. Log loss penalizes confident wrong probabilities. It chooses the number of trees. Recall in 38 slots still chooses the ranking.

```python
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=42).fit(train, y_train)
boost = XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.1, early_stopping_rounds=15,
                      eval_metric="logloss", random_state=42, n_jobs=1)
boost.fit(train, y_train, eval_set=[(valid, y_valid)], verbose=False)
print("Best number of boosting rounds:", boost.best_iteration + 1)
loss = boost.evals_result()["validation_0"]["logloss"]
ax = pd.Series(loss, index=range(1, len(loss) + 1)).plot()
ax.axvline(boost.best_iteration + 1, color="tab:orange", linestyle="--")
ax.set(xlabel="Boosting round", ylabel="Validation log loss", title="When does another tree stop helping?")
plt.show()
```

The dashed line marks 148 trees, where validation log loss is lowest.

A small Keras network learns 12 combinations of measurements in a hidden layer. Its sigmoid output gives a score between 0 and 1. The scaler above learned its center and spread on training cases only. TensorFlow may print a line starting `E0000` that mentions `use_unbounded_threadpool`; it is a harmless startup message, and the cell still runs.

```python
import tensorflow as tf
from tensorflow import keras

keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()
network = keras.Sequential([keras.layers.Input(shape=(train.shape[1],)),
                            keras.layers.Dense(12, activation="relu"),
                            keras.layers.Dense(1, activation="sigmoid")])
network.compile(optimizer="adam", loss="binary_crossentropy")
history = network.fit(train, y_train, validation_data=(valid, y_valid), epochs=20, batch_size=32, verbose=0)
print("Network weights and biases:", network.count_params())
curves = pd.DataFrame(history.history)[["loss", "val_loss"]].set_axis(range(1, 21)).rename_axis("epoch")
ax = curves.plot()
ax.set(xlabel="Epoch", ylabel="Log loss", title="Is the network still improving after 20 epochs?")
plt.show()
display(curves.tail(1).round(3))

def scores_for(name, cases):
    if name == "Radius":
        return cases["mean radius"]
    prepared = scale.transform(cases)
    if name == "Keras":
        return network.predict(prepared, verbose=0).ravel()
    return models[name].predict_proba(prepared)[:, 1]

models = {"Logistic": logistic, "Forest": forest, "XGBoost": boost}
candidates = ["Radius", *models, "Keras"]
validation = pd.DataFrame({
    name: results(y_valid, first_session(scores_for(name, X_valid), X_valid)) for name in candidates
}).T
winner = validation["recall"].idxmax()
display(validation.round(3))
print("Frozen ranking:", winner)
```

Both losses are still falling at epoch 20: 0.087 on training cases and 0.073 on validation cases. Validation loss has not started to rise, so 20 epochs stop before overfitting. Passing `validation_data` only scores each epoch and leaves the fitted weights unchanged. In the seeded run, all four fitted models catch 38 of 43 malignant cases (88.4%). The tie rule selects logistic regression. On another machine Keras scores can vary slightly.

The tie on 114 validation cases may hide a difference. Compare the three scikit-learn-compatible families on shared folds of the 455 training and validation cases, scored by ROC AUC. **ROC AUC** is the chance that a random malignant case scores above a random benign case. The pipeline refits the scaler inside each fold. XGBoost uses the 148 trees chosen above without early stopping. Keras is not a scikit-learn estimator, so it stays out.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

X_dev = pd.concat([X_train, X_valid])
y_dev = pd.concat([y_train, y_valid])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
families = {
    "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=boost.best_iteration + 1, max_depth=2, learning_rate=0.1,
                             eval_metric="logloss", random_state=42, n_jobs=1),
}
auc = pd.DataFrame({name: cross_val_score(model, X_dev, y_dev, cv=cv, scoring="roc_auc")
                    for name, model in families.items()})
display(auc.agg(["mean", "std"]).T.round(3))

ax = auc.plot(style="o", figsize=(6, 3.5), legend=False)
ax.scatter(range(3), auc.mean(), marker="_", s=600, color="black", zorder=3)
ax.set(xticks=range(3), xticklabels=auc.columns, xlim=(-0.5, 2.5), ylabel="ROC AUC per fold",
       title="Do the families differ across the same five folds?")
plt.show()
```

Logistic regression averages 0.994 AUC (standard deviation 0.007), the forest 0.987 (0.015) and XGBoost 0.995 (0.005). The largest gap, 0.008 between XGBoost and the forest, is smaller than the forest's fold-to-fold standard deviation. Gaps within about one fold standard deviation are noise, so the tie rule still freezes logistic regression.

### 6. How does the ranking perform on 114 held-out specimens?

Use the frozen, fitted ranking once on the held-out cases. Each horizontal bar shows recall, labeled with malignant cases caught out of all malignant cases. The highlighted validation bar identifies the choice that goes forward. The test bar shows what that choice delivered on different specimens.

```python
test_scores = scores_for(winner, X_test)
selected = first_session(test_scores, X_test)
final = results(y_test, selected)
display(pd.Series(final, name="Test").round(3))

summary = pd.concat([validation, pd.DataFrame([final], index=["test"])])
summary.index = [f"{name} (chosen)" if name == winner else name for name in candidates] + [f"{winner} (test)"]
caught = summary["malignant first"].astype(int)
labels = (caught.astype(str) + "/" + (caught + summary["malignant later"].astype(int)).astype(str)).tolist()
colors = ["tab:blue" if name == winner else "lightgray" for name in candidates] + ["tab:orange"]
ax = summary["recall"].plot.barh(color=colors, figsize=(7, 3.5))
ax.invert_yaxis()
ax.bar_label(ax.containers[0], labels=labels, padding=3)
ax.set(xlabel="Recall in 38 first-session slots", xlim=(0, 1.1),
       title="Validation candidates and the frozen ranking on test cases")
plt.show()

audit = X_test[["mean radius", "mean concavity"]].assign(
    malignant=y_test, first_session=selected, ranking_score=np.asarray(test_scores)
)
display(audit.loc[audit["malignant"].eq(1) & ~audit["first_session"]]
        .sort_values("ranking_score", ascending=False).head(5).round(3))
```

For Dr. Kim's teaching queue, logistic regression puts 38 of 42 malignant test cases first (90.5%). Four malignant cases remain for the later session. Case 73 had a mean radius of 13.80 and a logistic score of 0.051. Every first-session slot held a malignant case, so finding all 42 would have required more than 38 slots.

## Independent practice

Dr. Kim asks how sensitive the queue is to these modeling choices.

1. Dr. Kim asks which measurements the forest relies on. Run `permutation_importance(forest, valid, y_valid, scoring="neg_log_loss", random_state=42)` from `sklearn.inspection`. Match `importances_mean` to `X.columns`. Compare the five largest increases in loss with the forest's `feature_importances_`. Correlated measurements can substitute for a shuffled column. Expect worst area (0.080) and worst concave points (0.074) to lead the permutation list, and worst concave points (0.156) and worst area (0.146) to lead `feature_importances_`.
2. The lab asks whether the logistic scores match the observed malignant share. Group validation scores and diagnoses into four equally sized groups using `pd.qcut`. Compare mean score, observed malignant share and case count in each group. **Calibration** measures this agreement. A useful ranking can still have poorly calibrated probabilities. Expect three groups to match closely and the third group to average 0.40 against an observed share of 0.50.
3. A colleague proposes adding the pathologist's final diagnosis as a feature. Identify when that value becomes available relative to queue selection. Explain how including it would leak the answer.
4. A student proposes deeper trees. Compare the forest with `min_samples_leaf=1` against the current forest on training and validation cases using `forest.score` (accuracy), because both forests fill all 38 validation slots with malignant cases. Expect training accuracy to rise from 0.991 to 1.000 while validation accuracy falls from 0.965 to 0.956. Keep the test set closed.

## Optional extension: Where does the forest’s score change with radius?

Prerequisite: BONUS.md, Partial Dependence Plots.

The radius rule ranks larger specimens first. To see how the forest uses that same measurement, vary mean radius across the validation cases and average the predicted probabilities. The forest takes standardized inputs, so convert the horizontal axis back to the dataset’s original scale.

```python
from sklearn.inspection import partial_dependence

column = X.columns.get_loc("mean radius")
curve = partial_dependence(forest, valid, [column], method="brute")
radii = curve["grid_values"][0] * scale.scale_[column] + scale.mean_[column]
plt.step(radii, curve["average"][0], where="mid")
plt.xlabel("Mean radius")
plt.ylabel("Mean estimated probability of malignancy")
plt.show()
```

Other measurements include perimeter and area. Changing radius alone can create combinations rarely seen in the archive, so the curve describes the model.

## Optional extension: Does a larger network change which cases come first?

Prerequisite: BONUS.md, Dropout and L2 in Keras.

Compare the 12-unit network with two hidden layers and an L2 penalty on their weights. Two rankings can earn identical recall while sending different specimens to the first session. Compare both the count of malignant specimens and the overlap between the two queues.

```python
keras.utils.set_random_seed(42)
penalty = keras.regularizers.l2(0.001)
wide = keras.Sequential([
    keras.layers.Input(shape=(train.shape[1],)),
    keras.layers.Dense(64, activation="relu", kernel_regularizer=penalty),
    keras.layers.Dense(32, activation="relu", kernel_regularizer=penalty),
    keras.layers.Dense(1, activation="sigmoid"),
])
wide.compile(optimizer="adam", loss="binary_crossentropy")
wide.fit(train, y_train, epochs=20, batch_size=32, verbose=0)
wide_first = first_session(wide.predict(valid, verbose=0).ravel(), X_valid)
small_first = first_session(scores_for("Keras", X_valid), X_valid)
display(pd.Series({"malignant among first 38": y_valid[wide_first].sum(),
                   "specimens selected by both networks": (wide_first & small_first).sum()}))
```

In the seeded run, each network puts 38 malignant specimens first. They share 36 specimens, so two of the lab’s 38 selections change even though recall stays the same.
