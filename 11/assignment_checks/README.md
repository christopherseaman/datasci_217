# Assignment 11 checks (course-owned)

These checks grade the final exam. The handout in `11/assignment/` ships none of them, with no checker, workflow, or test, so each notebook's Checkpoints name every output file with its first line and line count instead, and the handout `CHECKS.md` lists the checks and their points. After the deadline, `uv run scripts/grade_submissions.py 11` clones each fork and runs `check_assignment.py` from this folder on the fork's committed files. To grade one submission by hand:

```bash
uv run --isolated --project 11/assignment --locked \
    python3 11/assignment_checks/check_assignment.py path/to/submission
uv run --isolated --project 11/assignment --locked \
    python3 11/assignment_checks/check_assignment.py path/to/submission --json
```

By default the checker downloads the latest `grading.py` from the course repository's `main` into `.checks/` and falls back to the bundled copy; `--local-checks` or `DS217_LOCAL_CHECKS=1` uses the bundled copy.

The first prints a readable report; `--json` prints the `datasci217/grading-result/v1` report instead. `uv run --isolated --project 11/assignment --locked` runs the command in a temporary environment built from the handout's `pyproject.toml` and `uv.lock`, so it leaves no `.venv` in the handout folder.

The report covers the 75 points graded from files; the other 25 come from human review of `report.md` and the notebooks, five 5-point categories that the handout `CHECKS.md` lists with what earns full credit. The command exits 0 only when every check passes, 1 when any does not, and 2 when the supplied release is missing or changed, so judge a run by its JSON, not its exit status. A run takes about 15 seconds.

The checks read only the CSV and PNG files in the submission's `output/` and its `report.md`. They never import, run, or read submitted code, and they ignore the submission's own `data/`: every expected value is recomputed from `11/assignment/data/` in this repository, after its SHA-256 is checked against the frozen release. They need NumPy, pandas, and scikit-learn at the versions `11/assignment/pyproject.toml` pins; run from any other Python, `check_assignment.py` says which package is missing and how to run it inside that environment.

## What each check scores

| Check | Points | Unit scored |
| --- | ---: | --- |
| `q1_release_audit.csv` | 2 | In proportion to the 7 checks with right `expected`, `observed`, and `passed` |
| `q1_station_coverage.csv` | 2 | In proportion to the 12 station values right |
| `q1_visualizations.png`, `q5_patterns.png`, `q8_final_visualizations.png` | 1 each | A complete PNG image that is not blank (not every pixel the same color); visual quality belongs to human review |
| `q2_cleaned_observations.csv: rows` | 2 | 1 for every valid release row present, 1 for no other, repeated, or unreadable row |
| `q2_cleaned_observations.csv: measurement_timestamp_utc` | 2 | In proportion to the rows right, rounded down |
| `q2_cleaned_observations.csv: solar_radiation_w_m2, interval_rain_mm, wind_speed_mps, maximum_wind_speed_mps` | 2 | In proportion to the 4 columns right (the only columns this release's rules change) |
| `q2_cleaned_observations.csv: the other nine sensor columns` | 1 | All nine unchanged apart from their rules |
| `q2_cleaning_audit.csv` | 2 | In proportion to the 3 result totals (`rows_rejected`, `set_missing`, `set_to_zero`) right |
| `q2_missingness.csv` | 1 | All 26 station and column counts and percents right |
| `q3_hourly_panel.csv: rows` | 2 | As for the Q2 rows, over the station-hour grid |
| `q3_hourly_panel.csv: sensor columns` | 2 | In proportion to the 13 columns right |
| `q3_hourly_panel.csv: source_observed` | 2 | In proportion to the rows right |
| `q3_hourly_panel.csv: hour, day_of_week, and month` | 2 | In proportion to the 3 columns right in every row |
| `q3_panel_summary.csv` | 2 | In proportion to the 10 station values right |
| `q4_features.csv`: rows, `row_id`, `target_timestamp_utc`, target, `model_eligible`, `_t` copies | 1 each | The column or column group right in every row present |
| `q4_features.csv: lags, 24-hour mean, and 1-hour change` | 2 | In proportion to the 5 columns right in every row present |
| `q4_features.csv: wind direction, target hour, and target day-of-year sine and cosine` | 2 | In proportion to the 6 columns right in every row present |
| `q4_feature_manifest.csv` | 2 | In proportion to the 19 predictors with right offsets and role and a nonblank source |
| `q5_monthly_station_summary.csv` | 2 | In proportion to the 240 station-month values right |
| `q5_correlations.csv` | 2 | In proportion to the 49 correlations right |
| `q6_X_*.csv: rows` | 3 | 1 per split with exactly its eligible rows |
| `q6_X_*.csv: values` | 2 | In proportion to the 63 split columns right |
| `q6_y_*.csv` | 3 | In proportion to the 6 parts (each split's rows and targets) right |
| `q6_split_summary.csv` | 2 | In proportion to the 12 split values right |
| `q7_model_spec.csv` | 4 | 1 each for the module and class, `parameters_json` (with `random_state` 217 and `n_jobs` 1 where the estimator has them), `feature_columns`, and `random_state` |
| `q7_validation_predictions.csv` | 4 | 1 each for the rows and a finite `model_prediction`; 2 in proportion to the 4 copied columns right (`station_name`, `target_timestamp_utc`, `actual`, `persistence_prediction`) |
| `q7_validation_metrics.csv` | 2 | In proportion to the 8 metric values right |
| `q7_permutation_importance.csv` | 2 | 1 for the 19 features, 1 for finite values with a nonnegative standard deviation |
| `q8_test_predictions.csv` | 6 | As for Q7, plus 1 each for `model_error` and `model_absolute_error` |
| `q8_test_metrics.csv` | 2 | In proportion to the 8 metric values right |
| `q8_station_metrics.csv` | 2 | In proportion to the 16 metric values right |
| `report.md` structure | 0 | Notes for the human reviewer: headings, placeholders, the metrics table against the saved metric files, and the three image embeds |

"In proportion" means the check's points times the share right, rounded down. A check scores only its own file, so no check depends on another passing, and one wrong value costs only its own share. Every failure says what was expected, what was found (with the first differing row), and which question and section to fix.

What never costs points: line endings, a byte-order mark, spaces around cells or header names, blank lines, a missing final newline, column order, extra columns, a leading unnamed index column, row order (rows are matched by key), number format (values within 0.006, which admits two-decimal rounding; percentages within 0.051; counts exact), the letter case of labels, boolean spellings (`True`, `true`, `1`, `yes`), missing-value spellings (empty, `NaN`, `<NA>`), and the form of a time (any offset or `Z`; a naive `_utc` time is read as UTC, and a naive coverage or split-summary time may be UTC or Chicago local). Also accepted: the `column_names` audit row written as a printed list, `missing_pct` as a fraction, the population standard deviation, an unnamed first column of correlation labels (or none, in the fixed order), `parameters_json` as a Python dict literal, comma-separated `feature_columns`, and the regressor's name in place of `student_model` when it is the only other model label.

A missing or extra row costs only the rows check: the value checks compare the rows present, provided at least half of the expected rows are there. A downstream file also passes when it follows from the student's own upstream file: the Q3 panel from their Q2 table, Q4 features (rows and values) from their Q3 panel, the Q5 summaries and Q6 splits from their Q4 file, the y rows from their X files, the Q7 and Q8 `actual` and `persistence_prediction` from their Q6 files, the Q2 missingness and audit totals from their Q2 table, the Q3 summary from their panel, the split summary from their X files, and the metrics from their prediction files. So one mistake is charged once, where it was made. The MSE saved as `rmse` is also charged once, in the first of `q7_validation_metrics.csv`, `q8_test_metrics.csv`, and `q8_station_metrics.csv`; later files' squared `rmse` cells count as right and their checks say "Same cause". UTC-midnight split boundaries are charged only in `q5_monthly_station_summary.csv`. The Q6 X rows a UTC boundary gives always count as right: the check says "Same cause" when Q5 shows the boundary (its 2023-12 counts are the UTC-boundary counts, or every count is the UTC-month count and no 2024-01 row appears), and otherwise names the UTC-midnight boundary and the fix at no cost. A second mistake in the Q6 rows, such as a missing row, still costs. When a predictions file lacks the split's rows or `model_prediction`, the model's metrics need only be numbers with the baseline's row count, `model_error` need only be numbers, and `model_absolute_error` is judged against `model_error`. A numeric metric also earns credit when invalid values in the prediction file make that metric impossible to recompute; the prediction check charges the invalid values. Model accuracy is never graded.

Two recurring errors cost points at the first affected check. Later checks accept measurements consistently rounded to tenths, including scores that could result from the rounded forecasts. Q2 also recognizes ambiguous Chicago hours that account for the differences in both Q1 coverage counts at the same station. Unrelated value errors, missing rows and duplicates still cost points.

## Changing a check

Keep the handout README's question points and file links in sync with `grading.py` and `CHECKS.md`. Each notebook's checkpoints give the CSV headers and line counts or identify the PNG. The [self-test](_grader_selftest/README.md) compares both notebook formats with the grading rules. Run both tests after changing a check.

```bash
uv run --isolated --project 11/assignment --locked python3 11/assignment_checks/_grader_selftest/run.py
uv run scripts/test_assignment_grading.py 11
```
