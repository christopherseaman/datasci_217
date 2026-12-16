# Assignment 11 checks

## Artifact checks

The exam totals 100 points, with 75 points graded from your committed files after the deadline, 25 by human review.

Automated checks read 25 CSVs and 3 PNGs in `output/`. They compare values against the frozen data and your earlier files. Q6 combines credit across splits. Human reviewers assess the analysis, interpretation and figures using the [rubric](#human-review).

| File | Check | Points |
| --- | --- | ---: |
| `output/q1_release_audit.csv` | Each of the seven checks with the manifest value in `expected`, your measured value in `observed`, and `passed` True | 2 |
| `output/q1_station_coverage.csv` | Each station's six values, in proportion to the values right | 2 |
| `output/q1_visualizations.png` | A PNG image that is not blank | 1 |
| `output/q2_cleaned_observations.csv` | 2 for exactly the valid release rows; 2 for `measurement_timestamp_utc`; 2 for `solar_radiation_w_m2` and the other sensor columns whose values a range rule changes, in proportion to those right; 1 for the sensor columns no rule changes | 7 |
| `output/q2_cleaning_audit.csv` | The `affected_values` totals of the `rows_rejected`, `set_missing`, and `set_to_zero` rows | 2 |
| `output/q2_missingness.csv` | Every station and sensor column's missing count and percent | 1 |
| `output/q3_hourly_panel.csv` | 2 for exactly one row per station and hour; 2 for the 13 sensor columns; 2 for `source_observed`; 2 for `hour`, `day_of_week`, and `month`, in proportion to those right | 8 |
| `output/q3_panel_summary.csv` | Each station's five values, in proportion to the values right | 2 |
| `output/q4_features.csv` | 1 each for: the rows; `row_id`; `target_timestamp_utc`; `target_air_temperature_c`; `model_eligible`; the seven `_t` copies. 2 for the three lags, the 24-hour mean, and the 1-hour change, and 2 for the sines and cosines of wind direction, target hour, and target day of year, each in proportion to the columns right | 10 |
| `output/q4_feature_manifest.csv` | Each predictor's offsets, role, and a nonblank source, in proportion to the rows right | 2 |
| `output/q5_monthly_station_summary.csv` | Each station-month's five values, in proportion to the values right | 2 |
| `output/q5_correlations.csv` | The 49 correlations, in proportion to the values right | 2 |
| `output/q5_patterns.png` | A PNG image that is not blank | 1 |
| `output/q6_X_*.csv` | 1 for each file's rows; 2 for the values, in proportion to the columns right across the three files | 5 |
| `output/q6_y_*.csv` | Each file's rows and target values, in proportion to the six parts right | 3 |
| `output/q6_split_summary.csv` | Each split's four values, in proportion to the values right | 2 |
| `output/q7_model_spec.csv` | 1 each for: one row naming a scikit-learn module and class; `parameters_json` as a dictionary with `random_state` 217 and `n_jobs` 1 where the estimator has them; the 19 predictors in `feature_columns`; `random_state` 217 | 4 |
| `output/q7_validation_predictions.csv` | 1 each for the rows and a finite `model_prediction` in every row; 2 for `station_name`, `target_timestamp_utc`, `actual`, and `persistence_prediction`, in proportion to those right | 4 |
| `output/q7_validation_metrics.csv` | The eight values, computed from your `q7_validation_predictions.csv`, in proportion to the values right | 2 |
| `output/q7_permutation_importance.csv` | 1 for one row per fixed predictor; 1 for finite values with a nonnegative `std_mae_increase` | 2 |
| `output/q8_test_predictions.csv` | 1 each for: the rows; a finite `model_prediction`; `model_error`; `model_absolute_error`. 2 for `station_name`, `target_timestamp_utc`, `actual`, and `persistence_prediction`, in proportion to those right | 6 |
| `output/q8_test_metrics.csv` | The eight values, computed from your `q8_test_predictions.csv`, in proportion to the values right | 2 |
| `output/q8_station_metrics.csv` | The 16 values, computed from your `q8_test_predictions.csv`, in proportion to the values right | 2 |
| `output/q8_final_visualizations.png` | A PNG image that is not blank | 1 |

"In proportion" means the part's points times the share right, rounded down.

## How the files are read

- Line endings, a byte-order mark, spaces around a value or a header name, blank lines, and a missing final newline do not matter. Neither do column order, extra columns, a leading column of row numbers, or row order: rows are matched by their key (station and time, `row_id`, `split`, `model`, and so on).
- Keep full precision when saving CSVs. The checks accept two decimal places for measurements and one for percentages. Counts must be exact. Consistently rounding measurements to tenths costs points only at the first affected check.
- Times are compared as instants: `2024-07-01 05:00:00+00:00`, `2024-07-01T05:00:00Z`, and `2024-07-01 00:00:00-05:00` are the same hour. In `q1_station_coverage.csv` and `q6_split_summary.csv`, a time written without an offset may be either UTC or Chicago local time.
- `True`/`False`, `true`/`false`, `1`/`0`, and `yes`/`no` all read as booleans; an empty field, `NaN`, and `<NA>` all read as missing. Labels such as station names, `model`, `split`, `role`, and `result` may use any letter case.
- You may use a fraction for `missing_pct`, population standard deviation (`ddof=0`) or an unnamed first column in `q5_correlations.csv`. Your regressor’s name can replace `student_model`.
- Repeated column names are accepted when their values agree. Conflicting copies fail the affected value check rather than silently choosing one.
- Where rows and values earn separate points, the value checks use matching rows if at least half are present. Extra months in the Q5 monthly summary and extra rows in either Q8 metrics file cost points.
- When a test prediction is missing or invalid, the residual checks use any values that still let them verify the calculation.
- A mistake carried into later files costs points once. For example, metrics computed correctly from your saved predictions still earn credit when a prediction is wrong.
- The model can earn full credit even if persistence wins.

## Human review

Reviewers use `report.md`, the figures and saved notebook outputs together. Each category is worth 5 points. Different cleaning methods, candidate choices and chart types can earn full credit.

| Category | Full credit (5) |
| --- | --- |
| Data and cleaning decisions | Use your audit, coverage and checks to explain which observations you could trust. Distinguish missing readings from hours without a station record. |
| Training patterns | Support a pattern with numbers from the training data and a readable figure. Interpret one correlation and explain its limits. |
| Forecast design and model choice | Show why the forecast uses only information available at the cutoff. Justify your choice using validation MAE for at least two candidates and persistence. |
| Model results tied to evidence | Use the saved metrics and figures to compare the fixed forecasts on validation and test. Explain how the test comparison varies by station and month. |
| Summary, limitations, and reproducibility | Answer the question in °C and explain a specific limit on that conclusion. The saved notebooks and outputs let another analyst trace the result. |

Partial work earns 2 to 4 points according to the accuracy of the reasoning and the evidence supporting it. A category earns 0 only when it has no substantive evidence. A leftover template prompt alone costs no points.
