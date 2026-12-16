# Assignment 11 checks

The exam totals 100 points, with 75 points graded from your committed files after the deadline, 25 by human review.

The [handout](README.md#tasks) defines the tasks. Each notebook’s **Checkpoint** gives the filename, CSV header and line count or names the figure.

## Artifact checks

The checks compare 25 CSVs and 3 PNGs in `output/` with the frozen data and your earlier files. For proportional credit, multiply the available points by the fraction correct and round down. For example, 4 correct columns out of 5 earn 1 of 2 points.

### Q1

| File | Check | Points |
| --- | --- | ---: |
| `output/q1_release_audit.csv` | Proportional to the share of seven checks with correct `expected`, `observed` and `passed` values | 2 |
| `output/q1_station_coverage.csv` | Proportional to correct coverage values across both stations, six per station | 2 |
| `output/q1_visualizations.png` | A readable PNG with visible content | 1 |

### Q2

| File | Check | Points |
| --- | --- | ---: |
| `output/q2_cleaned_observations.csv` | 2 for the valid rows. 2 proportional to correct UTC timestamps. 2 proportional to correctly cleaned sensor columns affected by the rules. 1 for preserving the other sensors. | 7 |
| `output/q2_cleaning_audit.csv` | Proportional to correct `affected_values` totals across the three `result` categories | 2 |
| `output/q2_missingness.csv` | Correct missing count and percentage for every station and sensor | 1 |

### Q3

| File | Check | Points |
| --- | --- | ---: |
| `output/q3_hourly_panel.csv` | 2 for the station and hour rows. 2 proportional to correct sensor columns, 2 to correct `source_observed` values and 2 to correct Chicago calendar columns. | 8 |
| `output/q3_panel_summary.csv` | Proportional to correct coverage and gap values across both stations, five per station | 2 |

### Q4

| File | Check | Points |
| --- | --- | ---: |
| `output/q4_features.csv` | 1 each for the rows, `row_id`, target time, target temperature, eligibility and the seven current readings together. 2 proportional to correct lag, mean and change columns. 2 proportional to correct sine and cosine columns. | 10 |
| `output/q4_feature_manifest.csv` | Proportional to predictors with correct offsets, role and a nonblank source | 2 |

### Q5

| File | Check | Points |
| --- | --- | ---: |
| `output/q5_monthly_station_summary.csv` | Proportional to correct summary values, five per station and training month | 2 |
| `output/q5_correlations.csv` | Proportional to correct values across all 49 correlations | 2 |
| `output/q5_patterns.png` | A readable PNG with visible content | 1 |

### Q6

Each `*` represents the three splits together. Points cover the entire set of files in that row.

| File | Check | Points |
| --- | --- | ---: |
| `output/q6_X_*.csv` | 1 per split for the correct rows. 2 proportional to correct columns across all three splits. | 5 |
| `output/q6_y_*.csv` | Proportional to six parts, the rows and target values for each split | 3 |
| `output/q6_split_summary.csv` | Proportional to correct summary values, four per split | 2 |

### Q7

| File | Check | Points |
| --- | --- | ---: |
| `output/q7_validation_predictions.csv` | 1 for the rows and 1 for finite model predictions. 2 proportional to correct station, target time, actual temperature and persistence columns. | 4 |
| `output/q7_validation_metrics.csv` | Proportional to correct MAE, RMSE, R² and row count for both forecasts on validation | 2 |
| `output/q7_model_spec.csv` | 1 each for a valid regressor module and class, a settings dictionary, all 19 fixed predictors and project seed 217. Settings must include `random_state=217` and `n_jobs=1` when supported. | 4 |
| `output/q7_permutation_importance.csv` | 1 for exactly the fixed predictors. 1 for finite values with nonnegative standard deviations. | 2 |

### Q8

| File | Check | Points |
| --- | --- | ---: |
| `output/q8_test_predictions.csv` | 4 for the same checks as [Q7 predictions](#q7) on test rows. 1 each for signed and absolute model errors. | 6 |
| `output/q8_test_metrics.csv` | Proportional to correct values across both forecasts, four per forecast | 2 |
| `output/q8_station_metrics.csv` | Proportional to correct values across all 16 results grouped by station and forecast | 2 |
| `output/q8_final_visualizations.png` | A readable PNG with visible content | 1 |

## How the files are read

- Rows match by key, such as station and time, `row_id`, `split` or `model`. Row order, column order, extra columns and a leading index column do not affect scores. Repeated columns must agree.
- Line endings, blank lines, a byte order mark, surrounding spaces and a missing final newline do not matter.
- Counts must be exact. Measurements allow two decimal places and percentages allow one. Consistently rounding measurements to tenths costs points only at the first affected check.
- Times match by instant. For example, `2024-07-01 05:00:00+00:00` and `2024-07-01 00:00:00-05:00` represent the same hour. Coverage and split summary timestamps without offsets may use UTC or Chicago time.
- Letter case does not matter for labels. Boolean fields accept `True` or `False`, `1` or `0`, and `yes` or `no`. Empty cells, `NaN` and `<NA>` count as missing.
- Accepted alternatives include fractions for `missing_pct`, population standard deviation and an unnamed first column for Q5 correlation labels. Your regressor’s name can replace `student_model`.
- Row checks worth 2 points award 1 for all expected rows and 1 for no extra, duplicate or unreadable rows. Row checks worth 1 point require both. Separate value checks use matching rows if at least half are present.
- Extra months in Q5 and extra rows in either Q8 metrics file cost points. Missing or invalid predictions still allow credit for errors that can be verified.
- A mistake carried forward costs points once. Correctly computed metrics can earn full credit even when a saved prediction is wrong.
- Your model can earn full credit even when persistence wins.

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
