# Assignment 11 requirements

## Forecasting Question

For each weather station and cutoff hour, predict the air temperature in degrees Celsius exactly one elapsed hour later:

```text
(station_name, cutoff_timestamp_utc) -> air temperature at cutoff + 1 hour
```

The source clock shows local time in `America/Chicago`. A valid timestamp identifies exactly one UTC instant. Ambiguous or nonexistent local times fail this standard. Use UTC for elapsed hours and Chicago time for calendar features and split boundaries.

## Frozen Source

- Release: `data/chicago_beach_sensors_2022_2024.csv`
- SHA-256: `7209cddd9b80e9475f9af17169b935e1ac2ef4a7a32fb72963ad0566b3474139`
- Rows: 50,895
- Stations: Foster Weather Station and Oak Street Weather Station
- The release begins at Chicago midnight on January 1, 2022 and excludes midnight on January 1, 2025.
- Provenance and release facts: `data/release_manifest.json`

Do not use live downloads or external data.

## Shared Rules

- Save every CSV in `output/` with `index=False` (only `q5_correlations.csv` keeps its row labels), with the columns listed in its first line. Select the column list explicitly before saving so no extra index or column slips in.
- Keep full precision for calculations and saved CSVs. Round only for display in notebooks and the report.
- A column whose name ends in `_utc` holds UTC times with their offset, such as `2024-07-01 05:00:00+00:00`; pandas writes that form for a UTC column.
- Follow the sort order at each checkpoint. Grading matches rows by key.
- Choose how to meet the Q2 and Q3 standards and verify the resulting tables. Lectures 05, 06 and 09 cover cleaning, joins and time zones.
- Choose the chart types and layout for each required comparison. Give each view a title, readable labels and units where applicable.
- Persistence predicts the current `air_temperature_c_t` for the next hour. Score every forecast on the same eligible rows within each period.
- Use validation **mean absolute error (MAE)** in °C to choose your model. Report MAE, RMSE and R2 for both forecasts using unrounded predictions. RMSE is the square root of mean squared error.
- Use the supplied scikit-learn version. Set `random_state=217` and `n_jobs=1` wherever a candidate supports them. Choose settings you can save as JSON and reload in Q8.
- Use a `Pipeline` with a `ColumnTransformer` that encodes `station_name` with one indicator per station and fills numeric gaps with each predictor’s median. Additional preprocessing such as scaling is optional. Fit preprocessing and the regressor together on training rows in Q7 and on training plus validation rows in Q8.
- Keep your choice fixed during testing. You can earn full credit even if persistence wins.

## Fixed Predictors

Use these 19 predictors in this order for the feature manifest, model inputs and saved specification.

```text
station_name
air_temperature_c_t
relative_humidity_pct_t
interval_rain_mm_t
wind_speed_mps_t
maximum_wind_speed_mps_t
barometric_pressure_hpa_t
solar_radiation_w_m2_t
wind_direction_sin_t
wind_direction_cos_t
air_temperature_lag_1h_c
air_temperature_lag_24h_c
air_temperature_lag_168h_c
air_temperature_mean_past_24h_c
air_temperature_change_1h_c
target_hour_sin
target_hour_cos
target_day_of_year_sin
target_day_of_year_cos
```

## Split Boundaries

Apply the boundaries to the **target time** (cutoff plus one hour). Each boundary is local midnight in `America/Chicago`. Compare it with the UTC target times as a time zone aware `pd.Timestamp` (Lecture 09's "Time Zones" card).

| Split | Target local time |
| --- | --- |
| train | before `2024-01-01 00:00` |
| validation | from `2024-01-01 00:00` up to but not including `2024-07-01 00:00` |
| test | from `2024-07-01 00:00` up to but not including `2025-01-01 00:00` |

Q6 writes all three partitions. Use the 19 fixed predictors to compare models on validation in Q7. Open the test files for evaluation in Q8.

At each split, the 23:00 local reading supplies the last fitting label and the current temperature for the first midnight forecast. The exercise assumes the reading arrives immediately and model selection and fitting can finish by that same cutoff.

## Q1: Setup and Exploration

> **Checkpoint: `output/q1_release_audit.csv`**
> First line `check_name,expected,observed,passed`; 8 lines.

Use the seven checks in the notebook’s `AUDIT_CHECKS` order. Compare each manifest value in `expected` with its measured value in `observed`. Set `passed` to True when they agree.

- Measure the CSV name, SHA-256 and byte size as in Lecture 05’s “Fingerprint the source file”.
- Count the loaded rows and columns. For `column_names`, compare the manifest’s `columns` with the CSV headers. Join each list in file order with `|` using `str.join` (Lecture 02).
- For `source_timezone`, record the zone used to localize the timestamps. The CSV contains no time zone.

> **Checkpoint: `output/q1_station_coverage.csv`**
> First line `station_name,expected_hours,observed_hours,missing_hours,coverage_pct,first_timestamp,last_timestamp`; 3 lines.

Report one row per station for the full release. Count every elapsed hour in the release window as expected. An hour is observed when the station has a valid timestamp, even if a sensor reading is missing.

Report the difference as `missing_hours` and the unrounded percentage of expected hours observed as `coverage_pct`. Give the earliest and latest valid timestamps in Chicago time or UTC.

> **Checkpoint: `output/q1_visualizations.png`**
> A PNG image.

Use only observations before January 1, 2024 in Chicago. Show a sensor’s distribution and its variation over time at each station in one figure with at least two panels.

## Q2: Data Cleaning

> **Checkpoint: `output/q2_cleaned_observations.csv`**
> First line `station_name,measurement_timestamp,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,rain_intensity_mm_per_hour,interval_rain_mm,total_rain_mm,precipitation_type_code,wind_direction_deg,wind_speed_mps,maximum_wind_speed_mps,barometric_pressure_hpa,solar_radiation_w_m2,battery_voltage_v,measurement_timestamp_utc`; the 50,895 release rows less the `rows_rejected` count in your `q2_cleaning_audit.csv`, plus the header. Sort by `measurement_timestamp_utc`, then `station_name`.

The cleaned table must meet these standards.

- Every source row with a release station and an unambiguous, valid timestamp appears exactly once. Reject only rows that fail this key requirement.
- `measurement_timestamp` retains the original text or the corresponding Chicago time. `measurement_timestamp_utc` identifies the same instant in UTC.
- Each sensor retains its valid readings and existing gaps. Unreadable values and readings outside the inclusive limits below become missing. Other fields in that row stay usable.
- The only numeric correction applies to solar radiation. Readings from −20 up to but excluding 0 become 0.

| Column | Valid values |
| --- | --- |
| `air_temperature_c` | -50 through 50 |
| `wet_bulb_temperature_c` | -50 through 50 |
| `relative_humidity_pct` | 0 through 100 |
| `rain_intensity_mm_per_hour` | 0 through 300 |
| `interval_rain_mm` | 0 through 100 |
| `total_rain_mm` | 0 through 2000 |
| `precipitation_type_code` | 0, 40, 60, or 70 |
| `wind_direction_deg` | 0 through 359 |
| `wind_speed_mps` | 0 through 75 |
| `maximum_wind_speed_mps` | 0 through 100 |
| `barometric_pressure_hpa` | 850 through 1100 |
| `solar_radiation_w_m2` | -20 through 1500 before the correction |
| `battery_voltage_v` | 0 through 20 |

> **Checkpoint: `output/q2_cleaning_audit.csv`**
> First line `rule,affected_values,result`; 16 lines, one row per rule below.

| Row | `affected_values` counts | `result` |
| --- | --- | --- |
| The station and timestamp key rule | rows rejected | `rows_rejected` |
| One row for each of the 13 sensor columns in the table above | values that were present and broke that column's rule; a value already missing is not counted | `set_missing` |
| The solar near-zero correction | values changed to 0 | `set_to_zero` |

`rule` is your own short, unique description, such as `air_temperature_c outside -50 to 50`. A rule that changes nothing still gets its row, with 0.

> **Checkpoint: `output/q2_missingness.csv`**
> First line `station_name,column_name,missing_count,missing_pct`; 27 lines.

One row per station and sensor column (2 stations times the 13 sensor columns from `air_temperature_c` through `battery_voltage_v`), counted in your cleaned table after the rules. `missing_pct` is the missing count over that station's cleaned rows, times 100.

## Q3: Data Wrangling

> **Checkpoint: `output/q3_hourly_panel.csv`**
> First line `station_name,measurement_timestamp_utc,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,rain_intensity_mm_per_hour,interval_rain_mm,total_rain_mm,precipitation_type_code,wind_direction_deg,wind_speed_mps,maximum_wind_speed_mps,barometric_pressure_hpa,solar_radiation_w_m2,battery_voltage_v,source_observed,hour,day_of_week,month`; 2 times the `expected_hours` in your `q1_station_coverage.csv`, plus the header. Sort by `measurement_timestamp_utc`, then `station_name`.

- The panel has exactly one row per station per elapsed UTC hour across the [release window](#frozen-source).
- Where Q2 has a row, `source_observed` is True and all 13 sensor fields match Q2, including any missing readings.
- Where Q2 has no row, `source_observed` is False and all 13 sensor fields are missing.
- `hour`, `day_of_week` (Monday is 0) and `month` describe the Chicago time of each row, including gaps.

Show how you verified coverage and key uniqueness in section 3.2. Choose checks that would reveal missing or duplicate hours.

> **Checkpoint: `output/q3_panel_summary.csv`**
> First line `station_name,expected_hours,observed_hours,missing_hours,gap_runs,longest_gap_hours`; 3 lines.

Report coverage for each station from the panel. A **gap run** is an uninterrupted stretch of hours with `source_observed` False at one station. Report the number of runs and the longest duration in hours.

## Q4: Feature Engineering

> **Checkpoint: `output/q4_features.csv`**
> First line `row_id,station_name,cutoff_timestamp_utc,target_timestamp_utc,target_air_temperature_c,model_eligible,air_temperature_c_t,relative_humidity_pct_t,interval_rain_mm_t,wind_speed_mps_t,maximum_wind_speed_mps_t,barometric_pressure_hpa_t,solar_radiation_w_m2_t,wind_direction_sin_t,wind_direction_cos_t,air_temperature_lag_1h_c,air_temperature_lag_24h_c,air_temperature_lag_168h_c,air_temperature_mean_past_24h_c,air_temperature_change_1h_c,target_hour_sin,target_hour_cos,target_day_of_year_sin,target_day_of_year_cos`; the same line count as `q3_hourly_panel.csv`: one row per panel row, eligible or not. Sort by `cutoff_timestamp_utc`, then `station_name`.

Each panel row’s `measurement_timestamp_utc` becomes its `cutoff_timestamp_utc`. All history and targets belong to that same station.

| Column | Rule |
| --- | --- |
| `target_timestamp_utc` | The cutoff plus one hour |
| `target_air_temperature_c` | The station's panel air temperature one row later (a lead, Lecture 09's "Lagged Features" card) |
| `model_eligible` | True when both the cutoff's and the target's air temperatures are observed |
| The seven columns from `air_temperature_c_t` through `solar_radiation_w_m2_t` | Copy each cutoff reading from the panel column named before `_t` |
| `wind_direction_sin_t`, `wind_direction_cos_t` | Sine and cosine of the wind direction on a 360-degree cycle (Lecture 10's "Cyclic Time Features" card) |
| `air_temperature_lag_1h_c`, `_lag_24h_c`, `_lag_168h_c` | Air temperature 1, 24, and 168 rows earlier (a lag, Lecture 09's "Lagged Features" card) |
| `air_temperature_mean_past_24h_c` | Mean of the available temperatures at the cutoff and 23 preceding hours. One reading suffices. The mean is missing if all 24 are missing. |
| `air_temperature_change_1h_c` | `air_temperature_c_t` minus `air_temperature_lag_1h_c` |
| `target_hour_sin`, `target_hour_cos` | Sine and cosine of the target's `America/Chicago` hour (0 to 23) on a 24-hour cycle |
| `target_day_of_year_sin`, `target_day_of_year_cos` | Sine and cosine of the target's `America/Chicago` day of the year minus 1, on a 366-day cycle every year |
| `row_id` | The lowercase station name with each run of spaces replaced by `_`, then `_`, then the cutoff's UTC hour as `YYYYMMDDHH`, such as `oak_street_weather_station_2024070105` |

Keep ineligible rows in this file. At the cutoff, the current temperature determines whether persistence can forecast. The next reading determines whether either forecast can be scored.

> **Checkpoint: `output/q4_feature_manifest.csv`**
> First line `feature_name,source,earliest_offset_hours,latest_offset_hours,role`; 20 lines, one per fixed predictor.

`source` is your short, nonblank description of what the feature reads. The offsets give the earliest and latest hour each feature reads, relative to the cutoff: 0 is the cutoff hour, -1 the hour before, and so on, so `latest_offset_hours` is never above 0. `station_name` and the target calendar features read no earlier hour, so their offsets are 0 and 0. `role` is `categorical` for `station_name` and `numeric` for the rest.

## Q5: Pattern Analysis

Use only the Q4 rows with `model_eligible` True whose target falls in the train period (target local time before 2024-01-01). Use this same subset for all three files.

> **Checkpoint: `output/q5_monthly_station_summary.csv`**
> First line `station_name,year,month,n_observed,mean_air_temperature_c,std_air_temperature_c,min_air_temperature_c,max_air_temperature_c`; 49 lines (2 stations times the 24 training months, plus the header).

One row per station and target local year and month, summarizing `target_air_temperature_c`: the count, mean, standard deviation (pandas' default `.std()`), minimum, and maximum.

> **Checkpoint: `output/q5_correlations.csv`**
> First line `feature,air_temperature_c_t,relative_humidity_pct_t,interval_rain_mm_t,wind_speed_mps_t,maximum_wind_speed_mps_t,barometric_pressure_hpa_t,solar_radiation_w_m2_t`; 8 lines.

The Pearson correlation matrix of those seven predictors (`.corr()`, Lecture 07). Save it with its row labels in a first column named `feature` (Lecture 07's "pandas Plotting and Correlation" card).

> **Checkpoint: `output/q5_patterns.png`**
> A PNG image.

One labeled figure showing monthly and hourly patterns in the training targets. Use the target time in Chicago for both views.

## Q6: Modeling Preparation

Use the eligible Q4 rows and the split boundaries above. Keep rows with missing predictors; Q7's imputer handles them.

> **Checkpoint: `output/q6_X_train.csv`, `output/q6_X_validation.csv`, `output/q6_X_test.csv`**
> First line `row_id,station_name,cutoff_timestamp_utc,target_timestamp_utc,air_temperature_c_t,relative_humidity_pct_t,interval_rain_mm_t,wind_speed_mps_t,maximum_wind_speed_mps_t,barometric_pressure_hpa_t,solar_radiation_w_m2_t,wind_direction_sin_t,wind_direction_cos_t,air_temperature_lag_1h_c,air_temperature_lag_24h_c,air_temperature_lag_168h_c,air_temperature_mean_past_24h_c,air_temperature_change_1h_c,target_hour_sin,target_hour_cos,target_day_of_year_sin,target_day_of_year_cos`; that split's `n_rows` in your `q6_split_summary.csv`, plus the header.

> **Checkpoint: `output/q6_y_train.csv`, `output/q6_y_validation.csv`, `output/q6_y_test.csv`**
> First line `row_id,target_air_temperature_c`; the same line count as the matching X file.

Sort each split by `target_timestamp_utc`, then `station_name`, and save X and y from the same sorted rows so their `row_id` values line up.

> **Checkpoint: `output/q6_split_summary.csv`**
> First line `split,n_rows,target_start,target_end,n_features`; 4 lines (`train`, `validation`, `test`).

`n_rows` counts the split's rows, `target_start` and `target_end` are its earliest and latest `target_timestamp_utc`, written as UTC times, and `n_features` counts all 19 fixed predictors, including `station_name`.

## Q7: Modeling

Choose at least two distinct candidates yourself. These can be different regressors or different settings of one regressor. Persistence is a separate benchmark.

- In section 7.2, show validation MAE for every candidate and persistence on the same rows. Explain which fitted candidate you selected and why. Keep the test files closed until Q8.
- Save predictions and metrics for persistence and the selected candidate only. Even if persistence wins, carry the selected candidate forward for comparison in Q8.

> **Checkpoint: `output/q7_validation_predictions.csv`**
> First line `row_id,station_name,target_timestamp_utc,actual,persistence_prediction,model_prediction`; the same line count as `q6_X_validation.csv`.

`actual` is the validation target, `persistence_prediction` is `air_temperature_c_t`, and `model_prediction` is your fitted pipeline's prediction for the same row.

> **Checkpoint: `output/q7_validation_metrics.csv`**
> First line `model,mae,rmse,r2,n`; 3 lines, one for `persistence_baseline` and one for `student_model`, both over the same validation rows.

> **Checkpoint: `output/q7_model_spec.csv`**
> First line `estimator_module,estimator_class,parameters_json,feature_columns,random_state`; 2 lines.

Pass your selected pipeline or regressor to `utils.save_model_spec(path, model, feature_columns)` (Lecture 11 Demo 4, step 3). You can also write the same CSV yourself.

The row identifies the regressor by its import module and class name. `parameters_json` holds its `get_params(deep=False)` settings as a JSON object. `feature_columns` lists the 19 fixed predictors in order, separated by `|`.

The CSV’s `random_state` column always holds the project seed, `217`. Include `random_state` and `n_jobs` in the regressor settings only when it supports them.

> **Checkpoint: `output/q7_permutation_importance.csv`**
> First line `feature,mean_mae_increase,std_mae_increase`; 20 lines, one per fixed predictor.

Run `permutation_importance` on the fitted pipeline with the validation predictors and target (Lecture 11 Demo 4, step 3). Use `scoring="neg_mean_absolute_error"`, `n_repeats=10`, and `random_state=217`. Save `importances_mean` as `mean_mae_increase` and `importances_std` as `std_mae_increase`. With this scorer, a positive value means shuffling that feature increased MAE.

## Q8: Results

The Q8 setup uses `utils.load_model_spec` to recover an unfitted regressor and the predictor order from `q7_model_spec.csv` (Lecture 11 Demo 4, step 4). Rebuild the pipeline with the same preprocessing you chose in Q7. Refit the entire pipeline on training plus validation rows. Evaluate the selected model and persistence once on identical test rows.

> **Checkpoint: `output/q8_test_predictions.csv`**
> First line `row_id,station_name,target_timestamp_utc,actual,persistence_prediction,model_prediction,model_error,model_absolute_error`; the same line count as `q6_X_test.csv`.

`model_error` is `model_prediction` minus `actual`, and `model_absolute_error` is its absolute value.

> **Checkpoint: `output/q8_test_metrics.csv`**
> First line `model,mae,rmse,r2,n`; 3 lines, as in Q7, over the test rows.

> **Checkpoint: `output/q8_station_metrics.csv`**
> First line `model,station_name,n,mae,rmse,r2`; 5 lines, one per model and station.

> **Checkpoint: `output/q8_final_visualizations.png`**
> A PNG image.

Use one figure with three views. Compare both forecasts on validation, show predicted and recorded test temperatures, and compare both forecasts’ MAE by month. Use the target’s Chicago month from July through December 2024.

## Q9: Writeup

> **Checkpoint: `report.md`**
> First line `# Next-Hour Chicago Beach Air Temperature Forecast`, followed by the six headings in the [template](report.md).

Replace all prompts in `report.md`. Keep the headings in order and preserve the three image paths. Q9 formats the four rows of validation and test metrics from your saved files.

The [rubric](CHECKS.md#human-review) assigns 25 human-review points across the report, figures and saved notebooks. Leave the timing check in section 4.4 and the candidate comparison and rationale in section 7.2. The report can refer to that evidence without repeating it.
