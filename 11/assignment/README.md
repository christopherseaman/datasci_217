# Assignment 11: Chicago Beach Weather Forecasting (Final Exam)

## Overview

The **cutoff** is the hour when you issue a forecast. Predict each station’s air temperature in °C one elapsed hour later. Can your model beat **persistence**, which repeats the current temperature? Report which forecast was more accurate, by how much and where the result held.

The City of Chicago’s frozen release contains 50,895 hourly records from Foster Weather Station and Oak Street Weather Station. Use only `data/chicago_beach_sensors_2022_2024.csv` and its [manifest](data/release_manifest.json). Leave both files unchanged.

```text
station_name,measurement_timestamp,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,...
Foster Weather Station,2022-01-01 00:00:00,3.39,,87,...
```

The release covers all of 2022 through 2024 in Chicago. The CSV records local time without an offset.

## Setup

1. Fork and clone the repository, then open its folder in VS Code.
2. Create the environment and verify the data.

    ```bash
    uv venv --seed
    source .venv/bin/activate
    uv sync
    bash download_data.sh
    ```

    Expect `Verified frozen release and manifest: data/chicago_beach_sensors_2022_2024.csv (4731351 bytes)`.
3. Open [Q1](q1_setup_exploration.ipynb) and select the `.venv` Python kernel for every notebook.
4. Run the first code cell. Expect the package versions and the first few records.

## Files

```text
assignment/
├── q1_*.ipynb … q8_*.ipynb    # analysis tasks and file checkpoints
├── q9_writeup.ipynb           # evidence, metrics table and report preview
├── project_utils.py           # Lecture 11 helpers for files, figures, model settings and reports
├── report.md                  # complete this template in Q9
├── HINTS.md                   # optional methods and troubleshooting
├── CHECKS.md                  # grading criteria and points
├── example_report/            # formatting example with fictional values
├── data/                      # frozen CSV and manifest
├── download_data.sh           # verifies both supplied files
├── pyproject.toml, uv.lock    # packages and versions
└── output/                    # save all 28 checkpoint files here
```

## Tasks

Complete the notebooks in order. Each reads its inputs from disk. You choose how to verify the data, which models to compare and how to visualize the results. [HINTS.md](HINTS.md) offers suggestions.

Automated checks award **75 points** for 25 CSVs and 3 figures. Human review awards **25 points** for your report, figures and saved notebook evidence. Each output filename below links to its grading criteria in [CHECKS.md](CHECKS.md).

| Question | Requirements | Notebook | Lecture 11 example | Points |
| --- | --- | --- | --- | ---: |
| Q1 | [Audit the release](#q1-setup-and-exploration) | [Setup and exploration](q1_setup_exploration.ipynb) | [Demo 1, steps 2 to 4][taxi1] | 5 |
| Q2 | [Clean the readings](#q2-data-cleaning) | [Data cleaning](q2_data_cleaning.ipynb) | [Demo 1, steps 5 to 7][taxi1] | 10 |
| Q3 | [Account for every hour](#q3-data-wrangling) | [Data wrangling](q3_data_wrangling.ipynb) | [Demo 2, steps 2 and 3][taxi2] | 10 |
| Q4 | [Build predictors and targets](#q4-feature-engineering) | [Feature engineering](q4_feature_engineering.ipynb) | [Demo 2, steps 4 to 6][taxi2] | 12 |
| Q5 | [Explore training patterns](#q5-pattern-analysis) | [Pattern analysis](q5_pattern_analysis.ipynb) | [Demo 3, steps 1 to 4][taxi3] | 5 |
| Q6 | [Split by target time](#q6-modeling-preparation) | [Modeling preparation](q6_modeling_preparation.ipynb) | [Demo 3, steps 5 to 7][taxi3] | 10 |
| Q7 | [Choose a model](#q7-modeling) | [Modeling](q7_modeling.ipynb) | [Demo 4, steps 1 to 3][taxi4] | 12 |
| Q8 | [Compare test forecasts](#q8-results) | [Results](q8_results.ipynb) | [Demo 4, steps 4 to 6][taxi4] | 11 |
| Q9 | [Explain the findings](#q9-writeup) | [Writeup](q9_writeup.ipynb) | [Demo 4, step 7][taxi4] | 25, human review |

[taxi1]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/01_setup.md
[taxi2]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/02_wrangling.md
[taxi3]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/03_model_prep.md
[taxi4]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.md

### Shared rules

- Save Q1 through Q8 files in `output/`. Each notebook’s **Checkpoint** gives the exact CSV header and line count or names the required figure.
- Use `index=False` except for the Q5 correlation matrix. Keep full precision in calculations and saved files. Round only for display.
- Use UTC for elapsed hours and `America/Chicago` for calendar fields and split boundaries. Save `_utc` timestamps with their offset, such as `2024-07-01 05:00:00+00:00`.
- Choose the charts and layout. Give each view a title, readable labels and units where applicable.
- Check values and open figures before committing and syncing each notebook’s work. `Readable` only confirms that a file opens.

### Split boundaries

Assign each forecast by its **target time**, one hour after the cutoff. Use `pd.Timestamp` with the Chicago time zone to compare each midnight boundary with UTC target times (Lecture 09).

| Split | First Chicago date included | First Chicago date excluded |
| --- | --- | --- |
| Train | January 1, 2022 | January 1, 2024 |
| Validation | January 1, 2024 | July 1, 2024 |
| Test | July 1, 2024 | January 1, 2025 |

At the validation and test boundaries, the 23:00 reading supplies the last fitting label and the first midnight forecast’s current temperature. Assume immediate reporting, model selection and fitting.

### Q1: Setup and Exploration

1. [`q1_release_audit.csv`](CHECKS.md#q1) compares seven release facts with the manifest in `AUDIT_CHECKS` order. Measure the filename, SHA-256, byte size, row count, column count and column names. Join names with `|` in file order. Report the time zone you apply to the timestamps. Set `passed` to True when `expected` and `observed` agree.
2. [`q1_station_coverage.csv`](CHECKS.md#q1) covers the full release. For each station, count every elapsed hour as expected. Count an hour as observed when its Chicago timestamp identifies exactly one UTC instant, even if a sensor reading is missing. Report missing hours, percent observed and the first and last valid timestamps in Chicago time or UTC.
3. [`q1_visualizations.png`](CHECKS.md#q1) uses readings from the training period only. Show one sensor’s distribution and variation over time at each station in at least two panels.

### Q2: Data Cleaning

Save [`q2_cleaned_observations.csv`](CHECKS.md#q2) sorted by `measurement_timestamp_utc`, then `station_name`. Choose how to apply and verify the following standards. Lecture 05 gives examples.

- Keep each source row with a release station and a valid time exactly once. Reject only invalid keys, including ambiguous or nonexistent Chicago times. Keep the original timestamp text or corresponding Chicago time alongside its UTC equivalent.
- Preserve valid readings and existing gaps. Set unreadable readings and values outside the table’s limits to missing. Both endpoints are valid.
- After applying the limits, set negative solar readings from −20 up to but excluding 0 to zero.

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

For [`q2_cleaning_audit.csv`](CHECKS.md#q2), give each rule a unique description. Include rules that changed zero values.

| Rule | What to count in `affected_values` | `result` |
| --- | --- | --- |
| Station and timestamp | Rejected rows | `rows_rejected` |
| One rule per sensor | Previously present readings set to missing | `set_missing` |
| Solar correction | Readings changed to zero | `set_to_zero` |

In [`q2_missingness.csv`](CHECKS.md#q2), count missing readings after cleaning for each station and sensor. Calculate `missing_pct` using that station’s retained rows as the denominator.

### Q3: Data Wrangling

Build [`q3_hourly_panel.csv`](CHECKS.md#q3) with one row per station and elapsed UTC hour across the full release. Sort by UTC time, then station. In section 3.2, show how you checked for missing and duplicate hours.

- When Q2 has a row, set `source_observed` to True and retain all 13 sensor values, including gaps.
- Otherwise, set it to False and leave every sensor missing.
- Derive Chicago `hour`, `day_of_week` (Monday is 0) and `month` for every row.

In [`q3_panel_summary.csv`](CHECKS.md#q3), report expected, observed and missing hours by station. Count **gap runs**, consecutive hours without a source row, and report the longest run in hours.

### Q4: Feature Engineering

Save every panel row in [`q4_features.csv`](CHECKS.md#q4), sorted by `cutoff_timestamp_utc`, then `station_name`. Use each row’s UTC timestamp as the cutoff. Compute all lags, windows and targets within station.

- Build `row_id` from the lowercase station name with each run of spaces replaced by `_`. Append `_` and the UTC cutoff hour as `YYYYMMDDHH`, as in `oak_street_weather_station_2024070105`.
- Record the target timestamp one elapsed hour later and that hour’s panel temperature. Mark `model_eligible` True when both current and target temperatures are observed, otherwise False.

Use these 19 predictors in the order shown for the manifest, model inputs and saved settings. Lecture 09 covers lags and rolling windows. Lecture 10 covers cyclic features.

| Predictors | Definition |
| --- | --- |
| `station_name` | Station at the cutoff |
| `air_temperature_c_t`, `relative_humidity_pct_t`, `interval_rain_mm_t`, `wind_speed_mps_t`, `maximum_wind_speed_mps_t`, `barometric_pressure_hpa_t`, `solar_radiation_w_m2_t` | Copy the seven cutoff readings from the corresponding panel columns |
| `wind_direction_sin_t`, `wind_direction_cos_t` | Encode wind direction on a cycle of 360 degrees |
| `air_temperature_lag_1h_c`, `air_temperature_lag_24h_c`, `air_temperature_lag_168h_c` | Temperatures 1, 24 and 168 hours earlier |
| `air_temperature_mean_past_24h_c` | Average available readings at the cutoff and during the preceding 23 hours. One reading suffices. Leave missing if none exist. |
| `air_temperature_change_1h_c` | Current temperature minus the temperature one hour earlier |
| `target_hour_sin`, `target_hour_cos` | Encode the Chicago target hour on a cycle of 24 hours |
| `target_day_of_year_sin`, `target_day_of_year_cos` | Encode the Chicago target day of year minus one on a cycle of 366 days every year |

For [`q4_feature_manifest.csv`](CHECKS.md#q4), describe each predictor’s source and its earliest and latest offsets in hours. Zero means the cutoff and −1 means one hour earlier. Use two zeros for station and target calendar fields. Label the station `categorical` and all other predictors `numeric`.

In section 4.4, show one station’s lag and target alongside its panel readings around a gap. Display the offsets. Assert that `row_id` is unique and every latest offset is at most zero.

### Q5: Pattern Analysis

Use the same eligible Q4 rows with [training targets](#split-boundaries) for all three outputs.

1. [`q5_monthly_station_summary.csv`](CHECKS.md#q5) summarizes target temperatures by station, Chicago target year and month. Report count, mean, standard deviation, minimum and maximum.
2. [`q5_correlations.csv`](CHECKS.md#q5) contains Pearson correlations among the seven current sensor readings. Use `.corr()` from Lecture 07 and label the first column `feature`.
3. [`q5_patterns.png`](CHECKS.md#q5) shows monthly and hourly patterns in target temperatures using Chicago target times.

### Q6: Modeling Preparation

Apply the [split boundaries](#split-boundaries) to eligible Q4 rows. Keep rows with missing predictors. Sort each split by `target_timestamp_utc`, then `station_name`. Save predictors and targets from those same rows so their `row_id` values align.

| Split | Predictors and identifiers | Targets and row IDs |
| --- | --- | --- |
| Train | [`q6_X_train.csv`](CHECKS.md#q6) | [`q6_y_train.csv`](CHECKS.md#q6) |
| Validation | [`q6_X_validation.csv`](CHECKS.md#q6) | [`q6_y_validation.csv`](CHECKS.md#q6) |
| Test | [`q6_X_test.csv`](CHECKS.md#q6) | [`q6_y_test.csv`](CHECKS.md#q6) |

In [`q6_split_summary.csv`](CHECKS.md#q6), report each split’s row count, earliest and latest UTC target timestamps and predictor count including station.

### Q7: Modeling

Choose at least two regressors or two settings of one regressor. Persistence is an additional benchmark. Leave the test files closed until Q8.

1. Use the supplied scikit-learn version and settings you can save as JSON. Set `random_state=217` and `n_jobs=1` wherever supported.
2. Use a `ColumnTransformer` to encode one indicator per station and fill numeric gaps with each predictor’s median. Scaling is optional. Fit preprocessing and the regressor together in a `Pipeline` on training rows only.
3. In section 7.2, show **mean absolute error (MAE)** in °C for all candidates and persistence in one table. Use identical validation rows. Choose a fitted candidate using validation MAE and justify the choice in Markdown. Keep that candidate for testing even if persistence wins.

Save results for the selected model and persistence only.

- [`q7_validation_predictions.csv`](CHECKS.md#q7) pairs each observed target with the current temperature as persistence and the model prediction.
- [`q7_validation_metrics.csv`](CHECKS.md#q7) reports MAE, root mean squared error (RMSE), R² and row count for `persistence_baseline` and `student_model`. Use unrounded predictions.
- [`q7_model_spec.csv`](CHECKS.md#q7) records the regressor’s module and class, `get_params(deep=False)` settings as JSON and ordered predictor names separated by `|`. The CSV’s `random_state` column always holds 217. Use `utils.save_model_spec` or write the equivalent CSV.
- [`q7_permutation_importance.csv`](CHECKS.md#q7) reports the mean and standard deviation of MAE increases for each original predictor. Run `permutation_importance` on the fitted pipeline and validation rows with `scoring="neg_mean_absolute_error"`, `n_repeats=10` and `random_state=217`.

### Q8: Results

Use `utils.load_model_spec` to recover the regressor and predictor order. Rebuild the same pipeline and refit on training and validation rows together. Evaluate both forecasts once on identical test rows.

1. [`q8_test_predictions.csv`](CHECKS.md#q8) adds signed model error (prediction minus actual temperature) and its absolute value to the Q7 prediction fields.
2. [`q8_test_metrics.csv`](CHECKS.md#q8) reports the Q7 metrics for both forecasts over the full test period.
3. [`q8_station_metrics.csv`](CHECKS.md#q8) reports those metrics separately for each station and forecast.
4. [`q8_final_visualizations.png`](CHECKS.md#q8) has three views. Compare both forecasts on validation, plot predicted against recorded test temperatures and compare both forecasts’ test MAE by Chicago target month.

### Q9: Writeup

Replace every prompt in [`report.md`](CHECKS.md#human-review). Preserve the six headings in order, three image paths and six table columns in the [template](report.md). Use Q9’s four metric rows in order, validation then test.

Explain which readings you trusted and how you handled gaps. Support a training pattern with numbers and interpret one correlation. Explain how your design kept future information out of the forecast. Compare both forecasts using your results, including differences by station and month. State a specific limit on your conclusion.

Leave the timing evidence in section 4.4 and the validation comparison and selection rationale in section 7.2.

## Check your work

1. Restart each kernel, **Run All** and save the outputs in order from Q1 through Q9.
2. Commit and sync all nine notebooks, `report.md` and the 28 files in `output/`.
3. Verify the report table and three images on GitHub. The course grades your fork’s `main` branch after the deadline.
