# Hints and Troubleshooting

Use these nudges after trying the question yourself. Most name a method and the lecture or demo step that teaches it.

## Paths and Handoffs

- Run the notebooks from this assignment folder, the one that holds `data/` and `output/`, so the relative paths work.
- Start each notebook by reading the files the previous one saved. Do not rely on variables from another notebook's kernel.
- Before saving a CSV, select the column list from the checkpoint explicitly, as in `frame[COLUMNS].to_csv(path, index=False)` (Lecture 04). That drops accidental index columns and extras.
- Read a saved UTC column back with `pd.to_datetime(frame[column], utc=True)` (Lecture 09) so it keeps its time zone.

## Q1: Release Audit and Coverage

- Read the expected values from `data/release_manifest.json` with `json.load()` (Lecture 07). Measure the observed name, hash, and size as Lecture 05's "Fingerprint the source file" snippet does.
- Join the column names in file order with `str.join`, using `|` as the separator (Lecture 02's "String Methods" card).
- Parse the source timestamps with `pd.to_datetime()` first. They are naive Chicago wall times, so localize them with both clock-change options set to `NaT` (Lecture 09's "Flag Clock-Change Timestamps" snippet).
- Convert the two local endpoints to UTC, then build the hourly grid with `pd.date_range` and count its hours (Lecture 11 Demo 1, step 3).
- For both plots, compare the localized observation times with the local boundary written as a time zone aware `pd.Timestamp` (Lecture 09's "Time Zones" card). A histogram and a daily mean line for each station (`resample("D")`) make a readable pair of panels (Lectures 07 and 09).

## Q2: Cleaning Without Inventing Data

- Count a rule's affected values before you change them. `.between()` is False for a missing value, so leave already missing values out of the count. Lecture 05's "Value replacement" and "Validation rules" cards cover both steps.
- `pd.to_numeric(frame[column], errors="coerce")` turns unreadable values into `NaN` (Lecture 05).
- `.between(low, high)` includes both bounds (Lecture 05). Precipitation type is a membership rule (`.isin`).
- Solar needs two masks. One marks values outside -20 to 1500, which become missing. The other marks values from -20 up to but not including 0, which become 0. Join its two comparisons with `&` (Lecture 05's "Validation rules" card).
- A row with one invalid sensor value still holds useful measurements. Reject rows only for their station and time, never for sensor values.
- Only ambiguous fall-back hours become `NaT` here. If many more rows disappear, check that you localized the naive times rather than parsing them as UTC.
- For missingness, `melt` the sensor columns to long form, then group by station and column (Lecture 06; Lecture 11 Demo 1, step 7).

## Q3: Complete Elapsed-Hour Panel

- Convert the local start and end to UTC, then build the hours with `pd.date_range(..., freq="h", inclusive="left")`; this handles the 23-hour and 25-hour local days for you (Lecture 11 Demo 2, step 2).
- A cross join builds every station at every hour (Lecture 06's `pd.merge()` card; Lecture 11 Demo 2, step 2).
- Left-join the cleaned rows with the merge options that check one row per key and record each row's origin (Lecture 06's "Merge cardinality and audit" card). Set `source_observed` from the `_merge` column. A source row can have a missing temperature, so do not use temperature to decide.
- Never fill the sensor columns after the join. A missing panel value is a real gap.
- For gap runs, sort by station and time, then adapt Lecture 09's "Count Gap Runs per Patient" snippet. Use the station where it uses the patient.

## Q4: Past-Only Forecast Features

- Sort by station and UTC time before any grouped `shift` or `rolling` (Lecture 09).
- The target and the lags are shifts of panel rows, because Q3 made every hour a row. Shift within each station. A positive shift reads earlier hours and a negative shift reads later ones (Lecture 09's "Lagged Features" card).
- For the rolling mean, call `rolling` inside a grouped `transform` so each station keeps its own window (Lecture 09's "Past-Only Panel Features" card). The window includes the cutoff row, so do not shift before rolling.
- The cyclic features use Lecture 10's "Cyclic Time Features" card, `np.sin(2 * np.pi * value / cycle_length)`: 360 for wind direction, 24 for the hour, and 366 for the day of the year minus 1.
- The target's calendar features describe cutoff plus one hour in Chicago local time. Convert with `.dt.tz_convert`, then read `.dt.hour` and `.dt.dayofyear` (Lecture 09).
- Build the station slug with `.str.lower()` and `.str.replace` (Lecture 05's "String operations" card). Write the cutoff hour as text with `.dt.strftime` (Lecture 09's "Parsing and Indexing Dates" card).
- Eligibility depends on the cutoff and next-hour temperatures only. The training-fitted imputer handles other missing predictors.

## Q5: Training-Only Exploration

- Filter to eligible rows with targets before local 2024-01-01 before grouping, correlating, or plotting.
- Convert the target time to Chicago time with `.dt.tz_convert`, then read `.dt.year`, `.dt.month`, and `.dt.hour` (Lecture 09).
- Named aggregation names the output columns for you (Lecture 08's "GroupBy Aggregation" card).
- `.corr()` on the seven columns returns the square matrix in column order (Lecture 07).

## Q6: Fixed Splits

- Compare the UTC target times with each local boundary written as a time zone aware `pd.Timestamp`. pandas compares the instants (Lecture 09's "Time Zones" card).
- Use only `model_eligible` rows and keep the rows with missing predictors.
- Sort once, then take X and y from the same sorted rows so their `row_id` values line up.
- For `n_features`, count the fixed predictors, including the station. The IDs and timestamps are not model features.

## Q7: Train-Fitted Pipeline

- Lecture 10's mixed-column snippet and Lecture 11's taxi pipeline show how one `ColumnTransformer` can encode a category and impute numeric inputs. [Lecture 10](https://github.com/christopherseaman/datasci_217/blob/main/10/README.md) · [Taxi model comparison](https://github.com/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.md)
- Fitting the whole pipeline on training rows fits the imputer and the encoder on training rows too, which keeps validation out of preprocessing.
- `LinearRegression`, `Ridge`, and `RandomForestRegressor` are all in the pinned scikit-learn. Check `model.get_params(deep=False)` for `random_state` and `n_jobs` before setting them.
- RMSE is the square root of `mean_squared_error` (Lecture 10's "Baselines and Metrics" card).
- R2 can be negative for a weak model. That is a valid result and does not cost points.
- With `scoring="neg_mean_absolute_error"`, `result.importances_mean` is positive when shuffling a feature makes MAE worse (Lecture 11 Demo 4, step 4).
- `get_params(deep=False)` lists the regressor's settings and `json.dumps()` writes them as text (Lecture 10; Lecture 07's "Saving Charts and Records" card). Q8's `json.loads()` reads them back.
- `estimator_module` and `estimator_class` come from your import line: `from sklearn.linear_model import Ridge` gives `sklearn.linear_model` and `Ridge` (Lecture 02's imports).

## Q8: Test Once

- Rebuild the regressor before reading any test file. Pass each setting you chose in Q7 from `parameters` by name, as Lecture 11 Demo 4, step 5 does.
- Put train and validation together with `pd.concat([...], ignore_index=True)` (Lecture 06), fit once, then predict the test rows.
- Persistence uses the test rows' `air_temperature_c_t`; eligibility guarantees it exists.
- Compute overall and station metrics from the saved prediction columns so they share the same rows (`groupby("station_name")`, Lecture 08). Write one function that returns the metric row, as Lecture 11 Demo 4's `metrics_for` does (Lecture 02).
- `model_error` is prediction minus actual, the opposite sign from Lecture 10's residual. For error by month, group the absolute errors by the Chicago month of the target (`dt.tz_convert`, Lecture 09; `groupby`, Lecture 08).
- A weak test score is not a processing error. Keep the Q7 choice fixed when rerunning the notebooks to verify your work.

## Q9: Report

- Keep the six headings from the scaffold exactly, and replace every bracketed placeholder.
- Copy the metrics from the Q9 notebook's results cell into the table; rounding to three decimals is fine.
- Keep the three image paths unchanged, and preview `report.md` in VS Code to see the images.
- Length and style are not scored, and the model does not need to beat persistence.
