# Hints and Troubleshooting

These suggestions are optional. The [assignment requirements](README.md#tasks) define the results your files need to show.

## Paths and Handoffs

- Run the notebooks from this assignment folder, the one that holds `data/` and `output/`, so the relative paths work.
- Each notebook starts with a fresh kernel. Read earlier results from the files in `output/`.
- Select the checkpoint columns and save with `index=False` (Lecture 04). For Q5 correlations, keep the row labels in a column named `feature` (Lecture 07).
- A CSV stores times as text. Lecture 09 covers reading a UTC column with `pd.to_datetime` and `utc=True`.
- For a figure with several panels, see `utils.figure_grid` and `utils.label_panel` in Lecture 11 Demo 1, step 4.

## Q1: Release Audit and Coverage

- Read the expected values from `data/release_manifest.json` with `json.load()` (Lecture 07). Measure the observed name, hash, and size as Lecture 05's "Fingerprint the source file" snippet does.
- Demo 1, step 2 shows the audit layout. Step 6 builds a table from a list of dictionaries. For each entry in `AUDIT_CHECKS`, compare `expected` with `observed` to set `passed`.
- Join the column names in file order with `str.join`, using `|` as the separator (Lecture 02's "String Methods" card).
- Which Chicago clock readings are impossible to place uniquely on a UTC timeline? Lecture 09’s “Flag Clock-Change Timestamps” snippet covers `tz_localize` and `NaT`.
- A station may miss the first or last hour. Compare its observed range with the release endpoints before counting expected hours (Lecture 11 Demo 1, step 3).
- Which sensors have readings at both stations during training? Check the counts before choosing one.
- A histogram can show a sensor’s spread. Lines for each station can show changes over time. If points overlap, try a shorter interval or daily summaries (`resample`, Lecture 09).

## Q2: Cleaning Without Inventing Data

- If the cleaned row count differs from the sum of Q1 observed hours, which keys disappeared or repeated?
- Lecture 05’s validation tools include `pd.to_numeric` for conversion, `between` for limits and `isin` for allowed codes.
- Existing gaps can fail a range test. How many readings were present before the rule ran?
- Test your solar rule on a few invented readings around −20 and 0. Which belong in each audit category?
- If a station’s percentages look too small, check the denominator. Lecture 11 Demo 1, step 7 uses `melt` and grouped summaries.

## Q3: Complete Elapsed-Hour Panel

- Lecture 11 Demo 2, step 2 builds a grid with `pd.date_range` and a cross join. Which endpoint belongs outside the release?
- With a left join, which table must keep every row? Lecture 06’s “Merge cardinality and audit” card covers `validate` and `indicator`.
- Could a duplicate hide a missing hour in a row count? An `assert` can catch a failed assumption.
- Could a row with a missing temperature still contain a wind reading? Check how your flag handles that case.
- Try a station with two consecutive absent hours, one observed hour and one more absence. Compare your run lengths with Lecture 09’s “Count Gap Runs per Patient” example.

## Q4: Past-Only Forecast Features

- Sort by station and UTC time before any grouped `shift` or `rolling` (Lecture 09).
- Trace a single cutoff by hand. Which hour supplies a lag, and which supplies the target? Compare with Lecture 09’s “Lagged Features” card.
- The current temperature is available at the cutoff. Which reading should end the window? See `min_periods` in Lecture 09’s “Past-Only Panel Features” card.
- Hours 23 and 0 are neighbors on a clock. Are they close together after encoding? See Lecture 10’s “Cyclic Time Features” card.
- The target's calendar features describe cutoff plus one hour in Chicago local time. Convert with `.dt.tz_convert`, then read `.dt.hour` and `.dt.dayofyear` (Lecture 09).
- Build the station slug with `.str.lower()` and `.str.replace` (Lecture 05's "String operations" card). Write the cutoff hour as text with `.dt.strftime` (Lecture 09's "Parsing and Indexing Dates" card).
- Eligibility depends on the cutoff and next-hour temperatures only. The training-fitted imputer handles other missing predictors.

## Q5: Training-Only Exploration

- Do all three outputs use the same eligible training targets?
- Convert the target time to Chicago time with `.dt.tz_convert`, then read `.dt.year`, `.dt.month`, and `.dt.hour` (Lecture 09).
- Lecture 08’s “GroupBy Aggregation” card shows how to name several summaries of one column.
- `.corr()` on the seven columns returns the square matrix in column order (Lecture 07). For a heatmap like Demo 3’s, include `import seaborn as sns` from its setup cell.
- A line can show change over months. A second panel can compare typical temperatures by local hour. Would separate station lines change your interpretation?
- Which two values quantify the pattern you see? What evidence would establish whether a correlated predictor improves a forecast?

## Q6: Fixed Splits

- Compare the UTC target times with each local boundary written as a time zone aware `pd.Timestamp`. pandas compares the instants (Lecture 09's "Time Zones" card).
- Use only `model_eligible` rows and keep the rows with missing predictors.
- Sort once, then take X and y from the same sorted rows so their `row_id` values line up.
- For `n_features`, count the fixed predictors, including the station. The IDs and timestamps are not model features.

## Q7: Train-Fitted Pipeline

- Possible candidates include `LinearRegression(n_jobs=1)`, `Ridge(random_state=217)` and `RandomForestRegressor(random_state=217, n_jobs=1)`. Two different `alpha` values for `Ridge` also let you compare how strongly the model shrinks its coefficients.
- For another regressor, check `get_params()`. Set `random_state=217` and `n_jobs=1` wherever supported.
- [Lecture 10](https://github.com/christopherseaman/datasci_217/blob/main/10/README.md) shows a pipeline with mixed columns. Which rows should supply the medians used to fill validation gaps?
- The [taxi comparison](https://github.com/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.md) in Demo 4, step 2 keeps the benchmark separate from candidate selection. How large is the MAE difference between your candidates in °C?
- RMSE has the same units as MAE. A negative R2 is possible. See Lecture 10’s “Baselines and Error Metrics”.
- `utils.save_model_spec` reads the regressor from the last step of your selected pipeline (Lecture 11 Demo 4, step 3). Do the saved settings match your choice in section 7.2?
- With `scoring="neg_mean_absolute_error"`, `result.importances_mean` is positive when shuffling a feature makes MAE worse (Lecture 11 Demo 4, step 3).

## Q8: Test Once

- `utils.load_model_spec` returns an unfitted `regressor` and the ordered `FEATURE_COLUMNS` list (Lecture 11 Demo 4, step 4).
- Reuse Q7’s preprocessing steps. Which rows now supply the medians for filling gaps?
- If you combine the fitting periods with `pd.concat`, do X and y still list the same IDs in order?
- Lecture 11 Demo 4, step 5 compares errors by taxi zone. Do station counts add up to the overall test count for each forecast?
- Bars can compare validation MAEs. A scatterplot with an equality line can reveal where the model predicts too high or low (Lecture 11 Demo 4, step 6).
- For the monthly comparison, try two lines on a shared scale. Check the Chicago target month and use absolute errors so opposite signs cannot cancel.

## Q9: Report

- Can a reader tell which forecast missed by less and by how many degrees? Use unrounded scores for the difference.
- Does the same forecast lead at both stations? Which month most challenges your overall conclusion?
- Which hours were missing from the comparison? How might those gaps limit what you can claim?
- Which of your findings would need another season or station to test?
- If a table looks wrong, compare the Q9 preview with the saved Q7 and Q8 metrics. The helper rounds to three decimals.
