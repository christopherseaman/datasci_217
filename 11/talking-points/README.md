---
notion:
  title_line: "# Lecture 11 demo talking points"
  role: demo
  status: mapped
  page_id: "438d9fdd-1a1a-811c-91cb-f26086f4fbf4"
  url: "https://app.notion.com/p/438d9fdd1a1a811c91cbf26086f4fbf4"
title: "Lecture 11 demo talking points"
permalink: /11/talking-points/
---

# Lecture 11 demo talking points

# Demo 1. Verify the release and clean the sampled trips

- A useful forecast question specifies the decision, comparison and unit of error before any modeling.
- Dispatch compares a model with repeating last week’s count. Recorded trips cannot reveal unmet demand.
- Mean absolute error (MAE) averages each forecast’s absolute difference from recorded pickups per zone per hour.

## 1. Get the frozen release

- A fixed release lets another analyst repeat the analysis on identical inputs.
- The course extracts and manifest stay in `data/`. The analysis writes its results to `output/`.
- `data_file()` retrieves missing inputs. `Path.mkdir()` creates the results folder.

## 2. Verify the files before counting pickups

- A readable file can still contain the wrong data. A fingerprint detects changes to its bytes.
- The manifest lists expected file sizes, fingerprints, row counts and columns. Its own fingerprint comes from the course.
- `hashlib.sha256()` computes the fingerprints. `Path.stat()` reports size, and `assert` stops a mismatched run.

## 3. Which zones and hours do the files cover?

- Coverage depends on what a row represents and how records entered the release.
- Each monthly sample takes 5,000 evenly spaced rows. The hourly counts use all qualifying trips in January’s 12 busiest zones.
- `value_counts()` checks the sample. `date_range()` supplies expected hours for comparison with grouped counts by zone.

## 4. What do training-period counts look like?

- Training data can guide model design while later outcomes stay available for evaluation.
- The histogram includes only positive counts before May. Plotting the same week reveals different peaks at JFK and Midtown.
- `figure_grid()` places the panels together. `hist()` groups values by size and `plot()` preserves their time order.

## 5. Which sampled records have a usable key?

- A usable key locates an event in time and space. One exclusion reason per trip prevents double counting.
- The sample audit checks for filing month mismatches. The full counts use pickup time across all six files.
- `tz_localize()` flags ambiguous or skipped times. `np.select()` records the first failed rule for each trip.

## 6. Which readings fall outside the course limits?

- A value can fail a study rule even when it is physically possible.
- A trip longer than 100 miles still contributes a pickup. Only its distance becomes missing.
- `notna()` checks the original field. After conversion, `between()` and `where()` keep readings within the limits.

## 7. What did each rule change?

- An audit separates rejected rows from changed fields and includes rules that changed nothing.
- Monthly missingness uses all retained trips that month as the denominator for each field.
- `melt()` stacks fields and `isna()` flags gaps. Grouped sums count missing values and means give their proportions.

## 8. How do trip records become hourly counts?

- Rebuilding totals from a complete subset tests whether the aggregation matches the source.
- All 2,600 LaGuardia trips on January 6 allow an exact check that the monthly sample cannot provide.
- `groupby().size()` counts trips by zone and UTC hour. An outer `merge()` exposes hours present on only one side.

### Can another analyst open the saved files?

- A handoff needs separate checks for file readability and numerical agreement.
- The audit, missingness table and figure must open. The hourly totals must also match the release.
- `utils.check_files()` opens each file. The equality assertion compares the two sets of hourly counts.

# Demo 2. Choose what the dispatcher can use before the next hour

- The unit of prediction determines how to organize the data.
- Dispatch needs one row for each zone and hour, even when the release has no trips for that hour.
- The manifest supplies the zone list. A complete hourly grid gives each row a fixed time interval.

## 1. Load the counts that will supply the target

- A lag should measure elapsed time. Checking the source timestamp exposes skipped hours.
- At LaGuardia, the previous recorded row for 09:00 UTC comes from 06:00.
- `sort_values()` orders observations. `shift(1)` moves the source hour alongside its count so the gap stays visible.

## 2. Which zone-hours have no source row?

- Starting with expected observations makes gaps visible even when the source omits them.
- Every zone needs every elapsed hour. UTC keeps intervals regular through the New York clock change.
- A cross join pairs zones with `date_range()` hours. In the left join, `validate="one_to_one"` checks uniqueness and `indicator=True` flags gaps.

## 3. How long do empty stretches last?

- The collection process determines whether an absent row represents zero or an unknown measurement.
- An empty taxi hour means zero recorded pickups. An absent temperature stays missing because 0 °C is a real reading.
- Grouped `cumsum()` marks runs and `size()` measures them. After `fillna(0)`, the 09:00 lag correctly reads 08:00.

## 4. What can dispatch use at the cutoff?

- Every predictor must be available at the instant the forecast is due.
- JFK’s midnight forecast can use the preceding hour only if counts arrive immediately. Midnight’s new count is the target.
- Within each zone, `shift()` before `rolling()` excludes the target. Sine and cosine keep adjacent clock hours close.

## 5. What does each feature read?

- A feature manifest makes the time range behind each predictor explicit.
- The local hour is known at the cutoff. The daily average uses only the 24 completed hours before it.
- A DataFrame records the earliest and latest offsets. `assert` checks that every latest offset is at most zero.

## 6. Check one JFK forecast by hand

- An independent calculation on one row catches errors that plausible forecasts can hide.
- At JFK, the last completed hour contributes 297 pickups to the daily average. The target count of 194 stays out.
- A timestamp slice with `.loc` includes both endpoints. `mean()` and an assertion verify the window against the feature table.

# Demo 3. Check the weekly pattern and split by target time

- Exploration should inform a decision that remains open.
- The weekly rule repeats the count 168 hours earlier. Training patterns can reveal where that rule needs help.
- Grouped summaries, correlations and plots compare candidate predictors before the May model comparison.

## 1. Which rows can guide our choices?

- Exploration and fitting should use the same eligible training population.
- Only targets before May with a full week of history can guide these choices.
- `checkpoint()` locates the model table. `.loc` filters eligible targets against a New York midnight `Timestamp`.

## 2. How do counts vary by zone and month?

- Comparing variation within and between groups helps identify useful predictors.
- Average pickups vary more across zones than across training months within a zone. That supports keeping zone ID.
- `groupby()` and `agg()` summarize each month. `pivot()` arranges zone means for a heatmap with one color scale.

## 3. Which earlier count tracks the target?

- A recurring relationship suggests a benchmark. Only forecast errors establish its accuracy.
- The previous hour, day and week offer three comparisons. The weekly count follows the target closely.
- `corr()` uses every eligible training row. Only `pairplot()` uses a reproducible subset from `sample()`.

## 4. What weekly pattern should a forecast carry?

- Two calendar effects can combine in ways that separate averages conceal.
- Weekend activity differs from weekday activity after midnight and during the morning commute.
- `pivot_table()` averages pickups by weekday and hour. A heatmap shows both dimensions together.

### Does the weekend increase apply to every zone?

- A pooled pattern can reverse within a group. That possibility matters when choosing a model.
- Weekend midnight counts rise in Midtown but fall at JFK. A forest can learn different adjustments by zone.
- A second `pivot_table()` separates zones. Horizontal bars show weekend minus weekday means around a zero line.

## 5. Which hours test the choice?

- Splitting by target time keeps each forecast in the period it predicts.
- New York midnight starts validation in May and testing in June. The March clock change shortens one training day.
- Time masks assign the splits. Daily `size()` counts and `plot_split_counts()` reveal boundaries without exposing later pickup values.

## 6. Save matching X and y

- Predictors and outcomes need matching identities and order. Equal file lengths alone cannot detect shuffled rows.
- Each taxi split uses one ordering by target hour and zone. Each `row_id` identifies a single forecast.
- `sort_values()` orders rows before `to_parquet()` saves X and y. Reloading both files tests whether their IDs still align.

## 7. What does each split cover?

- Counts and date ranges catch different mistakes. Correct totals can hide a misplaced boundary.
- Training starts after a week of history. Validation and test each begin immediately after the preceding period.
- `min()` and `max()` identify the first and last targets. `sum()` checks that the splits cover every eligible row.

## Independent practice. Should dispatch exclude unusually busy hours?

- Extreme values deserve investigation before removal. Dropping real peaks would make the forecasting task easier.
- Midtown accounts for most flagged hours. Those hours stay because the source gives no evidence of recording errors.
- `quantile()` supplies quartiles for the upper fence. `value_counts()` identifies which zones contribute the flagged observations.

# Demo 4. Which forecast is more accurate, by how much, and where?

- A fair comparison fixes the benchmark, metric and evaluation periods before selecting a model.
- May determines which candidate advances. June measures its advantage over the weekly rule on new hours.
- A shared scoring function calculates both forecasts’ errors from the same saved rows.

## 1. Open the training and validation files

- Separating test files during model selection protects the final comparison from accidental leakage.
- Only the training and validation files enter the comparison. The feature manifest fixes which columns the models receive.
- `read_csv()` retrieves the predictor names. `load_split()` checks matching row IDs before returning predictors and outcomes.

## 2. Does any candidate improve on the weekly rule in May?

- Each candidate needs the same validation rows and preprocessing learned entirely from training data.
- Three Ridge settings and one forest compete on May MAE. Negative pickup forecasts become zero before scoring.
- `ColumnTransformer` encodes zones and scales numeric inputs inside each pipeline. `idxmin()` selects the candidate with lowest MAE.

## 3. How close is each May forecast? MAE, RMSE and R2

- Saving predictions beside outcomes makes every reported score reproducible.
- Both forecasts face identical May hours. Root mean squared error (RMSE) gives large misses more weight than MAE.
- `metrics_for()` combines `mean_absolute_error()`, the square root of `mean_squared_error()` and `r2_score()` for each forecast.

## 4. What is frozen, and which inputs did the forest rely on in May?

- Recording the model before testing separates the selection decision from later explanations.
- The forest settings stay fixed. Related lags can substitute for one another, which affects their importance rankings.
- `get_params()` and `json.dumps()` preserve settings. `permutation_importance()` measures how shuffling each validation predictor changes MAE.

## 5. How well does the frozen forecast work in June? Refit once

- A final refit can use only outcomes available in time to issue the first test forecast.
- Using all of May assumes instant reporting, selection and refitting. A live dispatch system needs processing time.
- `json.loads()` restores settings. `concat()` combines training and validation rows for one refit before predicting June.

## 6. Where and when do the forecasts miss most?

- An average can hide important differences across places and times.
- Dispatch needs to know where the forest helps, when misses matter and whether the comparison holds throughout June.
- `slice_table()` uses saved errors to calculate group sizes, both MAEs and the gain over the weekly rule.

### Compare the 12 zones

- The largest remaining errors can occur where the new model still improves on the benchmark.
- JFK has the largest forest MAE. The weekly rule misses by even more there.
- `groupby()` separates zones. Paired horizontal bars show both MAEs on one scale.

### Find the local hours where June misses are large

- A miss in pickups and its share of typical volume answer different planning questions.
- At 04:00 a miss of 3.9 pickups amounts to 31% of the average count.
- `tz_convert()` recovers New York time. `plot_hourly_errors()` displays hourly MAE and its share of the mean.

### Does the result hold in each June week?

- Group sizes reveal partial periods that a chart of averages can hide.
- The first June week covers four days and the last covers five. Both forecasts face the same hours.
- `resample("W")` groups local target times into weeks ending Sunday. The table pairs row counts with each MAE.

## 7. What should the report show? One week at JFK

- A time plot can reveal a failure that a single error score cannot explain.
- The weekly rule repeats Memorial Day’s evening peak at JFK on an ordinary Monday in June.
- `plot()` aligns recorded pickups and both forecasts on the same local timeline.

### How are June errors spread?

- A group defined by the outcome can look very different from one dispatch can identify at the cutoff.
- At 400 or more recorded pickups, 73% of forecasts run low. At 400 or more forecast pickups, 48% run low.
- The vertical and horizontal lines in `scatter()` mark the two groups. Shared `hist()` bins compare signed errors.

### Check that each reported error has supporting rows

- A reported metric should be reproducible from the saved predictions alone.
- Every June target needs one forecast from each method. Each method’s zone totals must cover all June rows.
- `is_unique` detects repeated IDs. `check_evidence()` reopens the saved files and recomputes both MAEs for each period.

## 8. What can dispatch conclude?

- A defensible claim specifies the population, period, benchmark and size of the difference.
- Across 12 zones, the forest reduced June MAE by 10.1 pickups per zone per hour. Staffing depends on shift capacity.
- `metrics_table()` formats the saved May and June scores, keeping the selection and test results visible together.

### Hand over a reproducible analysis

- A second analyst needs the inputs, environment and run order behind a report.
- The taxi brief travels with four figures. A fresh run from the same release checks for hidden notebook state.
- `prepare_brief()` places the report beside its figures. `preview_report()` renders the saved text and images together.

## Independent practice. Which dates explain the largest misses?

- A pattern discovered during testing can motivate a new predictor. Evaluating that idea requires a fresh period.
- The weekly rule can repeat a holiday peak on an ordinary day. The June misses suggest checking holiday timing.
- `resample("D")` groups errors by day. `plot_daily_errors()` marks Juneteenth and June 5, one week after Memorial Day.

# Optional Demo 5. Where should dispatch review the forecast first?

- A map is useful when location affects which errors deserve investigation.
- Dispatch needs to locate large June misses among the 12 evaluated zones.
- The optional map joins Demo 4’s saved zone metrics to official taxi boundaries using zone IDs.

## 1. Which zones had the largest average misses?

- A fair ranking compares the same forecast, period and unit across locations.
- Each zone contributes 720 June hours. Only the selected forest’s rows enter the ranking.
- Filtering by model and checking `is_unique` leaves one row per zone. `nlargest()` ranks zones by MAE.

## 2. Which places do those zone IDs represent?

- Stable identifiers connect measurements to boundaries even when place names vary.
- Every evaluated zone needs a matching polygon. An unmatched airport could disappear from the map.
- GeoPandas `read_file()` loads boundaries. A validated merge, row count and `notna()` check the matches and geometry.

## 3. Where does the forecast warrant closer review?

- A map needs a distinct color for places with no evaluation data.
- A single color scale represents June MAE. Gray marks zones outside the study, including areas between measured zones.
- `plot()` overlays measured errors on gray boundaries. `representative_point()` anchors labels inside the two airport polygons.
