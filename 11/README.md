---
notion:
  title_line: "# From a Question to a Defensible Result"
  role: lecture
  status: mapped
  page_id: "2b0d9fdd-1a1a-8046-a882-cf3930ecf4de"
  url: "https://app.notion.com/p/2b0d9fdd1a1a8046a882cf3930ecf4de"
---

# From a Question to a Defensible Result

See [BONUS.md](BONUS.md) for the optional extensions.

[Demo talking points](talking-points/README.md)

**Live notebooks in Colab:** [1. Audit the trips](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb) · [2. Build the hourly table](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/02_wrangling.ipynb) · [3. Explore and split](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/03_model_prep.ipynb) · [4. Judge the forecast](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.ipynb) · [Optional zone map](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/05_geo_bonus.ipynb)

**Run locally:**

```shell
curl -fsSL https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/setup_demo.sh | sh
```

![xkcd 3172: Fifteen Years. Each row of a health record is part of someone's story.](media/fifteen_years_2x.png)

<callout icon="🧭" color="blue_bg">
	# This Lecture
	## Covers
	- **Project plan**: who needs the result, what to compare and what to deliver.
	- **Source and cleaning**: which records count, which rules to automate and what to log.
	- **Grid and features**: how a failed check changes the analysis.
	- **Training rows and splits**: which rows guide choices and which test them.
	- **Validation, test and delivery**: when to stop revising and what evidence to share.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 9.2 and Chapter 13.
	## Enables
	- Verify a release with SHA-256 hashes and count its coverage.
	- Log cleaning rules and build a complete hourly panel with a validated merge.
	- Explore patterns within the training period and assign rows by target time.
	- Name the metric first, compare candidates with a baseline on validation, then test once.
	- Use group errors to qualify a claim another analyst can reproduce.
</callout>

# Start with a question and a candidate claim

Does a model forecast the next hour’s recorded pickups more accurately than the weekly rule? By how many pickups, and in which zones and hours?

A **candidate claim** is a comparison the data could support or contradict. “The model has a lower average error” needs a target, a benchmark and a fair test.

| Decision | Taxi forecast |
| --- | --- |
| Audience and use | Dispatch planners need to know which zones and shifts see smaller forecast errors |
| Unit of prediction | Recorded yellow taxi pickups in one of 12 zones during the hour about to start |
| Benchmark | The recorded count 168 elapsed hours earlier |
| Measure | Mean absolute error (MAE) in pickups per zone per hour |
| Evidence | January through April for training, May for choosing a model, June for testing both forecasts |
| Deliverable | A brief showing both errors, the difference and where the comparison holds |

- [Lecture 07](../07/README.md), visualization contract. Demo 1 opening. Final contract.
- Source: [Rules of Machine Learning, Rule 2](https://developers.google.com/machine-learning/guides/rules-of-ml)

## Plan the work around decisions

![Coverage can narrow the question. Suspect training values can send the analysis back to cleaning. Both decisions precede the final test.](media/project_workflow.png)

- **Scope**: Trip records measure pickups. Estimating unmet requests would require a second source.
- **First result**: Rebuild one day of hourly counts for one zone. Check them against the release before processing every zone.
- **Risk**: A late feed makes the most recent hour unavailable. Ask when counts arrive before relying on that predictor.
- **Checkpoints**: Use `assert` to check row counts and unique keys. Commit each verified stage with a note explaining any changed rule.

- [Lecture 01](../01/README.md), Git setup. [Lecture 02](../02/README.md), `.gitignore`. [Lecture 03](../03/README.md), uv environments. [Lecture 04](../04/README.md), Restart and Run All.
- Source: [The Turing Way, Guide for Project Design](https://book.the-turing-way.org/project-design/project-design)

![No yak shaving! A detour to perfect the tools can become the whole project.](media/no_yak_shaving.png)

# Check what the records can measure

![Bar chart of hours without a counts row for each of the 12 taxi zones](media/taxi_coverage.png)

**Coverage** describes which events, places and times a release represents. Compare expected and observed hours for each entity across the full release. Use only training rows to explore pickup values.

Keep the original files unchanged. Record who supplied them, which release you used and what you may share. Check hashes, sizes and table shapes against the manifest.

The counts file has a row only when at least one qualifying pickup was recorded. LaGuardia has 247 hours without a row. The table alone cannot distinguish quiet hours from a reporting outage.

- **Selection bias**: The 12 busiest zones in January may have different patterns from the rest of the city.
- **Measurement bias**: A provider that systematically misses late trips understates nighttime pickups, even in hours with records.
- [Lecture 05](../05/README.md), file hashes and keys. Demo 1, steps 2 to 4. Final Q1.
- Source: [Good enough practices in scientific computing](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005510)

![xkcd 1999: Selection Effect. Who enters a sample determines whom it can describe.](media/xkcd_1999.png)

## Reuse existing tools and standards

- **Software**: An analyst wrote a package to exchange records with REDCap, then discovered PyCap already handled the imports and exports.
- **File organization**: A research team adapted the naming rules and folder structure of BIDS, a neuroimaging standard, to archive audio and video.

Build a custom tool when the available options cannot meet the project’s requirements, including security restrictions. [Brain Imaging Data Structure specification](https://bids-specification.readthedocs.io/en/stable/)

![Too busy for wheels: check whether a solution already exists before hauling the load by hand.](media/reinvent_the_wheel.png)

# Clean by rule and log every change

The cleaning audit uses 30,000 trips sampled evenly by row position within each monthly file. Forecasts use counts from all qualifying trips across the six files.

```text
rule                                  affected_values  result
unusable local timestamp                            0  rows_rejected
timestamp outside source month                      0  rows_rejected
zone outside selected set                       16658  rows_rejected
trip_distance_miles outside 0 to 100                0  set_missing
passenger_count outside 1 to 6                    246  set_missing
```

The **cleaning audit** records even rules that change nothing. A trip outside the selected zones leaves the analysis. A passenger count outside the course limits becomes missing, but the pickup still counts.

- [Lecture 05](../05/README.md), validation rules. [Lecture 06](../06/README.md), melt. Demo 1, steps 5 to 7. Final Q2.
- Source: [pandas, Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html)

## Automate a rule once you can check its result

Repeated tasks and costly manual errors can justify writing a function. Counts before and after each rule make its effects visible.

- **Cleaning exports**: A package for standard exports from LAVA, a clinical research database, cut processing time from hours to minutes.
- **Extracting test scores**: A team used `tabula-py`, `PyMuPDF` and `PyPDF2` to read PDF tables and eliminate manual transcription errors.

[Lecture 02](../02/README.md), functions. [R for Data Science, Functions](https://r4ds.hadley.nz/functions.html)

![xkcd 435: Purity. A health-data project needs domain knowledge as well as mathematics.](media/xkcd_435.png)

# Put each forecast target on one row

```text
LaGuardia Airport, January 6, 2023
target_hour_utc  release count  source_observed  event feed  scheduled sensor
05:00                      101  True                    101               101
06:00                       22  True                     22                22
07:00                           False                     0               NaN
08:00                           False                     0               NaN
09:00                        2  True                      2                 2
```

A row in the source represents a trip. A forecast needs one row per zone and hour, even when no trips appear. Group trips by zone and UTC hour, then left join those counts to every combination of selected zone and expected hour. UTC preserves elapsed hours across clock changes. Local time identifies the evening rush.

## What belongs in an empty hour?

The two consecutive empty rows form one gap lasting two hours. The collection process determines the value.

- **Event count**: The release records zero qualifying pickups in each empty hour. Actual demand remains unknown.
- **Scheduled sensor**: No observation arrived, so the reading stays missing. Zero degrees Celsius would be a measurement.
- **Source flag**: `source_observed=False` marks both unmatched rows under either rule.

## When a check changes the method

**Iteration** means revising a decision in response to evidence and repeating the check that exposed the problem. At LaGuardia, the 09:00 UTC forecast needs the count from 08:00.

| Input to `shift(1)` | Source hour | Recorded pickups | Time elapsed |
| --- | --- | --- | --- |
| Hours with trips | 06:00 | 22 | 3 hours |
| Complete hourly grid | 08:00 | 0 | 1 hour |

Both shifts run. Only the second reads the intended hour. Rebuild the dependent features and splits whenever the grid changes.

- [Lecture 06](../06/README.md), cross joins and validated merges. [Lecture 09](../09/README.md), time zones and gap runs. Demo 1, step 8. Demo 2, steps 1 to 3. Final Q3 covers the grid and gaps.
- Source: [Wickham, Tidy Data](https://www.jstatsoft.org/article/view/v059i10)

# Define the forecast clock before looking for patterns

![JFK pickup history and a closer view of the last completed hour and target on either side of midnight](media/taxi_cutoff.png)

The **cutoff** is the instant a forecast is issued. At midnight the calendar already gives the target hour and weekday. The previous hour’s 297 pickups are available only if the count arrives immediately. The 194 pickups during the new hour become known at 01:00.

**Leakage** occurs when a feature uses information unavailable at the cutoff. Record the earliest and latest times each feature reads, then check a lag, window and target against one zone’s original counts.

- [Lecture 09](../09/README.md), grouped shifts and windows. [Lecture 10](../10/README.md), cyclic features. Demo 2, steps 4 to 6. Final Q4.
- Source: [scikit-learn, Data leakage](https://scikit-learn.org/stable/common_pitfalls.html)

# Use training patterns to choose candidates

![Heatmap of mean training pickups by weekday and New York hour](media/taxi_weekly_pattern.png)

Weekend midnights look busier across the 12 zones. Does that pattern hold within each zone? Compute differences before rounding the means.

| Mean pickups at midnight | Weekday | Weekend | Change |
| --- | ---: | ---: | ---: |
| All zones | 63.7 | 102.8 | +39.2 |
| Midtown Center | 54.0 | 94.7 | +40.7 |
| JFK Airport | 215.2 | 180.7 | −34.5 |

The change reverses at JFK. Ridge adds one fixed weekend adjustment here. A forest can learn different adjustments by hour and zone.

![Pairplot of 2,000 training rows showing pickups against counts 1, 24 and 168 hours earlier](media/taxi_pairplot.png)

Across all 32,532 eligible training rows, the count from a week earlier tracks the target most closely (correlation 0.94). The plot samples 2,000 rows for readability. Forecast errors show whether recent counts and the calendar improve on the weekly rule.

Apply the training boundary before exploring patterns. Keep unusually busy hours unless the source gives evidence of a recording error.

- [Lecture 08](../08/README.md), distributions and pairplots. Demo 3, steps 1 to 4. Final Q5.
- Source: [DataSci 223 Lecture 05](https://christopherseaman.github.io/datasci_223/05/)

_Your capstone is not Pokémon for obscure ML: you don't have to catch 'em all._

# Split on the time being predicted

![Eligible rows per day, with a week of history followed by training, validation and test periods](media/taxi_split_timeline.png)

Compare the UTC **target time** with each local midnight boundary. The New York test period starts at 04:00 UTC on June 1, midnight in New York. Sort once, then save predictors and outcomes with matching row IDs.

- **Training**: Explore and fit on eligible targets. The first seven days supply history for the weekly lag.
- **Validation**: Choose the model using May MAE. Only labels available by the first June cutoff can guide that choice.
- **Test**: Evaluate both forecasts on the same June targets after the choice is fixed.

- [Lecture 10](../10/README.md), chronological splits. Demo 3, steps 5 to 7. Final Q6.
- Source: [scikit-learn, Time series split](https://scikit-learn.org/stable/modules/cross_validation.html#timeseries-cv)

# Compare forecasts on validation, then freeze

![Bar chart of May MAE for the weekly rule, three Ridge fits and the random forest](media/taxi_validation_candidates.png)

All five forecasts face the same 8,928 May zone and hour combinations. Changing the Ridge penalty moves MAE by just 0.25 pickups. The forest improves on the best Ridge fit by 2.1 pickups.

**Freezing the choice** means recording the predictors, preprocessing, model and settings before testing. Shuffling one validation feature at a time measures how much the fitted pipeline relies on it. Correlated inputs can substitute for one another.

Decide when to stop before comparing models. Here the lowest May MAE among four planned candidates settles the choice. A change prompted by June errors needs a fresh test period.

- [Lecture 10](../10/README.md), baselines, pipelines and model inspection. Demo 4, steps 1 to 4. Final Q7.
- Source: [Forecasting: Principles and Practice 5.2](https://otexts.com/fpp3/toolbox.html#sec-simple-methods)

## When should a script become reusable?

A script with fixed field names handled one LAVA export. A second export led to a copied script and two places to fix each bug. A field map let both exports share one cleaning routine.

For a single migration, fixed names may suffice. When several models need the same comparison, one scoring function keeps the metric and rows consistent. Demo 4 uses `build_pipeline` and `metrics_for`. [Cookiecutter Data Science, Opinions](https://cookiecutter-data-science.drivendata.org/opinions/)

![xkcd 974: The General Problem. Build the table the question needs before building a system for every question someone might ask.](media/pass_the_salt.png)

# Test once and find where the average hides larger misses

![Two line charts of June error by New York hour, in pickups and as a percent of the mean count](media/taxi_hourly_error.png)

Refit the chosen pipeline on training and validation rows available by the first test cutoff. The last May hour ends when the first June forecast is due. Using all of May assumes instant reporting, model selection and refitting. In production, set an earlier fitting cutoff to allow time for all three.

Score both forecasts once on the same June rows. An **error slice** summarizes misses for a group of those rows. Report the row count and MAE by zone, local hour and week. Two of June’s five weeks are partial.

At 04:00 the forest misses by just 3.9 pickups on average. With only 12.4 pickups per zone on average, that error amounts to 31% of the count.

![Line chart of recorded JFK pickups and both forecasts for June 1 to 7](media/taxi_final_results.png)

At JFK on June 5, the weekly rule repeats Memorial Day’s evening peak. At 22:00 it predicts 655 pickups against 493 recorded.

- [Lecture 10](../10/README.md), model selection. [Lecture 08](../08/README.md), grouped comparisons. [Lecture 09](../09/README.md), resampling. Demo 4, steps 5 to 7. Final Q8.
- Source: [Forecasting: Principles and Practice 5.8](https://otexts.com/fpp3/toolbox.html#sec-accuracy)

![xkcd 2582: Data Trap. Collecting outputs can distract from answering the original question.](media/xkcd_2582.png)

# Write the claim the comparison supports

- **Unsupported**: “The model predicts taxi demand accurately, so dispatch should use it across New York.”
- **Supported**: “Across 8,640 June 2023 observations in 12 zones, the forest reduced mean absolute error by 10.1 recorded pickups per zone per hour, from 32.3 to 22.2.”
- **Where**: The forest had lower MAE in all 12 zones and all 24 local hours. From midnight through 05:59, its MAE reached 25% to 37% of the mean count, versus 31% to 48% for the weekly rule.
- **Limits**: Trip records omit unmet demand. One June cannot establish performance in other seasons.

**Practical significance** depends on the decision. The forest reduces MAE by 23 pickups at 18:00 and only 1.1 at 04:00. Would either improvement change how dispatch staffs a shift?

## Hand the project to another analyst

| Reader | What they need | Check before delivery |
| --- | --- | --- |
| Decision maker | Result, scope and limitations | Can they tell where the forecast helps and what remains unknown? |
| Reviewer | Figures, saved predictions and metrics | Can they reproduce the reported difference from the same rows? |
| Next analyst | Source version, environment, code and run order | Can they rebuild the outputs without your notebook state? |

Start with an empty output folder. Restart each kernel and run every notebook in order with **Run All**. Check the regenerated numbers against the report and open each figure from the shared copy.

- [Lecture 07](../07/README.md), claims and figures. Demo 4, step 8. Final Q9.
- Source: [TRIPOD+AI checklist](https://www.tripod-statement.org/)

![xkcd 1513: Code Quality. Working code is the start; code another person can read is the goal.](media/xkcd_1513.png)

# Transfer to the final project

At two Chicago beach stations, can a model beat persistence (repeating the current temperature) one hour ahead?

| Decision | Taxi pickups | Beach temperature |
| --- | --- | --- |
| Source clock | Hourly counts already in UTC | Localize Chicago readings, then convert to UTC |
| Empty hour | Zero recorded pickups | Missing reading, `source_observed=False` |
| Row time | Start of the hour being predicted | Cutoff reading. June 30 at 23:00 predicts July 1 at midnight, the first test target in 2024 |
| Last 24 hours | Shift before rolling to exclude the target | Include the cutoff reading, with `min_periods=1` |
| Scored rows | All five history features available | Both temperatures observed. Impute other missing predictors inside the pipeline |
| Calendar | Encode the local target hour on a circle | Also encode the target day of year |
| Baseline | Count 168 hours earlier | Persistence repeats the current temperature |
| Prediction bounds | Clip negative counts to zero | Below freezing is valid |
| Error | Pickups and a share of the mean by zone, hour and week | Degrees Celsius by station and month. A percentage of the mean would change with the temperature scale |

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb)
