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

**Live notebooks in Colab:** [1. Audit the trips](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb) · [2. Build the hourly table](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/02_wrangling.ipynb) · [3. Choose the benchmark](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/03_model_prep.ipynb) · [4. Judge the forecast](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.ipynb) · [Optional zone map](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/05_geo_bonus.ipynb)

**Run locally:**

```shell
curl -fsSL https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/setup_demo.sh | sh
```

![xkcd 3172: Fifteen Years. Each row of a health record is part of someone's story.](media/fifteen_years_2x.png)

<callout icon="🧭" color="blue_bg">
	# This Lecture
	## Covers
	- **Question and coverage**: how the records limit the population and outcome a claim can describe.
	- **Row key and hourly grid**: why an empty event hour differs from a missing sensor reading.
	- **Forecast cutoff and training EDA**: what is available for a prediction and which patterns justify a weekly baseline.
	- **Validation and test**: how a frozen comparison and error breakdown support a report.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 9.2 (pair plots) and Chapter 13.
	## Enables
	- Verify release files with SHA-256 hashes and check their coverage against the question.
	- Use a validated merge to check a complete hourly panel.
	- Split by target time and use a pairplot and weekday-by-hour heatmap to explore training rows.
	- Compare forecasts on validation, then report held-out errors for the frozen comparison.
</callout>

# Start with a question and a candidate claim

An **answerable forecast question** names what to predict, for whom, and when the prediction must be available. A **candidate claim** gives the data a comparison it could support or contradict.

> How accurately can dispatch forecast next hour’s Yellow Taxi pickups in each of its 12 study zones? Where should dispatch expect the largest misses?

The dispatch planning team uses January through June 2023 records. Its candidate claim is that recent counts and calendar patterns improve on repeating last week’s count.

# Check what the records can measure

**Coverage** describes which events, places, and times a release represents. Measuring unmet demand would also require records of unserved requests.

| Coverage question | What the release can support |
| --- | --- |
| **Which trips?** | The NYC Taxi and Limousine Commission's Yellow Taxi records count reported pickups. Other taxi services and requests that never led to a pickup fall outside the count. |
| **Which places?** | The January source file identified 12 busy zones, including JFK and LaGuardia airports. Treating those zones as representative of quieter neighborhoods introduces **selection bias**. |
| **Which times?** | The panel counts valid pickups within January through June 2023. The teaching sample also checks whether each trip’s timestamp agrees with its source month. |
| **How trustworthy is the count?** | TLC receives provider-supplied trip records. **Measurement bias** is a systematic difference between the recorded and intended value, such as undercounting pickups if a provider consistently omits trips. |

The **release manifest** records **provenance**, including the source files. Matching a file’s SHA-256 **hash** (its fingerprint) verifies the copy used for analysis.

![xkcd 1999: Selection Effect. Who enters a sample determines whom it can describe.](media/xkcd_1999.png)

# Put each forecast target on one row

The **grain** is what one row represents. The **key** identifies that row. Forecasting pickups per zone-hour requires grouping events at the forecast grain.

| Table | Grain | Key | Rows |
| --- | --- | --- | --- |
| Cleaned teaching sample | One sampled pickup event | `course_row_id` | 13,342 |
| Derived hourly panel | One zone at one UTC hour | `pickup_zone_id`, `target_hour_utc` | 52,116 |

The panel counts 8,607,337 pickups from the full files. At JFK on January 1, the sample contains zero midnight pickups. The full records contain 258.

## Use UTC for the key and local time for the pattern

At JFK on March 12, the clock jumped from 01:59 to 03:00. The 01:00 and 03:00 pickups occupy consecutive elapsed hours.

| UTC key | New York hour beginning | JFK pickups during that hour |
| --- | --- | --- |
| March 12, 05:00 | 00:00 EST | 223 |
| March 12, 06:00 | 01:00 EST | 166 |
| March 12, 07:00 | 03:00 EDT | 58 |

In spring, 02:00 is **nonexistent** on this local date. In fall, a repeated hour is **ambiguous** without its UTC offset. On a complete grid sorted by UTC, shifting by one row within a zone moves one elapsed hour. Local time describes patterns such as the evening rush.

## Give an empty hour the meaning the source supports

A **complete panel** has one row per entity per expected hour. Cross the zones with the UTC hours, then join the counts onto that grid. The recording process determines what an unmatched row means.

| Source at 15:00 | Meaning of the absent row | Value on the grid |
| --- | --- | --- |
| Complete feed of taxi pickups | No reported pickups | `0` |
| Scheduled temperature sensor | No reading | `NaN`, with `source_observed=False` |

The taxi panel assigns zero reported pickups to 375 zone-hours with no source rows. A known feed outage would make those counts unknown. At a weather station, 0 °C is a possible reading, so filling an absent hour with zero invents a reading.

### Reference Card: Coverage and Keys

- `df.duplicated(subset=key).any()`: Check whether a key repeats.
- `pd.date_range(start_utc, end_utc, freq="h", inclusive="left")`: List elapsed UTC hours before the end boundary.
- `pd.merge(entities, hours, how="cross")`: Make one expected row for each entity and hour.
- `expected.merge(obs, on=key, how="left", validate="one_to_one", indicator=True)`: Keep the expected rows and mark whether each matched a source row.
- `panel["_merge"].eq("both")`: Record a Boolean `source_observed` flag for matched rows.

# Define the forecast clock before looking for patterns

Dispatch issues its forecast at the **cutoff**, when the **target hour** begins. A **lag** is an earlier value. It becomes usable when the count arrives, here at the end of its hour.

| JFK forecast issued March 12 at 03:00 local | What dispatch can use |
| --- | --- |
| Zone and local hour | JFK and 03:00 are known ahead of time. |
| Last completed hour | 166 pickups. The hour beginning at 01:00 ended when the clock reached 03:00. |
| Count from 168 elapsed hours earlier | The weekly rule uses 12 pickups from March 5 at 02:00 local. |
| Outcome for this forecast | 58 pickups, available at 04:00. Using this count at 03:00 would be **leakage**. |

## Split on the time being predicted

A **chronological split** assigns outcomes to periods by target time. Training outcomes can guide feature choices and model fitting. **Validation** outcomes guide the choice between forecasts. The **test** period measures how the fixed choice performs on later hours.

| Split | NYC local target hours | Rows | Decision |
| --- | --- | --- | --- |
| Training | January 8 through April 30 | 32,532 | Explore patterns and fit the pipeline. The first week lacks week-old history. |
| Validation | May 2023 | 8,928 | Apply the agreed scoring rule and freeze the choice. |
| Test | June 2023 | 8,640 | Measure final errors after decisions are fixed. |

### Code Snippet: Split on a Local-Midnight Boundary

| Target hour (UTC) | NYC local hour | In June test? |
| --- | --- | --- |
| June 1, 02:00 | May 31, 22:00 | False |
| June 1, 03:00 | May 31, 23:00 | False |
| June 1, 04:00 | June 1, 00:00 | True |
| June 1, 05:00 | June 1, 01:00 | True |

```python
test_start = pd.Timestamp("2023-06-01", tz="America/New_York")
frame["target_hour_utc"] >= test_start  # False, False, True, True for the rows above
```

# Use training data to choose what to compare

**Exploratory data analysis (EDA)** uses summaries and plots to choose what to model. The 32,532 training rows each have a full week of history.

## Which busy hours belong in the forecast?

The interquartile range rule flags 123 training counts above 527.5 pickups. Midtown Center accounts for 96 of them. Dispatch needs forecasts during rush hour, so retain those rows unless the records show a counting error.

## Which earlier count makes a useful benchmark?

![Across 2,000 training zone-hours, narrow diagonal bands connect pickups with their counts one hour and one week earlier. The wider 24-hour band shows more variation between adjacent days.](media/taxi_pairplot.png)

The target’s correlation with earlier counts is 0.94 at 168 hours, 0.91 at one hour and 0.88 at 24 hours. The weekly count makes a plausible **baseline**, a simple forecast to beat. Its errors on later hours will show how closely it predicts pickups.

## What could a model add to the weekly count?

![The training heatmap shows quieter weekend mornings and busier weekend nights. Thursday at 18:00 has the highest mean, 344.1 pickups per zone-hour.](media/taxi_weekly_pattern.png)

At 08:00, Thursday averages 185 pickups and Sunday averages 64. Repeating last Thursday captures the usual rush, but it cannot respond to a quieter morning today. **Ridge regression** can adjust for recent counts while limiting coefficient sizes. Each zone gets its own indicator, weekends get a separate shift, and numeric hour contributes a linear adjustment. May’s errors will show whether those adjustments help.

_Your capstone is not Pokémon for obscure ML: you don't have to catch 'em all._

# Compare forecasts on validation and test

Choose the scoring rule before comparing forecasts. **Mean absolute error (MAE)** averages the size of each miss, in pickups per zone-hour. **Root mean squared error (RMSE)** gives large misses more weight. Score both forecasts on identical zone-hours so each faces the same busy and quiet periods.

| Forecast | May MAE | Decision before June | June MAE | June RMSE |
| --- | ---: | --- | ---: | ---: |
| Weekly rule | 29.4 | Keep using the count from 168 hours earlier as the benchmark. | 32.3 | 50.2 |
| Ridge pipeline | 25.0 | Select Ridge, freeze its settings, and refit on January through May. | 25.6 | 37.8 |

Refit Ridge using labels available by the first June cutoff. Each later forecast can use newly completed June counts as history.

## Find where the average hides larger misses

The overall MAE answers which forecast misses by less on average. An **error slice** groups test errors by zone or hour to show where those misses grow. Report each group’s row count alongside its MAE.

| Slice of June Ridge errors | MAE | Zone-hours |
| --- | --- | --- |
| All 12 zones | 25.6 | 8,640 |
| JFK Airport | 36.5 | 720 |
| LaGuardia Airport | 35.5 | 720 |
| 04:00 local | 5.2 | 360 |
| 18:00 local | 40.8 | 360 |

![At 18:00 the average absolute miss is 40.8 pickups per zone-hour. The signed error (forecast minus observed) averages −5.3, so forecasts tend to run low at that hour.](media/taxi_hourly_errors.png)

![xkcd 2582: Data Trap. Collecting outputs can distract from answering the original question.](media/xkcd_2582.png)

## Write the claim the comparison supports

> Dispatch should use Ridge for these 12 zones if hourly counts arrive on time. Across 8,640 June zone-hours, Ridge missed by 25.6 pickups on average, compared with 32.3 for the weekly rule. At JFK, Ridge improved on the weekly rule (36.5 versus 43.1), yet JFK still had the largest average miss.

Using the June forecast operationally also requires enough time to refit before the first prediction.

# Transfer to the final project

The Chicago final asks whether a forecast can beat repeating the current temperature at two beach stations. Use the same project decisions as the taxi notebooks. The meaning of a weather reading changes the hourly table and the baseline.

| Taxi demo | Decision to make on Chicago weather | Earlier methods to reuse |
| --- | --- | --- |
| **1. Audit the release.** Separate the sampled trips from the full counts. | **Q1–Q2.** Verify the sensor file, check both stations’ coverage across the release, and document which readings survive cleaning. | Lecture 04, reading tables. Lecture 05, file hashes, byte counts, keys and missing values. |
| **2. Check the grid.** An empty event hour counts as zero recorded pickups. | **Q3.** Localize Chicago times before building the station and UTC hour grid. Keep an absent reading missing, mark it with `source_observed`, and measure consecutive gaps. | Lecture 06, cross and coverage joins. Lecture 09, time zones and gap runs. |
| **2. Trace a forecast row.** Taxi history ends before the row’s target hour. | **Q4.** A weather row marks the cutoff. Its current reading can enter the 24-hour mean. The target is one elapsed hour later. Use the target’s local clock for cyclic features. | Lecture 09, timestamp formatting, grouped shifts and windows. Lecture 10, cyclic time features. |
| **3. Examine training patterns.** Compare recent counts with last week’s count. | **Q5–Q6.** Explore eligible training rows, then save aligned predictors and outcomes by target time. Keep eligible rows with missing predictors for the fitted imputer. | Lecture 08, distributions, pairplots and grouped summaries. Lecture 10, chronological splits and pipelines. |
| **4. Freeze the comparison.** May MAE chooses between Ridge and the weekly rule. | **Q7.** Compare the pipeline with persistence on validation. Check which features it relies on and record settings before testing. | Lecture 10, baselines, permutation importance and `get_params()`. Lecture 07, saving settings as JSON. |
| **4. Write the dispatch brief.** Use the same June hours for both forecasts. | **Q8–Q9.** Score both forecasts on identical test rows using MAE, RMSE and R². Show station errors and write the recommendation those results support, even if persistence wins. | Lecture 10, refitting and scoring. Lectures 07 and 08, claims, figures and grouped comparisons. |

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb)
