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

**Live notebooks in Colab:** [1. Audit the trips](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb) · [2. Build the hourly table](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/02_wrangling.ipynb) · [3. Explore and split](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/03_model_prep.ipynb) · [4. Judge the forecast](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.ipynb) · [Optional zone map](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/05_geo_bonus.ipynb)

**Run locally:**

```shell
curl -fsSL https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/setup_demo.sh | sh
```

![xkcd 3172: Fifteen Years. Each row of a health record is part of someone's story.](media/fifteen_years_2x.png)

<callout icon="🧭" color="blue_bg">
	# This Lecture
	## Covers
	- **Question, release, cleaning**: what the records can measure.
	- **Hourly grid and features**: what a forecast can read at its cutoff.
	- **Training rows and splits**: which rows guide choices and which test them.
	- **Validation, test, claim**: how one frozen comparison supports a report.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 9.2 and Chapter 13.
	## Enables
	- Verify a release with SHA-256 hashes and count its coverage.
	- Log cleaning rules and build a complete hourly panel with a validated merge.
	- Explore training rows, then split by target time.
	- Compare a pipeline with a baseline on validation, then test once.
</callout>

# Start with a question and a candidate claim

An **answerable forecast question** names what to predict, for whom, and when the prediction must be available. A **candidate claim** gives the data a comparison it could support or contradict.

> How accurately can dispatch forecast next hour’s Yellow Taxi pickups in each of its 12 study zones? Where should dispatch expect the largest misses?

The dispatch planning team uses January through June 2023 records. Its candidate claim is that recent counts and calendar patterns improve on repeating one earlier count.

- Lecture 07, visualization contract. Demo 1 opening. Final contract.

![No yak shaving! A detour to perfect the tools can become the whole project.](media/no_yak_shaving.png)

# Check what the records can measure

**Coverage** describes which events, places, and times a release represents. Matching a file’s SHA-256 hash to the release manifest verifies the copy used for analysis.

- **Which trips?** Reported Yellow Taxi pickups. Requests that never led to a pickup fall outside the count.
- **Which places?** 12 busy zones, including JFK and LaGuardia airports. Treating them as representative of quieter neighborhoods introduces **selection bias**.
- **Which times?** January through June 2023.
- **How trustworthy is the count?** Providers supply the trip records. **Measurement bias** is a systematic difference between the recorded and intended value, such as a provider that consistently omits trips.
- Lecture 05, file hashes and keys. Demo 1, steps 2 to 4. Final Q1.

![xkcd 1999: Selection Effect. Who enters a sample determines whom it can describe.](media/xkcd_1999.png)

# Clean by rule and log every change

Record key decisions. Reject a row only when its key fails. Set an impossible value to missing and keep the row. Save one audit row per rule.

- **Key rule**: 16,658 of 30,000 sampled trips fall outside the 12 zones. 13,342 stay.
- **Value rule**: 246 passenger counts of 0 become missing. Each trip still counts as a pickup.
- Lecture 05, validation rules. Demo 1, steps 5 to 7. Final Q2.

# Put each forecast target on one row

Forecasting pickups per zone-hour requires grouping events at the forecast grain.

- **Cleaned sample**: one sampled pickup event per row, 13,342 rows.
- **Hourly panel**: one zone at one UTC hour per row, 52,116 rows.

At JFK on March 12, the clock jumped from 01:59 to 03:00. The 01:00 and 03:00 pickups occupy consecutive elapsed hours.

## Give an empty hour the meaning the source supports

Cross the zones with the UTC hours, then join the counts onto that grid. The recording process determines what an unmatched row means.

- **Complete feed of taxi pickups**: no reported pickups, so `0` in 375 zone-hours with no source rows.
- **Scheduled temperature sensor**: no reading, so `NaN`. 0 °C is a possible reading, so zero would invent one.

- Lecture 06, cross joins. Lecture 09, time zones and gap runs. Demo 2, steps 2 and 3. Final Q3.

# Define the forecast clock before looking for patterns

Dispatch issues its forecast at the **cutoff**, when the **target hour** begins. JFK forecast issued March 12 at 03:00 local:

- **Zone and local hour**: known ahead of time.
- **Last completed hour**: 166 pickups. The 01:00 hour ended when the clock reached 03:00.
- **168 elapsed hours earlier**: 12 pickups.
- **Outcome**: 58 pickups, available at 04:00. Using this count at 03:00 would be **leakage**.
- Lecture 09, grouped shifts and windows. Lecture 10, cyclic features. Demo 2, steps 4 to 6. Final Q4.

# Use training data to choose what to compare

The 32,532 training rows each have a full week of history.

## Which busy hours belong in the forecast?

The interquartile range rule flags 123 training counts above 527.5 pickups. Dispatch needs rush-hour forecasts, so retain those rows.

## Which earlier count makes a useful benchmark?

![Across 2,000 training zone-hours, narrow diagonal bands connect pickups with their counts one hour and one week earlier. The wider 24-hour band shows more variation between adjacent days.](media/taxi_pairplot.png)

The target’s correlation with earlier counts is 0.94 at 168 hours and 0.91 at one hour. The weekly count makes a plausible baseline.

## What could a model add to the weekly count?

![The training heatmap shows quieter weekend mornings and busier weekend nights. Thursday at 18:00 has the highest mean, 344.1 pickups per zone-hour.](media/taxi_weekly_pattern.png)

Repeating last Thursday captures the usual rush, but it cannot respond to a quieter morning today.

- Lecture 08, distributions and pairplots. Demo 3, steps 1 to 4. Final Q5.

_Your capstone is not Pokémon for obscure ML: you don't have to catch 'em all._

# Split on the time being predicted

- **Training**: January 8 through April 30, 32,532 rows. Explore and fit.
- **Validation**: May, 8,928 rows. Apply the agreed scoring rule and freeze the choice.
- **Test**: June, 8,640 rows. Measure final errors after decisions are fixed.
- Lecture 10, chronological splits. Demo 3, steps 5 to 7. Final Q6.

# Compare forecasts on validation and test

Choose the scoring rule before comparing forecasts. Score both forecasts on identical zone-hours so each faces the same busy and quiet periods.

- **Weekly rule**: May MAE 29.4. Keep it as the benchmark.
- **Ridge pipeline**: May MAE 24.0. Select Ridge, freeze its settings, and refit.
- **June**: MAE 32.3 and RMSE 50.2 for the weekly rule, 24.5 and 36.6 for Ridge.
- Lecture 10, baselines and pipelines. Demo 4, steps 1 to 5. Final Q7 and Q8.

![xkcd 974: The General Problem. Build the table the question needs before building a system for every question someone might ask.](media/pass_the_salt.png)

## Find where the average hides larger misses

An **error slice** groups test errors by zone to show where misses grow. Report each group’s row count alongside its MAE.

- **All 12 zones**: 24.5 across 8,640 zone-hours.
- **JFK Airport**: 36.2 across 720.

![Both forecasts miss JFK's June 4 peak of 693 pickups. June errors (forecast minus observed) center near zero.](media/taxi_final_results.png)

- Lecture 08, grouped comparisons. Demo 4, steps 6 and 7. Final Q8.

![xkcd 2582: Data Trap. Collecting outputs can distract from answering the original question.](media/xkcd_2582.png)

## Write the claim the comparison supports

> Dispatch should use Ridge for these 12 zones if hourly counts arrive on time. Across 8,640 June zone-hours, Ridge missed by 24.5 reported pickups on average, compared with 32.3 for the weekly rule.

- Lecture 07, claims and figures. Demo 4, step 8. Final Q9.

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb)
