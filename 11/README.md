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

Define clear objectives before opening the data: the unit, the outcome, and when the prediction is due. A **candidate claim** gives the data a comparison it could contradict.

> How accurately can dispatch forecast next hour’s Yellow Taxi pickups in each of its 12 study zones? Where should dispatch expect the largest misses?

Candidate claim: recent counts and calendar patterns beat repeating one earlier count.

- Lecture 07, visualization contract. Demo 1 opening. Final contract.

![No yak shaving! A detour to perfect the tools can become the whole project.](media/no_yak_shaving.png)

# Verify the release and what it covers

Match each file's hash, byte size, rows and columns to the release manifest. Count expected and observed hours per entity. **Coverage** is the events, places and times a release represents.

- **Trips**: reported Yellow Taxi pickups. Unmet requests fall outside the count.
- **Places**: the 12 zones busiest in January. Treating them as typical of quieter zones introduces **selection bias**.
- **Times**: January through June 2023.
- **Trust**: a provider that omits trips causes **measurement bias**, a systematic gap between recorded and intended values.
- Lecture 05, source to cleaned table. Demo 1, steps 2 to 4. Final Q1.

![xkcd 1999: Selection Effect. Who enters a sample determines whom it can describe.](media/xkcd_1999.png)

# Clean by rule and log every change

Record key decisions. Reject a row only when its key fails. Set an impossible value to missing and keep the row. Save one audit row per rule.

- **Key rule**: 16,658 of 30,000 sampled trips fall outside the 12 zones. 13,342 stay.
- **Value rule**: 246 passenger counts of 0 become missing. Each trip still counts as a pickup.
- Lecture 05, validation rules. Demo 1, steps 5 to 7. Final Q2.

# Put one entity-hour on each row of a complete grid

Key the table in UTC. Cross the entities with the expected hours, then left join the source rows. The recording process decides what an absent row means.

- **Grid**: 12 zones times 4,343 hours gives 52,116 rows. 375 have no source row, in runs of at most 4 hours.
- **Complete pickup feed**: an absent hour means zero reported pickups.
- **Weather sensor**: an absent hour stays missing, since 0 °C is a real reading.
- Lecture 06, cross joins. Lecture 09, time zones and gap runs. Demo 2, steps 2 and 3. Final Q3.

# Build features from what is known at the cutoff

Fix the cutoff and target hour for every row. A feature reads only values available by the cutoff. Record the earliest and latest hour each feature reads, then check one row by hand. JFK's forecast for March 12 at 03:00 local, after the clock skipped 02:00:

- **Known ahead**: zone and local hour.
- **Last completed hour**: 166 pickups, from 01:00 local.
- **168 hours earlier**: 12 pickups.
- **Outcome**: 58 pickups, available at 04:00. Using it earlier is **leakage**.
- Lecture 09, past-only windows. Lecture 10, cyclic features. Demo 2, steps 4 to 6. Final Q4.

# Explore training rows only

Apply the training boundary before the first plot. Later rows test the choices this step makes.

- **Busy hours**: 123 of 32,532 training counts exceed the interquartile fence. Dispatch needs rush-hour forecasts, so they stay.

![Across 2,000 training zone-hours, narrow diagonal bands connect pickups with their counts one hour and one week earlier. The wider 24-hour band shows more variation between adjacent days.](media/taxi_pairplot.png)

- **Benchmark**: the target correlates 0.94 with the count 168 hours earlier and 0.91 at one hour. The weekly count makes a plausible baseline.

![The training heatmap shows quieter weekend mornings and busier weekend nights. Thursday at 18:00 has the highest mean, 344.1 pickups per zone-hour.](media/taxi_weekly_pattern.png)

- **Model**: repeating last Thursday carries the usual rush but cannot respond to a quiet morning today.
- Lecture 08, EDA steps. Demo 3, steps 1 to 4. Final Q5.

_Your capstone is not Pokémon for obscure ML: you don't have to catch 'em all._

# Split by the time being predicted

Assign each row by its target time, comparing UTC targets with local-midnight boundaries. Save predictors and outcomes from the same sorted rows.

- **Training**: January 8 through April 30, 32,532 rows.
- **Validation**: May, 8,928 rows.
- **Test**: June, 8,640 rows.
- Lecture 10, splitting on target time. Demo 3, steps 5 to 7. Final Q6.

# Beat a simple baseline on validation, then freeze

Start simple and add flexibility gradually. Establish the success metric first. Score both forecasts on identical rows. Record the model's settings before opening the test rows.

- **May MAE**: 29.4 pickups per zone-hour for the weekly rule and 24.0 for Ridge. Freeze Ridge.
- **Reliance**: shuffling the week-old count raises May MAE by 45.3, the most of any input.
- Lecture 10, baselines to model inspection. Demo 4, steps 1 to 4. Final Q7.

![xkcd 974: The General Problem. Build the table the question needs before building a system for every question someone might ask.](media/pass_the_salt.png)

# Test once, then find where errors grow

Refit the frozen pipeline on training plus validation. Score the test rows once. Report each group's row count alongside its MAE.

- **All 12 zones**: June MAE 24.5 for Ridge and 32.3 for the weekly rule, across 8,640 zone-hours.
- **JFK Airport**: 36.2 versus 43.1 across 720, the largest zone miss.

![Both forecasts miss JFK's June 4 peak of 693 pickups. June errors (forecast minus observed) center near zero.](media/taxi_final_results.png)

- Lecture 10, model selection. Lecture 08, grouped aggregation. Demo 4, steps 5 to 7. Final Q8.

![xkcd 2582: Data Trap. Collecting outputs can distract from answering the original question.](media/xkcd_2582.png)

# Write the claim the evidence supports

Update stakeholders with the answer first: a number, its unit and the rows it covers.

> Dispatch should use Ridge for these 12 zones if hourly counts arrive on time. Across 8,640 June zone-hours, Ridge missed by 24.5 reported pickups on average, compared with 32.3 for the weekly rule.

- Lecture 07, claims and figures. Demo 4, step 8. Final Q9.

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb)
