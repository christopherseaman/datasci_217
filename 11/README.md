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
	- **Project habits**: planning, reuse, automation and adaptable design.
	- **Question, release, cleaning**: what the records can measure.
	- **Grid and features**: what a forecast can read at its cutoff.
	- **Training rows and splits**: which rows guide choices and which test them.
	- **Validation, test, claim**: how a frozen comparison supports a report.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 9.2 and Chapter 13.
	## Enables
	- Verify a release with SHA-256 hashes and count its coverage.
	- Log cleaning rules and build a complete hourly panel with a validated merge.
	- Explore training rows, then split by target time.
	- Compare a pipeline with a baseline on validation, then test once.
</callout>

# Plan your data project

- Projects need structure and planning.
- Regular evaluation of progress.
- Clear documentation of decisions.
- Defined outcomes and deliverables.

## Components of a data project plan

- **Initial planning**: define clear objectives and identify required resources. Set realistic timelines and establish success metrics.
- **Regular check-ins**: track progress and adjust timelines if needed. Document challenges and update stakeholders.
- **Documentation**: record key decisions and document processes. Note lessons learned and share knowledge.

## Work in a loop, not a line

```mermaid
flowchart LR
    Q[Question and claim] --> V[Release and coverage]
    V --> C[Clean and log]
    C --> G[Grid and features]
    G --> E[Explore training rows]
    E --> S[Split, validate, freeze]
    S --> T[Test once]
    T --> R[Report claim and limits]
    C -. surprise .-> Q
    E -. surprise .-> Q
```

# Don't reinvent the wheel

- Check if a solution already exists.
- Follow industry standards.
- Build on community knowledge.

![Too busy for wheels: check whether a solution already exists before hauling the load by hand.](media/reinvent_the_wheel.png)

# Work smarter, not harder

Consider automation when:

- The task is performed regularly.
- The process is well-defined.
- Errors in manual processing are costly.
- The time investment will pay off.

# Design for adaptability

- **Single-use**: quick to build, meets the immediate need.
- **Flexible**: takes longer to build, handles multiple cases.
- Will this use case repeat in different forms?
- Start simple, add flexibility gradually.

![xkcd 974: The General Problem. Build the table the question needs before building a system for every question someone might ask.](media/pass_the_salt.png)

# Start with a question and a candidate claim

An **answerable forecast question** names what to predict, for whom, and when the prediction must be available. A **candidate claim** gives the data a comparison it could support or contradict.

- Lecture 07, visualization contract. Demo 1 opening. Final contract.
- Source: [Rules of Machine Learning, Rule 2](https://developers.google.com/machine-learning/guides/rules-of-ml)

![No yak shaving! A detour to perfect the tools can become the whole project.](media/no_yak_shaving.png)

# Check what the records can measure

**Coverage** describes which events, places, and times a release represents. Match each file's SHA-256 hash, byte size, rows and columns to the release manifest. Then count expected and observed hours for each entity.

- **Selection bias**: treating the covered group as representative of a group the release left out.
- **Measurement bias**: a systematic difference between the recorded and intended value, such as a provider that misses late-night trips, so the recorded hourly count is lower than the true count.
- Lecture 05, file hashes and keys. Demo 1, steps 2 to 4. Final Q1.
- Source: [Good enough practices in scientific computing](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005510)

![xkcd 1999: Selection Effect. Who enters a sample determines whom it can describe.](media/xkcd_1999.png)

# Clean by rule and log every change

Record key decisions. Reject a row only when its key fails. Set an impossible value to missing and keep the row. Save one audit row per rule, including a rule that changed nothing. After each stage, assert the row count and that the key is unique.

- Lecture 05, validation rules. Demo 1, steps 5 to 7. Final Q2.
- Source: [pandas, Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html)

![xkcd 435: Purity. A health-data project needs domain knowledge as well as mathematics.](media/xkcd_435.png)

# Put each forecast target on one row

Group events at the forecast grain. Key the table in UTC, where each row is one elapsed hour. Local time describes patterns such as the evening rush. Cross the entities with the expected hours, then join the source rows onto that grid.

## Give an empty hour the meaning the source supports

The recording process determines what an unmatched row means. Count runs of absent hours before deciding.

- **Complete feed of events**: no reported events, so `0`.
- **Scheduled sensor**: no reading, so `NaN`, with `source_observed=False`. Zero would invent a reading.
- Lecture 06, cross joins. Lecture 09, time zones and gap runs. Demo 2, steps 2 and 3. Final Q3.
- Source: [Wickham, Tidy Data](https://www.jstatsoft.org/article/view/v059i10)

# Define the forecast clock before looking for patterns

A forecast is issued at the **cutoff**. A feature reads only values available by the cutoff. **Leakage** is using a value that is not available at the cutoff, such as the target hour's own count. Record the earliest and latest hour each feature reads, then check one row by hand.

- Lecture 09, grouped shifts and windows. Lecture 10, cyclic features. Demo 2, steps 4 to 6. Final Q4.
- Source: [scikit-learn, Data leakage](https://scikit-learn.org/stable/common_pitfalls.html)

# Use training data to choose what to compare

Apply the training boundary before the first plot. Later rows test the choices this step makes.

- Which unusual values belong in the forecast? Retain them unless the records show a recording error.
- Which earlier value makes a useful benchmark?
- What could a model add to that benchmark?
- Lecture 08, distributions and pairplots. Demo 3, steps 1 to 4. Final Q5.
- Source: [DataSci 223 Lecture 05](https://christopherseaman.github.io/datasci_223/05/)

_Your capstone is not Pokémon for obscure ML: you don't have to catch 'em all._

# Split on the time being predicted

Compare UTC target times with local-midnight boundaries. Save predictors and outcomes from the same sorted rows.

- **Training**: explore patterns and fit the pipeline.
- **Validation**: apply the agreed scoring rule and freeze the choice.
- **Test**: measure final errors after decisions are fixed.
- Lecture 10, chronological splits. Demo 3, steps 5 to 7. Final Q6.
- Source: [scikit-learn, Time series split](https://scikit-learn.org/stable/modules/cross_validation.html#timeseries-cv)

# Compare forecasts on validation, then freeze

Choose the scoring rule before comparing forecasts. Score both forecasts on identical rows so each faces the same busy and quiet periods. Record the model's settings before opening the test rows.

- Lecture 10, baselines, pipelines and model inspection. Demo 4, steps 1 to 4. Final Q7.
- Source: [Forecasting: Principles and Practice 5.2](https://otexts.com/fpp3/toolbox.html#sec-simple-methods)

# Test once and find where the average hides larger misses

Refit the frozen pipeline on training plus validation and score the test rows once. An **error slice** groups test errors to show where misses grow. Report each group’s row count alongside its MAE. One test period is one draw, so also score each week of it as its own period and report how much the error varies.

- Lecture 10, model selection. Lecture 08, grouped comparisons. Demo 4, steps 5 to 7. Final Q8.
- Source: [Forecasting: Principles and Practice 5.8](https://otexts.com/fpp3/toolbox.html#sec-accuracy)

![xkcd 2582: Data Trap. Collecting outputs can distract from answering the original question.](media/xkcd_2582.png)

# Write the claim the comparison supports

Give the answer first, with a number, its unit and the rows it covers. Limit the claim to the tested places and times. Report the result even if the baseline wins. Before reporting, restart and run every notebook in order from an empty `output/` folder. Commit after each checkpoint, so a broken step costs one question's work.

- Lecture 07, claims and figures. Demo 4, step 8. Final Q9.
- Source: [TRIPOD+AI checklist](https://www.tripod-statement.org/)

![xkcd 1513: Code Quality. Working code is the start; code another person can read is the goal.](media/xkcd_1513.png)

# Transfer to the final project

The Chicago final asks whether a forecast can beat repeating the current temperature at two beach stations. The decisions transfer, but several answers flip.

- **Source timestamps**: the taxi counts are stored in UTC. The weather file has Chicago clock times: localize, then convert to UTC.
- **Hour with no source row**: a true 0 for taxi pickups. Missing for a weather reading, flagged by `source_observed`.
- **Row timestamp**: a taxi row is the target hour, and its features end one hour earlier. A weather row is the cutoff hour, and the target is one elapsed hour later.
- **24-hour rolling mean**: `shift(1)` before rolling for taxi, because the row is the target hour. No shift for weather, with `min_periods=1`.
- **Eligible rows**: a taxi row needs every history feature. A weather row needs only its cutoff and target readings, and the pipeline's imputer fills the rest.
- **Prediction floor**: clip at 0 for counts. No floor for degrees Celsius.
- **Baseline**: the same hour last week for taxi. Persistence, the current temperature, for weather.
- **Calendar features**: sine and cosine of the target hour for taxi. Weather adds sine and cosine of the day of year.

Do not copy taxi-specific values, features, or outputs. Adapt each decision to the sensor data.

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb)
