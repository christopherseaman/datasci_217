# Handoff

Lectures 09 through 11 and their demos have been revised. Rules and settled decisions live in [AGENTS.md](AGENTS.md), and open work lives in [TODO.md](TODO.md).

## State

- The November 4 Notion audit found no problems on the lecture and BONUS pages for 08, 09, and 10. The revisions to Lectures 09 through 11 are pending publication to Notion.
- Handout repos: `ds217-26f-08` and `-09` were republished on November 4; `-10` last on October 30. No forks of 08 to 10 existed when their data and checks changed.
- Lectures 08 to 10 were reworked October 29 to November 4: causal-graph demo generators (`dowhy.gcm`), one stakeholder project per lecture's demos, hosted Parquet assignment data, 07-style handouts, and adversarial reviews of 08. Lecture 08 has four demos (Demo 0 is the EDA mini demo) and no demo terminal steps.
- Run `python3 scripts/lecture_metrics.py` for lecture lengths and demo counts.

## Waiting on the instructor

- A course server for SSH practice; Demo 08.3's terminal steps return then (TODO.md).

## Why Lecture 09 was revised

The instructor's words, 2026-11-18 and 19:

- "It feels like a collection of topics rather than a broad introduction to the topic of time series."
- "It feels like there is no arc connecting the methods."
- "Don't want to add lots of explanations and use cases."
- "Root cause is almost right: the sections don't build on each other. The new table for each section is just a symptom."
- "The idea is that the concepts should clearly build on each other."
- The same problem "probably" holds in other lectures.

### Root cause

The lecture introduces methods separately where one idea could explain why the next method makes sense. For example, irregular spacing explains why the previous two readings can describe very different lengths of time. Students can use that insight with any dataset when choosing a rolling window. Each example can use whichever data and code make its teaching point clearest.

### Evidence in `09/README.md` at commit `22355e9`

- “Regular and Irregular Series” distinguishes scheduled readings from visits recorded whenever they happen. “Missing Readings in a Bin” starts again with aggregation rules. The earlier distinction determines when an empty hour actually indicates a missed reading.
- “Trend, Seasonality, and Noise” defines patterns hundreds of lines before students choose a timescale for seeing them. Daily summaries, rolling windows, and weekday profiles give students different ways to distinguish those patterns.
- The centered fever curve peaks before the fever begins. That figure already shows why describing a completed event and recognizing it as it unfolds require different windows.

### Tried and rejected

- Commit `22355e9` added `## Trend, Seasonality, and Noise` and `### Reference Card: Time Series Questions` to topic 1, moved calendar selection into "Date and Time Data Types", and put frequencies before resampling. The instructor: these are additions that do not address the cause.
- The questions card stays only if changes, not additions, in the later sections tie back to it. Otherwise delete it. It currently lists the topics in file order, which the style guide's no-outline rule bans.
- Two previous plans focused on carrying datasets or snippet outputs forward. The instructor clarified that independent examples are appropriate throughout the lecture.
- The centered-window row and the dashed line in `daily_hr_rolling.png` from `22355e9` were requested. Keep them.

### Instructor decisions for Lecture 09

- Keep the three demo breaks. Coverage and resampling precede rolling and visualization. Clocks and patient history come last.
- Lecture snippets demonstrate one idea. The notebooks contain the analyst's full workflow, with short task lists where a step combines several decisions.
- The previous handoff records `22355e9` as the published Lecture 09 revision. Follow the reconciliation and publishing instructions in AGENTS.md when publication is requested.

## Revision plan for Lectures 09 through 11

### 09. What changed over time, and when could we tell?

1. A sampling schedule gives missing observations a meaning. Reading counts qualify an average, and consecutive empty intervals measure interruptions. Demo 1 audits site coverage before interpreting winter ED stays. [Resampling](09/README.md#resampling-readings-into-time-intervals) and [ED boarding report](09/demo/demo1_ed_timestamps.md)
2. Irregular spacing explains why averaging two readings can differ from averaging two hours. Demo 2 uses a monitoring gap to compare when competing windows first cross the alert threshold. [Rolling windows](09/README.md#rolling-window-operations) and [telemetry coverage](09/demo/demo2_telemetry_coverage.md)
3. The centered fever curve illustrates what hindsight can reveal. Demo 3 reconstructs the evidence available at hour 24 and reserves later encounters for evaluation. [Patient history](09/README.md#entity-aware-features-and-past-only-windows) and [ward cohort](09/demo/demo3_deterioration_cohort.md)

### 10. What evidence makes a model worth using?

1. The question determines the evidence. The diabetes demo estimates a BMI association, checks uncertainty and residuals, then uses weekly CO₂ measurements to define an observable forecast target and cutoff. [Inference and forecast design](10/demo/demo1_statistical_modeling.md)
2. A forecast needs a benchmark. The Mauna Loa demo compares persistence and other simple rules with regressions using the same validation weeks, then scores only the winner on later observations. [Model selection](10/README.md#freeze-then-test-once) and [weekly bulletin](10/demo/demo2_sklearn_prediction.md)
3. Greater flexibility has to earn its place. The biopsy demo holds review capacity fixed and compares a radius rule, logistic regression, a forest, XGBoost, and Keras. A tie on validation favors the simpler ranking. [Comparing model families](10/README.md#comparing-model-families) and [biopsy review](10/demo/demo3_trees_boosting_networks.md)

### 11. How well did the taxi forecast answer its question?

1. The NYC dispatch question limits the claim to recorded pickups in 12 zones. The source audit distinguishes the sampled events from the full count panel. A check of the complete hourly grid and one JFK forecast row establishes which history dispatch could use. [Release audit](11/demo/01_setup.md) and [hourly table](11/demo/02_wrangling.md)
2. The training cutoff precedes exploration. Weekly repetition motivates the baseline, and May MAE fixes the recommendation before both forecasts face the same June hours. The dispatch brief uses zone and hour errors to qualify the claim. [Training evidence](11/demo/03_model_prep.md) and [forecast comparison](11/demo/04_modeling.md)
3. The Chicago final follows these decisions with different data. A missing sensor hour stays missing, the row marks a cutoff, and persistence repeats the latest temperature. The exam handout maps each question to its worked taxi example. [Capstone](11/README.md#transfer-to-the-final-project) and [final exam](11/assignment/README.md#tasks)
