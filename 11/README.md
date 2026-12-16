---
notion:
  title_line: "# Here be Monsters"
  role: lecture
  status: mapped
  page_id: "2b0d9fdd-1a1a-8046-a882-cf3930ecf4de"
  url: "https://app.notion.com/p/2b0d9fdd1a1a8046a882cf3930ecf4de"
---

# Here be Monsters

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
	- **Project plan**: who needs the result, what decision it informs and what to deliver.
	- **Data quality**: how coverage and cleaning decisions limit a claim.
	- **Iteration**: when to revisit a decision and which work to repeat.
	- **Evaluation**: how to plan a fair comparison and decide when to stop.
	- **Delivery**: what readers need to act on a result or reproduce it.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 9.2 and Chapter 13.
	## Enables
	- Agree on a benchmark and a measure of success before comparing methods.
	- Check whether the records cover the population and period in the question.
	- Use a cleaning audit to explain which records changed and why.
	- Separate exploration, model selection and testing in a project plan.
	- Support a claim with evidence another analyst can reproduce.
</callout>

# Start with the decision

A **candidate claim** is a statement the evidence could support or overturn. “The new forecast is better” leaves two questions open. Better than what, and by how much?

| Question for the project team | Taxi forecast example |
| --- | --- |
| Who needs to decide what? | Dispatch planners choosing a forecast for the next hour |
| What needs predicting, and by when? | Recorded pickups in each zone for the hour about to start |
| What is the **baseline**, the comparison to beat? | The **weekly rule** repeats the pickup count from 168 hours earlier |
| How will we judge improvement? | Lower mean absolute error (MAE), in pickups per zone per hour |
| What will we deliver? | A brief comparing errors overall, by zone and by hour |

- [Lecture 07](../07/README.md), audience and evidence.
- Source: [Rules of Machine Learning, Rule 2](https://developers.google.com/machine-learning/guides/rules-of-ml)

## Test the riskiest assumption early

![Coverage can narrow the question. Suspect training values can send the analysis back to cleaning. Both decisions precede the final test.](media/project_workflow.png)

- **Scope**: Can the source answer the question? Trip records count pickups. Unmet requests need another source.
- **Feasibility**: Can the team get the inputs before the decision? Confirm reporting delays with the provider.
- **First check**: Rebuild a result someone can verify, such as one day of counts for one zone.
- **Checkpoints**: Agree on what must hold at each stage, such as one forecast per zone and hour. Automate the checks and commit each verified stage with its rationale.

- [Lecture 01](../01/README.md), Git setup. [Lecture 02](../02/README.md), `.gitignore`. [Lecture 03](../03/README.md), uv environments. [Lecture 04](../04/README.md), Restart and Run All.
- Source: [The Turing Way, Guide for Project Design](https://book.the-turing-way.org/project-design/project-design)

![No yak shaving! A detour to perfect the tools can become the whole project.](media/no_yak_shaving.png)

# The demos and the final exam

## New York City taxi pickups in class

The [NYC Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) publishes monthly trip records. Each yellow taxi trip counts as one **pickup**, even when several passengers share the ride. The **pickup zone** is the area where the trip began.

The 12 zones with the most recorded pickups in January 2023 include 10 Manhattan zones, JFK Airport and LaGuardia Airport. At midnight, for example, dispatch needs a forecast of pickups from midnight to 1 a.m. for each zone.

- **Demos 1 and 2** use a trip sample to check cleaning rules. A separate file contains hourly totals from the full January through June 2023 records. It omits hours when a zone has no recorded pickups.
- **Demos 3 and 4** compare the selected model with the weekly rule. January through April supply training data, May guides model selection and June tests both forecasts.

## Chicago beach weather on the final

Use hourly readings from Chicago’s Foster and Oak Street beach stations for 2022 through 2024 to predict air temperature one hour ahead. Can a model beat **persistence**, which repeats the current temperature?

The final gives you an analysis plan and asks you to apply familiar methods.

| Decision | Your responsibility |
| --- | --- |
| Cleaning rules | Apply the supplied rules and verify what changed |
| Missing observations | Follow the specified handling for absent hours and missing sensor readings |
| Feature engineering | Construct the 19 specified predictors |
| Splitting and preprocessing | Use the prescribed time periods and preprocessing rules |
| Model selection | Choose at least two candidates. Compare them and persistence by validation MAE and justify your selection |
| Visualization | Choose charts for the required comparisons |
| Interpretation | Explain which forecast was more accurate, by how much and where, using your results |

# Check what the records can measure

![Hours without a pickup record in each of the 12 taxi zones](media/taxi_coverage.png)

**Coverage** describes who or what appears in the records, where and when. Compare expected and observed hours for each zone across the full release. Narrow the claim if important groups or periods are missing. Explore pickup patterns only in training data.

- **Selection bias**: Busy zones may differ systematically from the rest of the city.
- **Measurement bias**: A provider that misses late trips systematically understates nighttime activity.

Preserve the original files. Record the provider, release version and sharing terms.

- [Lecture 05](../05/README.md), sources and keys.
- Source: [Good enough practices in scientific computing](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005510)

![xkcd 1999: Selection Effect. Who enters a sample determines whom it can describe.](media/xkcd_1999.png)

## Reuse existing tools and standards

- An analyst built a tool to **import study records** into [REDCap](https://www.project-redcap.org/), a platform for research surveys and databases. [PyCap](https://redcap-tools.github.io/PyCap/) already handled those imports and exports in Python.
- A research team adapted the **file naming and folder structure** of [BIDS](https://bids-specification.readthedocs.io/en/stable/), a neuroimaging standard, to organize audio and video.

Check existing tools against project requirements, including security restrictions, before building a custom solution.

![Too busy for wheels: check whether a solution already exists before hauling the load by hand.](media/reinvent_the_wheel.png)

# Decide what counts as usable data

Set rules with someone who understands how the records were collected. A **cleaning audit** records each rule, the action taken and how often it applied, including zero changes.

| What needs review? | Decision | Reason |
| --- | --- | --- |
| A trip falls outside the study area | Exclude the trip | Its inclusion would change the population under study |
| A passenger count of zero falls below the minimum of one | Mark that field missing | The pickup still counts |
| An hour looks unusually busy | Check the source before excluding it | Real peaks matter to dispatch |

- [Lecture 05](../05/README.md), validation rules. [Lecture 06](../06/README.md), reshaping audit tables.
- Source: [pandas, Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html)

## Automate work you can verify

Check a few cases by hand before automating a repeated or costly task. Compare the automated output with those cases.

- A UCSF team spent hours **cleaning each CSV export** from [LAVA](https://decisionlab.ucsf.edu/handbook/lab-resources-overview.html#lava-and-lava-query-5), a research database of participants and their visits. The team built a Python package that applied the same cleaning rules to each new file in minutes.
- To **extract test scores**, a team used [tabula-py](https://tabula-py.readthedocs.io/en/latest/), a Python package that converts PDF tables into pandas DataFrames. Compare patient IDs and scores with the original reports to catch shifted rows.

[Lecture 02](../02/README.md), functions. [R for Data Science, Functions](https://r4ds.hadley.nz/functions.html)

![xkcd 435: Purity. A health-data project needs domain knowledge as well as mathematics.](media/xkcd_435.png)

# Define what one observation represents

The **unit of analysis** is what one observation represents. The source records individual trips. Dispatch needs a count for every zone and hour, including quiet hours.

| When does the source create a record? | What to preserve if an hour has no record | What remains unknown |
| --- | --- | --- |
| A trip log records each pickup | Zero recorded pickups and a flag for the absent record | Whether the provider missed trips |
| A sensor should report every hour | A missing reading and the same flag | The temperature at that hour |

## When a check changes the plan

**Iteration** means revising a decision when evidence challenges it, then repeating the check.

| Project decision | Example |
| --- | --- |
| State the assumption | The previous record represents the previous hour |
| Look for a counterexample | A gap leaves several hours between consecutive records |
| Revise and verify | Include every expected hour and check the interval again |
| Trace the consequences | Rebuild every input, comparison and figure that used the old intervals |

- [Lecture 06](../06/README.md), joins. [Lecture 09](../09/README.md), clocks and gaps.
- Source: [Wickham, Tidy Data](https://www.jstatsoft.org/article/view/v059i10)

# Work backward from the deadline

![JFK pickup history and a closer view of the last completed hour and target on either side of midnight](media/taxi_cutoff.png)

The **cutoff** is when the forecast is due. An event can happen before the cutoff and reach the analyst afterward. Using information unavailable at the cutoff causes **leakage**.

The JFK example assumes the previous hour’s count arrives by midnight in New York (05:00 UTC on January 8). Monthly files cannot verify that timing. If the count arrives at 00:10 local time, the midnight forecast needs an earlier count.

- [Lecture 09](../09/README.md), time windows. [Lecture 10](../10/README.md), forecast inputs.
- Source: [scikit-learn, Data leakage](https://scikit-learn.org/stable/common_pitfalls.html)

# Reserve the final test before exploring patterns

![Eligible rows per day, with a week of history followed by training, validation and test periods](media/taxi_split_timeline.png)

Agree on the time boundaries and eligible observations up front. Assign each forecast to a period by the time it predicts.

| Period | What can the team decide? |
| --- | --- |
| Training | Which patterns merit investigation? Which inputs and methods are plausible? |
| Validation | Which candidate performs best by the agreed measure? |
| Test | How well does the fixed choice compare with the baseline on new observations? |

- [Lecture 10](../10/README.md), chronological splits.
- Source: [scikit-learn, Time series split](https://scikit-learn.org/stable/modules/cross_validation.html#timeseries-cv)

## Use exploration to decide what to compare

![Heatmap of mean training pickups by weekday and New York hour](media/taxi_weekly_pattern.png)

The heatmap averages training counts across all 12 zones. Check whether the weekend pattern holds within each zone before choosing one rule for all.

![Pairplot of 2,000 training rows showing pickups against counts 1, 24 and 168 hours earlier](media/taxi_pairplot.png)

Sample points for a readable plot. Calculate summaries on all eligible training rows. A strong association can suggest a baseline. Only a forecast comparison can establish its accuracy.

- [Lecture 08](../08/README.md), grouped summaries and pairplots.
- Source: [DataSci 223 Lecture 05](https://christopherseaman.github.io/datasci_223/05/)

_Your capstone is not Pokémon for obscure ML: you don't have to catch 'em all._

# Decide how to choose and when to stop

![Bar chart of May MAE for the weekly rule, two Ridge fits and the random forest](media/taxi_validation_candidates.png)

Set a **stopping rule** before comparing candidates. Fit preprocessing and models on training rows alone. For dispatch, stop after scoring the planned candidates on the same validation hours. Select the fitted model with the lowest validation MAE.

**Freeze the choice** by saving the inputs, preparation rules, model settings and reason for choosing them. Keep the baseline in the test comparison even if it wins on validation.

- [Lecture 10](../10/README.md), baselines and model selection.
- Source: [Forecasting: Principles and Practice 5.2](https://otexts.com/fpp3/toolbox.html#sec-simple-methods)

## When should a script become reusable?

The first LAVA cleaning script expected fixed column names. Copying it for a second export meant fixing each bug twice. A **field map** matched each export’s column names to a common set so both could use the same script.

Make a rule reusable when several analyses must apply it consistently. A shared scoring function keeps every candidate on the same measure. [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/opinions/)

![xkcd 974: The General Problem. Build the table the question needs before building a system for every question someone might ask.](media/pass_the_salt.png)

# Test once and check where the result holds

Refit the chosen pipeline once on training and validation rows together, keeping the saved settings. The demos and final assume instant reporting, model selection and refitting. In a live system, work backward from the first forecast deadline to allow time for all three.

![Two line charts of June error by New York hour, in pickups and as a percent of the mean count](media/taxi_hourly_error.png)

Compare both forecasts on identical observations. Report group sizes and errors by zone, local hour and week. Flag partial weeks. Show errors in pickups and relative to typical volume when both inform planning.

![Line chart of recorded JFK pickups and both forecasts for June 1 to 7](media/taxi_final_results.png)

Trace a large miss back to the original records. A possible explanation can suggest a change. Testing that change requires a fresh evaluation period.

- [Lecture 10](../10/README.md), model evaluation. [Lecture 08](../08/README.md), grouped comparisons. [Lecture 09](../09/README.md), resampling.
- Source: [Forecasting: Principles and Practice 5.8](https://otexts.com/fpp3/toolbox.html#sec-accuracy)

![xkcd 2582: Data Trap. Collecting outputs can distract from answering the original question.](media/xkcd_2582.png)

# Write a claim someone can check

State what you measured, the comparison, the size of the difference and where it holds. Name one limitation that could change the decision.

| Claim | Evidence it needs |
| --- | --- |
| A forecast is more accurate | Both errors on the same test observations, with units and dates |
| The improvement holds across shifts | Errors and observation counts for each shift |
| The improvement justifies changing staffing | Evidence about staffing capacity and the cost of forecast errors |

**Practical significance** asks whether the size of an improvement would change a decision.

## Hand the project to another analyst

| Reader | What they need | Check before delivery |
| --- | --- | --- |
| Decision maker | Result, scope and limitations | Can they tell where the forecast helps and what remains unknown? |
| Reviewer | Figures, saved predictions and metrics | Can they reproduce the reported difference from the same rows? |
| Next analyst | Source version, environment, code and run order | Can they rebuild the outputs without your notebook state? |

Restart each kernel and run every notebook in order in a fresh folder. Verify the report against the rebuilt tables and open the shared figures.

- [Lecture 07](../07/README.md), claims and figures. [Lecture 04](../04/README.md), Restart and Run All.
- Source: [TRIPOD+AI checklist](https://www.tripod-statement.org/)

![xkcd 1513: Code Quality. Working code is the start; code another person can read is the goal.](media/xkcd_1513.png)

# Which decisions change with the project?

| Decision | Taxi pickups | Beach temperature |
| --- | --- | --- |
| What does the timestamp mean? | Start of an hour whose count arrives later | Time of a reading available for the forecast |
| When can both forecasts be scored? | Both have the required history and the recorded count is available | The current reading supports a forecast. The next reading lets us score it |
| What is a useful baseline? | Repeat the count from 168 hours earlier | Repeat the current temperature |
| What units make errors meaningful? | Pickups per zone per hour, also relative to typical volume | Degrees Celsius. A percentage would change with the temperature scale |

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/11/demo/01_setup.ipynb)
