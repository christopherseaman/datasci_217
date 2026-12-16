# Assignment 11: Chicago Beach Weather Forecasting (Final Exam)

## Overview

Does a model forecast each beach station’s temperature one hour ahead more accurately than repeating its current reading? Check where each station recorded both a current temperature and a next-hour outcome. Compare forecasts on those hours, then use the saved evidence to answer the question in `report.md`.

`data/chicago_beach_sensors_2022_2024.csv` is a frozen extract of the City of Chicago's beach weather sensors: 50,895 hourly readings from Foster Weather Station and Oak Street Weather Station, for local 2022-01-01 through 2024-12-31.

```text
station_name,measurement_timestamp,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,...
Foster Weather Station,2022-01-01 00:00:00,3.39,,87,...
```

- `measurement_timestamp` is Chicago wall-clock time with no time zone written on it.
- `data/release_manifest.json` records the release's file name, SHA-256, size, row and column counts, columns, stations, and time zone.
- Leave both files exactly as they ship: Q1 checks them against each other.

## Setup

1. Fork and clone the repository, then open its folder in VS Code.
2. Create the environment and verify the data:

    ```bash
    uv venv --seed
    source .venv/bin/activate
    uv sync
    bash download_data.sh
    ```

    - Expect: `bash download_data.sh` prints `Verified frozen release and manifest: data/chicago_beach_sensors_2022_2024.csv (4731351 bytes)`. On a mismatch, discard your changes to `data/` in Source Control and run it again.
3. Open `q1_setup_exploration.ipynb` and select the `.venv` Python as the kernel. Select the same kernel in each notebook.
4. Run the first code cell.
    - Expect: the Python, NumPy, pandas, scikit-learn, and Matplotlib versions, then the first rows of the release.

## Files

```text
assignment/
├── assignment.md                 # the forecasting question, rules, and every file's columns: read it first
├── q1_setup_exploration.ipynb    # Q1 to Q8: complete every TODO, then run top to bottom
├── ...                           # q2_data_cleaning to q8_results, same pattern
├── q9_writeup.ipynb              # Q9: shows your saved results while you write report.md
├── q1_setup_exploration.md ... q9_writeup.md  # supplied plain-text copies of the notebooks; leave them as they are
├── project_utils.py              # supplied Lecture 11 helpers for files, figures, and the report
├── report.md                     # you complete in Q9
├── HINTS.md                      # supplied nudges for each question
├── CHECKS.md                     # supplied: the checks the course runs on your files, and their points
├── example_report/               # supplied formatting example with made-up numbers
├── data/                         # supplied frozen release and manifest; never edit them
├── download_data.sh              # supplied: verifies the two data files (it downloads nothing)
├── pyproject.toml, uv.lock       # supplied: the packages and exact versions `uv sync` installs
├── .python-version               # supplied: Python 3.13
├── .gitattributes, .gitignore    # supplied: keep the data byte for byte, keep .venv/ out of Git
└── output/                       # you make 28 files, each named in its Checkpoint
    ├── q1_*  # release audit, station coverage, visualizations
    ├── q2_*  # cleaned observations, cleaning audit, missingness
    ├── q3_*  # hourly panel, panel summary
    ├── q4_*  # features, feature manifest
    ├── q5_*  # monthly station summary, correlations, patterns
    ├── q6_*  # X and y for train, validation, test, and the split summary
    ├── q7_*  # validation predictions, validation metrics, model spec, permutation importance
    └── q8_*  # test predictions, test metrics, station metrics, final visualizations
```

## Tasks

1. Read [`assignment.md`](assignment.md): the forecasting question (each station's air temperature one hour after a cutoff hour), cleaning rules, fixed predictors, train, validation, and test periods, and every output file's columns.
2. Complete the nine notebooks in order. Each starts from the files the previous one saved in `output/`, so you can close one and open the next without rerunning anything. Commit and sync after each notebook's checkpoints.
    - Expect: every section that saves a file ends with a **Checkpoint** naming the file and its first line and line count, or saying it is a PNG image.
    - Q1 through Q8 list which output files open successfully. A `Readable` file can still contain mistakes.
    - The optional figure helpers set up panels and labels. Q9 formats your saved metrics and previews the report you write.
3. When stuck, open [`HINTS.md`](HINTS.md). It holds a few nudges per question, and most name the lecture that taught the tool.

| Question | Notebook | Decision and evidence | Lecture 11 taxi example | Points |
| --- | --- | --- | --- | ---: |
| Q1 | [`q1_setup_exploration.ipynb`](q1_setup_exploration.ipynb) | Which stations and hours does the release cover? Verify the source and plot training-period readings. | [Demo 1, steps 2 to 4][taxi1] | 5 |
| Q2 | [`q2_data_cleaning.ipynb`](q2_data_cleaning.ipynb) | Which readings survive the timestamp and sensor rules? Record the changes. | [Demo 1, steps 5 to 7][taxi1] | 10 |
| Q3 | [`q3_data_wrangling.ipynb`](q3_data_wrangling.ipynb) | Where are the gaps in the hourly grid? Preserve absent sensor readings as missing. | [Demo 2, steps 2 and 3][taxi2] | 10 |
| Q4 | [`q4_feature_engineering.ipynb`](q4_feature_engineering.ipynb) | At each cutoff, which predictors are available and which temperature is the target? | [Demo 2, steps 4 to 6][taxi2] | 12 |
| Q5 | [`q5_pattern_analysis.ipynb`](q5_pattern_analysis.ipynb) | What monthly and hourly patterns appear before the fixed training cutoff? | [Demo 3, steps 1 to 4][taxi3] | 5 |
| Q6 | [`q6_modeling_preparation.ipynb`](q6_modeling_preparation.ipynb) | Which eligible targets belong to each period? Save aligned predictor and outcome tables. | [Demo 3, steps 5 to 7][taxi3] | 10 |
| Q7 | [`q7_modeling.ipynb`](q7_modeling.ipynb) | Which candidate does validation favor? Compare at least two with persistence and record the selected settings. | [Demo 4, steps 1 to 4][taxi4] | 12 |
| Q8 | [`q8_results.ipynb`](q8_results.ipynb) | Test both fixed forecasts once on identical hours. How do errors differ by station and month? | [Demo 4, steps 5 to 7][taxi4] | 11 |
| Q9 | [`q9_writeup.ipynb`](q9_writeup.ipynb) | Which forecast does the evidence support, for which stations and conditions? Complete `report.md`. | [Demo 4, step 8][taxi4] | 25, human review |

[taxi1]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/01_setup.md
[taxi2]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/02_wrangling.md
[taxi3]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/03_model_prep.md
[taxi4]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.md

## Check your work

1. Restart each notebook's kernel and **Run All**, Q1 through Q9.
    - Expect: every cell finishes without an error.
2. Save each notebook after **Run All** so its outputs are committed. In Source Control, stage the nine notebooks, `report.md`, and the 28 `output/` files from the Checkpoints, commit (for example `Complete the final exam`), and sync. The course grades your fork's `main` branch after the deadline.
    - Expect: on GitHub, `report.md` shows its table and images, and `data/` shows no change.

The checks the course runs, and their points: [CHECKS.md](CHECKS.md)
