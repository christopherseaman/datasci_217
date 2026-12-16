# Assignment 11: Chicago Beach Weather Forecasting (Final Exam)

## Overview

Can a model beat **persistence**, which predicts the same temperature one hour from now? Compare forecasts where a station recorded both temperatures. Report how the comparison varies by station and month.

Automated checks award **75 points** for the 25 CSVs and 3 figures in `output/` from Q1 through Q8. Human review awards **25 points** for `report.md`, figures and saved notebook evidence. [CHECKS.md](CHECKS.md) lists the points for each file and review category.

`data/chicago_beach_sensors_2022_2024.csv` is a frozen extract of the City of Chicago's beach weather sensors: 50,895 hourly readings from Foster Weather Station and Oak Street Weather Station, for local 2022-01-01 through 2024-12-31.

```text
station_name,measurement_timestamp,air_temperature_c,wet_bulb_temperature_c,relative_humidity_pct,...
Foster Weather Station,2022-01-01 00:00:00,3.39,,87,...
```

- `measurement_timestamp` is Chicago wall-clock time with no time zone written on it.
- Q1 checks the CSV against `data/release_manifest.json`. Leave both files unchanged.

## Setup

1. Fork and clone the repository, then open its folder in VS Code.
2. Create the environment and verify the data:

    ```bash
    uv venv --seed
    source .venv/bin/activate
    uv sync
    bash download_data.sh
    ```

    Expect `Verified frozen release and manifest: data/chicago_beach_sensors_2022_2024.csv (4731351 bytes)`.
3. Open `q1_setup_exploration.ipynb` and select the `.venv` Python as the kernel. Select the same kernel in each notebook.
4. Run the first code cell.
    - Expect: the Python, NumPy, pandas, scikit-learn, and Matplotlib versions, then the first rows of the release.

## Files

```text
assignment/
├── assignment.md              # rules and file specifications for Q1 through Q9
├── q1_*.ipynb … q8_*.ipynb    # analysis notebooks with TODOs and checkpoints
├── q9_writeup.ipynb           # evidence, metrics table and report preview
├── project_utils.py           # Lecture 11 helpers for files, figures, model settings and reports
├── report.md                  # complete this template in Q9
├── HINTS.md                   # methods and troubleshooting by question
├── CHECKS.md                  # points by file and human review criteria
├── example_report/            # formatting example with fictional values
├── data/                      # frozen CSV and manifest
├── download_data.sh           # verifies both supplied files
├── pyproject.toml, uv.lock    # packages and versions
└── output/                    # save all 28 checkpoint files here
```

## Tasks

The [requirements](assignment.md) set the data quality standards, predictors, time splits and preprocessing. You choose how to clean and verify the data, which models to compare and how to show the results.

1. Read the [shared rules](assignment.md#shared-rules) and the requirements for each question. [HINTS.md](HINTS.md) offers optional methods, model ideas and chart suggestions.
2. Complete the notebooks in order. Each loads its inputs from disk. Save each file at its **Checkpoint** and verify its header and line count or open the PNG.
3. Check the values before committing and syncing each notebook’s work. `Readable` only confirms that the file opens.

| Question | Notebook | Decision and evidence | Lecture 11 taxi example | Points |
| --- | --- | --- | --- | ---: |
| Q1 | [`q1_setup_exploration.ipynb`](q1_setup_exploration.ipynb) | Which stations and hours does the release cover? Verify the source and plot training-period readings. | [Demo 1, steps 2 to 4][taxi1] | 5 |
| Q2 | [`q2_data_cleaning.ipynb`](q2_data_cleaning.ipynb) | Which rows and readings meet the [quality standards](assignment.md#q2-data-cleaning)? Account for the changes. | [Demo 1, steps 5 to 7][taxi1] | 10 |
| Q3 | [`q3_data_wrangling.ipynb`](q3_data_wrangling.ipynb) | Does the panel cover every elapsed hour? Distinguish absent rows from missing readings. | [Demo 2, steps 2 and 3][taxi2] | 10 |
| Q4 | [`q4_feature_engineering.ipynb`](q4_feature_engineering.ipynb) | At each cutoff, which predictors are available and which temperature is the target? | [Demo 2, steps 4 to 6][taxi2] | 12 |
| Q5 | [`q5_pattern_analysis.ipynb`](q5_pattern_analysis.ipynb) | What monthly and hourly patterns appear before the fixed training cutoff? | [Demo 3, steps 1 to 4][taxi3] | 5 |
| Q6 | [`q6_modeling_preparation.ipynb`](q6_modeling_preparation.ipynb) | Which eligible targets belong to each period? Save aligned predictor and outcome tables. | [Demo 3, steps 5 to 7][taxi3] | 10 |
| Q7 | [`q7_modeling.ipynb`](q7_modeling.ipynb) | Compare at least two candidates with persistence by validation MAE. Justify your choice and save its settings. | [Demo 4, steps 1 to 3][taxi4] | 12 |
| Q8 | [`q8_results.ipynb`](q8_results.ipynb) | Refit the selected model. Test both fixed forecasts once on identical hours. How do errors differ by station and month? | [Demo 4, steps 4 to 6][taxi4] | 11 |
| Q9 | [`q9_writeup.ipynb`](q9_writeup.ipynb) | Which forecast does the evidence support, for which stations and conditions? Complete `report.md`. | [Demo 4, step 7][taxi4] | 25, human review |

[taxi1]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/01_setup.md
[taxi2]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/02_wrangling.md
[taxi3]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/03_model_prep.md
[taxi4]: https://github.com/christopherseaman/datasci_217/blob/main/11/demo/04_modeling.md

## Check your work

1. Restart each kernel, **Run All** and save each notebook with its outputs, in order from Q1 through Q9.
2. Commit and sync the nine notebooks, `report.md` and all 28 files in `output/`.
3. Check the table and three images in `report.md` on GitHub. The course grades your fork’s `main` branch after the deadline.
