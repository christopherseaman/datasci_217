---
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Q9: Writeup

**25 points, human review**

Complete the root [`report.md`](report.md) using facts from your saved files. Concise, factual writing is welcome, and the model does not need to beat persistence. [CHECKS.md](CHECKS.md#human-review) says what earns full credit in each review category:

| Category | Points |
| --- | ---: |
| Data and cleaning decisions | 5 |
| Training patterns | 5 |
| Forecast design and model choice | 5 |
| Model results tied to evidence | 5 |
| Summary, limitations, and reproducibility | 5 |

## 9.1 Required Structure

Keep exactly these level-two headings, in order:

1. Executive Summary
2. Data and Cleaning
3. Patterns
4. Forecast Design
5. Model Results
6. Limitations

Keep the six-column metrics table, with columns `Evaluation set`, `Model`, `MAE`, `RMSE`, `R2`, and `n`, and fill its four rows: the two rows of `q7_validation_metrics.csv` labeled Validation, then the two rows of `q8_test_metrics.csv` labeled Test. Keep all three image embeds:

- `![Release exploration](output/q1_visualizations.png)`
- `![Training patterns](output/q5_patterns.png)`
- `![Final model results](output/q8_final_visualizations.png)`

## 9.2 Your Results

Use the saved tables below for your numbers. Check the hourly pattern against Q5 and compare both forecasts by Chicago month in the Q8 figure.

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

import pandas as pd

release_audit = pd.read_csv("output/q1_release_audit.csv")
station_coverage = pd.read_csv("output/q1_station_coverage.csv")
cleaning_audit = pd.read_csv("output/q2_cleaning_audit.csv")
panel_summary = pd.read_csv("output/q3_panel_summary.csv")
monthly_summary = pd.read_csv("output/q5_monthly_station_summary.csv")
correlations = pd.read_csv("output/q5_correlations.csv")
validation_metrics = pd.read_csv("output/q7_validation_metrics.csv")
importance = pd.read_csv("output/q7_permutation_importance.csv")
test_metrics = pd.read_csv("output/q8_test_metrics.csv")
station_metrics = pd.read_csv("output/q8_station_metrics.csv")

display(release_audit)
display(station_coverage)
display(cleaning_audit)
display(panel_summary)
display(monthly_summary)
display(correlations)
display(validation_metrics)
display(importance.sort_values("mean_mae_increase", ascending=False).head(5))
display(test_metrics)
display(station_metrics)
```

The helper below formats the values you saved in Q7 and Q8. You can paste the printed Markdown over the whole table in `report.md`. Check the numbers and write your own comparisons and conclusions.

```python
print(utils.metrics_table("output/q7_validation_metrics.csv", "output/q8_test_metrics.csv"))
```

Save `report.md`, then run this cell to preview your writing and figures together.

```python
utils.preview_report("report.md")
```

> **Checkpoint: `report.md`**
> First line `# Next-Hour Chicago Beach Air Temperature Forecast`, then the six headings from section 9.1.

## Check Your Work

- [ ] The six headings appear exactly and in order.
- [ ] No bracketed placeholder from the scaffold remains.
- [ ] The training patterns include numerical evidence and an interpretation of one correlation.
- [ ] The station metrics and the monthly plot support the comparison across places and months.
- [ ] The four table rows match `q7_validation_metrics.csv` and `q8_test_metrics.csv`.
- [ ] All three images show when you preview `report.md` in VS Code.
- [ ] The limitations are specific to this release and this evaluation design.
- [ ] Q4 section 4.4 prints rows that show one lag and one target, and a Markdown cell in Q7 section 7.2 says which regressor you kept and why.
- [ ] Every notebook was saved after **Run All**, so its outputs show.
