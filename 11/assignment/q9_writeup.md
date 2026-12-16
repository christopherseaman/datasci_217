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

Use your saved results to explain which forecast performed better. [CHECKS.md](CHECKS.md#human-review) gives the criteria for each category.

| Category | Points |
| --- | ---: |
| Data and cleaning decisions | 5 |
| Training patterns | 5 |
| Forecast design and model choice | 5 |
| Model results tied to evidence | 5 |
| Summary, limitations, and reproducibility | 5 |

## 9.1 Required Structure

Replace every bracketed prompt in the root [`report.md`](report.md). Preserve its six headings in order, three image embeds and six table columns. Use the two Q7 validation rows followed by the two Q8 test rows.

## 9.2 Your Results

Use the Q5 figure to check hourly patterns and the Q8 figure to compare forecasts by Chicago month.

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

You can paste the printed Markdown over the table in `report.md`. Verify the numbers and write your own conclusions.

```python
print(utils.metrics_table("output/q7_validation_metrics.csv", "output/q8_test_metrics.csv"))
```

Save `report.md`, then run this cell to preview the report.

```python
utils.preview_report("report.md")
```

> **Checkpoint: `report.md`**
> First line `# Next-Hour Chicago Beach Air Temperature Forecast`, then the six original headings in order.

## Check Your Work

- [ ] The report preview shows all three figures and no bracketed prompts.
- [ ] Training patterns include numbers and an interpretation of one correlation.
- [ ] The results compare both forecasts overall, by station and by month.
- [ ] Limitations refer to this release and evaluation design.
- [ ] Section 4.4 shows one lag and one target against the panel.
- [ ] Section 7.2 explains the model choice in a Markdown cell.
- [ ] All nine notebooks show saved outputs after **Run All**.
