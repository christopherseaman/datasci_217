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

# Q1: Setup and Exploration

**5 points**

Which hours did each station record? Audit the full [Chicago release](assignment.md#q1-setup-and-exploration), then plot only training observations.

## 1.1 Setup

```python
# These are the same helpers used in the Lecture 11 demos.
import project_utils as utils

from pathlib import Path
import hashlib
import json
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

print("Python", sys.version.split()[0])
print("NumPy", np.__version__, "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__,
      "| Matplotlib", matplotlib.__version__)

DATA_PATH = Path("data/chicago_beach_sensors_2022_2024.csv")
MANIFEST_PATH = Path("data/release_manifest.json")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
SOURCE_TIMEZONE = "America/Chicago"

with MANIFEST_PATH.open(encoding="utf-8") as handle:
    manifest = json.load(handle)

weather = pd.read_csv(DATA_PATH)
weather.head()
```

## 1.2 Release Audit

Take `expected` from the manifest. For `observed`, measure the file name, hash and size using Lecture 05's "Fingerprint the source file" snippet. Read the dimensions and column names from `weather`.

For `column_names`, compare `manifest["columns"]` with `weather.columns`. Join each list with `|` in file order. The CSV has no time zone, so compare the manifest's `source_timezone` with the `SOURCE_TIMEZONE` you use in section 1.3.

```python
AUDIT_COLUMNS = ["check_name", "expected", "observed", "passed"]
AUDIT_CHECKS = [
    "release_filename", "release_sha256", "release_byte_size", "row_count",
    "column_count", "column_names", "source_timezone",
]

# TODO: Measure each observed fact and build the seven rows in AUDIT_CHECKS order.
# TODO: Save output/q1_release_audit.csv with AUDIT_COLUMNS and index=False.
```

> **Checkpoint: `output/q1_release_audit.csv`**
> First line `check_name,expected,observed,passed`; 8 lines.

## 1.3 Station Coverage

Count coverage across the full release. An observed hour has a station record whose Chicago time identifies one UTC instant. A missing sensor value leaves that record intact.

```python
COVERAGE_COLUMNS = [
    "station_name", "expected_hours", "observed_hours", "missing_hours",
    "coverage_pct", "first_timestamp", "last_timestamp",
]

# TODO: Determine the expected and observed hours for each station over the release window.
# TODO: Report the missing hours, percentage observed and first and last valid timestamps.
# TODO: Save output/q1_station_coverage.csv, one row per station.
```

> **Checkpoint: `output/q1_station_coverage.csv`**
> First line `station_name,expected_hours,observed_hours,missing_hours,coverage_pct,first_timestamp,last_timestamp`; 3 lines.

## 1.4 First Visualizations

Choose a sensor and a display that shows its distribution and how readings vary over time at each station. Use at least two panels and only observations before midnight in Chicago on January 1, 2024.

Demo 1, step 4 shows two optional helpers, `utils.figure_grid(rows, cols)` and `utils.label_panel(ax, title, xlabel, ylabel)`.

```python
# TODO: Save your labeled figure to output/q1_visualizations.png.
```

> **Checkpoint: `output/q1_visualizations.png`**
> A PNG image.

## Check Your Work

- [ ] All seven checks pass in `AUDIT_CHECKS` order.
- [ ] Each station's observed and missing hours add up to its expected hours.
- [ ] The figure shows training data with titles, axis labels and units.
- [ ] Each CSV matches its checkpoint header and line count.

```python
display(utils.check_files([
    "output/q1_release_audit.csv",
    "output/q1_station_coverage.csv",
    "output/q1_visualizations.png",
]))
```

Next: [`q2_data_cleaning.ipynb`](q2_data_cleaning.ipynb)
