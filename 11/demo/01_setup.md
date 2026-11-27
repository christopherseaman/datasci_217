---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Demo 1: Decide which pickups the forecast can cover

The dispatch planning team wants an hourly forecast to help decide where and when to position yellow taxis. Use the January to June 2023 release to predict recorded pickups in 12 New York taxi zones for the next hour. Check which trips the release covers before choosing the counts to predict.

Run the cells from top to bottom.

```python
# If Colab asks for a restart, restart and rerun from the top.
%pip install -q --no-warn-conflicts pandas==3.0.5 numpy==2.3.3 pyarrow==25.0.0 matplotlib==3.11.1
```

## 1. Get the frozen release

A **release** is a frozen set of files. The supplied cell downloads any missing files into `data/` so everyone works from the same version.

```python
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

REPO_RAW = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11/demo/data"
FILENAMES = [
    "demo_release_manifest.json",
    "yellow_taxi_2023_h1_event_sample.parquet",
    "yellow_taxi_2023_h1_zone_hour_counts.parquet",
    "taxi_zone_lookup.csv",
]

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
for filename in FILENAMES:
    path = data_dir / filename
    if not path.exists():
        urlretrieve(f"{REPO_RAW}/{filename}", path)
    print(filename, path.stat().st_size, "bytes")
```

## 2. Verify the files before counting pickups

The **manifest** records the source, zone selection rule, and file fingerprints. A **SHA-256 hash** is a fingerprint computed from a file's bytes. Match the manifest to the course's published hash, then match each data file to the manifest's hash and byte count.

```python
manifest_path = data_dir / "demo_release_manifest.json"
published_manifest_sha256 = "558c28a8ab5a16769ac6ef9d170e7bd7f4ae4ef5d2a9e2b11fd2fb84d79b2c9d"
manifest_matches = hashlib.sha256(manifest_path.read_bytes()).hexdigest() == published_manifest_sha256
print("Manifest hash matches:", manifest_matches)
assert manifest_matches, "The manifest changed: rename it in data/ and rerun from the top"

with open(manifest_path) as file:
    manifest = json.load(file)

checks = []
for artifact_name, artifact in manifest["artifacts"].items():
    path = data_dir / artifact["filename"]
    checks.append({
        "artifact": artifact_name,
        "filename": artifact["filename"],
        "sha256_matches": hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"],
        "size_matches": path.stat().st_size == artifact["byte_size"],
    })
release_check = pd.DataFrame(checks)
display(release_check)

assert release_check["sha256_matches"].all() and release_check["size_matches"].all(), "A release file changed"
print("Verified release:", manifest["release_id"])
print("Source:", manifest["attribution"])
print("Official source files documented:", len(manifest["source_files"]))
```

**Expect:** all three data files match both checks. If a check fails, rename the affected file in `data/` and rerun from the top to download the published copy.

## 3. Identify the trips and zones the files represent

The NYC Taxi and Limousine Commission lists six monthly yellow taxi files. The course release draws 5,000 trip rows from each for practicing the cleaning audit. Check the **grain**, what one row represents, before counting. Here each `course_row_id` identifies one sampled trip record. Join the zone lookup to see where the records come from.

```python
events = pd.read_parquet(data_dir / manifest["artifacts"]["sample"]["filename"])
zones = pd.read_csv(data_dir / manifest["artifacts"]["lookup"]["filename"])

assert len(events) == manifest["sample_rows"] == 30_000
assert events["course_row_id"].is_unique
assert not events.duplicated(subset=["source_month", "source_row_number"]).any()

named = events.head().merge(zones, left_on="pickup_zone_id", right_on="LocationID").drop(columns="LocationID")
display(named)
monthly_coverage = pd.DataFrame(manifest["source_files"])[["month", "row_count"]]
monthly_coverage = monthly_coverage.rename(columns={"row_count": "source_trip_rows"})
sample_per_month = events["source_month"].value_counts()
monthly_coverage["sample_trip_rows"] = monthly_coverage["month"].map(sample_per_month)
display(monthly_coverage)
```

**Expect:** the first event names Midtown Center. Each month contributes 5,000 sampled trip rows even though the official file sizes vary. January has 3,066,766 source rows and May has 3,513,649. Raw source row counts include events that may fail the cleaning rules.

The forecast covers the 12 zones with the most qualifying pickups in the January source file. Check which places that rule includes.

```python
selected_zones = manifest["top_zone_selection"]["zone_ids"]
display(zones[zones["LocationID"].isin(selected_zones)])
```

**Expect:** 10 Manhattan zones and two Queens airports, JFK and LaGuardia. **Selection bias** arises when the chosen group differs from the group you want to describe. Results from these busy zones support planning for these zones. A citywide forecast would need coverage beyond them.

## 4. Audit which sampled records can contribute to a count

Providers supply the pickup times and zone IDs. **Measurement bias** is a systematic error in what gets recorded. A provider that routinely misses late-night trips could depress those counts even when every file passes its hash check.

Parse the New York wall-clock times and flag unreadable or ambiguous times, including clock times skipped at daylight saving. Flag times outside their source month and trips outside the selected zones. `np.select()` assigns the first applicable reason so each excluded record counts once.

```python
audit = events.copy()
audit["pickup_datetime_local"] = pd.to_datetime(
    audit["pickup_datetime_local"], errors="coerce"
).dt.tz_localize(
    manifest["source_timezone"], ambiguous="NaT", nonexistent="NaT"
)
audit["observed_month"] = audit["pickup_datetime_local"].dt.strftime("%Y-%m")

valid_timestamp = audit["pickup_datetime_local"].notna()
month_matches_source = audit["observed_month"] == audit["source_month"]
zone_is_selected = audit["pickup_zone_id"].isin(selected_zones)

audit["exclusion_reason"] = np.select(
    [~valid_timestamp, ~month_matches_source, ~zone_is_selected],
    ["unusable local timestamp", "timestamp outside source month", "zone outside selected set"],
    default="keep",
)
clean_events = audit[audit["exclusion_reason"] == "keep"].copy()

display(audit["exclusion_reason"].value_counts().rename("rows").to_frame())

assert clean_events["pickup_zone_id"].isin(selected_zones).all()
assert (clean_events["observed_month"] == clean_events["source_month"]).all()
assert len(clean_events) + (audit["exclusion_reason"] != "keep").sum() == len(events)
```

**Expect:** 13,342 sample rows retained and 16,658 excluded by the zone rule. Every sampled timestamp parses as a New York time within its source month. A time can still pass both checks and be recorded incorrectly.

## 5. Use the full counts for the forecast

The **panel** has one row per zone and hour. The release builder processed all six monthly files, kept valid records in the January to June window and selected zones, then counted them by elapsed hour. The sample audit checks each file's own month. The full panel uses the six-month window. Sample counts depend on which trips the course drew.

The target counts recorded yellow taxi pickups. Unmet requests, rides on other services, and trips missing from provider records fall outside that measure.

```python
panel = pd.read_parquet(data_dir / manifest["artifacts"]["panel"]["filename"])
full_panel_pickups = int(panel["pickup_count"].sum())

comparison = pd.DataFrame({
    "object": ["cleaned teaching sample", "derived full panel"],
    "row_grain": ["one sampled event", "one zone-hour"],
    "rows": [len(clean_events), len(panel)],
    "pickup_total": [len(clean_events), full_panel_pickups],
})
display(comparison)

assert len(panel) == manifest["panel_rows"] == 52_116
assert full_panel_pickups == 8_607_337
```

**Expect:** the sample represents 13,342 pickups after the audit. The full panel represents 8,607,337 pickups across 52,116 zone-hours. Use the verified panel for the forecast.

What would dispatch see at JFK on January 1 if it counted only the sampled trips?

```python
import matplotlib.pyplot as plt

jfk_panel = panel.loc[panel["pickup_zone_id"] == 132].set_index("target_hour_utc").sort_index()
first_day = jfk_panel["pickup_count"].iloc[:24]
jfk_events = clean_events.loc[clean_events["pickup_zone_id"] == 132, "pickup_datetime_local"]
sample_counts = jfk_events.dt.tz_convert("UTC").dt.floor("h").value_counts()
comparison = first_day.rename("Full records").to_frame()
comparison["Teaching sample"] = sample_counts.reindex(first_day.index, fill_value=0)
comparison.index = comparison.index.tz_convert("America/New_York").hour
ax = comparison.plot(marker=".", ylabel="Recorded pickups", xlabel="Local hour on January 1",
                     title="JFK pickups in the full records and the audit sample")
plt.show()
```

The sample contains zero JFK pickups in the midnight hour. The full records contain 258. An empty hour in a sample cannot establish a zero in the forecast table.

For Chicago beach weather, use the manifest to establish the stations and dates covered. The weather file contains readings, so a station-hour grid will expose any hours for which no temperature was recorded.
