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

# Demo 1: Verify the release and clean the sampled trips

Dispatch planners need a brief comparing two forecasts for the next hour in each zone. Can a model beat the count from 168 hours earlier? By how many pickups, and where?

- **Metric**: mean absolute error (MAE) in pickups per zone-hour.
- **May chooses**: validation rows choose the model.
- **June tests**: test rows are scored once, after the choice.

The January to June 2023 release covers 12 New York taxi zones. Test cleaning rules on the trip sample. Verify the hourly totals with one complete day from one zone.

Run the cells from top to bottom. Pause at the coverage chart (step 3), cleaning audit (7) and hourly comparison (8).

## 1. Get the frozen release

A **release** is a frozen set of files. The supplied `data_file` helper downloads missing inputs into `data/`. Keep the originals there and write results to `output/`.

```python
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

lecture_url = "https://raw.githubusercontent.com/christopherseaman/datasci_217/main/11"
for source in ["demo/demo_utils.py", "assignment/project_utils.py"]:
    filename = Path(source).name
    if not Path(filename).exists():
        urlretrieve(f"{lecture_url}/{source}", filename)

import project_utils as utils
from demo_utils import data_file

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
manifest_path = data_file("demo_release_manifest.json")
print(manifest_path)
```

**Expect:** `data/demo_release_manifest.json`. This file identifies the release and its inputs.

## 2. Verify the files before counting pickups

The **manifest** records the source, zone selection rule, and file fingerprints. A **SHA-256 hash** is a fingerprint computed from a file's bytes. Check the manifest against its published hash and each listed file against its hash and size. The extra LaGuardia extract has its own hash in step 8.

```python
published_manifest_sha256 = "c97af7dec1b6b99ecb6a4660b645c3e1af71033aa3a4009dddea642c55ea0fc9"
manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
assert manifest_sha256 == published_manifest_sha256, "The manifest changed. Check demo_release_manifest.json."
checks = [{
    "check_name": "manifest_sha256",
    "expected": published_manifest_sha256,
    "observed": manifest_sha256,
}]
with open(manifest_path) as file:
    manifest = json.load(file)
for artifact_name, artifact in manifest["artifacts"].items():
    path = data_file(artifact["filename"])
    checks.append({
        "check_name": f"{artifact_name}_sha256",
        "expected": artifact["sha256"],
        "observed": hashlib.sha256(path.read_bytes()).hexdigest(),
    })
    checks.append({
        "check_name": f"{artifact_name}_byte_size",
        "expected": artifact["byte_size"],
        "observed": path.stat().st_size,
    })
for check in checks[1:]:
    assert check["observed"] == check["expected"], check["check_name"]
events = pd.read_parquet(data_file(manifest["artifacts"]["sample"]["filename"]))
counts = pd.read_parquet(data_file(manifest["artifacts"]["panel"]["filename"]))
for name, frame in [("sample", events), ("counts", counts)]:
    checks.append({"check_name": f"{name}_row_count", "expected": manifest[f"{name}_rows"], "observed": len(frame)})
    checks.append({
        "check_name": f"{name}_column_names",
        "expected": "|".join(manifest[f"{name}_columns"]),
        "observed": "|".join(frame.columns),
    })
release_audit = pd.DataFrame(checks)
release_audit["passed"] = release_audit["expected"] == release_audit["observed"]
display(release_audit)

assert release_audit["passed"].all(), "A release file changed"
print("Verified release:", manifest["release_id"])
print("Source:", manifest["attribution"])
print("Official source files documented:", len(manifest["source_files"]))
```

**Expect:** 11 checks pass, including the row counts and column names for both trip and count tables. If a check fails, rename the affected file in `data/` and rerun from the top.

## 3. Which zones and hours do the files cover?

The [NYC Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) publishes monthly files from trip providers. The manifest records the source and its accuracy disclaimer. Check the source terms before sharing raw records.

Check the **grain**, what one row represents, before counting. Each `course_row_id` identifies one sampled trip. The release takes 5,000 evenly spaced rows from each monthly file. Join the zone lookup to see where the records come from.

```python
zones = pd.read_csv(data_file(manifest["artifacts"]["lookup"]["filename"]))

assert events["course_row_id"].is_unique
assert not events.duplicated(subset=["source_month", "source_row_number"]).any()

named = events.head().merge(zones, left_on="pickup_zone_id", right_on="LocationID").drop(columns="LocationID")
display(named)
monthly_coverage = pd.DataFrame(manifest["source_files"])[["month", "row_count"]]
monthly_coverage = monthly_coverage.rename(columns={"row_count": "source_trip_rows"})
sample_per_month = events["source_month"].value_counts()
monthly_coverage["sample_trip_rows"] = monthly_coverage["month"].map(dict(sample_per_month))
display(monthly_coverage)
```

**Expect:** the first event names Midtown Center. January has 3,066,766 source rows and May has 3,513,649. Their equal sample sizes hide that difference. The full files supply the hourly counts.

The forecast covers the 12 zones with the most qualifying pickups in the January source file.

```python
selected_zones = manifest["top_zone_selection"]["zone_ids"]
display(zones[zones["LocationID"].isin(selected_zones)])
```

**Expect:** 10 Manhattan zones and two Queens airports, JFK and LaGuardia. **Selection bias** arises when the chosen group differs from the group you want to describe. Results from these busy zones support planning for these zones. A citywide forecast would need coverage beyond them.

The counts file has one row per zone and UTC hour with at least one kept pickup. Compare each zone's rows with the elapsed hours `pd.date_range()` lists for the release window.

```python
assert not counts.duplicated(["pickup_zone_id", "target_hour_utc"]).any()
timezone = manifest["source_timezone"]
window_hours = pd.date_range(
    pd.Timestamp("2023-01-01", tz=timezone), pd.Timestamp("2023-07-01", tz=timezone),
    freq="h", inclusive="left",
)

coverage = counts.groupby("pickup_zone_id").agg(
    observed_hours=("target_hour_utc", "count"),
    first_hour_utc=("target_hour_utc", "min"),
    last_hour_utc=("target_hour_utc", "max"),
).reindex(selected_zones).reset_index()
coverage["observed_hours"] = coverage["observed_hours"].fillna(0).astype("int64")
coverage["expected_hours"] = len(window_hours)
coverage["missing_hours"] = coverage["expected_hours"] - coverage["observed_hours"]
coverage["coverage_pct"] = (100 * coverage["observed_hours"] / coverage["expected_hours"]).round(2)
display(coverage[[
    "pickup_zone_id", "expected_hours", "observed_hours", "missing_hours",
    "coverage_pct", "first_hour_utc", "last_hour_utc",
]])

by_zone = coverage.merge(zones, left_on="pickup_zone_id", right_on="LocationID").sort_values("missing_hours")
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(by_zone["Zone"], by_zone["missing_hours"])
ax.set_title("LaGuardia has 247 hours with no recorded pickups")
ax.set_xlabel("Hours without a counts row, January to June")
plt.tight_layout()
plt.show()
```

**Expect:** 4,343 expected hours per zone. Penn Station (186) has a positive count every hour. LaGuardia (138) has 247 hours without a counts row. The bar for LaGuardia is nearly six times the next one, Upper East Side North at 43. For Chicago beach weather, observed hours are the rows whose timestamp localizes to a valid time.

## 4. What do training-period counts look like?

Use only hours before local May 1. The counts file omits hours with zero recorded pickups, so this first distribution describes positive counts only.

Use `utils.figure_grid(1, 2)` to put the distribution beside one week of hourly counts. The panels are numbered from `axes[0]`. Give each panel its own title and units with `utils.label_panel`.

```python
training_counts = counts[counts["target_hour_utc"] < pd.Timestamp("2023-05-01", tz=timezone)].copy()
training_counts["hour_local"] = training_counts["target_hour_utc"].dt.tz_convert(timezone)
in_week = training_counts["hour_local"].between("2023-02-06", "2023-02-13", inclusive="left")
week = training_counts[in_week]

fig, axes = utils.figure_grid(1, 2)
axes[0].hist(training_counts["pickup_count"], bins=40)
utils.label_panel(axes[0], "Positive hourly pickup counts, 12 zones, before May 1",
                  "Recorded pickups in one zone-hour", "Zone-hours")
for zone_id, zone_name in [(132, "JFK Airport"), (161, "Midtown Center")]:
    one_zone = week[week["pickup_zone_id"] == zone_id]
    axes[1].plot(one_zone["hour_local"], one_zone["pickup_count"], label=zone_name)
utils.label_panel(axes[1], "One week of hourly pickups, February 6 to 12",
                  "New York time", "Recorded pickups")
axes[1].tick_params(axis="x", rotation=45)
axes[1].legend()
plt.tight_layout()
plt.savefig(output_dir / "01_release_exploration.png", dpi=150)
plt.show()
print("Training zone-hours:", len(training_counts), "| median count:", training_counts["pickup_count"].median())
```

**Expect:** 34,294 training zone-hours with at least one pickup and a median of 162 pickups. Midtown Center peaks at 599 on Thursday evening and JFK at 488 late Sunday.

## 5. Which sampled records have a usable key?

Providers supply the pickup times and zone IDs. **Measurement bias** is a systematic error in what gets recorded. A provider that routinely misses late-night trips could depress those counts even when every file passes its hash check.

Parse the New York wall-clock times and flag unreadable or ambiguous times, including clock times skipped at daylight saving. For the sample audit, flag trips filed outside their pickup month and trips outside the selected zones. The full counts use pickup time across all six files, so a trip filed a month late can still count. `np.select()` assigns the first applicable reason so each excluded record counts once.

```python
audit = events.copy()
audit["pickup_datetime_local"] = pd.to_datetime(
    audit["pickup_datetime_local"], errors="coerce"
).dt.tz_localize(
    timezone, ambiguous="NaT", nonexistent="NaT"
)
audit["observed_month"] = audit["pickup_datetime_local"].dt.strftime("%Y-%m")

valid_timestamp = audit["pickup_datetime_local"].notna()
month_matches_source = audit["observed_month"] == audit["source_month"]
zone_is_selected = audit["pickup_zone_id"].isin(selected_zones)

key_reasons = ["unusable local timestamp", "timestamp outside source month", "zone outside selected set"]
audit["exclusion_reason"] = np.select(
    [~valid_timestamp, ~month_matches_source, ~zone_is_selected],
    key_reasons,
    default="keep",
)
clean_events = audit[audit["exclusion_reason"] == "keep"].copy()
clean_events["pickup_hour_utc"] = clean_events["pickup_datetime_local"].dt.tz_convert("UTC").dt.floor("h")

display(pd.DataFrame({"rows": audit["exclusion_reason"].value_counts()}))
display(clean_events[["course_row_id", "pickup_datetime_local", "pickup_zone_id", "pickup_hour_utc"]].head(3))

assert len(clean_events) + (audit["exclusion_reason"] != "keep").sum() == len(events)
```

**Expect:** 13,342 sample rows retained and 16,658 excluded by the zone rule. Every sampled timestamp parses as a New York time within its source month. Kept rows gain `pickup_hour_utc`.

## 6. Which readings fall outside the course limits?

The manifest’s `value_rules` set the limits for this analysis. A trip could exceed 100 miles. Its distance would become missing under this rule, but the pickup still counts. Check which fields were present before numeric conversion so the audit includes unreadable entries and excludes existing gaps.

```python
value_columns = list(manifest["value_rules"])
missing_before = clean_events[value_columns].isna().sum()

value_changes = []
for column in value_columns:
    low = manifest["value_rules"][column]["valid_min"]
    high = manifest["value_rules"][column]["valid_max"]
    original = clean_events[column]
    values = pd.to_numeric(original, errors="coerce")
    in_range = values.between(low, high).fillna(False)
    broke_rule = original.notna() & ~in_range
    clean_events[column] = values.where(in_range)
    value_changes.append({
        "rule": f"{column} outside {low} to {high}",
        "affected_values": broke_rule.sum(),
        "result": "set_missing",
    })

display(pd.DataFrame(value_changes))
display(clean_events[value_columns].describe())
display(pd.DataFrame({"missing_before_rules": missing_before}))
assert len(clean_events) == 13_342
```

**Expect:** the passenger rule sets 246 recorded counts of 0 to missing and the distance rule changes 0 values. All 13,342 rows stay. Another 222 passenger counts were already missing, so no rule counts them.

## 7. What did each rule change?

The audit has one row per rule, including rules that changed nothing. Missingness is counted after the rules.

```python
key_changes = []
for reason in key_reasons:
    key_changes.append({
        "rule": reason,
        "affected_values": (audit["exclusion_reason"] == reason).sum(),
        "result": "rows_rejected",
    })
cleaning_audit = pd.DataFrame(key_changes + value_changes)
cleaning_audit.to_csv(output_dir / "01_cleaning_audit.csv", index=False)
display(cleaning_audit)

long = clean_events.melt(id_vars="source_month", value_vars=value_columns, var_name="column_name")
long["is_missing"] = long["value"].isna()
missingness = long.groupby(["source_month", "column_name"]).agg(
    missing_count=("is_missing", "sum"),
    missing_pct=("is_missing", "mean"),
).reset_index()
missingness["missing_pct"] = (100 * missingness["missing_pct"]).round(2)
missingness.to_csv(output_dir / "01_missingness.csv", index=False)
display(missingness)

passengers = missingness[missingness["column_name"] == "passenger_count"]
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(passengers["source_month"], passengers["missing_pct"])
ax.set_title("Passenger count is missing in 2.9 to 4.3 percent of kept rows each month")
ax.set_ylabel("Missing after the rules (%)")
plt.tight_layout()
plt.show()
```

**Expect:** five audit rows. The zone rule rejects 16,658 rows, the passenger rule sets 246 values missing, and the other three change 0. No distance is missing. Passenger count is missing in 64 January rows (2.89 percent) and 93 April rows (4.3 percent). The bars rise from January to April, then fall to 3.47 percent in June.

## 8. How do trip records become hourly counts?

Check one zone and day before using the full counts as the forecast target. The extract contains all trips in the January file for LaGuardia (138) on January 6, 2023. A complete day lets you check the hourly totals, including hours when no qualifying trips appear.

- **Count** the qualifying trips by zone and UTC hour with `.size()`.
- **Check** both directions with an outer merge. An hour present on only one side must fail the comparison.

```python
day_path = data_file("yellow_taxi_2023_01_06_laguardia_trips.parquet")
day_sha256 = "ea2c2c78d05b4a6532a2cb8ddac376df9b5499f667e1be52a96f7dcd69f036e5"
assert hashlib.sha256(day_path.read_bytes()).hexdigest() == day_sha256, "The LaGuardia extract changed"
day_trips = pd.read_parquet(day_path)
day_local = pd.to_datetime(day_trips["pickup_datetime_local"], errors="coerce").dt.tz_localize(
    timezone, ambiguous="NaT", nonexistent="NaT"
)
keep = (
    day_local.notna()
    & (day_local.dt.strftime("%Y-%m") == day_trips["source_month"])
    & day_trips["pickup_zone_id"].isin(selected_zones)
)
day_trips["pickup_hour_utc"] = day_local.dt.tz_convert("UTC").dt.floor("h")
trip_counts = (
    day_trips[keep].groupby(["pickup_zone_id", "pickup_hour_utc"]).size()
    .rename("trip_pickups").reset_index()
)

day_start = pd.Timestamp("2023-01-06", tz=timezone)
release_day = counts[
    (counts["pickup_zone_id"] == 138)
    & counts["target_hour_utc"].between(day_start, day_start + pd.Timedelta(days=1), inclusive="left")
]
compared = trip_counts.merge(
    release_day.rename(columns={"target_hour_utc": "pickup_hour_utc", "pickup_count": "release_pickups"}),
    on=["pickup_zone_id", "pickup_hour_utc"], how="outer", validate="one_to_one",
)
display(compared.head(5))
assert (compared["trip_pickups"] == compared["release_pickups"]).all(), "A trip count differs from the release"

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(compared["pickup_hour_utc"].dt.tz_convert(timezone).dt.hour, compared["trip_pickups"])
ax.set_xticks(range(0, 24, 3))
ax.set_title("LaGuardia, January 6: no pickups recorded at 02:00 or 03:00")
ax.set_xlabel("Pickup hour (New York)")
ax.set_ylabel("Pickups counted from trips")
plt.tight_layout()
plt.show()
print("Trips kept:", keep.sum(), "of", len(day_trips), "| hourly rows:", len(compared),
      "| release pickups in those rows:", compared["release_pickups"].sum())
```

**Expect:** five rows where `trip_pickups` equals `release_pickups`: 101, 22, 2, 3 and 1. No row exists for 07:00 or 08:00 UTC. Those hours are 02:00 and 03:00 in New York, where the chart has no bar. The tallest bar is 247 pickups at 19:00. Then `Trips kept: 2600 of 2600 | hourly rows: 22 | release pickups in those rows: 2600`.

All 22 totals match. The full counts measure recorded yellow taxi pickups. Unmet requests, rides on other services, and trips missing from provider records fall outside that measure.

For Chicago beach weather, a single key rule counts rows from other stations and ambiguous clock changes. Each of 13 sensor columns gets a rule, and solar readings from −20 up to but excluding 0 become 0.

### Can another analyst open the saved files?

```python
display(utils.check_files([
    "output/01_cleaning_audit.csv",
    "output/01_missingness.csv",
    "output/01_release_exploration.png",
]))
```

**Expect:** three rows marked `Readable`. The file check confirms the files open. The trip comparison above tests whether the counts agree.
