---
notion:
  title_line: "# Time Series Analysis: Temporal Data and Trends"
  role: lecture
  status: mapped
  page_id: "2a8d9fdd-1a1a-80ed-828d-e5feb58d5ed9"
  url: "https://app.notion.com/p/2a8d9fdd1a1a80ed828de5feb58d5ed9"
---

# Time Series Analysis: Temporal Data and Trends

See [BONUS.md](BONUS.md) for the optional extensions.

**Live notebooks in Colab:** [Demo 1](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/09/demo/demo1_ed_timestamps.ipynb) · [Demo 2](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/09/demo/demo2_telemetry_coverage.ipynb) · [Demo 3](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/09/demo/demo3_deterioration_cohort.ipynb)

**Run locally:**

```shell
curl -fsSL https://raw.githubusercontent.com/christopherseaman/datasci_217/main/09/demo/setup_demo.sh | sh
```

![xkcd 2048: Curve-Fitting. One scatter plot, twelve fitted curves, twelve different messages; not every pattern in a time series is meaningful.](media/xkcd_2048.png)

<callout icon="🧭" color="blue_bg">
	# This Lecture
	## Covers
	- **Dated data**: timestamps, Python `datetime`, the DatetimeIndex, and calendar slicing.
	- **Resampling and rolling windows**: time bins, missing readings, panels, per-patient grids, gap runs, and count and time windows.
	- **Time series visualization**: trend, seasonal cycles, and gaps at different timescales.
	- **Clocks and honest history**: UTC conversion, clock changes, past-only windows, and availability at prediction time.
	- **Readings**: McKinney, _Python for Data Analysis_ (3rd ed.) 9.2, 11.1 to 11.4, 11.6, and 11.7.
	## Enables
	- Parse text timestamps into a DatetimeIndex and select one day or week of readings.
	- Resample heart rates into daily means and count gap runs on a per-patient hourly grid.
	- Plot a 7-day rolling mean over raw daily readings in matplotlib.
	- Convert local clinic times to UTC and flag repeated or skipped clock times.
	- Build past-only features per patient with `groupby()`, `shift()`, and `rolling(..., closed='left')`.
</callout>

# Understanding Time Series Data

- **Time series**: one measurement repeated over time, such as an ICU heart rate every minute or a hospital's daily flu admissions.
- Timestamps put readings in order. The distance between two timestamps tells how much time passed.

![Tufte, _The Visual Display of Quantitative Information_, p. 74: Connecticut traffic deaths for 1955 and 1956 alone suggest a crackdown worked; the 1951 to 1959 series shows 1955 was the peak year.](media/tufte_vdqi_p74_traffic_deaths.png)

## Forms of Time

- **Timestamp**: one instant, such as the blood draw at `2024-03-01 08:15`.
- **Period**: a whole span, such as "March 2024" in a monthly report.
- **Elapsed time**: time since a starting point, such as hours since admission.

![One admission, three forms of time: the blood draw's timestamp 2024-03-01 08:15, the period March 2024 (shaded), and elapsed time, 12 hours since admission on February 29 at 20:15.](media/forms_of_time.png)

## Regular and Irregular Series

| Type | Spacing | Example |
| --- | --- | --- |
| **Regular** | A repeating rule (daily, hourly, monthly) | Daily patient temperature readings |
| **Irregular** | Variable intervals, recorded when something happens | Clinic visit dates |

An empty hour on an hourly monitor means a scheduled reading is missing. Two clinic visits can be days apart with no visit expected in between.

![Regular: an hourly monitor on January 5, 2024, with 14 of 24 readings and no rows 08:00 to 17:00. Irregular: one patient charted at 02:00, 03:30, 04:30, 08:00, and 09:00 UTC (the worldwide reference clock) on November 3, 1 to 3.5 hours apart.](media/regular_irregular.png)

# Ordering and Selecting Observations

A **datetime** represents a date and clock time. Subtract two datetimes to measure the interval between observations. Timestamps stored as text need **parsing** first. Python's `datetime` handles one value, and pandas can parse a whole column. **Formatting** turns a datetime back into text.

## Python datetime Module

### Reference Card: Python `datetime`

- `datetime(year, month, day, hour, minute)`: One date and time; hour and minute default to 0.
- `datetime.now()`: The computer clock's current date and time.
- `datetime.strptime(text, format)`: Parse text into a datetime ("string parse time").
- `dt.strftime(format)`: Format a datetime as text ("string format time").
- `timedelta(days=30)`: A duration (also `hours=`, `weeks=`) to add to a datetime. Subtracting two datetimes returns a `timedelta`; `.days` reads its whole days.
- Format codes: `%Y` four-digit year, `%m` month 01-12, `%d` day, `%H` 24-hour hour, `%M` minute, `%S` second, `%I` with `%p` 12-hour clock with AM/PM, `%B` full month name (`%b`: `Mar`), `%A` weekday name.

### Code Snippet: Python `datetime`

```python
from datetime import datetime, timedelta

lab_time = datetime.strptime("2023-12-25 14:30:00", "%Y-%m-%d %H:%M:%S")
print(lab_time.strftime("%B %d, %Y at %I:%M %p"))
print(lab_time + timedelta(days=30))  # 30-day follow-up
age = datetime(2024, 3, 1) - datetime(1990, 5, 15)
print(age.days)  # age in days on March 1, 2024
```

```text
December 25, 2023 at 02:30 PM
2024-01-24 14:30:00
12344
```

## pandas DatetimeIndex

`pd.to_datetime()` returns `datetime64` values, which sort by time rather than character by character.

![Four weights from 81.9 to 83.4 kg: as text, '3/9/2024' sorts last and the dates sit evenly spaced; after `pd.to_datetime()`, March 9 comes first and March 12 to 20 spans 8 days.](media/text_vs_datetime_axis.png)

- **`Timestamp`**: one value in the column.
- **`DatetimeIndex`**: timestamps as row labels, read by date selection, resampling, and time windows.
- **`.dt` accessor**: reaches a datetime _column's_ date methods, as `.str` does for text (Lecture 05): `s.dt.hour`. The index needs none: `df.index.hour`.

### Reference Card: Parsing and Indexing Dates

| Task | Code | Purpose and key arguments | Typical output |
| --- | --- | --- | --- |
| Parse | `pd.to_datetime(s, format='%Y-%m-%d %H:%M')` | Convert text; `format=` states the pattern in the `datetime` card's format codes; `errors='coerce'` turns bad values into `NaT` | `datetime64` Series |
| Index | `df.set_index('recorded_at').sort_index()` | Timestamps as row labels, in order | `DataFrame` with `DatetimeIndex` |
| Check | `df.index.is_monotonic_increasing` | `True` when the timestamps are in order (sorted); check before slicing | `True` / `False` |
| Parts | `df.index.month` or `s.dt.month`; also `.year`, `.hour`, `.dayofweek`, `.dayofyear`, `.day_name()` | Calendar parts from the index or a datetime column; `dayofweek` runs Monday `0` to Sunday `6`, `dayofyear` `1` to 365 (366 in a leap year) | Numbers (`int32`) or names |
| Round | `s.dt.floor('h')` | Round each time down to the hour (`'D'` for the day) | Series |
| Format | `s.dt.strftime('%Y%m%d%H')` | Write each time as text with `strftime` codes, such as `'2024030108'` for 08:00 on 1 March 2024 | Series of text |
| Duration | `pd.Timedelta(days=2)`, `pd.Timedelta(hours=6)` | pandas' `timedelta`; add it to or subtract it from a timestamp | `Timedelta` |
| Elapsed | `df['end'] - df['start']` | Time between two datetime columns, row by row, such as length of stay; `.dt.total_seconds() / 3600` gives hours and `.dt.days` whole days | `timedelta64` Series |

### Code Snippet: Text Column to DatetimeIndex

`vitals` contains the three readings below; `recorded_at` starts as text and `heart_rate` is in bpm.

```python
vitals['recorded_at'] = pd.to_datetime(vitals['recorded_at'], format='%Y-%m-%d %H:%M')
vitals = vitals.set_index('recorded_at').sort_index()
display(vitals)
print(vitals.index.hour)
```

| recorded_at | heart_rate |
| --- | --- |
| 2024-03-01 08:00:00 | 72 |
| 2024-03-01 20:00:00 | 76 |
| 2024-03-02 08:00:00 | 88 |

```text
Index([8, 20, 8], dtype='int32', name='recorded_at')
```

<callout icon="⚠️" color="yellow_bg">
	## Sort by time first
	A date slice on unsorted rows can raise `KeyError`. Use `sort_index()` first. For rows grouped by patient, a mask such as `df[(df['recorded_at'] >= '2024-03-01') & (df['recorded_at'] < '2024-03-08')]` selects dates in any order. The end is midnight at the start of the next day.
</callout>

![xkcd 2867: DateTime. T2 minus T1 looks like simple subtraction until time zones and clock changes, later in this lecture, get involved.](media/xkcd_2867.png)

## Selecting Rows by Date

With timestamps in order, one date can select every reading taken that day. **Partial-string indexing** lets `.loc` select a whole month with `'2024-03'` or a single minute with `'2024-03-01 08:00'`.

![Hourly heart rate, January 1 to 28, 2024: a `.loc` date range from January 15 to 17 selects all 72 hours of the three fever days, and `.loc` on January 5 selects that day's 14 rows, none from 08:00 to 17:00.](media/time_series_indexing.png)

### Reference Card: Calendar Selection

- `df.loc['2024-03']`: Every row in March 2024; `'2024'` selects the whole year
- `df.loc['2024-03-01':'2024-03-07']`: A date range, both endpoints included, like label slices
- `df.loc['2024-03-01 08:00']`: One timestamp
- `ts['2024-03']`: The same shortcut on a Series; `df['2024-03']` on a DataFrame looks for a _column_ and raises `KeyError`

### Code Snippet: Calendar Selection

`study_day`, a Series named `value`, numbers the dates of January and February 2024 from 1.

```python
print(study_day.loc['2024-02'].shape)  # leap year: 29 days
display(study_day.loc['2024-01-30':'2024-02-02'])
```

```text
(29,)
2024-01-30    30
2024-01-31    31
2024-02-01    32
2024-02-02    33
Freq: D, Name: value, dtype: int64
```

# Resampling Readings into Time Intervals

- Selecting one day keeps every observation that day. **Resampling** divides the timeline into intervals at a chosen **frequency**, such as one day or one hour.
- **Downsampling**: many readings combined into fewer, longer **bins** (consecutive periods, such as each hour).
- **Upsampling**: readings spread over more, shorter slots, most of which start empty.

![Downsampling: 91 daily home weights (gray) become 3 month-end means, 82.02, 82.00, and 82.34 kg, each labeled with its month's last day; March's mean barely shows the 84.4 kg peak.](media/resampling_example.png)

## Date Ranges and Frequencies

A frequency **alias** names a repeating rule. For an hourly monitor, `pd.date_range(start, end, freq='h')` gives the expected recording times: a **grid**, one row per time step with or without a reading. The same `'h'` defines hourly reporting bins.

![`pd.date_range('2024-01-01', '2024-03-31', freq=...)`: `W-MON` gives 13 Mondays from January 1, `MS` the first of each month, and `ME` each month's last day, including February 29.](media/date_range_aliases.png)

### Reference Card: Frequency Aliases

| Alias | Meaning | Health example | Older alias (pandas 3 raises `ValueError`) |
| --- | --- | --- | --- |
| `'min'`, `'15min'` | Minutes | Bedside monitor | `'T'` |
| `'h'`, `'2h'` | Hours | Hourly vitals | `'H'` |
| `'D'` | Calendar days | Daily symptom diary | |
| `'W'` / `'W-MON'` | Every Sunday / every Monday (weeks end on that day) | Weekly check-in | |
| `'MS'` / `'ME'` | Month start / month end | Monthly lab draw / monthly report | `'M'` |

- `pd.date_range(start, end, freq='h')`: Every hour from `start` to `end` as a DatetimeIndex; `periods=3` in place of `end` sets the number of rows. `inclusive='left'` leaves out `end`.
- `ts.index.diff().value_counts()`: Each spacing between consecutive rows and how many times it occurs.

### Code Snippet: An Hourly Grid

```python
print(pd.date_range('2024-01-01 08:00', periods=3, freq='h'))
```

```text
DatetimeIndex(['2024-01-01 08:00:00', '2024-01-01 09:00:00',
               '2024-01-01 10:00:00'],
              dtype='datetime64[us]', freq='h')
```

### Code Snippet: Spacing Check

`arrivals` holds four weeks of hourly emergency department (ED) arrival counts, with no rows during a 6-hour outage.

```python
display(arrivals.index.diff().value_counts())
```

| | count |
| --- | --- |
| 0 days 01:00:00 | 664 |
| 0 days 07:00:00 | 1 |

`index.diff()` gives the time since the previous row. A regular series shows one spacing; here the seven-hour interval spans six missing hours.

## How Many Readings Support Each Mean?

`resample()` works like `groupby()`: it groups readings into separate time intervals. Pair the mean with a count. On January 5 the hourly monitor's daily mean represents only 14 of 24 scheduled readings.

![`resample('D').count()` on an hourly monitor, January 1 to 28, 2024: 24 readings on 27 days and 14 on January 5, when it was unplugged for 10 hours.](media/daily_reading_counts.png)

### Reference Card: Resampling Aggregations

- `ts.resample('h').mean()`: Hourly means, labeled with the start of each hour
- `ts.resample('D').mean()`: Daily means, labeled with the date; also `.sum()`, `.max()`, `.min()`, `.std()`
- `ts.resample('W').mean()`: Weekly means, labeled with each week's ending Sunday
- `ts.resample('ME').mean()`: Monthly means, labeled with the month's last day
- `ts.resample('D').count()`: Non-missing readings per bin; a zero means no measured values
- `ts.resample('D').agg(['mean', 'std', 'min', 'max'])`: Multiple aggregations
- `df.resample('W').agg({'temperature': ['mean', 'std'], 'heart_rate': 'mean'})`: Different summaries per column; `df.resample('ME').mean()` on a table with a text column raises `TypeError`

### Code Snippet: Weekly Summaries

`heart_rate` holds one reading per day from Sunday, January 1 through Sunday, January 8.

```python
display(heart_rate.resample('W').agg(['mean', 'count']).round(1))
```

|  | mean | count |
| --- | --- | --- |
| 2023-01-01 | 72.0 | 1 |
| 2023-01-08 | 75.9 | 7 |

`count` shows the first weekly mean describes one day and the second seven.

## How Resampling Draws Bins

The first weekly bin above holds one day because weeks end on Sunday. Two arguments control bin edges:

- `closed`: which edge belongs to the bin; `'left'` puts a 10:00 reading in the 10:00-12:00 bin.
- `label`: which edge names the bin in the output.

![`resample('2h')` on March 1, 2024: each bin includes its left edge and excludes its right, so 10:00 opens the second bin; the means are 72.3 (3 readings, labeled 08:00) and 79.0 (2 readings, labeled 10:00).](media/resample_bins_2h.png)

### Reference Card: Bin Edges

- `ts.resample('2h', closed='left', label='left')`: Each bin includes and is named by its start; the default for clock frequencies (`'min'`, `'h'`, `'D'`) and start-anchored ones (`'MS'`).
- `ts.resample('W', closed='right', label='right')`: Each bin includes and is named by its end; the default for end-anchored frequencies (`'W'`, `'ME'`).

### Code Snippet: Bin Boundaries

`readings` holds the figure's five March 1, 2024 readings, with a DatetimeIndex.

```python
display(readings.resample('2h').agg(['mean', 'count']))
```

|  | mean | count |
| --- | --- | --- |
| 2024-03-01 08:00:00 | 72.333333 | 3 |
| 2024-03-01 10:00:00 | 79.000000 | 2 |

![xkcd 1985: Meteorologist. Five hourly 20% chances of rain do not say how likely rain is this afternoon; a longer bin needs an aggregation that answers the question being asked.](media/xkcd_1985.png)

## Missing Readings in a Bin

A low count can mean missing values in recorded rows or missing rows on the schedule. Compare the reading count with the row count:

- **Partly missing bin**: the summary uses the readings that remain, so one reading can stand for the whole hour.
- **All-missing or empty bin**: `.mean()` is `NaN`, but `.sum()` is `0`, a true total for unscheduled visits and a false one on a scheduled monitor.

### Reference Card: Missing Readings in a Bin

- `ts.resample('h').size()`: Rows per bin, missing or not; `size` above `count` means blank readings, and `size` of `0` means no rows at all.
- `ts.resample('h').sum(min_count=1)`: `NaN` in place of `0` for a bin with no readings.

### Code Snippet: Partial, Missing, and Empty Bins

`hr` holds half-hourly heart rates on March 1, 2024: 70 and 74 in the 08:00 hour, 80 and `NaN` in the 09:00 hour, two `NaN` in the 10:00 hour, no rows in the 11:00 hour, and 76 at 12:00.

```python
display(hr.resample('h').agg(['mean', 'sum', 'count', 'size']))
```

|  | mean | sum | count | size |
| --- | --- | --- | --- | --- |
| 2024-03-01 08:00:00 | 72.0 | 144.0 | 2 | 2 |
| 2024-03-01 09:00:00 | 80.0 | 80.0 | 1 | 2 |
| 2024-03-01 10:00:00 | NaN | 0.0 | 0 | 2 |
| 2024-03-01 11:00:00 | NaN | 0.0 | 0 | 0 |
| 2024-03-01 12:00:00 | 76.0 | 76.0 | 1 | 1 |

## Upsampling: Filling a Finer Grid

The 11:00 hour above has no rows. `asfreq()` lays a series onto a grid without combining observations: values exactly on the grid stay, and every other slot, like that hour, is `NaN` until `ffill()` or `interpolate()` fills it.

![Six temperatures charted every 4 hours on January 15, 2024, on an hourly grid: `asfreq()` leaves 15 of 21 slots NaN, `ffill(limit=2)` leaves 5, and `interpolate()` fills all 21 with straight lines.](media/charted_temp_upsampling.png)

### Reference Card: Upsampling

- `ts.resample('h').asfreq()`: A finer grid; new slots are `NaN`.
- `ts.resample('h').ffill(limit=2)`: Carry the last reading forward at most 2 slots (**last observation carried forward**, LOCF); without `limit`, one stale value fills any gap.
- `ts.resample('h').interpolate()`: Straight-line fill between known readings.

Filled values are estimates; flag them or keep the original column. Interpolation uses the later endpoint: the 09:00 estimate below needs the 11:00 reading, so an alert running at 09:00 cannot use it.

### Code Snippet: Upsampling Choices

`pulse` records 70.0 and 76.0 bpm (floats) at 08:00 and 11:00 on March 1, 2024, with a DatetimeIndex.

```python
display(pd.DataFrame({
    'asfreq': pulse.resample('h').asfreq(),
    'ffill': pulse.resample('h').ffill(),
    'interpolate': pulse.resample('h').interpolate(),
}))
```

|  | asfreq | ffill | interpolate |
| --- | --- | --- | --- |
| 2024-03-01 08:00:00 | 70.0 | 70.0 | 70.0 |
| 2024-03-01 09:00:00 | NaN | 70.0 | 72.0 |
| 2024-03-01 10:00:00 | NaN | 70.0 | 74.0 |
| 2024-03-01 11:00:00 | 76.0 | 76.0 | 76.0 |

![xkcd 2316: Hair Growth Rate. The same monthly total fits steady growth or one five-foot hair on the hour; an upsampled grid fills slots nobody observed, so its filled values are guesses.](media/xkcd_2316.png)

## Resampling Each Patient Separately

- **Panel**: one history per **entity** (a patient, sensor, or site) stacked in one table with an entity column such as `patient_id`; most calculations run per entity with `groupby()`.
- **Grain**: what one row represents, stated before computing anything: "one heart-rate reading for one patient at one time."

![A panel: three patients' charted heart rates on November 3, 2024, one line per patient_id; P01 rises from 88 to 118 bpm, P02 stays near 70, and P03 falls from 104 to 92.](media/icu_panel_hr_utc.png)

**Grouped resampling** bins each patient's readings separately (split-apply-combine), so no bin mixes patients.

![Two-hour bins on March 1, 2024: P1's means are 73.5 and 80.0 bpm and P2's 90.0 and 94.0; the whole-table means, 79.0 and 87.0, fall between the patients and describe neither.](media/per_patient_bins.png)

### Reference Card: Grouped Resampling

**Task:**

- Check that readings sit on the hour
    - `df['recorded_at'].eq(df['recorded_at'].dt.floor('h')).all()`
    - Result: `True` only if every reading is exactly on the hour; a grid drops the rest
- Check for repeated keys
    - `df.duplicated(['patient_id', 'recorded_at']).sum()`
    - Result: `0` means one row per slot; otherwise average each key first with `df.groupby(['patient_id', 'recorded_at'], as_index=False)['heart_rate'].mean()`
- Mark real rows
    - `df['source_row'] = 1`
    - Result: Grid-created rows get `NaN` there, so `grid['source_row'].isna()` separates them from real readings with a missing value
- Group by patient
    - `per_patient = df.set_index('recorded_at').groupby('patient_id')`
    - Result: Each patient's rows, indexed by time
- Summarize bins
    - `per_patient['heart_rate'].resample('2h').agg(['mean', 'count'])`
    - Result: One row per patient per bin, with a `(patient_id, recorded_at)` MultiIndex
- Name the summaries
    - `per_patient.resample('2h').agg(mean_hr=('heart_rate', 'mean'), n_rows=('source_row', 'count'))`
    - Result: `(column, function)` pairs; `count` skips missing values, so counting `source_row` includes readings with no heart rate
- Flatten
    - `.reset_index()`
    - Result: `patient_id` and `recorded_at` as ordinary columns
- Build a grid
    - `per_patient[['heart_rate', 'source_row']].resample('h').asfreq()`
    - Result: Each patient's hourly grid, first reading's hour to last; empty hours are `NaN`

### Code Snippet: Hourly Grid per Patient

`vitals` has datetime `recorded_at` on March 1, 2024: P1 has 72 bpm at 08:00 and a row with no heart rate at 11:00; P2 has 90 and 94 at 09:00 and 10:00.

```python
vitals['source_row'] = 1
per_patient = vitals.set_index('recorded_at').groupby('patient_id')
grid = per_patient[['heart_rate', 'source_row']].resample('h').asfreq().reset_index()
grid['grid_created'] = grid['source_row'].isna()
grid['value_missing'] = grid['source_row'].notna() & grid['heart_rate'].isna()
display(grid.drop(columns='source_row'))
```

|  | patient_id | recorded_at | heart_rate | grid_created | value_missing |
| --- | --- | --- | --- | --- | --- |
| 0 | P1 | 2024-03-01 08:00:00 | 72.0 | False | False |
| 1 | P1 | 2024-03-01 09:00:00 | NaN | True | False |
| 2 | P1 | 2024-03-01 10:00:00 | NaN | True | False |
| 3 | P1 | 2024-03-01 11:00:00 | NaN | False | True |
| 4 | P2 | 2024-03-01 09:00:00 | 90.0 | False | False |
| 5 | P2 | 2024-03-01 10:00:00 | 94.0 | False | False |

P1's three `NaN` rows look alike. `grid_created` marks 09:00 and 10:00, a `size` of `0`; `value_missing` marks 11:00, a `size` above `count`.

## Gap Runs

A **gap run** is a stretch of consecutive empty slots on one patient's grid. The running count of observed rows stays flat across the gap, giving its hours the same number.

![`cumsum()` of `source_observed` stays flat through each gap: P1 has runs of 2 and 3 hours (run_id 1 and 2), and P2 has one 1-hour run (run_id 2).](media/gap_run_tiles.png)

### Reference Card: Gap Runs

**Task:**

- Flag real rows
    - `df['source_observed'] = ~df['grid_created']`
    - Result: `True` for real rows, even with a missing value; for readings off the hour, use `hourly['n_rows'] > 0` on a grouped `resample('h')` count
- Number the runs
    - `df['run_id'] = df.groupby('patient_id')['source_observed'].cumsum()`
    - Result: Running count of each patient's real readings (`cumsum()` counts `True` as 1)
- Measure each gap run
    - `df[~df['source_observed']].groupby(['patient_id', 'run_id']).size()`
    - Result: Each gap run's length in hours; count the runs and take their `max()` per patient

### Code Snippet: Count Gap Runs per Patient

`hours` holds the hourly slots in the gap diagram, in order within each patient. P1 has two gaps, lasting two and three hours. P2 has one missing hour.

```python
hours['run_id'] = hours.groupby('patient_id')['source_observed'].cumsum()
gaps = hours[~hours['source_observed']]
runs = gaps.groupby(['patient_id', 'run_id']).size().rename('gap_hours').reset_index()
display(runs)
display(runs.groupby('patient_id')['gap_hours'].agg(['count', 'max']))
```

|  | patient_id | run_id | gap_hours |
| --- | --- | --- | --- |
| 0 | P1 | 1 | 2 |
| 1 | P1 | 2 | 3 |
| 2 | P2 | 2 | 1 |

| patient_id | count | max |
| --- | --- | --- |
| P1 | 2 | 3 |
| P2 | 1 | 1 |

A patient with no gaps has no rows in `runs`; report 0 runs for them.

# LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/09/demo/demo1_ed_timestamps.ipynb)

# Rolling Window Operations

A weekly bin gives one mean per calendar week. A **rolling window** moves the interval along the series, giving a mean at each reading. With irregular readings or a gap run, the last two rows can span minutes or days.

![xkcd 605: Extrapolating. Two readings make a line, not a trend; a rolling mean over several readings is steadier than any single change.](media/xkcd_605.png)

## Count Windows and Time Windows

![At 11:00, `rolling(2)` averages 08:00's 145 with 130 to get 137.5, three hours apart; `rolling('2h')` covers the readings after 09:00 up to 11:00 and finds only 130.](media/count_vs_time_window.png)

### Reference Card: Rolling Windows

- `ts.rolling(window=5)`: A **count window**, **trailing** by default: the current row and the 4 before it, however far apart; needs an aggregation, like `resample()`
- `ts.rolling(window=5).mean()`, `.std()`, `.sum()`, `.min()`, `.max()`: One value per row; `NaN` unless the window has 5 nonmissing readings, as in the first 4 rows
- `ts.rolling('7D').mean()`: A **time window**: the readings in the 7 days ending at each row, for irregular data such as clinic visits; needs a sorted DatetimeIndex; starts at one nonmissing reading
- `ts.rolling('2h', closed='left').mean()`: A past-only time window: at 11:00 it covers 09:00 up to but excluding 11:00
- `ts.rolling(window=7, min_periods=3).mean()`: Start once the window holds 3 readings, not all 7

### Code Snippet: Count Window vs Time Window

`glucose` contains the four readings below, in mg/dL, with a sorted DatetimeIndex.

```python
compare = pd.DataFrame({
    'glucose': glucose,
    'last_2_readings': glucose.rolling(2).mean(),
    'last_2_hours': glucose.rolling('2h').mean(),
})
display(compare)
```

|  | glucose | last_2_readings | last_2_hours |
| --- | --- | --- | --- |
| 2024-03-01 07:00:00 | 110 | NaN | 110.0 |
| 2024-03-01 08:00:00 | 145 | 127.5 | 127.5 |
| 2024-03-01 11:00:00 | 130 | 137.5 | 130.0 |
| 2024-03-01 11:30:00 | 180 | 155.0 | 155.0 |

## Trailing and Centered Windows

![Daily heart rate (gray) with seven-day trailing (blue) and centered (dashed) means around the January 15 to 17 fever: the centered mean rises from January 12 and holds near 84.5 bpm January 14 to 18; the trailing mean reaches that level January 17 and holds it through January 21.](media/daily_hr_rolling.png)

### Reference Card: Window Position

- `ts.rolling(window=7, center=True).mean()`: A **centered window**: 3 rows before, the current row, and 3 after; the mean is centered on the event, but it reads later rows, so it starts rising 3 rows early; it describes a finished series and never feeds an alert

# Reading Patterns at Different Timescales

Window length or bin width sets the **timescale** a plot shows: the seven-day trailing mean above reached its high two days after the fever began and held it four days after the fever ended. Draw the observations beneath their rolling mean so brief spikes remain visible. Break the line at missing intervals and label each axis with its unit.

![Tufte, _The Visual Display of Quantitative Information_, p. 30: New York City's weather for 1980 shows 1,888 numbers, daily highs and lows against the normal range plus monthly precipitation and daily humidity.](media/tufte_vdqi_p30_nyc_weather.jpg)

## Trend, Seasonality, and Noise

- **Trend** is a lasting change in level. A rolling mean makes a gradual rise easier to see.
- **Seasonality** is a repeating pattern. Comparing the same hour, weekday, or month across cycles reveals when demand regularly peaks.
- **Noise** is the scatter around those patterns. A longer average smooths that scatter but can also hide a short event.

![A year of daily clinic visits is the sum of a trend rising from 100 to 120, a seasonal cycle of plus or minus 10 that peaks in January, and noise of a few visits a day.](media/series_components.png)

## Plotting Readings with Their Rolling Mean

![Daily influenza-like illness visits (gray) with the 30-day rolling mean (blue): smoother, and about two weeks behind, so it sits above the readings while visits fall and below them while they rise](media/viz_ili_rolling.png)

![Bar chart of mean daily visits for each calendar month, highest in January and lowest in July](media/viz_ili_monthly.png)

![Daily flu-like illness visits, December 2022 to March 2023: as reported, the line bridges the February 1 to 14 outage; after `asfreq('D')`, the 14 missing days become NaN and the line breaks.](media/ili_outage_gap.png)

### Reference Card: Time Series Plotting

- `ts.plot()`: Line plot with the DatetimeIndex on the x-axis; returns the `Axes` (`ax = ts.plot()`)
- `ts.plot(figsize=(12, 6), title='Title', marker='o')`: Figure size, title, and a marker at each reading
- `ts.asfreq('D').plot()`: `NaN` for missing days, so the line breaks at gaps; `ts.resample('D').asfreq()` keeps only readings stamped exactly at midnight.
- `ts.groupby(ts.index.month).mean().plot(kind='bar', ax=ax)`: Seasonal bars, drawn on a new `fig, ax = plt.subplots()`; bars on the dated line's Axes raise `AttributeError` or overwrite its date axis.
- `ax.axhline(98.6, linestyle='--', label='Normal')`: Horizontal reference line for a clinical threshold
- `ax.fill_between(ts.index, mean - std, mean + std, alpha=0.2)`: Shade one rolling standard deviation around the rolling mean; `alpha` keeps the lines visible

### Code Snippet: Time-Series Plotting

`ts` is a clinic's year of daily influenza-like illness visits, with a DatetimeIndex.

```python
ax = ts.plot(alpha=0.5, label='Daily', color='gray')
ts.rolling(window=30).mean().plot(ax=ax, linewidth=2, label='30-Day Rolling Mean', color='blue')
ax.set(title='Influenza-like Illness Visits with Rolling Mean', xlabel='Date', ylabel='Visits per day')
ax.legend()
plt.show()
```

## Exploring a Time Series (EDA)

![Four weeks of hourly ED arrivals: hourly spacing with one 6-hour gap and a flat daily level; arrivals peak at midday and on Mondays.](media/time_series_eda.png)

In the ED arrivals plot, the daily mean stays level even though arrivals rise and fall within each day:

- **Spacing and gaps**: `index.diff()` finds one seven-hour jump; `asfreq('h').isna().sum()` counts six missing hours.
- **Level and trend**: daily means (`resample('D').mean()`) reveal whether the level drifts over the four weeks.
- **Hour and weekday profiles**: averaging by hour reveals the midday peak. Averaging by weekday reveals the Monday peak.

### Reference Card: Time Series EDA

- `by_hour = s.groupby(s.index.hour).mean()`: Average at each hour. For weekday profiles, group by `s.index.dayofweek` (Monday `0`).
- `by_hour.idxmin()` and `by_hour.idxmax()`: Clock hours with the lowest and highest averages.

### Code Snippet: Hour Profile

`arrivals` holds hourly ED arrival counts for four weeks of March 2024, with a DatetimeIndex.

```python
by_hour = arrivals.groupby(arrivals.index.hour).mean()
print("Busiest hour:", by_hour.idxmax(), "Mean arrivals:", round(by_hour.max(), 1))
```

```text
Busiest hour: 11 Mean arrivals: 13.8
```

![xkcd 2023: Y-Axis. Readers now check where the axis starts, so the graph bends the gridlines instead; label the axes and let the readings, not the drawing, carry the trend.](media/xkcd_2023.png)

# LIVE DEMO!

[Open Demo 2 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/09/demo/demo2_telemetry_coverage.ipynb)

# Time Zone Handling

- **Time zone**: a region's rule for turning an instant into a **wall-clock** reading (what a local clock shows), including when **daylight saving time** shifts the clocks an hour in spring and fall.
- A window ending at 09:00 in New York must exclude Chicago's 08:30 visit that day. The Chicago visit happens half an hour later. A shared clock puts both visits in order.

## Putting Local Times on a Shared Clock

- A **naive** timestamp is a clock reading with no zone, like `2024-03-09 09:00`; pandas cannot tell which instant it means.
- An **aware** timestamp carries a zone or UTC offset, like `2024-03-09 09:00-05:00`, so it pins down one instant.
- **UTC** (Coordinated Universal Time) has no daylight saving time, so it is safe for storing and ordering data.

![Four clinic visits on March 15, 2024: by local clock reading, Chicago's 08:30 (CH-01) comes first; in UTC, New York's 09:00 (NY-01, 13:00 UTC) is first and CH-01 (13:30 UTC) second.](media/two_clinics_utc.png)

### Reference Card: Time Zones

- `ts.tz_localize('America/New_York')`: Attach the recording zone, by its region/city name, to a naive DatetimeIndex; clock times are unchanged.
- `ts.tz_convert('UTC')`: Show aware timestamps in another zone; instants are unchanged. Raises `TypeError` on naive data.
- `df['t'].dt.tz_localize(...)` and `.dt.tz_convert(...)`: The same operations on a datetime column.
- `ts.index.tz` / `s.dt.tz`: The attached zone; `None` means naive.
- `ax.set(xlabel='Time (UTC)')`: Name the zone on a plot's time axis.
- `pd.to_datetime(text, utc=True)`: Parse text that has an offset or is known UTC to aware UTC values.
- `pd.Timestamp('2024-03-09 14:00', tz='UTC')`, `pd.date_range(..., tz='UTC')`: Build aware timestamps and ranges directly.
- `df['t_utc'] < pd.Timestamp('2024-01-01', tz='America/New_York')`: Give a cutoff a `tz`: the column's, or the local zone for a local-midnight cutoff; pandas compares instants (05:00 UTC here). A naive `Timestamp` here or in a subtraction raises `TypeError`.

### Code Snippet: Local Clinic Times to UTC

`clinic`, a Series named `value`, holds 120 and 118 at naive New York times: 09:00 on March 9 and 11, 2024.

```python
aware = clinic.tz_localize('America/New_York')
display(aware)
display(aware.tz_convert('UTC'))
```

```text
2024-03-09 09:00:00-05:00    120
2024-03-11 09:00:00-04:00    118
Name: value, dtype: int64
2024-03-09 14:00:00+00:00    120
2024-03-11 13:00:00+00:00    118
Name: value, dtype: int64
```

New York's clocks moved forward on March 10, so its UTC offset goes from -05:00 (five hours behind) to -04:00.

<callout icon="⚠️" color="yellow_bg">
	## Localize in the recording zone
	Localizing these New York readings as `'UTC'` raises no error but shifts each instant 4 or 5 hours. Store in UTC; convert to the reporting zone before `resample('D')` or any grouping by local day: a UTC-binned census starts each New York day at 19:00 or 20:00 the evening before.
</callout>

![xkcd 1799: Bad Map Projection: Time Zones. Each country is redrawn where its clocks say it should be; a wall-clock reading alone does not pin down where, or when, something happened.](media/xkcd_1799.png)

## Clock Changes: Repeated and Skipped Times

- **Nonexistent**: on spring-forward night (March 10, 2024 in New York), clocks jump from 02:00 to 03:00, so 02:30 never happens.
- **Ambiguous**: on fall-back night (November 3, 2024), clocks return from 02:00 to 01:00, so 01:30 happens twice.

![New York clock against UTC: on March 10, 2024 the clock skips 02:00 to 03:00, so 02:30 meets no instant; on November 3 it repeats 01:00 to 02:00, so 01:30 meets two (05:30 and 06:30 UTC); both become NaT.](media/ny_clock_changes_2024.png)

### Reference Card: Daylight-Saving Arguments

- `s.dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT')`: Repeated and skipped clock times become `NaT`; without them they raise `ValueError`.
- `aware.isna().sum()`: Count the readings set aside; report it before dropping them.

### Code Snippet: Flag Clock-Change Timestamps

`local` holds naive New York timestamps: March 10, 2024 at 01:00 and 02:30, and November 3 at 01:30 and 03:00.

```python
aware = local.dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT')
display(aware.dt.tz_convert('UTC'))
print("Set aside:", aware.isna().sum())
```

```text
0   2024-03-10 06:00:00+00:00
1                         NaT
2                         NaT
3   2024-11-03 08:00:00+00:00
dtype: datetime64[us, UTC]
Set aside: 2
```

_Time series analysis is 90% datetime wrangling, 5% actual analysis, and 5% swearing at time zone conversions._

# Entity-Aware Features and Past-Only Windows

A **feature** is an input to a risk score or alert rule. The centered fever curve starts rising three days before the fever because its average includes later readings. At **prediction time**, when the score runs, those readings are still unknown.

A **past-only feature** uses earlier observations from the same patient, compared with prediction time on the shared UTC clock. Including information unavailable when the score runs causes **future leakage**, which can inflate measured performance.

## Shifting and Lagging

- **Shifting**: sliding values down or up the rows while the dates stay in place.
- **Lag**: an earlier row's value, such as the last visit's blood pressure; a **lead** is a later row's.

![Daily weights, March 6 to 14, 2024: `shift(1)` (lag) moves each value one row later and `shift(-1)` (lead) one row earlier; `diff()`, today minus the lag, crosses the 1.0 kg alert line only on March 10, at +1.3 kg.](media/shifting_lagging.png)

Shifting counts rows, not time: with irregular clinic visits, the "previous" reading can be one or four weeks back.

### Reference Card: Lagged Features

- `ts.shift(1)`: Lag: the previous row's value; the first row becomes `NaN`
- `ts.shift(-1)`: Lead: the next row's value; the last row becomes `NaN`
- `ts.diff()`: Current value minus the previous row's
- `ts.shift(1, freq='D')`: Moves the timestamps one day later, values unchanged, with no `NaN`; lines up "yesterday's value" by date, not by row

### Code Snippet: Lagged Features

`weight` contains the three daily weights below, in kg.

```python
weight['lag_1'] = weight['weight'].shift(1)
weight['lead_1'] = weight['weight'].shift(-1)
weight['diff'] = weight['weight'].diff()
display(weight)
```

|  | weight | lag_1 | lead_1 | diff |
| --- | --- | --- | --- | --- |
| 2023-01-01 | 70.5 | NaN | 70.8 | NaN |
| 2023-01-02 | 70.8 | 70.5 | 70.2 | 0.3 |
| 2023-01-03 | 70.2 | 70.8 | NaN | -0.6 |

## Grouped Lags and Past-Only Windows

In a panel, a plain `shift(1)` runs down the whole stacked column, across patients; grouping by `patient_id` keeps each shift inside one patient's history.

![Six readings on March 1, 2024: grouped `shift(1)` (green) stays inside each patient, plain `shift(1)` hands P1's 11:30 reading of 95 to P2's first row, and `rolling('2h', closed='left')` at P1's 11:30 finds no reading from 09:30, so NaN.](media/grouped_shift_leak.png)

Sort by patient and time first: `shift()` reads row order, so on unsorted rows a "previous" reading can be a later one.

### Reference Card: Past-Only Panel Features

`hr = df.groupby('patient_id')['heart_rate']`

**Task:**

- Order each history
    - `df.sort_values(['patient_id', 'recorded_at'])`
    - Result: Patients together, oldest reading first; do this before building `hr`
- Previous value
    - `hr.shift(1)`
    - Result: Same-patient previous reading; `NaN` on each patient's first row
- Next value (the one a score predicts)
    - `hr.shift(-1)`
    - Result: Same-patient next reading; never use this later value as a current feature
- Change
    - `hr.diff()`
    - Result: Current minus previous, same patient
- Mean of previous n readings
    - `hr.transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())`
    - Result: Excludes the current row; aligned to the original rows
- Mean over previous 2 hours
    - `df.set_index('recorded_at').groupby('patient_id')['heart_rate'].rolling('2h', closed='left').mean()`
    - Result: `closed='left'` excludes the current time; `reset_index()`, then `merge(..., validate='one_to_one')` it back

### Code Snippet: Grouped Past-Only Features

`vitals` has the figure's six readings, with datetime `recorded_at` values.

```python
vitals = vitals.sort_values(['patient_id', 'recorded_at'])
hr = vitals.groupby('patient_id')['heart_rate']
vitals['previous_hr'] = hr.shift(1)
vitals['mean_prev_2'] = hr.transform(lambda s: s.shift(1).rolling(2, min_periods=1).mean())
display(vitals)
```

|  | patient_id | recorded_at | heart_rate | previous_hr | mean_prev_2 |
| --- | --- | --- | --- | --- | --- |
| 0 | P1 | 2024-03-01 08:00:00 | 72 | NaN | NaN |
| 1 | P1 | 2024-03-01 09:00:00 | 80 | 72.0 | 72.0 |
| 2 | P1 | 2024-03-01 11:30:00 | 95 | 80.0 | 76.0 |
| 3 | P2 | 2024-03-01 09:00:00 | 88 | NaN | NaN |
| 4 | P2 | 2024-03-01 10:00:00 | 86 | 88.0 | 88.0 |
| 5 | P2 | 2024-03-01 11:00:00 | 84 | 86.0 | 87.0 |

At 11:30, P1's previous two readings average 76 bpm. Both are older than two hours, so a window limited to the preceding two hours is empty.

![xkcd 2289: Scenario 4. The fourth scenario's curve bends back in time; a feature that reads rows from after the prediction time is the same kind of time travel.](media/xkcd_2289.png)

## Availability at Prediction Time

- **Who gets scored?** Start with the patients on the unit at the prediction time. A patient whose monitor has gone silent still belongs on that list.
- **Available feature**: all its inputs have been reported by the prediction time. A lab drawn at 10:30 can still be pending at 11:00.
- **Chronological holdout**: choose a rule using outcomes already known by a single cutoff date, then test it on later predictions. The same patient can contribute readings on both sides.

![Prediction time 11:00 on March 1, 2024: lactate (resulted 08:45) and troponin (10:50) are available, creatinine (resulted 11:15) is not; with the holdout cutoff drawn at the same 11:00 to share an axis, 4 vitals are `earlier` and 2, including P2's 11:00, are `later_holdout`.](media/lab_availability_timeline.png)

### Reference Card: Availability and Chronological Blocks

- `labs['resulted_at'] <= prediction_time`: `True` where the value was known at prediction time; a missing `resulted_at` (`NaT`) compares `False`.
- `np.where(df['recorded_at'] < cutoff, 'earlier', 'later_holdout')`: `earlier` before the cutoff, `later_holdout` from it on; `<` puts a reading exactly at the cutoff, such as P2's 11:00 above, in the holdout.

### Code Snippet: Recorded Is Not Available

`labs` has the three tests below, with datetime collection and reporting columns.

```python
prediction_time = pd.Timestamp('2024-03-01 11:00')
labs['available'] = labs['resulted_at'] <= prediction_time
labs['turnaround_h'] = ((labs['resulted_at'] - labs['collected_at']).dt.total_seconds() / 3600).round(2)
display(labs)
```

|  | test | collected_at | resulted_at | available | turnaround_h |
| --- | --- | --- | --- | --- | --- |
| 0 | lactate | 2024-03-01 08:00:00 | 2024-03-01 08:45:00 | True | 0.75 |
| 1 | creatinine | 2024-03-01 09:30:00 | 2024-03-01 11:15:00 | False | 1.75 |
| 2 | troponin | 2024-03-01 10:30:00 | 2024-03-01 10:50:00 | True | 0.33 |

# LIVE DEMO!

[Open Demo 3 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_217/blob/main/09/demo/demo3_deterioration_cohort.ipynb)
