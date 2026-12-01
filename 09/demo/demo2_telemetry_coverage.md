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
  language_info:
    name: python
    version: 3.13
---

# Demo 2: Is 4 West Watching Its Patients?

Demo 1 checked when the ED feed went quiet. On 4 West, a bedside monitor should record heart rate and oxygen saturation (SpO2) every five minutes of a patient's stay.

Sam Okoye, the unit's nurse manager, and the patient-safety officer use the January to March 2024 synthetic archive to decide whether to buy portable monitors for imaging and walks.

- Measure hourly coverage within each stay and flag gaps of three or more empty hours.
- Review what the monitor showed before stay `S0023`'s ICU transfer and choose an alert window.

Run the cells from top to bottom.

```python
# Installs the course's pandas, pyarrow (for Parquet), and dowhy (for generate_data.py) in Colab (uv sync already did locally); if Colab asks, restart and rerun from the top
%pip install -q --no-warn-conflicts pandas==3.0.5 pyarrow==25.0.0 seaborn==0.13.2 dowhy==0.14
```

## Core walkthrough

### 1. Load the stays and the monitor feed

Load the stay, telemetry, and nurse-charted temperature tables with `pd.read_parquet()`. The supplied setup downloads the generator if needed and builds missing data from a fixed seed.

```python
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REPO_RAW = 'https://raw.githubusercontent.com/christopherseaman/datasci_217/main/09/demo'
TABLES = ['stays', 'telemetry', 'charted_temps', 'ed_visits']
if not Path('generate_data.py').exists():
    urlretrieve(f'{REPO_RAW}/generate_data.py', 'generate_data.py')
if not all(Path(f'data/{name}.parquet').exists() for name in TABLES):
    import generate_data
    generate_data.build()

stays = pd.read_parquet('data/stays.parquet')
telemetry = pd.read_parquet('data/telemetry.parquet')
temps = pd.read_parquet('data/charted_temps.parquet')
print(stays.shape, telemetry.shape, temps.shape)
display(stays.head(3))
display(telemetry.head(3))
display(stays['outcome'].value_counts())
print('Readmitted patients:', stays['patient_id'].duplicated().sum())
```

Expect 688 stays, 550,659 monitor readings, and 11,509 temperature records. Check the outcomes: 630 discharges, 37 ICU transfers, and 21 still on the unit at the archive cutoff. The 57 stays for returning patients make `stay_id` the key for one continuous monitoring episode.

### 2. What did the monitor record in each hour of each stay?

- Group by `stay_id` before `resample('h')` so each row covers one stay-hour.
- Use `agg()` to put vital-sign summaries beside the reading count. Count `source_row` so a record with a missing heart rate still counts.
- Compare against 12 scheduled readings per full hour. Admission and departure hours may have fewer scheduled readings.

```python
telemetry['source_row'] = 1
hourly = (
    telemetry.set_index('recorded_at')
    .groupby('stay_id')
    .resample('h')
    .agg(mean_hr=('heart_rate', 'mean'),
         median_hr=('heart_rate', 'median'),
         max_hr=('heart_rate', 'max'),
         min_spo2=('spo2', 'min'),
         n_readings=('source_row', 'count'))
    .reset_index()
)
print(hourly.shape)
display(hourly.head(4).round({'mean_hr': 1}))
```

Expect 49,375 stay-hours. `S0001` arrived at 00:39, so its first hour has four readings and the next hours have 12. The grid spans the first through last recorded hour of each stay. Whole empty hours before the first reading or after the last fall outside this audit.

Plot the hourly means with `sns.lineplot()` and list the empty hours beside the chart.

```python
three = ['S0002', 'S0005', 'S0006']
fig, ax = plt.subplots(figsize=(10, 3.5))
sns.lineplot(data=hourly[hourly['stay_id'].isin(three)], x='recorded_at', y='mean_hr', hue='stay_id', ax=ax)
ax.set(title='Hourly mean heart rate, three 4 West stays', xlabel='Date and hour, January 2024', ylabel='Mean heart rate (bpm)')
plt.show()
display(hourly.loc[hourly['stay_id'].isin(three) & (hourly['n_readings'] == 0), ['stay_id', 'recorded_at', 'mean_hr']])
```

The three lines start within two hours of each other on January 1 and end on different dates. The table shows four empty hours across `S0002` and `S0005`. Check the table for gaps because `sns.lineplot()` joins the points on either side of `NaN`.

Compare `groupby('patient_id')` with `groupby('stay_id')` to see what readmissions do to the grid.

```python
by_patient = telemetry.set_index('recorded_at').groupby('patient_id')['source_row'].resample('h').count()
print('Hours grouped by stay:', len(hourly), ' by patient:', len(by_patient))
print('Empty hours by stay:', (hourly['n_readings'] == 0).sum(), ' by patient:', (by_patient == 0).sum())
```

Expect 1,260 empty hours by stay and 28,902 by patient. The additional 27,642 hours measure time between admissions.

### 3. When do patients come off the monitor?

Classify each stay-hour with `pd.cut()` and compute shares with `value_counts(normalize=True)`. Group empty hours by `.dt.hour` to see when they occur.

```python
coverage = pd.cut(hourly['n_readings'], bins=[-1, 0, 11, 12], labels=['none', 'partial', 'full'])
display(coverage.value_counts(normalize=True).round(3))

empty_hour = hourly.loc[hourly['n_readings'] == 0, 'recorded_at'].dt.hour
fig, ax = plt.subplots(figsize=(9, 3.5))
empty_hour.value_counts().sort_index().plot(kind='bar', ax=ax, rot=0, color='steelblue')
ax.set(title='4 West stay-hours with no telemetry reading, by clock hour', xlabel='Hour of day', ylabel='Empty stay-hours')
plt.show()
print('Empty hours starting 09:00 to 20:00:', round(empty_hour.between(9, 20).mean(), 3))
```

Across the 49,375 stay-hours, expect shares of 0.870 full, 0.105 partial, and 0.026 empty. A first or last hour with fewer than 12 readings counts as partial even when every scheduled reading arrived. About 73% of empty hours start from 09:00 through 20:00, when patients are more likely to leave the bed. Sam can use the timing to assess when portable monitors might help.

### 4. Which stays had 3 or more empty hours in a row?

A **gap run** is a stretch of consecutive empty hours. Mark hours with readings, then use `cumsum()` within each stay. The sum remains constant across each gap, so `groupby().size()` can count its hours.

```python
hourly['observed'] = hourly['n_readings'] > 0
hourly['run_id'] = hourly.groupby('stay_id')['observed'].cumsum()
runs = (hourly[~hourly['observed']]
        .groupby(['stay_id', 'run_id'])
        .size()
        .rename('gap_hours')
        .reset_index())
print(len(runs), 'gap runs')

fig, ax = plt.subplots(figsize=(8, 3.5))
runs['gap_hours'].value_counts().sort_index().plot(kind='bar', ax=ax, rot=0, color='steelblue')
ax.set(title='Length of each telemetry gap run', xlabel='Consecutive empty hours', ylabel='Gap runs')
plt.show()
```

Expect 615 runs, including 365 one-hour gaps and two nine-hour gaps.

Summarize the runs by stay. Use a left merge and `fillna(0)` to keep stays that had no empty hours.

```python
per_stay = runs.groupby('stay_id').agg(n_gaps=('gap_hours', 'count'), longest_gap=('gap_hours', 'max')).reset_index()
audit = stays[['stay_id', 'outcome']].merge(per_stay, on='stay_id', how='left', validate='one_to_one')
audit = audit.fillna({'n_gaps': 0, 'longest_gap': 0})
print('Stays with no empty hour:', (audit['n_gaps'] == 0).sum(), 'of', len(audit))
print('Stays with 3 or more empty hours in a row:', (audit['longest_gap'] >= 3).sum())
display(audit.sort_values(['longest_gap', 'n_gaps'], ascending=False).head(3))
display(audit.groupby('outcome').agg(stays=('longest_gap', 'size'), share_3h_or_more=('longest_gap', lambda s: (s >= 3).mean())).round(3))
```

Expect 318 of 688 stays with no empty hour and 116 with three or more in a row. A break from 10:05 to 13:55 contributes two whole empty clock hours. One of the longest gaps is nine hours in `S0509`. The three-hour threshold flags 10 of 37 ICU transfers and 104 of 630 discharges. Four transfers would move the ICU share by about 11 percentage points.

**What we tell Sam:** 2.6% of stay-hours had no reading, 73% of them from 09:00 through 20:00, and 116 of 688 stays went three or more hours in a row unmonitored. Portable monitors could cover those daytime hours. The archive does not record why a patient was off the monitor.

### 5. What temperature could the team see between rounds?

Bring nurse-charted temperatures onto the hourly grid for the `S0023` review. First try `asfreq()` on the original records. This cell demonstrates an intentional error.

```python
try:
    temps.set_index('charted_at').groupby('stay_id')['temperature_f'].resample('h').asfreq()
except ValueError as error:
    print('ValueError:', error)
```

Expect `ValueError: cannot reindex on an axis with duplicate labels`. An hourly slot needs one value. Use `duplicated()` to find rounds with multiple entries.

```python
repeated = temps.duplicated(['stay_id', 'charted_at'], keep=False)
print('Repeated rows:', temps.duplicated(['stay_id', 'charted_at']).sum(), ' stays:', temps.loc[repeated, 'stay_id'].nunique())
display(temps[repeated].head(6))
print('Share of repeated rounds with a reading of 99.5 or more:',
      round((temps[repeated].groupby(['stay_id', 'charted_at'])['temperature_f'].max() >= 99.5).mean(), 2))
```

Expect 241 extra rows across 105 stays. At 08:00 on January 3, `S0005` has 100.2 and 99.6 °F. In 87% of repeated rounds, at least one reading reaches 99.5 °F. Use the mean to represent the reading and its recheck.

```python
temps = temps.groupby(['stay_id', 'charted_at'], as_index=False)['temperature_f'].mean()
print(temps.shape, temps.duplicated(['stay_id', 'charted_at']).sum())
```

Expect 11,268 rows and zero repeated keys. Compare three ways to upsample `S0023`'s temperatures to an hourly grid.

- `asfreq()` leaves new hours empty.
- `ffill(limit=2)` carries each round forward for two hours. `drawstyle='steps-post'` holds its value flat in the plot.
- `interpolate()` draws a straight line between rounds using the readings on both sides.

```python
one_temp = temps[temps['stay_id'] == 'S0023'].set_index('charted_at')['temperature_f']
filled = pd.DataFrame({
    'asfreq': one_temp.resample('h').asfreq(),
    'ffill_2': one_temp.resample('h').ffill(limit=2),
    'interpolate': one_temp.resample('h').interpolate(),
})
display(filled.tail(9))

last_day_temp = filled.tail(9)
fig, ax = plt.subplots(figsize=(9, 3.5))
last_day_temp['interpolate'].plot(ax=ax, color='#0072B2', label='interpolate()')
last_day_temp['ffill_2'].plot(ax=ax, drawstyle='steps-post', color='#D55E00', label='ffill(limit=2)')
last_day_temp['asfreq'].plot(ax=ax, style='o', color='black', label='Charted (asfreq)')
ax.set(title='Stay S0023: charted temperature on an hourly grid, January 6', xlabel='Time (unit clock)', ylabel='Temperature (°F)')
ax.legend(loc='upper left')
plt.show()
```

The black dots mark the measured values: 97.4, 98.6, and 99.4 °F at 08:00, 12:00, and 16:00. The orange steps break where the two-hour carry ends. The interpolated 99.2 °F at 15:00 uses the 16:00 reading, which the alert would receive one hour later.

### 6. Rapid-response review: which window should the alert use?

`S0023` went to the ICU at 17:12 on January 6. Compare `rolling(12)` with `rolling('1h')` around the return to the monitor. Both use 12 readings when the monitor reports every five minutes.

```python
s0023 = telemetry[telemetry['stay_id'] == 'S0023'].set_index('recorded_at')['heart_rate'].dropna()
windows = pd.DataFrame({
    'heart_rate': s0023,
    'last_12_readings': s0023.rolling(12).mean(),
    'last_1_hour': s0023.rolling('1h').mean(),
    'hour_min_3_readings': s0023.rolling('1h', min_periods=3).mean(),
})
display(windows.loc['2024-01-06 11:20':'2024-01-06 14:45'].round(1))
```

The last reading before the gap was at 11:30. At 13:55 the 12-reading mean still includes older readings and is 98.3 bpm. The hourly mean is 118.0 bpm from the new reading alone. Requiring three readings leaves that estimate blank until 14:05.

Plot the raw readings, the 1-hour mean, and a band of one rolling standard deviation on either side. Use `asfreq('5min')` to break the lines where data are missing. Add the 120 bpm threshold with `ax.axhline()`.

```python
last_day = s0023.loc['2024-01-05 17:12':]
mean_1h = last_day.rolling('1h').mean().asfreq('5min')
sd_1h = last_day.rolling('1h').std().asfreq('5min')

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(last_day.index, last_day, '.', color='gray', markersize=3, label='Reading (every 5 min)')
ax.plot(mean_1h.index, mean_1h, color='#0072B2', label='1-hour rolling mean')
ax.fill_between(mean_1h.index, mean_1h - sd_1h, mean_1h + sd_1h, color='#0072B2', alpha=0.2, label='± 1 SD')
ax.axhline(120, color='black', linestyle=':', label='Alert (120 bpm)')
ax.set(title='Stay S0023: heart rate in the 24 hours before ICU transfer',
       xlabel='Time (unit clock)', ylabel='Heart rate (bpm)')
ax.legend(loc='upper left')
ax.grid(alpha=0.3)
plt.show()
print('First hour mean:', round(last_day.iloc[:12].mean(), 1), ' Last hour mean:', round(last_day.iloc[-12:].mean(), 1))
```

The readings and band break from 11:30 to 13:55. The first and final hours average 93.3 and 136.8 bpm. The 1-hour mean crosses 120 bpm at 14:00. `rolling('1h', min_periods=3)` waits for three readings and still crosses at 14:05. The 12-reading mean crosses at 14:40.

For this case, requiring three readings within one hour flags the rise 35 minutes sooner than averaging 12 readings. Monitoring stopped after 11:30 and resumed at 13:55. What could an early-warning score know from routine ward records during such a gap?

## Independent practice

Run the core walkthrough again if you started a new runtime.

### 1. The unit director wants a monthly unit report

A unit-level count is fine to resample across patients: one admission is one event, whoever it is. Index the stays by admission time, then summarize each month with a different aggregation per column.

```python
stays['los_days'] = (stays['left_at'] - stays['admitted_at']).dt.total_seconds() / 86400
stays['icu_transfer'] = stays['outcome'] == 'ICU transfer'
monthly = stays.set_index('admitted_at').resample('ME').agg(
    {'stay_id': 'count', 'los_days': ['mean', 'max'], 'icu_transfer': 'sum', 'age': 'median'})
display(monthly.round(1))
```

Expect three month-end rows, `2024-01-31` to `2024-03-31`, with `247`, `209`, and `232` admissions, mean stays of `3.0`, `3.1`, and `2.8` days, `14`, `11`, and `12` ICU transfers, and a median age of `68` or `69`. `icu_transfer` is `True` or `False`, so its `sum` counts transfers. March's mean is low partly because 21 of its stays were still on the unit when the archive ends, so their lengths are cut short.

### 2. The morning huddle list is too long

At the 07:00 huddle, the charge nurse wants a list of patients still on 4 West whose heart rate topped 120 bpm the day before. A single 5-minute reading can be a motion artifact: when the patient moves, the monitor can count the jolts as beats.

Compare the daily maximum of the raw readings with the daily maximum of the hourly medians from step 2. First count the stay-days where only the raw rule flags a reading. Then add 31 hours to each day's midnight to get the next morning's 07:00 huddle. Keep stays with `left_at` after the huddle. For stays still on the unit when the archive ended, `left_at` is the archive cutoff.

```python
raw_daily = telemetry.set_index('recorded_at').groupby('stay_id')['heart_rate'].resample('D').max()
hour_daily = hourly.set_index('recorded_at').groupby('stay_id')['median_hr'].resample('D').max()
both = pd.DataFrame({'raw_max': raw_daily, 'hourly_median_max': hour_daily})
one_reading = both[(both['raw_max'] > 120) & (both['hourly_median_max'] <= 120)]
print('Stay-days flagged by a reading but by no hour:', len(one_reading))
stay, day = one_reading.index[0]
that_day = telemetry[(telemetry['stay_id'] == stay) & (telemetry['recorded_at'].dt.floor('D') == day)]
display(that_day.sort_values('heart_rate', ascending=False).head(4))

huddles = both.reset_index().merge(stays[['stay_id', 'left_at', 'outcome']], on='stay_id', validate='many_to_one')
huddles['huddle_at'] = huddles['recorded_at'] + pd.Timedelta(hours=31)
huddles = huddles[huddles['huddle_at'] < huddles['left_at']]
for name, column in [('raw reading', 'raw_max'), ('hourly median', 'hourly_median_max')]:
    flagged = huddles[huddles[column] > 120]
    print(f'{name:>13}: {flagged["stay_id"].nunique()} stays listed,',
          flagged.loc[flagged['outcome'] == 'ICU transfer', 'stay_id'].nunique(), 'later ICU transfers')
```

The daily comparison finds `493` stay-days where only the raw reading rule flags the stay. On January 1, `S0001` has a reading of `145.0` bpm at 06:40. All other readings that day are at or below `90.0` bpm.

Across the 07:00 huddles, the raw rule lists `266` distinct stays, including `25` later ICU transfers. The hourly median lists `11` stays, including `5` later transfers. The hourly median gives the charge nurse a shorter list and identifies fewer stays that later need ICU care.

### 3. The review wants every stay's temperatures beside the monitor hours

Lay each stay's temperatures on its own hourly grid, now that step 5 left one row per round. `asfreq()` keeps only readings exactly on the grid, so check that first; `source_row` tells grid-created slots from charted rows with no value.

```python
print('All on the hour:', temps['charted_at'].eq(temps['charted_at'].dt.floor('h')).all())
display(temps['charted_at'].dt.hour.value_counts().sort_index())

temps['source_row'] = 1
temp_grid = (
    temps.set_index('charted_at')
    .groupby('stay_id')[['temperature_f', 'source_row']]
    .resample('h')
    .asfreq()
    .reset_index()
)
temp_grid['grid_created'] = temp_grid['source_row'].isna()
temp_grid['value_missing'] = temp_grid['source_row'].notna() & temp_grid['temperature_f'].isna()
print(temp_grid.shape)
display(temp_grid[['grid_created', 'value_missing']].sum())
```

Expect `All on the hour: True`, and fewer `04:00` rounds (`1566`) than any other round (about `1940`): nurses skip the night round for stable patients who are asleep. The grid has `(46256, 6)` rows. `34988` are `grid_created`: three empty hours between rounds, and more where a round was missed. `172` are `value_missing`: a nurse started a row but entered no temperature.

### 4. A reviewer asks whether a centered window flags `S0023` sooner

A centered window looks forward as well as back, which suits a retrospective chart review but not an alert. `min_periods` lets a trailing window start before it is full.

```python
hourly_023 = hourly[hourly['stay_id'] == 'S0023'].set_index('recorded_at')['mean_hr']
compare = pd.DataFrame({
    'hourly_mean': hourly_023,
    'trailing_6h': hourly_023.rolling(6).mean(),
    'trailing_6h_min3': hourly_023.rolling(6, min_periods=3).mean(),
    'centered_6h_min3': hourly_023.rolling(6, min_periods=3, center=True).mean(),
})
display(compare.head(4).round(1))
display(compare.tail(12).round(1))
```

Expect `trailing_6h` to be `NaN` for the stay's first rows, and from 12:00 on January 6 to the end: each 6-hour window there contains the empty 12:00 hour, whose mean is `NaN`. `trailing_6h_min3` keeps a value through the first rows (`93.6` at 12:00 on January 1, the mean of 3 hours) and through the gap, and first passes 120 at 16:00 (`121.1`). `centered_6h_min3` already reads `121.1` at 14:00, two hours earlier, because it averages heart rates from after 14:00. The answer for the reviewer: it looks sooner only because it reads the future.

### 5. Dr. Reyes wants Demo 1's Eastside outage drawn honestly for the committee

Demo 1 found that Eastside's ED sent no visits from August 12 to 20, 2024. Count its visits per date, then compare two ways of filling the calendar.

```python
ed = pd.read_parquet('data/ed_visits.parquet')
ed['arrival'] = pd.to_datetime(ed['arrival_time'], format='%Y-%m-%d %H:%M', errors='coerce')
east = ed[ed['site'] == 'Eastside'].dropna(subset=['arrival'])
east_daily = east.groupby(east['arrival'].dt.floor('D')).size()
print(len(east_daily), 'dates with visits')
print('resample fills the outage with:', east_daily.resample('D').sum().loc['2024-08-15'])
print('asfreq fills it with:', east_daily.asfreq('D').loc['2024-08-15'])
```

Expect `722 dates with visits`. `resample('D').sum()` fills the outage with `0`, as if nobody came, while `asfreq('D')` fills it with `nan`, which a line plot leaves as a break.

```python
summer = east_daily.asfreq('D').loc['2024-06-01':'2024-10-31']
fig, ax = plt.subplots(figsize=(10, 3.5))
summer.plot(ax=ax, color='gray', alpha=0.6, label='Daily visits')
summer.rolling('28D').mean().plot(ax=ax, color='#0072B2', linewidth=2, label='28-day mean')
ax.set(title='Eastside ED visits, June to October 2024', xlabel='Date', ylabel='Visits per day', ylim=(0, 250))
ax.legend(loc='lower left')
plt.show()

fig, ax = plt.subplots(figsize=(8, 3.5))
by_month = east_daily.groupby(east_daily.index.month).mean()
by_month.plot(kind='bar', ax=ax, rot=0, color='steelblue',
              title='Eastside mean daily visits by calendar month, 2023 to 2024', xlabel='Month', ylabel='Visits per day')
plt.show()
```

Expect a daily line between about 130 and 220 visits with a nine-day break in mid-August, and a 28-day mean near 170 that keeps going through the break (a time window averages whatever days were reported). The bars are highest in January and December, the flu season, at about 190 a day, and near 170 the rest of the year. The monthly means use only reported days, so the outage does not pull August down.

### 6. The rapid-response committee wants `S0023`'s last day as a table

The committee reads 4-hour blocks, the same span as a nurse's vitals round. `agg()` with a list of functions gives one column per summary, and `count` shows how many readings each block holds.

```python
display(s0023.loc['2024-01-06'].resample('4h').agg(['mean', 'std', 'min', 'max', 'count']).round(1))
```

Expect five blocks, the last one at `16:00` because the transfer came at 17:12. The `08:00` block holds `42` readings and the `12:00` block only `25`: the gap ran from 11:30 to 13:55. The `12:00` block jumps to a mean of `125.3`, with a `max` of `139.0`, and the `16:00` block reaches `137.7`, against means of `82` to `89` earlier in the day.

### 7. The alert team asks whether 120 bpm means the same at 3 a.m. and 3 p.m.

Before changing a threshold, run the time series EDA steps on the series it watches. Start with spacing: `S0023`'s readings are 5 minutes apart except where the monitor went quiet. Then build one unit-wide heart rate per clock hour (the mean of every stay's hourly mean, a unit-level summary like practice 1) and check its level, its hour and weekday profiles, and its autocorrelation.

Prerequisite: BONUS.md, Autocorrelation and Partial Autocorrelation, for the `autocorr()` and `lag_plot()` lines. Nothing in the core route or the assignment needs this.

```python
display(s0023.index.diff().value_counts())

unit_hr = hourly.groupby('recorded_at')['mean_hr'].mean().asfreq('h')
print('Unit hours:', len(unit_hr), ' missing:', unit_hr.isna().sum())
display(unit_hr.resample('ME').mean().round(1))
by_hour = unit_hr.groupby(unit_hr.index.hour).mean()
by_weekday = unit_hr.groupby(unit_hr.index.dayofweek).mean()
print('Lowest hour:', by_hour.idxmin(), round(by_hour.min(), 1), ' highest hour:', by_hour.idxmax(), round(by_hour.max(), 1))
print('Weekday means from', round(by_weekday.min(), 1), 'to', round(by_weekday.max(), 1))
for lag in [1, 12, 24]:
    print(f'lag {lag}:', round(unit_hr.autocorr(lag=lag), 2))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
by_hour.plot(ax=axes[0], marker='o', color='steelblue', xticks=range(0, 24, 3),
             title='4 West mean heart rate by clock hour', xlabel='Hour of day', ylabel='Heart rate (bpm)')
pd.plotting.lag_plot(unit_hr, lag=24, ax=axes[1], s=6, alpha=0.4)
axes[1].set(title='Unit heart rate against the same hour the next day', xlabel='Hour t (bpm)', ylabel='Hour t + 24 (bpm)')
plt.show()
```

Expect `S0023`'s spacing to be `0 days 00:05:00` for `1311` gaps between readings and `7` of 10 minutes, then 11 longer breaks, from 25 minutes up to `0 days 06:35:00` earlier in the stay, including the `0 days 02:25:00` off the monitor in step 6. The unit series has `2184` hours and `0` missing: some patient is always on the monitor. Monthly means are `83.5`, `81.6`, and `81.9` bpm, so there is no trend. The lowest hour is `3` at `76.3` bpm and the highest is `15` at `88.5`, a 12 bpm daily swing, while the weekday means differ by under 2 bpm (`81.5` to `83.4`). The line climbs from 03:00 to a mid-afternoon peak. Autocorrelation is `0.95` at lag 1, `-0.51` at lag 12 (afternoon against early morning), and `0.88` at lag 24, the tight diagonal in the lag plot.

**What we tell the alert team:** the unit's heart rate follows the clock, not the weekday, and swings about 12 bpm each day. A fixed 120 bpm line sits 44 bpm above the 03:00 mean and 32 above the 15:00 mean, so a night-time rise has further to climb before it alerts; the team can weigh an hour-aware threshold.

### 8. Sam asks whether an exponentially weighted mean would catch the rise sooner

Prerequisite: BONUS.md, Exponentially Weighted Means. Nothing in the core route or the assignment needs this. These cells use `last_day` and `mean_1h` from step 6.

A vendor's alert smooths with an exponentially weighted mean (EWM) in place of a window. Put `ewm(span=12)` beside step 6's two windows for the hour after `S0023` returned to the monitor, then draw it over the readings from 10:00 to the transfer.

```python
smoothers = pd.DataFrame({
    'heart_rate': last_day,
    'last_1_hour': last_day.rolling('1h').mean(),
    'last_12_readings': last_day.rolling(12).mean(),
    'ewm_12': last_day.ewm(span=12).mean(),
})
display(smoothers.loc['2024-01-06 13:55':'2024-01-06 14:55'].round(1))

ewm_12 = smoothers['ewm_12'].asfreq('5min')
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(last_day.loc['2024-01-06 10:00':].index, last_day.loc['2024-01-06 10:00':], '.', color='gray', markersize=4, label='Reading (every 5 min)')
ax.plot(mean_1h.loc['2024-01-06 10:00':].index, mean_1h.loc['2024-01-06 10:00':], color='#0072B2', label='1-hour rolling mean')
ax.plot(ewm_12.loc['2024-01-06 10:00':].index, ewm_12.loc['2024-01-06 10:00':], color='#D55E00', linestyle='--', label='EWM, span 12')
ax.axhline(120, color='black', linestyle=':', label='Alert (120 bpm)')
ax.set(title='Stay S0023: two smoothers after the monitor gap, January 6',
       xlabel='Time (unit clock)', ylabel='Heart rate (bpm)')
ax.legend(loc='upper left')
ax.grid(alpha=0.3)
plt.show()
```

Expect 13 rows, `13:55` to `14:55`. `last_1_hour` passes 120 at `14:00` (`120.5`), 5 minutes after the patient returned. `ewm_12` starts at `100.2` and first passes 120 at `14:50` (`120.9`), 55 minutes after the return and 10 minutes behind `last_12_readings` (`120.8` at `14:40`). Like a count window, EWM weights rows, so it still carries the readings from before the gap. In the chart, the dashed EWM line resumes near 100 after the gap and climbs toward the 1-hour mean, meeting it at about 15:40.

**What we tell Sam:** an EWM would have alerted 50 minutes after the 1-hour time window did. The recommendation from step 6 stands.
