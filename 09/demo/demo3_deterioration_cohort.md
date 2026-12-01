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

# Demo 3: A Day-1 Early-Warning Cohort from Three Hospitals

Demo 2 showed how a monitor gap changes when a rolling alert crosses its threshold. A day-1 score has a fixed decision time, so each summary must use readings available at that hour.

Dr. Reyes and Dr. Daniel Kim need a training table before they can decide whether to pilot a score for later ICU transfer. Use synthetic ward data from New York, Chicago, and Phoenix to reconstruct what the score would know 24 hours after admission.

- Localize each hospital's chart times and convert them to UTC so readings can be compared with lab report times.
- Group by encounter before calculating lags and rolling means so each reading uses its own patient's history.
- Filter readings and lab reports at hour 24, then keep one row per eligible encounter.
- Hold out the latest encounters by date to test the score on later stays.

Run the cells from top to bottom.

```python
# Installs the course's pandas, pyarrow (for Parquet), and dowhy (for generate_data.py) in Colab (uv sync already did locally); if Colab asks, restart and rerun from the top
%pip install -q --no-warn-conflicts pandas==3.0.5 pyarrow==25.0.0 dowhy==0.14
```

## Core walkthrough

### 1. Load the three hospitals' extracts

This supplied cell downloads `generate_data.py` when the folder lacks it (`urlretrieve(url, path)` saves the file at a web address to `path`), runs its `build()` when a table in `data/` is missing (about 25 seconds, once), and reads three tables. The seed is fixed, so your values match the ones below.

```python
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_RAW = 'https://raw.githubusercontent.com/christopherseaman/datasci_217/main/09/demo'
TABLES = ['encounters', 'ward_vitals', 'labs']
if not Path('generate_data.py').exists():
    urlretrieve(f'{REPO_RAW}/generate_data.py', 'generate_data.py')
if not all(Path(f'data/{name}.parquet').exists() for name in TABLES):
    import generate_data
    generate_data.build()

encounters = pd.read_parquet('data/encounters.parquet')
vitals = pd.read_parquet('data/ward_vitals.parquet')
labs = pd.read_parquet('data/labs.parquet')
print(encounters.shape, vitals.shape, labs.shape)
display(encounters.head(3))
display(vitals.head(3))
display(labs.head(3))
```

Expect `(10000, 8) (267392, 6) (57397, 5)`: 10,000 ward encounters in 2024, their charted heart rate and SpO2, and their lab orders. Each encounter has the patient's `age` and admitting `diagnosis`. `admitted_at` and `left_at` are already aware UTC datetimes (`datetime64[us, UTC]`). `recorded_local` is text on each hospital's wall clock, in no particular row order. The lab times are text ending in `Z`, which means UTC.

### 2. Which readings can we put on the same clock?

Put each hospital's readings on the same timeline as the lab reports.

- Parse New York's wall-clock text and check its zone with `.dt.tz`.
- Try converting before localizing, then try localizing without a rule for the repeated hour. Both attempts intentionally fail.
- Use `tz_localize()` with each site's zone, set aside times with no single instant, and use `tz_convert('UTC')` to align the remaining readings.

```python
ZONES = {'New York': 'America/New_York', 'Chicago': 'America/Chicago', 'Phoenix': 'America/Phoenix'}
new_york = vitals[vitals['site'] == 'New York']
ny_local = pd.to_datetime(new_york['recorded_local'], format='%Y-%m-%d %H:%M')
print('Zone:', ny_local.dt.tz)
try:
    ny_local.dt.tz_convert('UTC')
except TypeError as error:
    print('TypeError:', error)
try:
    ny_local.dt.tz_localize('America/New_York')
except ValueError as error:
    print('ValueError:', error)
```

Expect `Zone: None`: the parsed text is naive. Converting it raises `TypeError: Cannot convert tz-naive timestamps, use tz_localize to localize`, because pandas cannot move a time to UTC without knowing its starting zone. Localizing first raises `ValueError: Cannot infer dst time from 2024-11-03 01:30:00, try using the 'ambiguous' argument`. That clock time happened twice, and the text does not say which. The fix sets these readings aside as `NaT`, along with any time that never happened, then converts to UTC. Each site is one piece, and `pd.concat()` (Lecture 06) stacks them.

```python
pieces = []
for site, zone in ZONES.items():
    piece = vitals[vitals['site'] == site].copy()
    local = pd.to_datetime(piece['recorded_local'], format='%Y-%m-%d %H:%M')
    piece['recorded_at'] = (local.dt.tz_localize(zone, ambiguous='NaT', nonexistent='NaT')
                            .dt.tz_convert('UTC'))
    pieces.append(piece)
localized = pd.concat(pieces)

set_aside = localized[localized['recorded_at'].isna()]
display(set_aside.groupby('site').size())
display(set_aside.sort_values('recorded_local')[['encounter_id', 'site', 'recorded_local']])

vitals = (localized.dropna(subset=['recorded_at'])
          .sort_values(['encounter_id', 'recorded_at'])
          .reset_index(drop=True))
print(vitals.shape, vitals['recorded_at'].dt.tz, encounters['admitted_at'].dt.tz)
```

Expect `13` readings set aside: `8` in New York and `5` in Chicago, none in Phoenix, because Arizona does not change its clocks. The table lists `4` readings typed by hand at `2024-03-10 02:41` to `02:55`, an hour that never happened on the spring-forward night, and `9` charted between `2024-11-03 01:12` and `01:59`, the hour that happened twice. `vitals` keeps `(267379, 7)` rows, sorted by encounter and then time, and prints `UTC UTC`: the readings and the admission times now share one zone.

**What we tell Dr. Kim:** 13 of 267,392 readings are set aside because their wall-clock time names no single instant; the table notes the count.

One Chicago patient, encounter `E08393`, was charted through that night.

```python
night = localized[(localized['encounter_id'] == 'E08393')
                  & localized['recorded_local'].between('2024-11-02 23:00', '2024-11-03 03:59')]
display(night.sort_values('recorded_local')[['recorded_local', 'recorded_at', 'heart_rate']])
```

Expect four rows. `00:21` becomes `05:21:00+00:00` and `03:41` becomes `09:41:00+00:00`: on the wall clock they look 3 hours 20 minutes apart, but 4 hours 20 minutes passed. The `01:15` and `01:28` rows show `NaT`.

Plot the wall clock against UTC. The dotted lines show daylight time (UTC minus 5 hours) and standard time (UTC minus 6 hours). Each set-aside reading could sit on either line, so it gets an x-mark on both. `tz_localize(None)` drops the zone and keeps the clock reading, so subtracting 5 or 6 hours gives the Chicago wall clock. `ax.axhspan(low, high)` shades a horizontal band, here the repeated 01:00 hour, and `mdates.DateFormatter('%H:%M')` prints the axis ticks as clock times.

```python
import matplotlib.dates as mdates

night = night.copy()
night['wall_clock'] = pd.to_datetime(night['recorded_local'])
night = night.sort_values('wall_clock')
kept = night.dropna(subset=['recorded_at'])
unsure = night[night['recorded_at'].isna()]
hours_utc = pd.date_range('2024-11-03 05:00', '2024-11-03 10:00', freq='h', tz='UTC')
fig, ax = plt.subplots(figsize=(8, 4))
for offset, style in [(5, ':'), (6, '--')]:
    ax.plot(hours_utc, hours_utc.tz_localize(None) - pd.Timedelta(hours=offset), style, color='gray',
            label=f'Wall clock = UTC minus {offset} hours')
ax.plot(kept['recorded_at'], kept['wall_clock'], 'o', color='#0072B2', markersize=8, label='Localized reading')
for offset in (5, 6):
    ax.plot((unsure['wall_clock'] + pd.Timedelta(hours=offset)).dt.tz_localize('UTC'), unsure['wall_clock'],
            'x', color='#D55E00', markersize=10, label='Set aside: two possible instants' if offset == 5 else None)
ax.axhspan(pd.Timestamp('2024-11-03 01:00'), pd.Timestamp('2024-11-03 02:00'), color='#D55E00', alpha=0.1)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
ax.yaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
ax.set(title='Encounter E08393: the night Chicago fell back', xlabel='Time (UTC)', ylabel='Wall clock (Chicago)')
ax.legend(loc='upper left')
ax.grid(alpha=0.3)
plt.show()
```

Expect the `00:21` reading on the dotted daylight line and the `03:41` reading on the dashed standard line. The shaded band, `01:00` to `02:00` on the wall clock, crosses both lines, so those clock times map to two instants an hour apart: `01:15` could be `06:15` or `07:15` UTC.

### 3. Which readings belong in each patient's history?

UTC gives the order of the readings, and `encounter_id` determines which readings belong in a patient's history. A plain `shift(1)` gives an encounter's first row the previous encounter's last heart rate. Use `~vitals['encounter_id'].duplicated()` to mark each first row and count how often that happened.

```python
first_row = ~vitals['encounter_id'].duplicated()
leaked = vitals['heart_rate'].shift(1)[first_row].notna().sum()
print('First rows:', first_row.sum(), ' given another encounter\'s heart rate:', leaked)
```

Expect `First rows: 10000  given another encounter's heart rate: 9861`. The first row in the table and 138 other first rows got `NaN`. Those 138 followed an encounter that ended without a charted heart rate.

Group by `encounter_id` to keep each calculation within a stay.

- Use `shift(1)` for the previous reading and `diff()` for the change from that reading to the current one.
- Put `shift(1)` before `rolling(3)` to average up to three earlier readings.
- Use `rolling('8h', closed='left')` to average readings from the previous eight hours, excluding the current time.

```python
by_encounter = vitals.groupby('encounter_id')['heart_rate']
vitals['previous_hr'] = by_encounter.shift(1)
vitals['hr_change'] = by_encounter.diff()
vitals['mean_prev_3'] = by_encounter.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

prev_8h = (vitals.set_index('recorded_at')
           .groupby('encounter_id')['heart_rate']
           .rolling('8h', closed='left')
           .mean()
           .rename('mean_prev_8h')
           .reset_index())
vitals = vitals.merge(prev_8h, on=['encounter_id', 'recorded_at'], validate='one_to_one')
print(vitals.shape)
display(vitals.loc[vitals['encounter_id'] == 'E00002',
                   ['recorded_at', 'heart_rate', 'previous_hr', 'hr_change', 'mean_prev_3', 'mean_prev_8h']].head(5))
```

Expect `(267379, 11)`: the merge matched one feature row to each reading. In `E00002`'s first five readings, `previous_hr` and `hr_change` start as `NaN`. At `02:21` on January 2, `mean_prev_3` is `77.333333` (the 80, 74, and 78 readings, back to 17:59 the day before) but `mean_prev_8h` is `76.0`: only the 22:06 and 00:41 readings fall in the 8 hours before. The grouped rolling step takes a few seconds on 267,379 rows.

Plot the first 12 readings. At each reading's time, the gray step and the colored markers come only from the black dots to their left. `ax.step()` draws a staircase line in place of sloped segments.

```python
first_12 = vitals[vitals['encounter_id'] == 'E00002'].head(12).set_index('recorded_at')
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(first_12.index, first_12['heart_rate'], 'o', color='black', markersize=8, label='Charted heart rate')
ax.step(first_12.index, first_12['previous_hr'], where='pre', color='gray', label='previous_hr')
ax.plot(first_12.index, first_12['mean_prev_3'], 's', color='#0072B2', label='mean_prev_3')
ax.plot(first_12.index, first_12['mean_prev_8h'], '^', color='#D55E00', label='mean_prev_8h')
ax.set(title='Encounter E00002: past-only features', xlabel='Time (UTC)', ylabel='Heart rate (bpm)')
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
ax.grid(alpha=0.3)
plt.show()
```

Expect the gray step to carry each black dot forward to the next reading time. At `02:21` on January 2 the blue square sits at `77.3`, the mean of the three dots before it, and the orange triangle sits at `76`, the mean of the two dots in the 8 hours before. No marker uses the dot directly above it.

### 4. Which patients and lab results qualify at hour 24?

The score runs 24 hours after admission, the **prediction time**. Encounters that ended before then (discharged or already transferred) never get a score, so they leave the cohort.

```python
encounters['prediction_time'] = encounters['admitted_at'] + pd.Timedelta(hours=24)
cohort = encounters[encounters['left_at'] > encounters['prediction_time']].copy()
print('Cohort:', len(cohort), 'of', len(encounters))
display(cohort['outcome'].value_counts())
```

Expect `Cohort: 9511 of 10000`, with `360` ICU transfers. `120` of the 480 transfers happened in the first 24 hours, before the score would run.

The prediction time also sets the deadline for lab reports. Compare it with `resulted_at` because a sample can be drawn hours before anyone sees the result. `pd.to_datetime(..., utc=True)` reads the lab system's UTC text. A blank `resulted_at` becomes `NaT` and fails the `<=` comparison, so the row counts as not yet reported. In the chart, `stacked=True` puts each test's two counts in one bar.

```python
labs['collected_at'] = pd.to_datetime(labs['collected_at'], utc=True)
labs['resulted_at'] = pd.to_datetime(labs['resulted_at'], utc=True)
labs['turnaround_h'] = (labs['resulted_at'] - labs['collected_at']).dt.total_seconds() / 3600
display(labs.groupby('test')['turnaround_h'].median().round(2))

cohort_labs = labs.merge(cohort[['encounter_id', 'prediction_time']], on='encounter_id', validate='many_to_one')
cohort_labs['collected_by_then'] = cohort_labs['collected_at'] <= cohort_labs['prediction_time']
cohort_labs['available'] = cohort_labs['resulted_at'] <= cohort_labs['prediction_time']
drawn = cohort_labs[cohort_labs['collected_by_then']]
known = pd.crosstab(drawn['test'], drawn['available'].map({True: 'reported by then', False: 'not yet reported'}))
display(known)

fig, ax = plt.subplots(figsize=(8, 3))
known[['reported by then', 'not yet reported']].plot(kind='barh', stacked=True, ax=ax, color=['#0072B2', '#D55E00'])
ax.set(title='Labs drawn before the prediction time', xlabel='Lab orders', ylabel='')
ax.legend(title='')
plt.show()
```

Expect median turnarounds of `0.65` hours for lactate, `1.15` for troponin, `1.78` for creatinine, and `45.38` for a blood culture. Among labs drawn by the prediction time, `not yet reported` counts `2114` blood cultures, `2010` creatinines, `48` lactates, and `51` troponins. In the chart, almost the whole blood-culture bar is orange (a culture takes about two days), and about a sixth of the creatinine bar.

**What we tell Dr. Kim:** By hour 24, 164 blood cultures had reported results and 2,114 were still pending. Using collection time alone would admit 4,223 unreported results across the four tests.

### 5. What evidence does each encounter contribute at hour 24?

- Filter vitals at the hour-24 cutoff. The rows are already sorted by encounter and time, so `groupby().tail(1)` keeps the latest eligible row.
- Filter to reported lactate results, sort by report time, and keep the latest result per encounter.
- Left join both sets of features to the cohort so encounters with missing features still get a row.

```python
at_or_before = vitals.merge(cohort[['encounter_id', 'prediction_time']], on='encounter_id', validate='many_to_one')
at_or_before = at_or_before[at_or_before['recorded_at'] <= at_or_before['prediction_time']]
last_vitals = at_or_before.groupby('encounter_id').tail(1)

lactate = cohort_labs[(cohort_labs['test'] == 'lactate') & cohort_labs['available']]
last_lactate = (lactate.sort_values('resulted_at').groupby('encounter_id').tail(1)
                [['encounter_id', 'value']].rename(columns={'value': 'last_lactate'}))

features = (cohort[['encounter_id', 'patient_id', 'site', 'prediction_time', 'outcome']]
            .merge(last_vitals[['encounter_id', 'heart_rate', 'previous_hr', 'hr_change', 'mean_prev_3', 'mean_prev_8h']],
                   on='encounter_id', how='left', validate='one_to_one')
            .merge(last_lactate, on='encounter_id', how='left', validate='one_to_one'))
features['icu_transfer'] = features['outcome'] == 'ICU transfer'
print(features.shape)
display(features.head(3).round({'mean_prev_3': 1, 'mean_prev_8h': 1}))
```

Expect `(9511, 12)`: one row per encounter. A missing `last_lactate` means no lactate had been reported by the prediction time, not a normal result.

### 6. Which encounters should we hold back to test the score?

Each row now represents what the score could use at hour 24. Set aside encounters with prediction times from October 1, 2024 onward as a **chronological holdout**, a test set that comes after the training rows. This intentional error compares the aware `prediction_time` column with a naive cutoff.

```python
try:
    features['prediction_time'] < pd.Timestamp('2024-10-01')
except TypeError as error:
    print('TypeError:', error)
```

Expect `TypeError: Invalid comparison between dtype=datetime64[us, UTC] and Timestamp`: an aware column cannot be compared with a naive timestamp. Give the cutoff the column's zone.

```python
cutoff = pd.Timestamp('2024-10-01', tz='UTC')
features['block'] = np.where(features['prediction_time'] < cutoff, 'earlier', 'later_holdout')
display(features.groupby('block')['icu_transfer'].agg(['count', 'sum', 'mean']).round(3))
in_both = features.groupby('patient_id')['block'].nunique()
print('Patients in both blocks:', (in_both == 2).sum(), 'of', len(in_both))
```

Expect `7089` earlier encounters (`268` transfers) and `2422` in the holdout (`92`), both at a `0.038` transfer rate. `136` of 8,513 patients were readmitted across the cutoff and appear in both blocks.

An October 1 review would know the outcomes only for stays that had already ended. Compare lactate groups within those completed stays. `np.select()` assigns missing lactates to `none reported`.

```python
completed = cohort.loc[cohort['left_at'] < cutoff, 'encounter_id']
earlier = features[features['encounter_id'].isin(completed)].copy()
earlier['lactate_group'] = np.select([earlier['last_lactate'] > 2, earlier['last_lactate'] <= 2],
                                     ['over 2', '2 or less'], default='none reported')
display(earlier.groupby('lactate_group')['icu_transfer'].agg(['count', 'mean']).round(3))
display(earlier.groupby('icu_transfer')[['heart_rate', 'hr_change', 'mean_prev_3']].mean().round(1))
```

Expect 6,993 completed stays. Transfer rates are `0.055` for lactate at or below 2 mmol/L (1,516 stays), `0.125` above 2 (778), and `0.019` with none reported (4,699). In the second table, the last heart rate averages `90.4` bpm before an ICU transfer against `79.2`, and `mean_prev_3` `90.7` against `80.0`, while `hr_change` is `-0.5` against `-0.4`: the level separates the groups and the one-step change does not.

**What we tell Dr. Kim:** among earlier encounters, the transfer rate with lactate over 2 mmol/L was more than twice the rate with lower lactate. Keep the encounters with no reported lactate as a separate group because the decision to order the test may reflect clinical concern.

### 7. What could the score see before one later ICU transfer?

Dr. Kim wants one slide for the pilot decision. Plot holdout encounter `E09294`, an 82-year-old New York patient who transferred to the ICU on December 12 (UTC). Add a 4-hour rolling mean and a vertical line at hour 24 to show which readings the score could use. The dashed line at 100 bpm marks tachycardia (a fast heart rate).

```python
one = vitals[vitals['encounter_id'] == 'E09294'].set_index('recorded_at')['heart_rate']
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(one.index, one, 'o', color='gray', markersize=4, label='Charted heart rate')
ax.plot(one.index, one.rolling('4h').mean(), color='#0072B2', linewidth=2, label='4-hour rolling mean')
ax.axhline(100, color='#D55E00', linestyle='--', label='Tachycardia (100 bpm)')
ax.axvline(pd.Timestamp('2024-12-08 05:58', tz='UTC'), color='black', linestyle=':', label='Score runs (hour 24)')
ax.set(title='Encounter E09294: heart rate before ICU transfer', xlabel='Time (UTC)', ylabel='Heart rate (bpm)')
ax.legend(loc='upper left')
ax.grid(alpha=0.3)
plt.show()
display(encounters.loc[encounters['encounter_id'] == 'E09294', ['site', 'diagnosis', 'admitted_at', 'left_at', 'outcome']])
```

Expect readings about every 4 hours, with one 8-hour gap after the dotted line, between about 75 and 100 bpm for four days, then hourly checks on December 11 as the rolling mean crosses the dashed line and climbs to about 115 bpm before the transfer at `01:03` UTC on December 12. The latest heart rate available at hour 24 was 92 bpm at `04:55` UTC, 63 minutes before the dotted line. The rise came more than three days later.

## Independent practice

These are follow-up requests from the hospitals and reviewers; continue on your own after class. These cells reuse `vitals`, `last_vitals`, `features`, and `ZONES` from the core; if the runtime closed, run the cells above again first.

### 1. New York's daily count does not match the system report

The New York hospital counts its charted heart rates per day on its own clock, and its numbers differ from a report binned in UTC. Convert to the reporting zone before `resample('D')`; binning in UTC starts each New York day at 19:00 or 20:00 the evening before. `vitals` is sorted by encounter, not time, so sort the index before slicing dates.

Prerequisite: BONUS.md, Resolving Clock-Change Times, for the `date_range` loop. Nothing in the core route or the assignment needs this.

```python
ny = vitals[vitals['site'] == 'New York'].set_index('recorded_at')['heart_rate'].sort_index()
utc_days = ny.loc['2024-11-01':'2024-11-05'].resample('D').count()
local_days = ny.tz_convert('America/New_York').loc['2024-11-01':'2024-11-05'].resample('D').count()
display(pd.DataFrame({'utc_day': utc_days.values, 'new_york_day': local_days.values},
                     index=['Nov 1', 'Nov 2', 'Nov 3', 'Nov 4', 'Nov 5']))
display(pd.DataFrame({'today': local_days, 'yesterday': local_days.shift(1, freq='D')}))

for day in ['2024-03-10', '2024-11-03', '2024-11-04']:
    hours = pd.date_range(day, pd.Timestamp(day) + pd.Timedelta(days=1), freq='h',
                          tz='America/New_York', inclusive='left')
    print(day, len(hours), 'hours')
```

Expect the columns to disagree every day, because a New York day starts 4 or 5 hours after a UTC day: `314` and `331` on November 1, `333` and `315` on November 2. November 3 differs most, `306` charted heart rates on the New York day against `281` on the UTC day: that local day ran 25 hours. Step 2 set aside every reading charted in its repeated 01:00 hour, so that hour holds none in either column. The extra hour is the day's last, 23:00 to midnight, which ends at 05:00 UTC on November 4. The table does not print it: `ny.loc['2024-11-04 04:00':'2024-11-04 04:59'].count()` gives 27, and without them the New York day would hold 279, 2 fewer than the UTC day. The second table lines up each New York day with the day before by date: `shift(1, freq='D')` moves the labels a day later, so November 1 has no `yesterday` and a November 6 row holds November 5's `332`. The `date_range` lines print `23`, `25`, and `24` hours: a local daily count on March 10 covers one hour less.

### 2. A reviewer proposes the next heart rate as a feature

Two tempting features read the row after the current one: the next heart rate (a lead, `shift(-1)`) and a centered 3-reading mean. At each encounter's feature row from step 5, find when that next reading was charted.

```python
vitals['next_time'] = vitals.groupby('encounter_id')['recorded_at'].shift(-1)
check = (last_vitals[['encounter_id', 'recorded_at', 'prediction_time']]
         .merge(vitals[['encounter_id', 'recorded_at', 'next_time']],
                on=['encounter_id', 'recorded_at'], validate='one_to_one'))
hours_late = (check['next_time'] - check['prediction_time']).dt.total_seconds() / 3600
print('Feature rows:', len(check), ' next reading after the prediction time:', (hours_late > 0).sum())
print('Median hours after the prediction time:', round(hours_late.median(), 1))
```

Expect `Feature rows: 9511  next reading after the prediction time: 9387` and a median of `2.0` hours. The other 124 encounters had no later reading. Every feature row is the last reading before the score runs, so a lead or a centered window there reads a value nobody had yet. Use `shift(-1)` only to build a target, never a feature.

### 3. Phoenix asks why its offset never changes

The same zone name gives different UTC offsets in winter and summer, except in Phoenix: Arizona does not use daylight saving time.

```python
for zone in ZONES.values():
    winter = pd.Timestamp('2024-01-15 12:00', tz='UTC').tz_convert(zone)
    summer = pd.Timestamp('2024-07-15 12:00', tz='UTC').tz_convert(zone)
    print(f'{zone:<20} {winter.strftime("%H:%M %z")}  {summer.strftime("%H:%M %z")}')
```

Expect New York at `-0500` in January and `-0400` in July, Chicago at `-0600` and `-0500`, and Phoenix at `-0700` both times.

### 4. Dr. Kim asks how old the newest encounter is today

`pd.Timestamp.now(tz='UTC')` reads the current time as an aware UTC timestamp, so it can be subtracted from the aware `prediction_time` column; a naive `pd.Timestamp.now()` would raise a `TypeError`, as in step 6.

```python
now = pd.Timestamp.now(tz='UTC')
print(now.tz, (now - features['prediction_time'].max()).days, 'days since the newest prediction time')
```

Expect `UTC` and a day count that depends on today's date: `670` on November 3, 2026, one more for each later day. The newest prediction time across both blocks is `2025-01-02 05:06` UTC.
