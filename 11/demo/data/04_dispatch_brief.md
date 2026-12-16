# June dispatch forecast

## Executive Summary

For the 12 New York zones studied, the random forest forecast recorded yellow taxi pickups more accurately than the weekly rule. Across 8,640 June 2023 forecasts, mean absolute error (MAE) fell from 32.3 to 22.2 pickups per zone per hour. The largest improvement came at 18:00, when MAE fell by 23 pickups.

## Data and Cleaning

The NYC Taxi and Limousine Commission files cover January through June 2023. The analysis used January’s 12 busiest zones. The release passed all 11 file and table checks.

Of 30,000 sampled trips, 16,658 fell outside those zones. Invalid passenger counts affected 246 remaining records. Those trips still counted as pickups. Recounting 2,600 LaGuardia trips on January 6 reproduced the course release’s hourly totals for that day.

The full release supplied the forecasts. The grid included 375 combinations of zone and hour with zero recorded pickups. Tracking time in UTC kept each hourly step consistent through the spring clock change.

![Positive counts and one week of pickups at JFK and Midtown](01_release_exploration.png)

## Patterns

Training counts peaked on Thursdays at 18:00, averaging 344.1 pickups per zone. Weekend midnights averaged 39.2 more pickups than weekday midnights across all zones. JFK went the other way, averaging 34.5 fewer. These differences motivated testing a model that could vary the weekend adjustment across zones.

![Training averages by New York weekday and hour](03_patterns.png)

## Forecast Design

At the start of each hour, the weekly rule repeats the count from 168 elapsed hours earlier. Across all 32,532 eligible training rows, that count had a correlation of 0.94 with the target. This made it a useful benchmark.

The fitted models also used the zone, calendar and recent completed counts. Each pipeline learned its preprocessing from January through April. The forest had lower May MAE than either Ridge setting. The final fit included May and kept the forest settings fixed.

## Model Results

Both forecasts used the same hours in each period. MAE and RMSE are in pickups per zone per hour.

| Evaluation set | Model | MAE | RMSE | R2 | n |
| --- | --- | --- | --- | --- | --- |
| Validation | Weekly rule | 29.437 | 46.378 | 0.876 | 8928 |
| Validation | Random forest | 21.911 | 33.280 | 0.936 | 8928 |
| Test | Weekly rule | 32.285 | 50.224 | 0.839 | 8640 |
| Test | Random forest | 22.216 | 33.808 | 0.927 | 8640 |

The forest reduced MAE by 7.5 pickups in May and 10.1 in June. It had lower June MAE in all 12 zones, all 24 local hours and all five calendar weeks, including two partial weeks.

The improvement averaged just 1.1 pickups at 04:00. At that hour, the forest’s average miss of 3.9 pickups amounted to 31% of the mean count.

![June error in pickups and as a percentage of average volume](04_hourly_error.png)

JFK had the largest forest MAE, 34.2 pickups against the weekly rule’s 43.1. At 22:00 on June 5, the weekly rule repeated Memorial Day’s 655 pickups. The recorded count was 493.

![The first week of June at JFK](04_final_results.png)

## Limitations

The records omit unmet requests. A reporting outage can look like a quiet hour. The forecasts assume completed counts arrive immediately, and one June gives limited evidence about other seasons. Staffing decisions also depend on how many extra pickups a shift can accommodate.
