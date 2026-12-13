# Next-Hour Chicago Beach Air Temperature Forecast

## Executive Summary

[Which option does the test evidence support: keep persistence, switch to the model, or switch only at one station? Give both test MAEs and their gap in degrees Celsius. Name the selected regressor, the release period, and what one forecast represents.]

## Data and Cleaning

[Summarize the release audit, station coverage, timestamp handling, and range-rule effects.]

![Release exploration](output/q1_visualizations.png)

## Patterns

[Report one or two training-only monthly or local-hour patterns.]

![Training patterns](output/q5_patterns.png)

## Forecast Design

[Describe the exact next-hour target, persistence baseline, past-only features, pipeline preprocessing, and chronological splits.]

## Model Results

[Replace the four metric rows below with the two Q7 validation rows and two Q8 test rows; keep this six-column layout.]

| Evaluation set | Model | MAE | RMSE | R2 | n |
|---|---|---:|---:|---:|---:|
| Validation | persistence_baseline | [value] | [value] | [value] | [value] |
| Validation | student_model | [value] | [value] | [value] | [value] |
| Test | persistence_baseline | [value] | [value] | [value] | [value] |
| Test | student_model | [value] | [value] | [value] | [value] |

[Compare both forecasts on validation using the table. Compare them again on test, then apply the decision rule to each station: name the stations where the model's test MAE is lower and any where persistence stays.]

![Final model results](output/q8_final_visualizations.png)

## Limitations

[Give concrete limitations tied to the two-station release, sensor missingness, predictors, chronological evaluation, or deployment assumptions. Say where the forecast should not be relied on and what one test period cannot show.]
