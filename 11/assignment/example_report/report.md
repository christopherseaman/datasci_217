# Next-Hour Chicago Beach Air Temperature Forecast: Example Structure

> The numbers below illustrate the format using fictional data.

## Executive Summary

Does Ridge improve on repeating the current temperature one hour ahead? Across 100 test forecasts at two stations, Ridge reduced mean absolute error by 0.05 °C.

## Data and Cleaning

One station recorded 98 of 100 expected hours and the other recorded 95. Keeping the seven empty hours in the grid prevented lags from skipping gaps.

## Patterns

Training temperatures averaged 14 °C at noon and 10 °C at midnight. Temperature and humidity moved in opposite directions (correlation −0.42). That association alone cannot establish whether humidity improves a forecast.

## Forecast Design

Persistence repeated each station’s current reading. Ridge used the same reading alongside earlier measurements and calendar features. The pipeline learned replacement medians from training data so later readings could not influence validation.

## Model Results

| Evaluation set | Model | MAE | RMSE | R2 | n |
|---|---|---:|---:|---:|---:|
| Validation | persistence_baseline | 1.23 | 1.75 | 0.81 | 100 |
| Validation | student_model | 1.11 | 1.62 | 0.84 | 100 |
| Test | persistence_baseline | 1.34 | 1.88 | 0.79 | 100 |
| Test | student_model | 1.29 | 1.82 | 0.80 | 100 |

Ridge reduced MAE by 0.12 °C on validation and 0.05 °C on test. Its test improvement averaged 0.10 °C at one station. The forecasts tied at the other station. The monthly comparison favored Ridge in four of six months.

## Limitations

Both forecasts require an observed temperature at the cutoff. The comparison leaves open how either method performs during a sensor outage.
