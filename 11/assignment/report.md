# Next-Hour Chicago Beach Air Temperature Forecast

## Executive Summary

[Which forecast had lower test MAE, and by how many degrees Celsius? Identify the model, stations and period your answer covers.]

## Data and Cleaning

[Summarize the audit and station coverage. What evidence shows that cleaning preserved usable readings and distinguished them from gaps?]

![Release exploration](output/q1_visualizations.png)

## Patterns

[Report a training pattern with numbers from Q5. What does one correlation tell you, and what remains uncertain?]

![Training patterns](output/q5_patterns.png)

## Forecast Design

[Describe what each forecast could use at the cutoff. How did your split and preprocessing keep future information out of the comparison?]

## Model Results

[Replace the table with the four rows from Q9. Delete this prompt.]

| Evaluation set | Model | MAE | RMSE | R2 | n |
|---|---|---:|---:|---:|---:|
| Validation | persistence_baseline | [value] | [value] | [value] | [value] |
| Validation | student_model | [value] | [value] | [value] | [value] |
| Test | persistence_baseline | [value] | [value] | [value] | [value] |
| Test | student_model | [value] | [value] | [value] | [value] |

[Compare the forecasts on validation and test using your numbers. Where does the overall test result hold across stations and months?]

![Final model results](output/q8_final_visualizations.png)

## Limitations

[Give a specific limitation of the data or evaluation. How does it narrow your conclusion?]
