# Forecast quality

Written by src/evaluate.py (tools/forecast_eval.py writes the same file). MSE: mean over samples and the 18 outputs of (forecast - target)^2. Hit rate per vehicle type: over the samples where that type has demand in the next hour, the fraction in which the forecast's top district (ties: lowest number) is one of the districts with the highest actual demand. The validation days were also used to choose H, the learning rate and the early-stopping epoch; the evaluation days (seed 73) were not used for anything before this.

## Validation days (seed 42) (24 days, 127 samples per day)

| Forecaster | MSE | Hit rate Ambulance | Hit rate FireTruck | Hit rate PoliceUnit | Hit rate mean |
|---|---|---|---|---|---|
| tod | 19.4046 | 17.1% | 19.8% | 19.5% | 18.8% |
| persistence | 23.9483 | 53.9% | 47.0% | 49.8% | 50.2% |
| linear | 9.1309 | 87.2% | 55.7% | 69.0% | 70.6% |
| mlp | 3.9032 | 92.3% | 75.1% | 87.9% | 85.1% |

## Evaluation days (seed 73) (10 days, 127 samples per day)

| Forecaster | MSE | Hit rate Ambulance | Hit rate FireTruck | Hit rate PoliceUnit | Hit rate mean |
|---|---|---|---|---|---|
| tod | 19.5570 | 12.9% | 17.8% | 16.4% | 15.7% |
| persistence | 24.6850 | 53.7% | 48.0% | 49.2% | 50.3% |
| linear | 9.5778 | 83.9% | 52.8% | 67.4% | 68.0% |
| mlp | 4.2792 | 92.8% | 74.9% | 87.6% | 85.1% |
