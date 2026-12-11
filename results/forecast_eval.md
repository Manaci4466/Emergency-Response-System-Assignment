# Forecast quality on the 24 validation days (127 samples per day)

Written by tools/forecast_eval.py. The validation days were also used to choose H, the learning rate and the early-stopping epoch.

| Forecaster | MSE | Hit rate Ambulance | Hit rate FireTruck | Hit rate PoliceUnit | Hit rate mean |
|---|---|---|---|---|---|
| tod | 19.4046 | 17.1% | 19.8% | 19.5% | 18.8% |
| persistence | 23.9483 | 53.9% | 47.0% | 49.8% | 50.2% |
| linear | 9.1309 | 87.2% | 55.7% | 69.0% | 70.6% |
| mlp | 3.9032 | 92.3% | 75.1% | 87.9% | 85.1% |
