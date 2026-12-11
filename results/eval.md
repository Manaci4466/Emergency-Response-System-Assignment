# Frozen evaluation on 10 held-out days (data/Evaluation)

Written by src/evaluate.py. Settings for every policy: tick 1 s, tau 0.5, reposition interval 300 s, max move 900 s, models/forecaster.json (read only). Every plan: 0 validator errors (statistics included). Per-day values: results/eval_per_day.csv.

## Per policy: mean ± standard deviation over days

| Policy | Deadlines met % | Critical on time % | Weighted missed | Avg response (s) | Unhandled | Overtime (s) | Moves | Move time (s) | Moves cut by a dispatch |
|---|---|---|---|---|---|---|---|---|---|
| csp+none | 48.4 ± 7.5 | 20.1 ± 8.8 | 814.2 ± 156.4 | 2045.7 ± 491.4 | 5.8 ± 5.6 | 39047.7 ± 10954.9 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| greedy+none | 37.5 ± 8.2 | 15.2 ± 7.8 | 938.4 ± 170.8 | 2490.8 ± 659.8 | 12.0 ± 12.0 | 49444.5 ± 6142.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| csp+tod | 49.9 ± 7.1 | 22.1 ± 11.0 | 789.9 ± 145.8 | 1978.6 ± 472.3 | 6.4 ± 7.9 | 37277.3 ± 6926.3 | 219.5 ± 34.0 | 88171.5 ± 14465.1 | 53.1 ± 8.8 |
| csp+persistence | 51.9 ± 6.9 | 25.6 ± 8.1 | 757.0 ± 152.0 | 1878.2 ± 345.7 | 4.0 ± 5.1 | 40847.1 ± 11190.6 | 175.8 ± 23.3 | 74870.5 ± 11006.5 | 47.9 ± 4.8 |
| csp+linear | 52.3 ± 6.9 | 27.6 ± 9.3 | 747.9 ± 156.9 | 1843.8 ± 336.9 | 4.4 ± 4.4 | 38346.0 ± 6062.4 | 248.2 ± 32.6 | 101836.3 ± 13724.3 | 57.0 ± 7.1 |
| csp+mlp | 51.9 ± 7.0 | 26.6 ± 8.4 | 753.8 ± 153.0 | 1833.3 ± 325.5 | 4.7 ± 4.9 | 36365.5 ± 7951.5 | 219.5 ± 22.8 | 92344.7 ± 11056.2 | 46.1 ± 3.6 |

## Paired comparisons (same days): mean difference A - B and days better / equal / worse for A

| A | B | deadlines_met_pct (mean diff; b/e/w) | critical_on_time_pct (mean diff; b/e/w) | weighted_missed (mean diff; b/e/w) |
|---|---|---|---|---|
| greedy+none | csp+none | -10.89; 0/0/10 | -4.96; 0/2/8 | +124.20; 0/0/10 |
| csp+tod | csp+none | +1.50; 5/0/5 | +2.00; 6/1/3 | -24.30; 7/0/3 |
| csp+persistence | csp+none | +3.55; 9/0/1 | +5.51; 8/1/1 | -57.20; 10/0/0 |
| csp+linear | csp+none | +3.92; 9/0/1 | +7.46; 8/0/2 | -66.30; 10/0/0 |
| csp+mlp | csp+none | +3.57; 9/0/1 | +6.43; 8/1/1 | -60.40; 9/0/1 |
| csp+mlp | csp+tod | +2.07; 7/0/3 | +4.44; 6/2/2 | -36.10; 7/0/3 |
| csp+mlp | csp+persistence | +0.02; 5/1/4 | +0.93; 6/1/3 | -3.20; 6/1/3 |
