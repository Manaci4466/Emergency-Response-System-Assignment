# Frozen evaluation on 10 held-out days (data/Evaluation_scale07)

Written by src/evaluate.py. Settings for every policy: tick 1 s, tau 0.5, reposition interval 300 s, max move 900 s, models/forecaster.json (read only). Every plan: 0 validator errors (statistics included). Per-day values: results/eval_per_day_scale07.csv.

## Per policy: mean ± standard deviation over days

| Policy | Deadlines met % | Critical on time % | Weighted missed | Avg response (s) | Unhandled | Overtime (s) | Moves | Move time (s) | Moves cut by a dispatch |
|---|---|---|---|---|---|---|---|---|---|
| csp+none | 72.9 ± 5.1 | 32.9 ± 10.3 | 363.5 ± 64.7 | 901.7 ± 198.9 | 0.0 ± 0.0 | 20792.6 ± 5861.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| greedy+none | 69.0 ± 4.5 | 30.3 ± 10.6 | 398.1 ± 69.1 | 944.9 ± 184.7 | 0.0 ± 0.0 | 23039.7 ± 5542.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| csp+tod | 73.9 ± 4.3 | 36.7 ± 9.8 | 345.7 ± 52.3 | 889.1 ± 171.9 | 0.1 ± 0.3 | 19576.0 ± 3350.4 | 293.7 ± 24.6 | 124044.9 ± 11106.6 | 58.0 ± 5.4 |
| csp+persistence | 75.2 ± 4.6 | 39.8 ± 11.9 | 330.8 ± 59.5 | 816.2 ± 183.3 | 0.0 ± 0.0 | 19439.2 ± 3516.4 | 232.9 ± 18.5 | 102551.0 ± 7735.7 | 48.4 ± 9.1 |
| csp+linear | 75.9 ± 4.8 | 44.2 ± 11.6 | 313.0 ± 58.1 | 826.6 ± 168.4 | 0.0 ± 0.0 | 20494.0 ± 4324.5 | 347.6 ± 23.3 | 151849.4 ± 12646.5 | 55.5 ± 8.0 |
| csp+mlp | 75.4 ± 6.1 | 45.0 ± 13.9 | 315.9 ± 74.8 | 826.7 ± 183.1 | 0.0 ± 0.0 | 20239.5 ± 3779.7 | 309.2 ± 10.5 | 133626.6 ± 6812.7 | 50.6 ± 4.6 |

## Paired comparisons (same days): mean difference A - B and days better / equal / worse for A

| A | B | deadlines_met_pct (mean diff; b/e/w) | critical_on_time_pct (mean diff; b/e/w) | weighted_missed (mean diff; b/e/w) |
|---|---|---|---|---|
| greedy+none | csp+none | -3.90; 0/0/10 | -2.61; 2/2/6 | +34.60; 1/0/9 |
| csp+tod | csp+none | +1.04; 8/0/2 | +3.85; 7/3/0 | -17.80; 8/0/2 |
| csp+persistence | csp+none | +2.31; 9/0/1 | +6.93; 8/1/1 | -32.70; 9/0/1 |
| csp+linear | csp+none | +3.05; 9/0/1 | +11.32; 10/0/0 | -50.50; 10/0/0 |
| csp+mlp | csp+none | +2.50; 8/0/2 | +12.10; 8/2/0 | -47.60; 9/0/1 |
| csp+mlp | csp+tod | +1.46; 7/0/3 | +8.25; 7/2/1 | -29.80; 8/0/2 |
| csp+mlp | csp+persistence | +0.18; 4/2/4 | +5.17; 8/1/1 | -14.90; 6/0/4 |
