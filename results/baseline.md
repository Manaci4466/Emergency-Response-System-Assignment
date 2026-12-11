# Baseline (policy csp, --reposition none, tau 0.5, tick 1 s)

Written by tools/freeze_baseline.py. Files: results/baseline/<scenario>/.

| Scenario | Incidents | Handled | Deadlines met | Critical on time | Weighted missed | Avg response | 1-skill on time | 2-skill on time | Unhandled at end | Overtime | Team sizes | Moves | Validator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scenario1 | 420 | 414 | 39.5% | 8/63 | 978 | 2403.4 s | 127 / 239 | 39 / 181 | 6 | 40099.4 s | 390 x size 1, 24 x size 2 | 0 | 0 errors, 254 warnings |
| small | 7 | 7 | 28.6% | 1/2 | 24 | 112.8 s | - | - | - | - | - | 0 | 0 errors, 5 warnings |
| medium | 12 | 12 | 91.7% | 6/6 | 4 | 34.6 s | - | - | - | - | - | 0 | 0 errors, 1 warnings |
| large | 20 | 20 | 65.0% | 5/8 | 36 | 1319.2 s | - | - | - | - | - | 0 | 0 errors, 7 warnings |
