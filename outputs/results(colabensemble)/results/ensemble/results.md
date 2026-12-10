# Model combination results (test split, mean ± std over seeds [0, 1, 2])

Fallback thresholds and the reference single model are chosen on the validation split only.

## Summary

| task       | method                                   | kind     |   seeds | test accuracy (%)   | test balanced_accuracy (%)   | test macro_f1 (%)   | val macro_f1 (%)   | threshold (per seed)   | test fallback rate (%)   |   Δ macro-F1 vs best single (pts) |   Δ bal. acc vs best single (pts) | reference single model   |
|:-----------|:-----------------------------------------|:---------|--------:|:--------------------|:-----------------------------|:--------------------|:-------------------|:-----------------------|:-------------------------|----------------------------------:|----------------------------------:|:-------------------------|
| all_assets | avg(efficientnet_b2 + densenet121)       | ensemble |       3 | 99.73 ± 0.03        | 94.03 ± 1.10                 | 94.22 ± 0.85        | 99.54 ± 0.25       |                        |                          |                              1.97 |                              2.17 | densenet121              |
| all_assets | fallback(efficientnet_b2 -> densenet121) | fallback |       3 | 99.67 ± 0.05        | 92.95 ± 1.28                 | 93.50 ± 0.82        | 99.62 ± 0.18       | 0.77, 0.51, 0.65       | 1.0                      |                              1.25 |                              1.09 | densenet121              |
| all_assets | efficientnet_b2                          | single   |       3 | 99.61 ± 0.08        | 92.60 ± 2.35                 | 93.07 ± 0.48        | 99.51 ± 0.22       |                        |                          |                              0.83 |                              0.74 | densenet121              |
| all_assets | fallback(densenet121 -> efficientnet_b2) | fallback |       3 | 99.63 ± 0.05        | 92.67 ± 1.71                 | 92.98 ± 1.40        | 99.62 ± 0.18       | 0.00, 0.71, 0.00       | 0.3                      |                              0.73 |                              0.81 | densenet121              |
| all_assets | densenet121                              | single   |       3 | 99.61 ± 0.05        | 91.86 ± 1.27                 | 92.25 ± 1.32        | 99.59 ± 0.13       |                        |                          |                              0    |                              0    | densenet121              |

## Per-class test recall (%), mean over seeds

| task       | class                                    |   support |   efficientnet_b2 |   densenet121 |   avg(efficientnet_b2 + densenet121) |   fallback(densenet121 -> efficientnet_b2) |   fallback(efficientnet_b2 -> densenet121) |
|:-----------|:-----------------------------------------|----------:|------------------:|--------------:|-------------------------------------:|-------------------------------------------:|-------------------------------------------:|
| all_assets | glass_insulator/good                     |        29 |              94.3 |          95.4 |                                 96.6 |                                       93.1 |                                       93.1 |
| all_assets | glass_insulator/missing_cap              |        30 |              67.8 |          61.1 |                                 64.4 |                                       64.4 |                                       66.7 |
| all_assets | lightning_rod_suspension/good            |       231 |              99.6 |         100   |                                100   |                                      100   |                                      100   |
| all_assets | lightning_rod_suspension/rust            |        20 |              96.7 |          95   |                                 96.7 |                                       95   |                                       95   |
| all_assets | polymer_insulator_upper_shackle/corrosão |         0 |               0   |           0   |                                  0   |                                        0   |                                        0   |
| all_assets | polymer_insulator_upper_shackle/normal   |         0 |               0   |           0   |                                  0   |                                        0   |                                        0   |
| all_assets | vari_grip/bird_nest                      |        23 |              91.3 |          89.9 |                                 92.8 |                                       92.8 |                                       92.8 |
| all_assets | vari_grip/good                           |       238 |              98.9 |          98.7 |                                 99.2 |                                       98.7 |                                       99   |
| all_assets | vari_grip/rust                           |        20 |              90   |          90   |                                 96.7 |                                       93.3 |                                       93.3 |
| all_assets | yoke_suspension/good                     |      5742 |              99.9 |          99.9 |                                100   |                                       99.9 |                                      100   |
| all_assets | yoke_suspension/rust                     |        20 |              95   |          96.7 |                                100   |                                       96.7 |                                       96.7 |
