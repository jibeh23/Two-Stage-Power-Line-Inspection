# efficientnet_b2_baseline: test split, mean ± std over 3 seeds

## Overall

| task       |   seeds | accuracy (%)   | balanced acc (%)   | macro-F1 (%)   | best epoch   |
|:-----------|--------:|:---------------|:-------------------|:---------------|:-------------|
| all_assets |       3 | 99.61 ± 0.08   | 92.60 ± 2.35       | 93.07 ± 0.48   | 21, 24, 12   |

## Per class

| task       | class                                    |   support | recall (%)   | F1 (%)       |
|:-----------|:-----------------------------------------|----------:|:-------------|:-------------|
| all_assets | glass_insulator/good                     |        29 | 94.25 ± 1.99 | 82.87 ± 1.62 |
| all_assets | glass_insulator/missing_cap              |        30 | 67.78 ± 6.94 | 78.07 ± 4.13 |
| all_assets | lightning_rod_suspension/good            |       231 | 99.57 ± 0.75 | 98.87 ± 1.23 |
| all_assets | lightning_rod_suspension/rust            |        20 | 96.67 ± 2.89 | 98.29 ± 1.48 |
| all_assets | polymer_insulator_upper_shackle/corrosão |         0 | 0.00 ± 0.00  | 0.00 ± 0.00  |
| all_assets | polymer_insulator_upper_shackle/normal   |         0 | 0.00 ± 0.00  | 0.00 ± 0.00  |
| all_assets | vari_grip/bird_nest                      |        23 | 91.30 ± 7.53 | 90.02 ± 0.39 |
| all_assets | vari_grip/good                           |       238 | 98.88 ± 0.97 | 98.54 ± 0.19 |
| all_assets | vari_grip/rust                           |        20 | 90.00 ± 8.66 | 94.59 ± 4.93 |
| all_assets | yoke_suspension/good                     |      5742 | 99.92 ± 0.13 | 99.95 ± 0.05 |
| all_assets | yoke_suspension/rust                     |        20 | 95.00 ± 8.66 | 96.48 ± 4.16 |

## Per asset

| asset                    |    n | accuracy (%)   | balanced acc (%)   | macro-F1 (%)   |
|:-------------------------|-----:|:---------------|:-------------------|:---------------|
| glass_insulator          |   59 | 80.79 ± 2.59   | 81.02 ± 2.51       | 80.47 ± 2.87   |
| lightning_rod_suspension |  251 | 99.34 ± 0.46   | 98.12 ± 1.07       | 98.96 ± 0.61   |
| vari_grip                |  281 | 97.63 ± 0.41   | 93.39 ± 5.07       | 94.40 ± 1.59   |
| yoke_suspension          | 5762 | 99.91 ± 0.12   | 97.46 ± 4.30       | 98.22 ± 2.08   |

