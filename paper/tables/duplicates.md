| Model | Duplicated in | Duplicated test blocks | Accuracy all (%) | Accuracy duplicated (%) | Accuracy without (%) | All − without (pp) | Macro-F1 without (%) | ECE (TS) duplicated | ECE (TS) without |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | official train | 15,942 | 72.17 | 81.80 | 71.96 | 0.20 | 72.47 | 0.016 | 0.011 |
| LightGBM | our train subset | 7,513 | 72.17 | 82.90 | 72.06 | 0.11 | 72.54 | 0.047 | 0.011 |
| CNN | official train | 15,942 | 78.67 ± 0.08 | 83.72 ± 0.71 | 78.56 ± 0.07 | 0.11 ± 0.01 | 78.87 ± 0.11 | 0.021 ± 0.005 | 0.005 ± 0.000 |
| CNN | our train subset | 7,513 | 78.67 ± 0.08 | 80.03 ± 1.43 | 78.65 ± 0.07 | 0.01 ± 0.01 | 78.93 ± 0.11 | 0.042 ± 0.015 | 0.005 ± 0.000 |
| Transformer | official train | 15,942 | 79.62 | 84.80 | 79.51 | 0.11 | 80.00 | 0.012 | 0.002 |
| Transformer | our train subset | 7,513 | 79.62 | 80.99 | 79.61 | 0.01 | 80.04 | 0.025 | 0.002 |
