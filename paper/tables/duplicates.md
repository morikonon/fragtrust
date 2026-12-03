| Model | Duplicated in | Duplicated test blocks | Accuracy all (%) | Accuracy duplicated (%) | Accuracy without (%) | All − without (pp) | Macro-F1 without (%) | ECE (TS) duplicated | ECE (TS) without |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | official train | 15,942 | 72.16±0.04 | 81.80±0.08 | 71.95±0.04 | 0.20±0.0009 | 72.45±0.07 | 0.016±0.001 | 0.011±0.0002 |
| LightGBM | our train subset | 7,513 | 72.16±0.04 | 82.84±0.10 | 72.05±0.04 | 0.11±0.0006 | 72.52±0.07 | 0.047±0.0007 | 0.011±0.0001 |
| CNN-M | official train | 15,942 | 78.72±0.11 | 83.92±0.62 | 78.61±0.10 | 0.11±0.01 | 78.95±0.16 | 0.021±0.003 | 0.005±0.0005 |
| CNN-M | our train subset | 7,513 | 78.72±0.11 | 80.35±1.15 | 78.71±0.10 | 0.02±0.01 | 79.01±0.16 | 0.043±0.011 | 0.005±0.0005 |
| Transformer | official train | 15,942 | 79.74±0.10 | 84.81±0.12 | 79.63±0.10 | 0.11±0.003 | 80.12±0.10 | 0.013±0.002 | 0.002±0.0002 |
| Transformer | our train subset | 7,513 | 79.74±0.10 | 80.95±0.14 | 79.72±0.10 | 0.01±0.002 | 80.16±0.11 | 0.027±0.002 | 0.002±0.0002 |
| CNN-M ensemble | official train | 15,942 | 80.10 | 85.06 | 79.99 | 0.11 | 80.28 | 0.016 | 0.010 |
| CNN-M ensemble | our train subset | 7,513 | 80.10 | 81.39 | 80.08 | 0.01 | 80.33 | 0.031 | 0.010 |
| ByteResNet (pretrained) | official train | 15,942 | 82.05 | 86.99 | 81.95 | 0.10 | 82.49 | 0.014 | 0.004 |
| ByteResNet (pretrained) | our train subset | 7,513 | 82.05 | 81.29 | 82.06 | -0.01 | 82.54 | 0.025 | 0.004 |
