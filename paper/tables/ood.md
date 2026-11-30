| Model | Probe | AUROC (MSP) | AUROC (entropy) | AUROC (energy) | AUROC (byte entropy) | Abstained at 99% (%) | APS 95% set size | Most frequent prediction |
|---|---|---|---|---|---|---|---|---|
| LightGBM | AES-CTR | 0.910 | 0.888 | – | 0.911 | 100.00 | 18.66 | 7z (15.65 %) |
| LightGBM | random | 0.910 | 0.888 | – | 0.911 | 100.00 | 18.65 | 7z (15.58 %) |
| CNN | AES-CTR | 0.930 ± 0.001 | 0.915 ± 0.004 | 0.784 ± 0.003 | 0.911 ± 0.000 | 99.97 ± 0.01 | 15.42 ± 1.07 | 7z (69.84 %) |
| CNN | random | 0.930 ± 0.001 | 0.916 ± 0.004 | 0.784 ± 0.003 | 0.911 ± 0.000 | 99.96 ± 0.02 | 15.42 ± 1.09 | 7z (69.98 %) |
| Transformer | AES-CTR | 0.936 | 0.926 | 0.906 | 0.911 | 99.85 | 15.21 | xz (22.14 %) |
| Transformer | random | 0.937 | 0.926 | 0.907 | 0.911 | 99.80 | 15.23 | xz (22.28 %) |
