# ACIT reviewer analyses: ToN_IoT

| cell | cond | macro-F1 | ECE | Brier | NLL | compression | FPR | FNR |
|---|---|---|---|---|---|---|---|---|
| group_dedup/binary | none | 0.752±0.019 | 0.0812 | 0.0900 | 0.177 | 0.810 | 0.536 | 0.014 |
| group_dedup/binary | slog | 0.931±0.012 | 0.0050 | 0.0185 | 0.040 | 0.370 | 0.138 | 0.006 |
| group_dedup/multiclass | none | 0.330±0.014 | 0.1566 | 0.3885 | 0.769 | 0.810 | nan | nan |
| group_dedup/multiclass | slog | 0.686±0.009 | 0.0061 | 0.0548 | 0.164 | 0.372 | nan | nan |
| standard/binary | none | 0.901±0.007 | 0.0521 | 0.0456 | 0.102 | 0.875 | 0.184 | 0.007 |
| standard/binary | slog | 0.771±0.012 | 0.0171 | 0.0530 | 0.181 | 0.356 | 0.547 | 0.007 |
| standard/multiclass | none | 0.443±0.005 | 0.0899 | 0.4780 | 1.179 | 0.875 | nan | nan |
| standard/multiclass | slog | 0.691±0.025 | 0.1388 | 0.3221 | 0.853 | 0.356 | nan | nan |
