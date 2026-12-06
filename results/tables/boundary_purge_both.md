# Two-sided boundary purge of the validation window

Per horizon h, validation rows whose effective trading day is among the first h or last h of the 505 validation trading days are dropped (first h: their labels overlap training labels; last h: their labels reach the 2022 test period); combiner, firm means and price pool are refitted; frozen forecasts and test rows untouched. Gate: the unpurged run reproduces the committed ladder (passed).

| quantity (of 69) | committed | tail (val/test) | head (train/val) | both |
|---|--:|--:|--:|--:|
| primary_holm | 38 | 37 | 37 | 37 |
| primary_genuine | 38 | 35 | 35 | 37 |
| firm_holm | 8 | 8 | 10 | 9 |
| maximal_holm | 9 | 9 | 9 | 10 |
| AND_full_holm | 0 | 0 | 0 | 0 |
| AND_genuine_holm | 0 | 0 | 0 | 0 |
| zero-text firm mean beats f_R (of 6) | 4 | 4 | 4 | 4 |

Validation rows dropped (both edges; first model per channel): {'event_driven/h5': 97, 'event_driven/h10': 262, 'event_driven/h20': 828, 'long_form/h5': 7, 'long_form/h10': 17, 'long_form/h20': 64}

Verdict flips (committed -> both): primary_genuine 1, firm 1, pool 3

Max |change| in rel. QLIKE improvement (pp, committed -> both): {"primary": 0.8551, "firm": 1.0632, "maximal": 0.7771}

## C6 (prompted LLM) on 8-Ks vs firm identity, both edges purged

| h | rel% committed | rel% both | DM | Holm p | adds |
|---|--:|--:|--:|--:|---|
| 5 | +0.518 | +0.526 | -5.06 | 2.87e-05 | True |
| 10 | +0.244 | +0.240 | -4.56 | 3.00e-04 | True |
| 20 | +0.215 | +0.245 | -3.72 | 8.16e-03 | True |

Not covered: early stopping and the training of text models used the boundary rows; redoing them needs retraining.
