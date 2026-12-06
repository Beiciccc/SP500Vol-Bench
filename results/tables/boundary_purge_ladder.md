# Boundary-purge sensitivity of the reference ladder

Validation rows whose forward h-day label window [d+1, d+h] reaches into the 2022 test period (effective day in the last h of 505 validation trading days) are dropped; the combiner weights, firm means and price-pool weights are refitted on the purged validation rows. Test rows and frozen forecasts are untouched. Gate: the unpurged run reproduces the committed tables to <1e-9 (passed).

| quantity | committed | purged |
|---|---|---|
| primary_holm (of 69) | 38 | 37 |
| primary_genuine (of 69) | 38 | 35 |
| firm_holm (of 69) | 8 | 8 |
| maximal_holm (of 69) | 9 | 9 |
| AND_full_holm (of 69) | 0 | 0 |
| AND_genuine_holm (of 69) | 0 | 0 |
| zero-text firm mean beats f_R (comparisons of 6) | 4 | 4 |

Verdict flips: {'primary_genuine': 3, 'firm_holm': 0, 'maximal_holm': 2}

Max |change| in rel. QLIKE improvement (pp): {"primary_rel_pct": 0.3871, "firm_rel_pct": 0.5978, "maximal_rel_pct": 0.3398}

Validation rows dropped per channel/horizon (first model of each channel): {'event_driven/h5': 34, 'event_driven/h10': 112, 'event_driven/h20': 349, 'long_form/h5': 0, 'long_form/h10': 9, 'long_form/h20': 30}

## C6 (prompted LLM) on 8-Ks vs the firm-identity reference

| h | rel% committed | rel% purged | DM purged | Holm p purged | adds (Holm) purged |
|---|---|---|---|---|---|
| 5 | +0.518 | +0.523 | -5.03 | 3.36e-05 | True |
| 10 | +0.244 | +0.249 | -4.48 | 4.34e-04 | True |
| 20 | +0.215 | +0.233 | -3.71 | 8.21e-03 | True |

Not covered: early stopping of trained text models also used these validation labels and cannot be redone without retraining; C6 is zero-shot and has no early stopping.
