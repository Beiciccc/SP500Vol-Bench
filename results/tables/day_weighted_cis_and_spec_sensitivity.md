# Day-weighted intervals, zero-text Holm, and specification sensitivity

Arithmetic on committed tables only. Gates passed: the 8-K h=5 drop interval and the post-cutoff interval are reproduced, every point estimate lies inside its interval, and the primary specification gives 0 cells passing all three references on both seed bases.

## Day-weighted relative improvement (%), survivors

| reference | survivors | median rel% (day) | intervals excluding 0 |
|---|--:|--:|--:|
| primary | 38 | 1.63 | 38 of 38 |
| firm | 8 | 0.23 | 8 of 8 |
| maximal | 9 | 1.85 | 9 of 9 |

Prompted Qwen3-32B on 8-Ks against the firm-identity reference:

| h | rel% filing-weighted | rel% day-weighted | 95% interval |
|---|--:|--:|---|
| 5 | +0.52 | +0.41 | [0.24, 0.56] |
| 10 | +0.24 | +0.20 | [0.10, 0.28] |
| 20 | +0.21 | +0.20 | [0.09, 0.29] |

## Zero-text firm mean against recalibrated HAR (six comparisons)

| channel | h | rel% (filing-weighted) | clustered DM | raw p | Holm p (6) |
|---|--:|--:|--:|--:|--:|
| event_driven | 5 | +1.98 | -3.50 | 0.0005 | 0.0025 |
| event_driven | 10 | +1.50 | -1.74 | 0.0826 | 0.1652 |
| event_driven | 20 | +0.12 | -0.17 | 0.8630 | 0.8630 |
| long_form | 5 | +0.17 | -2.26 | 0.0241 | 0.0723 |
| long_form | 10 | +1.70 | -4.08 | 0.0000 | 0.0003 |
| long_form | 20 | -1.39 | -3.13 | 0.0018 | 0.0071 |

Better than recalibrated HAR on the day-clustered test (DM < 0) at raw p<.05: 4 of 6; after Holm over the six: 3 of 6. The filing-weighted rel% has the opposite sign in 1 of 6 comparisons (long_form h=20).

## Cells passing all three references under other specifications

| basis | firm term | price pool | firm survivors | pool survivors | all three |
|---|---|---|--:|--:|--:|
| seed ensemble | valmean | eqw_pool | 8 | 17 | 2 |
| seed ensemble | valmean | fitted_pool | 8 | 9 | 0 |
| seed ensemble | valmean | valbest_single | 8 | 34 | 6 |
| single seed | ebshrink | eqw_pool | 8 | 19 | 2 |
| single seed | ebshrink | fitted_pool | 8 | 8 | 0 |
| single seed | ebshrink | valbest_single | 8 | 28 | 5 |
| single seed | pit252 | eqw_pool | 14 | 19 | 9 |
| single seed | pit252 | fitted_pool | 14 | 8 | 8 |
| single seed | pit252 | valbest_single | 14 | 28 | 14 |
| single seed | trainmean | eqw_pool | 10 | 19 | 7 |
| single seed | trainmean | fitted_pool | 10 | 8 | 4 |
| single seed | trainmean | valbest_single | 10 | 28 | 9 |
| single seed | valmean | eqw_pool | 8 | 19 | 2 |
| single seed | valmean | fitted_pool | 8 | 8 | 0 |
| single seed | valmean | valbest_single | 8 | 28 | 5 |
