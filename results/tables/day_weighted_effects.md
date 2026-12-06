# Day-weighted effect sizes for the reference ladder

Tests are day-clustered DM on daily mean loss differentials, so the tested estimand is the day-weighted mean differential. rel_file = committed filing-weighted relative QLIKE improvement; rel_day = the same quantity with each effective trading day weighted equally (the tested estimand). Vol-unit QLIKE, seed-ensemble text, committed fits; nothing refitted. Gate: rel_file, DM and p reproduce the committed tables (max abs diff 1.4e-10).

| rung | Holm survivors | sign(rel_file) != sign(rel_day), all 69 | among survivors | survivors rel_file range | survivors rel_day range | max abs(rel_day - rel_file), all 69 | corr(rel_file, rel_day) |
|---|--:|--:|--:|---|---|--:|--:|
| primary | 38 | 3 | 0 | +0.02 to +5.92% | +0.03 to +6.14% | 3.90 pp | 0.928 |
| firm | 8 | 2 | 0 | +0.08 to +0.52% | +0.12 to +0.41% | 5.61 pp | 0.933 |
| maximal | 9 | 8 | 0 | +0.00 to +4.01% | +0.00 to +4.81% | 4.33 pp | 0.896 |

## 8-K C6 (prompted Qwen3-32B) on both weightings

| rung | h | rel_file | rel_day | DM | Holm p | survives |
|---|--:|--:|--:|--:|--:|---|
| firm | 5 | +0.518% | +0.406% | -4.98 | 4.3e-05 | True |
| firm | 10 | +0.244% | +0.198% | -4.43 | 0.00053 | True |
| firm | 20 | +0.215% | +0.196% | -3.58 | 0.013 | True |
| maximal | 5 | +0.398% | +0.241% | -1.94 | 1 | False |
| maximal | 10 | +0.121% | -0.007% | +0.05 | 1 | False |
| maximal | 20 | +0.086% | +0.005% | -0.02 | 1 | False |
| primary | 5 | +1.214% | +0.915% | -5.04 | 2.5e-05 | True |
| primary | 10 | +0.998% | +0.760% | -3.76 | 0.0065 | True |
| primary | 20 | +0.658% | +0.498% | -1.98 | 0.66 | False |

## 8-K C6 loss levels (mean test QLIKE, vol units), filing- and day-weighted

drop CI = day-block bootstrap 95% CI of the day-weighted drop firm_ref - firm_ref_plus_C6 (committed mbb_ci_daily, B=2000, seed 2026).

| h | weighting | recal HAR | firm ref | firm ref + C6 | pool | pool + C6 | drop 95% CI (day) |
|--:|---|--:|--:|--:|--:|--:|---|
| 5 | file | 0.12677 | 0.12426 | 0.12362 | 0.12327 | 0.12278 |  |
| 5 | day | 0.12487 | 0.12242 | 0.12192 | 0.12193 | 0.12164 | [0.00029, 0.00068] |
| 10 | file | 0.08919 | 0.08785 | 0.08763 | 0.08687 | 0.08677 |  |
| 10 | day | 0.08923 | 0.08797 | 0.08780 | 0.08738 | 0.08738 | [0.00009, 0.00024] |
| 20 | file | 0.06506 | 0.06498 | 0.06484 | 0.06336 | 0.06330 |  |
| 20 | day | 0.06656 | 0.06642 | 0.06629 | 0.06501 | 0.06501 | [0.00006, 0.00019] |

## Survivors whose filing-weighted effect has the opposite sign

- none
