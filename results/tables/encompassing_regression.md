# Forecast-encompassing regression: RV = a + b*f_HAR + g*f_text + e (test, HAC lag h-1)
g is the coefficient on the text-only forecast given the HAR-RV forecast. The regression is in levels, fitted on the test split of the seed-2026 runs, with HAC standard errors at lag h-1. Because a, b and g are fitted in-sample on the test split, g is a conditional-correlation diagnostic and not an out-of-sample loss reduction. A significantly positive g means that the text forecast is correlated with realised volatility beyond the HAR-RV forecast.


## long_form
| model | h | g (text coef) | HAC t | p | verdict |
|---|---|---|---|---|---|
| B1_bow_ridge | 5 | +0.145 | +4.61 | 0.0000 | positive, significant |
| B1_bow_ridge | 10 | +0.177 | +4.21 | 0.0000 | positive, significant |
| B1_bow_ridge | 20 | +0.200 | +4.26 | 0.0000 | positive, significant |
| B2_tfidf_ridge | 5 | +0.698 | +16.23 | 0.0000 | positive, significant |
| B2_tfidf_ridge | 10 | +0.668 | +17.26 | 0.0000 | positive, significant |
| B2_tfidf_ridge | 20 | +0.690 | +21.12 | 0.0000 | positive, significant |
| B3_lm_linear | 5 | +0.652 | +6.82 | 0.0000 | positive, significant |
| B3_lm_linear | 10 | +0.722 | +7.31 | 0.0000 | positive, significant |
| B3_lm_linear | 20 | +0.707 | +9.99 | 0.0000 | positive, significant |
| B4_lm_features | 5 | +1.123 | +5.93 | 0.0000 | positive, significant |
| B4_lm_features | 10 | +0.554 | +5.94 | 0.0000 | positive, significant |
| B4_lm_features | 20 | +0.566 | +8.60 | 0.0000 | positive, significant |
| C1_bert_s1 | 5 | +0.327 | +2.41 | 0.0160 | positive, significant |
| C1_bert_s1 | 10 | +0.109 | +4.41 | 0.0000 | positive, significant |
| C1_bert_s1 | 20 | +0.511 | +16.62 | 0.0000 | positive, significant |
| C2_finbert_s1 | 5 | +0.439 | +8.74 | 0.0000 | positive, significant |
| C2_finbert_s1 | 10 | +0.534 | +14.40 | 0.0000 | positive, significant |
| C2_finbert_s1 | 20 | +1.483 | +7.32 | 0.0000 | positive, significant |
| C2_finbert_s2 | 5 | +0.783 | +11.89 | 0.0000 | positive, significant |
| C2_finbert_s2 | 10 | +0.365 | +9.68 | 0.0000 | positive, significant |
| C2_finbert_s2 | 20 | +0.034 | +0.28 | 0.7758 | not significant |
| C2_finbert_s3 | 5 | +0.416 | +12.44 | 0.0000 | positive, significant |
| C2_finbert_s3 | 10 | +0.679 | +11.25 | 0.0000 | positive, significant |
| C2_finbert_s3 | 20 | +0.290 | +9.18 | 0.0000 | positive, significant |
| C2_finbert_s4 | 5 | +0.295 | +2.81 | 0.0049 | positive, significant |
| C2_finbert_s4 | 10 | +0.375 | +11.05 | 0.0000 | positive, significant |
| C2_finbert_s4 | 20 | +0.459 | +14.86 | 0.0000 | positive, significant |
| C3_roberta_s1 | 5 | +0.447 | +11.63 | 0.0000 | positive, significant |
| C3_roberta_s1 | 10 | +0.550 | +10.14 | 0.0000 | positive, significant |
| C3_roberta_s1 | 20 | +0.872 | +8.18 | 0.0000 | positive, significant |
| C4_longformer | 5 | +0.531 | +10.69 | 0.0000 | positive, significant |
| C4_longformer | 10 | +0.452 | +12.98 | 0.0000 | positive, significant |
| C4_longformer | 20 | -0.330 | -1.99 | 0.0468 | negative, significant |

## event_driven
| model | h | g (text coef) | HAC t | p | verdict |
|---|---|---|---|---|---|
| B1_bow_ridge | 5 | +0.054 | +3.87 | 0.0001 | positive, significant |
| B1_bow_ridge | 10 | +0.054 | +4.20 | 0.0000 | positive, significant |
| B1_bow_ridge | 20 | +0.089 | +3.61 | 0.0003 | positive, significant |
| B2_tfidf_ridge | 5 | +0.372 | +13.94 | 0.0000 | positive, significant |
| B2_tfidf_ridge | 10 | +0.366 | +14.77 | 0.0000 | positive, significant |
| B2_tfidf_ridge | 20 | +0.376 | +17.22 | 0.0000 | positive, significant |
| B3_lm_linear | 5 | +1.184 | +5.71 | 0.0000 | positive, significant |
| B3_lm_linear | 10 | +1.024 | +5.73 | 0.0000 | positive, significant |
| B3_lm_linear | 20 | +1.023 | +6.73 | 0.0000 | positive, significant |
| B4_lm_features | 5 | +2.882 | +6.81 | 0.0000 | positive, significant |
| B4_lm_features | 10 | +1.953 | +6.10 | 0.0000 | positive, significant |
| B4_lm_features | 20 | +1.236 | +6.63 | 0.0000 | positive, significant |
| C2_finbert_s1 | 5 | +0.360 | +17.65 | 0.0000 | positive, significant |
| C2_finbert_s1 | 10 | +0.506 | +20.69 | 0.0000 | positive, significant |
| C2_finbert_s1 | 20 | +0.388 | +22.05 | 0.0000 | positive, significant |

**Summary:** of 48 encompassing tests, 46 show a significantly positive text coefficient, 1 a significantly negative one and 1 no significant coefficient.