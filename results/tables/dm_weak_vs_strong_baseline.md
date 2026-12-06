# Text models against a weak and a strong price baseline (long-form test, seed 2026).
Squared-error DM statistics of each text model against naive persistence (the trailing 22-day realised volatility) and against HAR-RV. Positive means the text model is worse. * marks p<.05, ns a statistic that is not significant.

| text model | vs baseline | h5 | h10 | h20 |
|---|---|---|---|---|
| C4_longformer | weak: naive RV persistence | -0.17 ns | +0.19 ns | -1.12 ns |
| C4_longformer | strong: HAR-RV | +13.23* | +14.84* | +13.49* |
| C2_finbert_s1 | weak: naive RV persistence | -1.91 ns | -0.20 ns | +0.77 ns |
| C2_finbert_s1 | strong: HAR-RV | +10.86* | +14.46* | +15.79* |

Both text models are significantly worse than HAR-RV in every cell. Against naive persistence no statistic is significant.