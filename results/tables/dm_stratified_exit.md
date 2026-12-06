# Stratified DM tests against HAR-RV: exiting versus other tickers (long-form test, seed 2026).
The exiting stratum holds the filings of tickers with a membership interval that closes inside the sample, the survivor stratum those of all other tickers. Squared-error DM statistics with the HLN correction. Positive means the text model is worse. * marks p<.05 without multiplicity correction. n_filings counts distinct test filings.

| stratum | model | n_filings | h5 | h10 | h20 |
|---|---|---|---|---|---|
| exiting | C2_finbert_s1 | 829 | +6.64* | +6.54* | +9.66* |
| survivor | C2_finbert_s1 | 7122 | +8.92* | +13.11* | +13.52* |
| exiting | C4_longformer | 829 | +7.28* | +6.61* | +8.47* |
| survivor | C4_longformer | 7122 | +11.35* | +13.58* | +11.31* |
| exiting | D2_gated_fusion | 829 | +6.23* | +6.07* | +4.78* |
| survivor | D2_gated_fusion | 7122 | +9.74* | +9.89* | +7.79* |