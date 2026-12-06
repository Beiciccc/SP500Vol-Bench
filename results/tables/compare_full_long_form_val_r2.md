# Validation R2 of the long-form text and fusion models (mean over training seeds 2026-2028; HAR-RV is one deterministic fit)

Dataset=full split=val disclosure=long_form
============================================================
                      n                      r2                
horizon              5       10      20      5       10      20
model                                                          
A2_har_rv        3956.0  3950.0  3943.0  0.1883  0.1100 -0.0214
C1_bert_s1       3956.0  3950.0  3943.0 -0.2859 -0.3258 -0.2690
C2_finbert_s1    3956.0  3950.0  3943.0 -0.3029 -0.2811 -0.2940
C3_roberta_s1    3956.0  3950.0  3943.0 -0.3641 -0.2774 -0.3010
C4_longformer    3956.0  3950.0  3943.0 -0.2663 -0.2660 -0.2656
D1_concat_mlp    3956.0  3950.0  3943.0  0.1205 -0.0330 -0.1246
D2_gated_fusion  3956.0  3950.0  3943.0  0.0436 -0.0009 -0.1512
