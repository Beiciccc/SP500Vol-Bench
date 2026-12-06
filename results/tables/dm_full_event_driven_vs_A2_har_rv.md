# DM: full event_driven test vs A2_har_rv

=== Diebold-Mariano vs A2_har_rv (dataset=full, disclosure=event_driven, split=test) ===
Positive DM = challenger WORSE than baseline. p<0.05 = significant.

--- B1_bow_ridge vs A2_har_rv ---
  h= 5: DM=+8.013 p=0.0000  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1241/0.1027
  h=10: DM=+8.046 p=0.0000  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1143/0.0892
  h=20: DM=+9.091 p=0.0000  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1063/0.0778

--- B2_tfidf_ridge vs A2_har_rv ---
  h= 5: DM=+29.548 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1225/0.1027
  h=10: DM=+28.040 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1134/0.0892
  h=20: DM=+26.868 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1072/0.0778

--- B3_lm_linear vs A2_har_rv ---
  h= 5: DM=+28.991 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1204/0.1027
  h=10: DM=+26.963 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1094/0.0892
  h=20: DM=+25.565 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1008/0.0778

--- B4_lm_features vs A2_har_rv ---
  h= 5: DM=+28.615 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1199/0.1027
  h=10: DM=+26.444 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1086/0.0892
  h=20: DM=+25.097 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.0998/0.0778

--- C2_finbert_s1 vs A2_har_rv ---
  h= 5: DM=+20.731 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1133/0.1027
  h=10: DM=+26.405 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1103/0.0892
  h=20: DM=+24.313 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1007/0.0778

--- D2_gated_fusion vs A2_har_rv ---
  h= 5: DM=+18.263 p=0.0000  ** p<0.01  -> D2_gated_fusion WORSE   MAE(C/B)=0.1037/0.1027
  h=10: DM=+24.277 p=0.0000  ** p<0.01  -> D2_gated_fusion WORSE   MAE(C/B)=0.0961/0.0892
  h=20: DM=+13.141 p=0.0000  ** p<0.01  -> D2_gated_fusion WORSE   MAE(C/B)=0.0799/0.0778

