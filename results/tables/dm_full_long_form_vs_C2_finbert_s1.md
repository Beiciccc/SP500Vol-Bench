# DM: full long_form test vs C2_finbert_s1

=== Diebold-Mariano vs C2_finbert_s1 (dataset=full, disclosure=long_form, split=test) ===
Positive DM = challenger WORSE than baseline. p<0.05 = significant.

--- A2_har_rv vs C2_finbert_s1 ---
  h= 5: DM=-10.854 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.1058/0.1140
  h=10: DM=-14.459 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.0907/0.1068
  h=20: DM=-15.788 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.0764/0.1028

--- B1_bow_ridge vs C2_finbert_s1 ---
  h= 5: DM=+3.959 p=0.0001  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1324/0.1140
  h=10: DM=+2.381 p=0.0173  * p<0.05  -> B1_bow_ridge WORSE   MAE(C/B)=0.1177/0.1068
  h=20: DM=-0.003 p=0.9976    ns      -> B1_bow_ridge BETTER   MAE(C/B)=0.1020/0.1028

--- B2_tfidf_ridge vs C2_finbert_s1 ---
  h= 5: DM=+8.432 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1177/0.1140
  h=10: DM=-0.396 p=0.6923    ns      -> B2_tfidf_ridge BETTER   MAE(C/B)=0.1061/0.1068
  h=20: DM=-18.658 p=0.0000  ** p<0.01  -> B2_tfidf_ridge BETTER   MAE(C/B)=0.0934/0.1028

--- B3_lm_linear vs C2_finbert_s1 ---
  h= 5: DM=+20.176 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1202/0.1140
  h=10: DM=+7.847 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1084/0.1068
  h=20: DM=-20.393 p=0.0000  ** p<0.01  -> B3_lm_linear BETTER   MAE(C/B)=0.0939/0.1028

--- B4_lm_features vs C2_finbert_s1 ---
  h= 5: DM=+22.785 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1227/0.1140
  h=10: DM=+9.574 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1097/0.1068
  h=20: DM=-19.469 p=0.0000  ** p<0.01  -> B4_lm_features BETTER   MAE(C/B)=0.0952/0.1028

--- C1_bert_s1 vs C2_finbert_s1 ---
  h= 5: DM=+27.980 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.1304/0.1140
  h=10: DM=-1.852 p=0.0640    ns      -> C1_bert_s1 BETTER   MAE(C/B)=0.1133/0.1068
  h=20: DM=-13.871 p=0.0000  ** p<0.01  -> C1_bert_s1 BETTER   MAE(C/B)=0.0985/0.1028

--- C2_finbert_s2 vs C2_finbert_s1 ---
  h= 5: DM=+22.061 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.1222/0.1140
  h=10: DM=-6.920 p=0.0000  ** p<0.01  -> C2_finbert_s2 BETTER   MAE(C/B)=0.1045/0.1068
  h=20: DM=-22.099 p=0.0000  ** p<0.01  -> C2_finbert_s2 BETTER   MAE(C/B)=0.0960/0.1028

--- C2_finbert_s3 vs C2_finbert_s1 ---
  h= 5: DM=+11.841 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.1209/0.1140
  h=10: DM=+7.320 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.1082/0.1068
  h=20: DM=-14.951 p=0.0000  ** p<0.01  -> C2_finbert_s3 BETTER   MAE(C/B)=0.0917/0.1028

--- C2_finbert_s4 vs C2_finbert_s1 ---
  h= 5: DM=+23.524 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.1230/0.1140
  h=10: DM=+11.505 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.1158/0.1068
  h=20: DM=-18.755 p=0.0000  ** p<0.01  -> C2_finbert_s4 BETTER   MAE(C/B)=0.0896/0.1028

--- C3_roberta_s1 vs C2_finbert_s1 ---
  h= 5: DM=+20.507 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.1247/0.1140
  h=10: DM=+16.712 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.1138/0.1068
  h=20: DM=-22.545 p=0.0000  ** p<0.01  -> C3_roberta_s1 BETTER   MAE(C/B)=0.0929/0.1028

--- C4_longformer vs C2_finbert_s1 ---
  h= 5: DM=+12.719 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.1175/0.1140
  h=10: DM=+3.203 p=0.0014  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.1080/0.1068
  h=20: DM=-22.058 p=0.0000  ** p<0.01  -> C4_longformer BETTER   MAE(C/B)=0.0950/0.1028

--- D1_concat_mlp vs C2_finbert_s1 ---
  h= 5: DM=-11.733 p=0.0000  ** p<0.01  -> D1_concat_mlp BETTER   MAE(C/B)=0.1056/0.1140
  h=10: DM=-13.425 p=0.0000  ** p<0.01  -> D1_concat_mlp BETTER   MAE(C/B)=0.0966/0.1068
  h=20: DM=-17.008 p=0.0000  ** p<0.01  -> D1_concat_mlp BETTER   MAE(C/B)=0.0814/0.1028

--- D2_gated_fusion vs C2_finbert_s1 ---
  h= 5: DM=-9.042 p=0.0000  ** p<0.01  -> D2_gated_fusion BETTER   MAE(C/B)=0.1075/0.1140
  h=10: DM=-14.195 p=0.0000  ** p<0.01  -> D2_gated_fusion BETTER   MAE(C/B)=0.0951/0.1068
  h=20: DM=-17.111 p=0.0000  ** p<0.01  -> D2_gated_fusion BETTER   MAE(C/B)=0.0820/0.1028

