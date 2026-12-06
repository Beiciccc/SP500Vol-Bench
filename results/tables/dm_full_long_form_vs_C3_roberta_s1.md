# DM: full long_form test vs C3_roberta_s1

=== Diebold-Mariano vs C3_roberta_s1 (dataset=full, disclosure=long_form, split=test) ===
Positive DM = challenger WORSE than baseline. p<0.05 = significant.

--- A2_har_rv vs C3_roberta_s1 ---
  h= 5: DM=-16.725 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.1058/0.1247
  h=10: DM=-17.185 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.0907/0.1138
  h=20: DM=-12.920 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.0764/0.0929

--- B1_bow_ridge vs C3_roberta_s1 ---
  h= 5: DM=+2.093 p=0.0364  * p<0.05  -> B1_bow_ridge WORSE   MAE(C/B)=0.1324/0.1247
  h=10: DM=+1.086 p=0.2776    ns      -> B1_bow_ridge WORSE   MAE(C/B)=0.1177/0.1138
  h=20: DM=+1.786 p=0.0742    ns      -> B1_bow_ridge WORSE   MAE(C/B)=0.1020/0.0929

--- B2_tfidf_ridge vs C3_roberta_s1 ---
  h= 5: DM=-13.716 p=0.0000  ** p<0.01  -> B2_tfidf_ridge BETTER   MAE(C/B)=0.1177/0.1247
  h=10: DM=-16.457 p=0.0000  ** p<0.01  -> B2_tfidf_ridge BETTER   MAE(C/B)=0.1061/0.1138
  h=20: DM=-4.295 p=0.0000  ** p<0.01  -> B2_tfidf_ridge BETTER   MAE(C/B)=0.0934/0.0929

--- B3_lm_linear vs C3_roberta_s1 ---
  h= 5: DM=-4.096 p=0.0000  ** p<0.01  -> B3_lm_linear BETTER   MAE(C/B)=0.1202/0.1247
  h=10: DM=-12.330 p=0.0000  ** p<0.01  -> B3_lm_linear BETTER   MAE(C/B)=0.1084/0.1138
  h=20: DM=+4.977 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.0939/0.0929

--- B4_lm_features vs C3_roberta_s1 ---
  h= 5: DM=+1.435 p=0.1513    ns      -> B4_lm_features WORSE   MAE(C/B)=0.1227/0.1247
  h=10: DM=-8.903 p=0.0000  ** p<0.01  -> B4_lm_features BETTER   MAE(C/B)=0.1097/0.1138
  h=20: DM=+9.262 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.0952/0.0929

--- C1_bert_s1 vs C3_roberta_s1 ---
  h= 5: DM=+14.966 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.1304/0.1247
  h=10: DM=-8.355 p=0.0000  ** p<0.01  -> C1_bert_s1 BETTER   MAE(C/B)=0.1133/0.1138
  h=20: DM=+6.031 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.0985/0.0929

--- C2_finbert_s1 vs C3_roberta_s1 ---
  h= 5: DM=-20.507 p=0.0000  ** p<0.01  -> C2_finbert_s1 BETTER   MAE(C/B)=0.1140/0.1247
  h=10: DM=-16.712 p=0.0000  ** p<0.01  -> C2_finbert_s1 BETTER   MAE(C/B)=0.1068/0.1138
  h=20: DM=+22.545 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1028/0.0929

--- C2_finbert_s2 vs C3_roberta_s1 ---
  h= 5: DM=-1.502 p=0.1332    ns      -> C2_finbert_s2 BETTER   MAE(C/B)=0.1222/0.1247
  h=10: DM=-17.471 p=0.0000  ** p<0.01  -> C2_finbert_s2 BETTER   MAE(C/B)=0.1045/0.1138
  h=20: DM=+17.351 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.0960/0.0929

--- C2_finbert_s3 vs C3_roberta_s1 ---
  h= 5: DM=-9.244 p=0.0000  ** p<0.01  -> C2_finbert_s3 BETTER   MAE(C/B)=0.1209/0.1247
  h=10: DM=-13.911 p=0.0000  ** p<0.01  -> C2_finbert_s3 BETTER   MAE(C/B)=0.1082/0.1138
  h=20: DM=-7.325 p=0.0000  ** p<0.01  -> C2_finbert_s3 BETTER   MAE(C/B)=0.0917/0.0929

--- C2_finbert_s4 vs C3_roberta_s1 ---
  h= 5: DM=+2.006 p=0.0449  * p<0.05  -> C2_finbert_s4 WORSE   MAE(C/B)=0.1230/0.1247
  h=10: DM=-1.752 p=0.0798    ns      -> C2_finbert_s4 BETTER   MAE(C/B)=0.1158/0.1138
  h=20: DM=-10.081 p=0.0000  ** p<0.01  -> C2_finbert_s4 BETTER   MAE(C/B)=0.0896/0.0929

--- C4_longformer vs C3_roberta_s1 ---
  h= 5: DM=-11.986 p=0.0000  ** p<0.01  -> C4_longformer BETTER   MAE(C/B)=0.1175/0.1247
  h=10: DM=-12.789 p=0.0000  ** p<0.01  -> C4_longformer BETTER   MAE(C/B)=0.1080/0.1138
  h=20: DM=+11.949 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.0950/0.0929

--- D1_concat_mlp vs C3_roberta_s1 ---
  h= 5: DM=-18.388 p=0.0000  ** p<0.01  -> D1_concat_mlp BETTER   MAE(C/B)=0.1056/0.1247
  h=10: DM=-19.568 p=0.0000  ** p<0.01  -> D1_concat_mlp BETTER   MAE(C/B)=0.0966/0.1138
  h=20: DM=-12.505 p=0.0000  ** p<0.01  -> D1_concat_mlp BETTER   MAE(C/B)=0.0814/0.0929

--- D2_gated_fusion vs C3_roberta_s1 ---
  h= 5: DM=-17.324 p=0.0000  ** p<0.01  -> D2_gated_fusion BETTER   MAE(C/B)=0.1075/0.1247
  h=10: DM=-19.382 p=0.0000  ** p<0.01  -> D2_gated_fusion BETTER   MAE(C/B)=0.0951/0.1138
  h=20: DM=-12.838 p=0.0000  ** p<0.01  -> D2_gated_fusion BETTER   MAE(C/B)=0.0820/0.0929

