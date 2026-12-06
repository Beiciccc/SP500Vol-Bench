# DM: full long_form test vs A2_har_rv

=== Diebold-Mariano vs A2_har_rv (dataset=full, disclosure=long_form, split=test) ===
Positive DM = challenger WORSE than baseline. p<0.05 = significant.

--- B1_bow_ridge vs A2_har_rv ---
  h= 5: DM=+5.783 p=0.0000  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1324/0.1058
  h=10: DM=+4.908 p=0.0000  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1177/0.0907
  h=20: DM=+4.631 p=0.0000  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1020/0.0764

--- B2_tfidf_ridge vs A2_har_rv ---
  h= 5: DM=+13.643 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1177/0.1058
  h=10: DM=+13.451 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1061/0.0907
  h=20: DM=+11.859 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.0934/0.0764

--- B3_lm_linear vs A2_har_rv ---
  h= 5: DM=+15.265 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1202/0.1058
  h=10: DM=+15.433 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1084/0.0907
  h=20: DM=+13.349 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.0939/0.0764

--- B4_lm_features vs A2_har_rv ---
  h= 5: DM=+16.422 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1227/0.1058
  h=10: DM=+15.782 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1097/0.0907
  h=20: DM=+13.897 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.0952/0.0764

--- C1_bert_s1 vs A2_har_rv ---
  h= 5: DM=+19.011 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.1304/0.1058
  h=10: DM=+15.979 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.1133/0.0907
  h=20: DM=+13.880 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.0985/0.0764

--- C2_finbert_s1 vs A2_har_rv ---
  h= 5: DM=+10.854 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1140/0.1058
  h=10: DM=+14.459 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1068/0.0907
  h=20: DM=+15.788 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1028/0.0764

--- C2_finbert_s2 vs A2_har_rv ---
  h= 5: DM=+16.082 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.1222/0.1058
  h=10: DM=+12.794 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.1045/0.0907
  h=20: DM=+13.882 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.0960/0.0764

--- C2_finbert_s3 vs A2_har_rv ---
  h= 5: DM=+15.108 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.1209/0.1058
  h=10: DM=+14.753 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.1082/0.0907
  h=20: DM=+11.131 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.0917/0.0764

--- C2_finbert_s4 vs A2_har_rv ---
  h= 5: DM=+16.193 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.1230/0.1058
  h=10: DM=+17.466 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.1158/0.0907
  h=20: DM=+10.914 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.0896/0.0764

--- C3_roberta_s1 vs A2_har_rv ---
  h= 5: DM=+16.725 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.1247/0.1058
  h=10: DM=+17.185 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.1138/0.0907
  h=20: DM=+12.920 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.0929/0.0764

--- C4_longformer vs A2_har_rv ---
  h= 5: DM=+13.229 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.1175/0.1058
  h=10: DM=+14.842 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.1080/0.0907
  h=20: DM=+13.489 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.0950/0.0764

--- D1_concat_mlp vs A2_har_rv ---
  h= 5: DM=+5.342 p=0.0000  ** p<0.01  -> D1_concat_mlp WORSE   MAE(C/B)=0.1056/0.1058
  h=10: DM=+12.220 p=0.0000  ** p<0.01  -> D1_concat_mlp WORSE   MAE(C/B)=0.0966/0.0907
  h=20: DM=+10.402 p=0.0000  ** p<0.01  -> D1_concat_mlp WORSE   MAE(C/B)=0.0814/0.0764

--- D2_gated_fusion vs A2_har_rv ---
  h= 5: DM=+11.381 p=0.0000  ** p<0.01  -> D2_gated_fusion WORSE   MAE(C/B)=0.1075/0.1058
  h=10: DM=+11.408 p=0.0000  ** p<0.01  -> D2_gated_fusion WORSE   MAE(C/B)=0.0951/0.0907
  h=20: DM=+8.941 p=0.0000  ** p<0.01  -> D2_gated_fusion WORSE   MAE(C/B)=0.0820/0.0764

