# DM: full long_form test vs D1_concat_mlp

=== Diebold-Mariano vs D1_concat_mlp (dataset=full, disclosure=long_form, split=test) ===
Positive DM = challenger WORSE than baseline. p<0.05 = significant.

--- A2_har_rv vs D1_concat_mlp ---
  h= 5: DM=-5.342 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.1058/0.1056
  h=10: DM=-12.220 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.0907/0.0966
  h=20: DM=-10.402 p=0.0000  ** p<0.01  -> A2_har_rv BETTER   MAE(C/B)=0.0764/0.0814

--- B1_bow_ridge vs D1_concat_mlp ---
  h= 5: DM=+5.610 p=0.0000  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1324/0.1056
  h=10: DM=+3.754 p=0.0002  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1177/0.0966
  h=20: DM=+3.710 p=0.0002  ** p<0.01  -> B1_bow_ridge WORSE   MAE(C/B)=0.1020/0.0814

--- B2_tfidf_ridge vs D1_concat_mlp ---
  h= 5: DM=+14.960 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1177/0.1056
  h=10: DM=+12.243 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.1061/0.0966
  h=20: DM=+11.113 p=0.0000  ** p<0.01  -> B2_tfidf_ridge WORSE   MAE(C/B)=0.0934/0.0814

--- B3_lm_linear vs D1_concat_mlp ---
  h= 5: DM=+16.635 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1202/0.1056
  h=10: DM=+16.640 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.1084/0.0966
  h=20: DM=+13.146 p=0.0000  ** p<0.01  -> B3_lm_linear WORSE   MAE(C/B)=0.0939/0.0814

--- B4_lm_features vs D1_concat_mlp ---
  h= 5: DM=+17.913 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1227/0.1056
  h=10: DM=+17.442 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.1097/0.0966
  h=20: DM=+14.138 p=0.0000  ** p<0.01  -> B4_lm_features WORSE   MAE(C/B)=0.0952/0.0814

--- C1_bert_s1 vs D1_concat_mlp ---
  h= 5: DM=+20.722 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.1304/0.1056
  h=10: DM=+8.722 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.1133/0.0966
  h=20: DM=+14.233 p=0.0000  ** p<0.01  -> C1_bert_s1 WORSE   MAE(C/B)=0.0985/0.0814

--- C2_finbert_s1 vs D1_concat_mlp ---
  h= 5: DM=+11.733 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1140/0.1056
  h=10: DM=+13.425 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1068/0.0966
  h=20: DM=+17.008 p=0.0000  ** p<0.01  -> C2_finbert_s1 WORSE   MAE(C/B)=0.1028/0.0814

--- C2_finbert_s2 vs D1_concat_mlp ---
  h= 5: DM=+17.598 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.1222/0.1056
  h=10: DM=+9.408 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.1045/0.0966
  h=20: DM=+14.225 p=0.0000  ** p<0.01  -> C2_finbert_s2 WORSE   MAE(C/B)=0.0960/0.0814

--- C2_finbert_s3 vs D1_concat_mlp ---
  h= 5: DM=+16.559 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.1209/0.1056
  h=10: DM=+15.312 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.1082/0.0966
  h=20: DM=+8.333 p=0.0000  ** p<0.01  -> C2_finbert_s3 WORSE   MAE(C/B)=0.0917/0.0814

--- C2_finbert_s4 vs D1_concat_mlp ---
  h= 5: DM=+17.686 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.1230/0.1056
  h=10: DM=+18.272 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.1158/0.0966
  h=20: DM=+8.940 p=0.0000  ** p<0.01  -> C2_finbert_s4 WORSE   MAE(C/B)=0.0896/0.0814

--- C3_roberta_s1 vs D1_concat_mlp ---
  h= 5: DM=+18.388 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.1247/0.1056
  h=10: DM=+19.568 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.1138/0.0966
  h=20: DM=+12.505 p=0.0000  ** p<0.01  -> C3_roberta_s1 WORSE   MAE(C/B)=0.0929/0.0814

--- C4_longformer vs D1_concat_mlp ---
  h= 5: DM=+14.296 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.1175/0.1056
  h=10: DM=+14.809 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.1080/0.0966
  h=20: DM=+13.625 p=0.0000  ** p<0.01  -> C4_longformer WORSE   MAE(C/B)=0.0950/0.0814

--- D2_gated_fusion vs D1_concat_mlp ---
  h= 5: DM=+16.324 p=0.0000  ** p<0.01  -> D2_gated_fusion WORSE   MAE(C/B)=0.1075/0.1056
  h=10: DM=-11.072 p=0.0000  ** p<0.01  -> D2_gated_fusion BETTER   MAE(C/B)=0.0951/0.0966
  h=20: DM=-1.806 p=0.0709    ns      -> D2_gated_fusion BETTER   MAE(C/B)=0.0820/0.0814

