"""Forecast-encompassing regressions of realised volatility on HAR-RV and text forecasts.

RV = a + b*f_HAR + g*f_text + e, fitted by OLS on the TEST split itself with HAC
standard errors (lag h-1), for every standalone text model and horizon.
g measures whether a text forecast is correlated with RV conditional on the HAR
forecast. Because a, b and g are fitted in-sample on the test years, this is a
conditional-correlation diagnostic, not a validation-frozen out-of-sample loss
reduction; the out-of-sample incremental test is forecast_combination.py.

Output: results/tables/encompassing_regression.md
"""
import numpy as np, pandas as pd
from math import erf, sqrt
KEY=["ticker","accession","horizon_days"]
def preds(run,disc):
    p=pd.read_parquet(f"results/runs/{run}_full_{disc}_seed2026/predictions.parquet")
    return p[p.split=="test"]
def norm_p(t):  # two-sided normal p
    return 2*(1-0.5*(1+erf(abs(t)/sqrt(2))))
def ols_hac(y,X,L):
    XtXi=np.linalg.inv(X.T@X); beta=XtXi@X.T@y; r=y-X@beta
    S=X*r[:,None]; Om=S.T@S
    for l in range(1,L+1):
        w=1-l/(L+1); G=S[l:].T@S[:-l]; Om+=w*(G+G.T)
    cov=XtXi@Om@XtXi; return beta, np.sqrt(np.diag(cov))
TEXT={"long_form":["B1_bow_ridge","B2_tfidf_ridge","B3_lm_linear","B4_lm_features","C1_bert_s1","C2_finbert_s1","C2_finbert_s2","C2_finbert_s3","C2_finbert_s4","C3_roberta_s1","C4_longformer"],
      "event_driven":["B1_bow_ridge","B2_tfidf_ridge","B3_lm_linear","B4_lm_features","C2_finbert_s1"]}
md=["# Forecast-encompassing regression: RV = a + b*f_HAR + g*f_text + e (test, HAC lag h-1)",
    "g is the coefficient on the text-only forecast given the HAR-RV forecast. The regression is in levels, fitted on the test split of the seed-2026 runs, with HAC standard errors at lag h-1. Because a, b and g are fitted in-sample on the test split, g is a conditional-correlation diagnostic and not an out-of-sample loss reduction. A significantly positive g means that the text forecast is correlated with realised volatility beyond the HAR-RV forecast.\n"]
total=0; sig_pos=0; sig_neg=0
for disc,models in TEXT.items():
    har=preds("A2_har_rv",disc)[KEY+["prediction_realised_vol","label_realised_vol","filing_time_utc"]].rename(columns={"prediction_realised_vol":"fhar"})
    print(f"\n=== {disc} ===")
    md.append(f"\n## {disc}\n| model | h | g (text coef) | HAC t | p | verdict |\n|---|---|---|---|---|---|")
    for m in models:
        c=preds(m,disc)[KEY+["prediction_realised_vol"]].rename(columns={"prediction_realised_vol":"ftext"})
        d=har.merge(c,on=KEY).sort_values("filing_time_utc")
        line=f"  {m:16s}"
        for h in (5,10,20):
            s=d[d.horizon_days==h]; y=s.label_realised_vol.to_numpy()
            X=np.column_stack([np.ones(len(s)),s.fhar.to_numpy(),s.ftext.to_numpy()])
            beta,se=ols_hac(y,X,max(1,h-1)); g=beta[2]; t=g/se[2]; p=norm_p(t)
            total+=1
            if p<0.05 and g>0: sig_pos+=1; v="positive, significant"
            elif p<0.05 and g<0: sig_neg+=1; v="negative, significant"
            else: v="not significant"
            line+=f"  h{h}:g={g:+.3f} t={t:+.2f} p={p:.3f}"
            md.append(f"| {m} | {h} | {g:+.3f} | {t:+.2f} | {p:.4f} | {v} |")
        print(line)
print(f"\nTOTAL {total} regressions: g sig POSITIVE (text adds)={sig_pos}; g sig NEGATIVE (text harms)={sig_neg}; no incremental (n.s.)={total-sig_pos-sig_neg}")
md.append(f"\n**Summary:** of {total} encompassing tests, {sig_pos} show a significantly positive text coefficient, {sig_neg} a significantly negative one and {total-sig_pos-sig_neg} no significant coefficient.")
open("results/tables/encompassing_regression.md","w").write("\n".join(md))
print("wrote results/tables/encompassing_regression.md")
