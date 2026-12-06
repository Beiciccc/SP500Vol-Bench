"""Firm-mean helpers and the zero-text firm-identity check (single seed).

Text models can encode FIRM IDENTITY (some firms are persistently volatile)
rather than disclosure content, and a recalibrated-HAR reference has no firm
term. The firm-identity reference adds the firm's own validation-period mean RV:

    f_R_firm = exp( a + b*log fHAR + c*log firm_mean_val_RV )   (val-fit, frozen)

firm_mean_val_RV = the firm's mean label_realised_vol over ITS OWN val-split rows
(same disclosure set + horizon); firms absent from val get the global val mean
(coverage reported).

This module provides the shared helpers (`fit_apply_log`, `firm_means`, used by
matched_firm_swap.py and kogan_dissolve.py) and writes one table: the ZERO-TEXT
check, f_R_firm (no text at all) against plain f_R on the full A2 panel, per
disclosure set and horizon, with day-clustered DM and Holm over the six cells
(results/tables/firm_identity_control_zerotext.csv). The 69-cell firm-identity
grid is written by maximal_reference_firm_control.py (single seed) and
basis_alignment_ensemble.py (seed ensemble).

Run from repo root: .venv/bin/python scripts/analysis/firm_identity_control.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/analysis")
import forecast_combination as fc
from clustered_dm import dm_test_clustered

EPS = fc.EPS
KEY = fc.KEY
SORT = fc.SORT


def fit_apply_log(yv, Xv_list, Xt_list):
    ly = np.log(np.clip(np.asarray(yv, float), EPS, None))
    Lv = [np.log(np.clip(np.asarray(x, float), EPS, None)) for x in Xv_list]
    Lt = [np.log(np.clip(np.asarray(x, float), EPS, None)) for x in Xt_list]
    beta = fc.ols(ly, np.column_stack([np.ones(len(ly))] + Lv))
    return np.exp(np.column_stack([np.ones(len(Lt[0]))] + Lt) @ beta), beta


def firm_means(dv, dt):
    """Firm mean val RV mapped to val and test rows; returns (fm_val, fm_test, coverage)."""
    fmap = dv.groupby("ticker")["label_realised_vol"].mean()
    gmean = float(dv["label_realised_vol"].mean())
    fm_v = dv["ticker"].map(fmap).to_numpy(dtype=float)
    fm_t = dt["ticker"].map(fmap)
    coverage = float(fm_t.notna().mean())
    return fm_v, fm_t.fillna(gmean).to_numpy(dtype=float), coverage


def main():
    zero_rows = []
    for disc in fc.SETS:
        har = fc.load("A2_har_rv", disc)[
            ["split"] + KEY + ["label_realised_vol", "filing_time_utc",
                               "effective_trading_day", "prediction_realised_vol"]
        ].rename(columns={"prediction_realised_vol": "fhar"})

        # ZERO-TEXT firm-mean-only vs plain f_R (per disc x h, full A2 panel)
        for h in fc.HORIZONS:
            dv = har[(har.horizon_days == h) & (har.split == "val")].sort_values(SORT, kind="mergesort")
            dt = har[(har.horizon_days == h) & (har.split == "test")].sort_values(SORT, kind="mergesort")
            yv, yt = dv.label_realised_vol.to_numpy(), dt.label_realised_vol.to_numpy()
            fhv, fht = dv.fhar.to_numpy(), dt.fhar.to_numpy()
            fm_v, fm_t, cov = firm_means(dv, dt)
            days_t = dt.effective_trading_day.to_numpy()
            fR, _ = fit_apply_log(yv, [fhv], [fht])
            fRf, bF = fit_apply_log(yv, [fhv, fm_v], [fht, fm_t])
            lR, lRf = fc.qlike(yt, fR), fc.qlike(yt, fRf)
            rel = 100.0 * (lR.mean() - lRf.mean()) / lR.mean()
            dm, p, nd = dm_test_clustered(lRf, lR, days_t, h)
            zero_rows.append({"disc": disc, "h": h, "n_test": len(dt), "n_days": nd,
                              "coverage": cov, "qlike_R": float(lR.mean()),
                              "qlike_R_firm": float(lRf.mean()), "rel_pct": float(rel),
                              "c_firm": float(bF[2]), "dm_clustered": dm, "p_clustered": p})

    zdf = pd.DataFrame(zero_rows)
    zdf["p_holm"] = fc.holm(zdf.p_clustered.fillna(1.0).values)

    out = Path("results/tables")
    zdf.to_csv(out / "firm_identity_control_zerotext.csv", index=False)
    print(zdf[["disc", "h", "rel_pct", "dm_clustered", "p_clustered", "coverage"]].to_string(index=False))
    print("wrote results/tables/firm_identity_control_zerotext.csv")


if __name__ == "__main__":
    main()
