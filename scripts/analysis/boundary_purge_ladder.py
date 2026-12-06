"""Boundary-purge sensitivity of the reference ladder.

Why. Validation labels are forward windows [d+1, d+h] over trading days, where d is
the filing's effective trading day (src/sp500vol/data/alignment.py: label_start =
next_trading_day(effective_day), h trading days). A validation filing whose d lies in
the last h validation trading days therefore has a label that reaches into the 2022
test period. Those labels enter the validation-fitted combiner weights, the firm-
identity means and the price-pool weights.

What this does. Drops every such validation row (per horizon h; the firm means are
recomputed from the purged validation rows, pooled over horizons within a channel as
in the committed construction) and re-runs, on the frozen predictions:
  * the primary rung (seed-ensemble text vs recalibrated HAR, vol-unit QLIKE,
    day-clustered DM, Holm over 69, five-seed label-shuffle placebo, genuine flag);
  * the firm-identity rung and the maximal five-price-pool rung (Holm over 69);
  * their conjunction (Holm) and the strict variant (placebo-gated primary).
Test rows, frozen forecasts and every other choice are untouched.

Not covered. Trained text models also used these validation labels for early
stopping; that cannot be redone without retraining. The prompted C6 arm (the 8-K
residual) is zero-shot and has no early stopping.

Gate (hard). With the purge OFF, every cell must reproduce the committed tables
m1_ensemble_primary.csv, firm_identity_ensemble.csv, maximal_reference_ensemble.csv
and control_intersection_ensemble.csv to < 1e-9; otherwise the script aborts and
writes nothing.

Outputs: results/tables/boundary_purge_ladder.{csv,md}

Run from the repo root:  python scripts/analysis/boundary_purge_ladder.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/analysis")
sys.path.insert(0, "src")
import forecast_combination as fc  # noqa: E402
import m1_ensemble_primary as mep  # noqa: E402  (ensemble_text, cell_stats — THE primary)
from clustered_dm import dm_test_clustered  # noqa: E402
from maximal_reference_firm_control import (  # noqa: E402
    PRICE, build_price_panel, firm_mean_val, log_ols_frozen)

T = Path("results/tables")
KEY, SORT, HORIZONS = fc.KEY, fc.SORT, fc.HORIZONS
GRIDKEY = ["disc", "model", "h"]
TOL = 1e-9


# ----------------------------------------------------------------------------- purge
def val_tail_days():
    """Last-h validation trading days, from the union of effective days in both channels."""
    days = set()
    for disc in fc.SETS:
        a2 = pd.read_parquet(mep.run_dir("A2_har_rv", disc, 2026))
        v = a2[a2.split == "val"]
        days |= set(pd.to_datetime(v.effective_trading_day).dt.normalize())
    days = sorted(days)
    return {h: set(days[-h:]) for h in HORIZONS}, len(days)


def purge(d, tails):
    """Drop validation rows whose forward h-day label reaches past the last val day."""
    eff = pd.to_datetime(d.effective_trading_day).dt.normalize()
    drop = pd.Series(False, index=d.index)
    for h in HORIZONS:
        drop |= (d.split == "val") & (d.horizon_days == h) & eff.isin(tails[h])
    return d[~drop]


# ----------------------------------------------------------------------------- rungs
def primary_grid(tails):
    """m1_ensemble_primary 'ens' path, with an optional validation purge."""
    rows = []
    for disc, models in mep.SETS.items():
        har = pd.read_parquet(mep.run_dir("A2_har_rv", disc, 2026))[
            ["split"] + KEY + ["prediction_realised_vol", "label_realised_vol",
                               "filing_time_utc", "effective_trading_day"]
        ].rename(columns={"prediction_realised_vol": "fhar"})
        if tails is not None:
            har = purge(har, tails)
        for m in models:
            ens, used = mep.ensemble_text(m, disc)
            d = har.merge(ens, on=KEY)
            for h in HORIZONS:
                dv = d[(d.horizon_days == h) & (d.split == "val")].sort_values(SORT, kind="mergesort")
                dt = d[(d.horizon_days == h) & (d.split == "test")].sort_values(SORT, kind="mergesort")
                if len(dv) < 100 or len(dt) < 30:
                    continue
                st = mep.cell_stats(
                    dv.label_realised_vol.to_numpy(), dv.fhar.to_numpy(), dv.ftext.to_numpy(),
                    dt.label_realised_vol.to_numpy(), dt.fhar.to_numpy(), dt.ftext.to_numpy(),
                    dt.effective_trading_day.to_numpy(), h)
                rows.append({"disc": disc, "model": m, "h": h, "n_val": len(dv),
                             "n_test": len(dt), **st})
    df = pd.DataFrame(rows)
    df["vol_dmq_holm_clu"] = fc.holm(df.vol_p_q_clu.fillna(1.0).values)
    df["primary_holm"] = (df.vol_dm_q_clu < 0) & (df.vol_dmq_holm_clu < 0.05)
    df["primary_genuine"] = df.primary_holm & (df.vol_placebo_dm_clu.abs() < 2.0)
    return df


def control_grids(tails):
    """basis_alignment_ensemble.run_grids, with an optional validation purge applied
    BEFORE the firm means are formed."""
    max_rows, firm_rows = [], []
    for disc, models in fc.SETS.items():
        panel = build_price_panel(disc)
        if tails is not None:
            panel = purge(panel, tails)
        fmap, gmean, _, _ = firm_mean_val(panel)
        panel["firm_mean_val"] = panel.ticker.map(fmap).fillna(gmean).astype(float)
        for m in models:
            ens, _ = mep.ensemble_text(m, disc)
            d = panel.merge(ens, on=KEY, how="inner")
            for h in HORIZONS:
                dv = d[(d.horizon_days == h) & (d.split == "val")].sort_values(SORT, kind="mergesort")
                dt = d[(d.horizon_days == h) & (d.split == "test")].sort_values(SORT, kind="mergesort")
                if len(dv) < 100 or len(dt) < 30:
                    continue
                yv, yt = dv.label_realised_vol.to_numpy(), dt.label_realised_vol.to_numpy()
                ftv, ftt = dv.ftext.to_numpy(), dt.ftext.to_numpy()
                fhv, fhr = dv.A2_har_rv.to_numpy(), dt.A2_har_rv.to_numpy()
                days_t = (dt.effective_trading_day.fillna(dt.filing_time_utc)).to_numpy()
                base = {"disc": disc, "model": m, "h": h, "n_val": len(dv), "n_test": len(dt)}

                fR_a2, _, _ = fc.log_combo(yv, fhv, ftv, fhr, ftt)
                lR_a2 = fc.qlike(yt, fR_a2)
                qR_a2 = float(lR_a2.mean())

                pv = [dv[c].to_numpy() for c in PRICE]
                pt = [dt[c].to_numpy() for c in PRICE]
                fRs, _ = log_ols_frozen(yv, pv, pt)
                fUs, _ = log_ols_frozen(yv, pv + [ftv], pt + [ftt])
                lRs, lUs = fc.qlike(yt, fRs), fc.qlike(yt, fUs)
                qRs, qUs = float(lRs.mean()), float(lUs.mean())
                dm_s, p_s, _ = dm_test_clustered(lUs, lRs, days_t, h)
                max_rows.append({**base, "rel_impr_pct_maximal": 100.0 * (qRs - qUs) / qRs,
                                 "dm_q_clustered": dm_s, "p_q_clustered": p_s})

                fmv, fmt = dv.firm_mean_val.to_numpy(), dt.firm_mean_val.to_numpy()
                fRf, _ = log_ols_frozen(yv, [fhv, fmv], [fhr, fmt])
                fUf, _ = log_ols_frozen(yv, [fhv, fmv, ftv], [fhr, fmt, ftt])
                lRf, lUf = fc.qlike(yt, fRf), fc.qlike(yt, fUf)
                qRf, qUf = float(lRf.mean()), float(lUf.mean())
                dm_f, p_f, _ = dm_test_clustered(lUf, lRf, days_t, h)
                dm_fo, p_fo, _ = dm_test_clustered(lRf, lR_a2, days_t, h)
                firm_rows.append({**base, "rel_impr_pct_firm": 100.0 * (qRf - qUf) / qRf,
                                  "dm_q_clustered": dm_f, "p_q_clustered": p_f,
                                  "rel_impr_firmMeanOnly_vs_fR": 100.0 * (qR_a2 - qRf) / qR_a2,
                                  "dm_firmMeanOnly_vs_fR": dm_fo, "p_firmMeanOnly_vs_fR": p_fo,
                                  "firm_beats_fR": bool(dm_fo < 0 and p_fo < 0.05)})
    out = []
    for rows in (max_rows, firm_rows):
        df = pd.DataFrame(rows)
        df["holm_p"] = fc.holm(df.p_q_clustered.fillna(1.0).values)
        df["adds_holm"] = (df.dm_q_clustered < 0) & (df.holm_p < 0.05)
        out.append(df)
    return out[0], out[1]


def ladder(tails):
    prim = primary_grid(tails)
    mx, fi = control_grids(tails)
    ix = (prim[GRIDKEY + ["primary_holm", "primary_genuine"]]
          .merge(mx[GRIDKEY + ["adds_holm"]].rename(columns={"adds_holm": "maximal_holm"}),
                 on=GRIDKEY, validate="1:1")
          .merge(fi[GRIDKEY + ["adds_holm"]].rename(columns={"adds_holm": "firm_holm"}),
                 on=GRIDKEY, validate="1:1"))
    assert len(ix) == 69, f"grid must be 69 cells, got {len(ix)}"
    ix["AND_full_holm"] = ix.primary_holm & ix.maximal_holm & ix.firm_holm
    ix["AND_genuine_holm"] = ix.primary_genuine & ix.maximal_holm & ix.firm_holm
    return prim, mx, fi, ix


# ----------------------------------------------------------------------------- gate
def gate(prim, mx, fi, ix):
    """Purge OFF must reproduce the committed tables cell for cell."""
    c_prim = pd.read_csv(T / "m1_ensemble_primary.csv")
    c_fi = pd.read_csv(T / "firm_identity_ensemble.csv")
    c_mx = pd.read_csv(T / "maximal_reference_ensemble.csv")
    c_ix = pd.read_csv(T / "control_intersection_ensemble.csv")
    rep = {}

    def cmp(new, old, cols, tag):
        j = new.merge(old[GRIDKEY + cols], on=GRIDKEY, suffixes=("", "_c"), validate="1:1")
        assert len(j) == 69, f"{tag}: joined {len(j)} cells"
        for c in cols:
            if j[c].dtype == bool or j[c + "_c"].dtype == bool:
                rep[f"{tag}.{c}.mismatch"] = int((j[c].astype(bool) != j[c + "_c"].astype(bool)).sum())
            else:
                rep[f"{tag}.{c}.maxdiff"] = float((j[c] - j[c + "_c"]).abs().max())

    cmp(prim, c_prim, ["vol_rel_impr_pct", "vol_dm_q_clu", "vol_p_q_clu", "vol_placebo_dm_clu"], "primary")
    cmp(prim.rename(columns={"primary_genuine": "genuine_ens_vol"}), c_prim, ["genuine_ens_vol"], "primary")
    cmp(fi, c_fi, ["rel_impr_pct_firm", "dm_q_clustered", "p_q_clustered", "rel_impr_firmMeanOnly_vs_fR", "adds_holm"], "firm")
    cmp(mx, c_mx, ["rel_impr_pct_maximal", "dm_q_clustered", "p_q_clustered", "adds_holm"], "maximal")
    rep["counts.new"] = {k: int(ix[k].sum()) for k in ("primary_holm", "primary_genuine", "maximal_holm", "firm_holm", "AND_full_holm", "AND_genuine_holm")}
    rep["counts.committed"] = {"primary_holm": int(c_ix.primary_holm.sum()), "primary_genuine": int(c_ix.primary_genuine.sum()),
                               "maximal_holm": int(c_ix.maximal_holm.sum()), "firm_holm": int(c_ix.firm_holm.sum()),
                               "AND_full_holm": int(c_ix.AND_full_holm.sum()), "AND_genuine_holm": int(c_ix.AND_genuine_holm.sum())}
    ok = all((v < TOL) if k.endswith("maxdiff") else (v == 0) for k, v in rep.items() if k.startswith(("primary.", "firm.", "maximal.")))
    ok = ok and rep["counts.new"] == rep["counts.committed"]
    return ok, rep


# ----------------------------------------------------------------------------- main
def main():
    tails, n_val_days = val_tail_days()
    print(f"validation trading days: {n_val_days}; purged tails: "
          + ", ".join(f"h={h}: {min(tails[h]).date()}..{max(tails[h]).date()}" for h in HORIZONS))

    base = ladder(None)
    ok, rep = gate(*base)
    print(json.dumps(rep, indent=1, default=str))
    if not ok:
        raise SystemExit("GATE FAIL: the unpurged run does not reproduce the committed ladder; aborting.")
    print("GATE PASS: unpurged run reproduces the committed ladder.")

    pur = ladder(tails)
    (p0, m0, f0, i0), (p1, m1, f1, i1) = base, pur

    # ---- per-cell comparison table
    cols_p = ["vol_rel_impr_pct", "vol_dm_q_clu", "vol_dmq_holm_clu", "vol_placebo_dm_clu", "primary_holm", "primary_genuine", "n_val"]
    cols_f = ["rel_impr_pct_firm", "dm_q_clustered", "holm_p", "adds_holm", "n_val"]
    cols_m = ["rel_impr_pct_maximal", "dm_q_clustered", "holm_p", "adds_holm"]
    t = (p0[GRIDKEY + cols_p].merge(p1[GRIDKEY + cols_p], on=GRIDKEY, suffixes=("_base", "_purged"))
         .merge(f0[GRIDKEY + cols_f].add_prefix("firm_").rename(columns={f"firm_{k}": k for k in GRIDKEY}), on=GRIDKEY)
         .merge(f1[GRIDKEY + cols_f].add_prefix("firm_").rename(columns={f"firm_{k}": k for k in GRIDKEY}), on=GRIDKEY, suffixes=("_base", "_purged"))
         .merge(m0[GRIDKEY + cols_m].add_prefix("max_").rename(columns={f"max_{k}": k for k in GRIDKEY}), on=GRIDKEY)
         .merge(m1[GRIDKEY + cols_m].add_prefix("max_").rename(columns={f"max_{k}": k for k in GRIDKEY}), on=GRIDKEY, suffixes=("_base", "_purged"))
         .merge(i0[GRIDKEY + ["AND_full_holm", "AND_genuine_holm"]], on=GRIDKEY)
         .merge(i1[GRIDKEY + ["AND_full_holm", "AND_genuine_holm"]], on=GRIDKEY, suffixes=("_base", "_purged")))
    assert len(t) == 69
    t.to_csv(T / "boundary_purge_ladder.csv", index=False)

    # ---- summary
    def cnt(df, c):
        return int(df[c].sum())
    summary = {
        "primary_holm": (cnt(p0, "primary_holm"), cnt(p1, "primary_holm")),
        "primary_genuine": (cnt(p0, "primary_genuine"), cnt(p1, "primary_genuine")),
        "firm_holm": (cnt(f0, "adds_holm"), cnt(f1, "adds_holm")),
        "maximal_holm": (cnt(m0, "adds_holm"), cnt(m1, "adds_holm")),
        "AND_full_holm": (cnt(i0, "AND_full_holm"), cnt(i1, "AND_full_holm")),
        "AND_genuine_holm": (cnt(i0, "AND_genuine_holm"), cnt(i1, "AND_genuine_holm")),
    }
    flips = {
        "primary_genuine": int((t.primary_genuine_base != t.primary_genuine_purged).sum()),
        "firm_holm": int((t.firm_adds_holm_base != t.firm_adds_holm_purged).sum()),
        "maximal_holm": int((t.max_adds_holm_base != t.max_adds_holm_purged).sum()),
    }
    dmax = {
        "primary_rel_pct": float((t.vol_rel_impr_pct_purged - t.vol_rel_impr_pct_base).abs().max()),
        "firm_rel_pct": float((t.firm_rel_impr_pct_firm_purged - t.firm_rel_impr_pct_firm_base).abs().max()),
        "maximal_rel_pct": float((t.max_rel_impr_pct_maximal_purged - t.max_rel_impr_pct_maximal_base).abs().max()),
    }
    n_val_drop = {f"{d}/h{h}": int(g.n_val_base.iloc[0] - g.n_val_purged.iloc[0])
                  for (d, h), g in t[t.model == t.groupby("disc").model.transform("first")].groupby(["disc", "h"])}
    zt = {k: int((df.groupby(["disc", "h"]).firm_beats_fR.sum() > 0).sum()) for k, df in (("base", f0), ("purged", f1))}
    c6 = t[(t.disc == "event_driven") & (t.model == "C6_llmtext")].sort_values("h")

    md = ["# Boundary-purge sensitivity of the reference ladder", "",
          "Validation rows whose forward h-day label window [d+1, d+h] reaches into the 2022 test period "
          f"(effective day in the last h of {n_val_days} validation trading days) are dropped; the combiner weights, "
          "firm means and price-pool weights are refitted on the purged validation rows. Test rows and frozen "
          "forecasts are untouched. Gate: the unpurged run reproduces the committed tables to <1e-9 (passed).", "",
          "| quantity | committed | purged |", "|---|---|---|"]
    for k, (a, b) in summary.items():
        md.append(f"| {k} (of 69) | {a} | {b} |")
    md.append(f"| zero-text firm mean beats f_R (comparisons of 6) | {zt['base']} | {zt['purged']} |")
    md += ["", f"Verdict flips: {flips}", "", f"Max |change| in rel. QLIKE improvement (pp): " + json.dumps({k: round(v, 4) for k, v in dmax.items()}),
           "", f"Validation rows dropped per channel/horizon (first model of each channel): {n_val_drop}", "",
           "## C6 (prompted LLM) on 8-Ks vs the firm-identity reference", "",
           "| h | rel% committed | rel% purged | DM purged | Holm p purged | adds (Holm) purged |", "|---|---|---|---|---|---|"]
    for _, r in c6.iterrows():
        md.append(f"| {r.h} | {r.firm_rel_impr_pct_firm_base:+.3f} | {r.firm_rel_impr_pct_firm_purged:+.3f} | "
                  f"{r.firm_dm_q_clustered_purged:+.2f} | {r.firm_holm_p_purged:.2e} | {bool(r.firm_adds_holm_purged)} |")
    md += ["", "Not covered: early stopping of trained text models also used these validation labels and cannot "
           "be redone without retraining; C6 is zero-shot and has no early stopping."]
    (T / "boundary_purge_ladder.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
