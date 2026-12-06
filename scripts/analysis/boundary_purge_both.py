"""Two-sided boundary purge of the validation window.

Why. boundary_purge_ladder.py purges the validation/test boundary: validation rows whose
forward h-day label reaches into 2022. The train/validation boundary has the mirror
problem: training rows from late 2019 carry labels that extend up to h trading days into
2020, so the trained models (and HAR) have fitted returns that the first validation
rows' labels also cover. Their validation predictions there are partly in-sample, and
those predictions enter the validation-fitted combiner and price pool (the firm means
average validation labels only; they are refitted on the same rows for consistency). No
training label reaches the test period (validation spans two years).

What this does. Drops, per horizon h, every validation row whose effective trading day is
among the FIRST h or the LAST h validation trading days, refits the combiner, the firm
means (pooled over horizons within a channel, as committed) and the price pool on the
remaining validation rows, and reruns the ladder on the frozen forecasts with the
committed inference. Reuses boundary_purge_ladder.py verbatim (its purge() drops
validation rows whose day is in the per-horizon set passed to it).

Not covered. Early stopping of trained text models used validation labels and the
models were trained on the boundary rows; neither can be redone without retraining.

Gate (hard). With nothing purged, the run must reproduce the committed ladder tables
(boundary_purge_ladder.gate), else the script aborts.

Outputs: results/tables/boundary_purge_both.{csv,md}

Run from the repo root:  python scripts/analysis/boundary_purge_both.py
"""
import json
import sys

import pandas as pd

sys.path.insert(0, "scripts/analysis")
sys.path.insert(0, "src")
import boundary_purge_ladder as bpl  # noqa: E402
import forecast_combination as fc  # noqa: E402
import m1_ensemble_primary as mep  # noqa: E402

T, GRIDKEY, HORIZONS = bpl.T, bpl.GRIDKEY, bpl.HORIZONS


def val_edge_days():
    days = set()
    for disc in fc.SETS:
        a2 = pd.read_parquet(mep.run_dir("A2_har_rv", disc, 2026))
        v = a2[a2.split == "val"]
        days |= set(pd.to_datetime(v.effective_trading_day).dt.normalize())
    days = sorted(days)
    heads = {h: set(days[:h]) for h in HORIZONS}
    tails = {h: set(days[-h:]) for h in HORIZONS}
    return heads, tails, days


def counts(prim, mx, fi, ix):
    return {"primary_holm": int(prim.primary_holm.sum()), "primary_genuine": int(prim.primary_genuine.sum()),
            "firm_holm": int(fi.adds_holm.sum()), "maximal_holm": int(mx.adds_holm.sum()),
            "AND_full_holm": int(ix.AND_full_holm.sum()), "AND_genuine_holm": int(ix.AND_genuine_holm.sum())}


def main():
    heads, tails, days = val_edge_days()
    both = {h: heads[h] | tails[h] for h in HORIZONS}
    print(f"validation trading days: {len(days)} ({days[0].date()}..{days[-1].date()})")

    base = bpl.ladder(None)
    ok, rep = bpl.gate(*base)
    if not ok:
        raise SystemExit("GATE FAIL: unpurged run does not reproduce the committed ladder; aborting.")
    print("GATE PASS")

    variants = {"committed": base, "tail (val/test)": bpl.ladder(tails),
                "head (train/val)": bpl.ladder(heads), "both": bpl.ladder(both)}
    summ = {k: counts(*v) for k, v in variants.items()}

    p0, m0, f0, i0 = base
    pB, mB, fB, iB = variants["both"]
    t = (p0[GRIDKEY + ["vol_rel_impr_pct", "primary_genuine", "n_val"]]
         .merge(pB[GRIDKEY + ["vol_rel_impr_pct", "primary_genuine", "n_val"]], on=GRIDKEY, suffixes=("_base", "_both"))
         .merge(f0[GRIDKEY + ["rel_impr_pct_firm", "adds_holm"]], on=GRIDKEY)
         .merge(fB[GRIDKEY + ["rel_impr_pct_firm", "adds_holm", "dm_q_clustered", "holm_p"]], on=GRIDKEY, suffixes=("_base", "_both"))
         .merge(m0[GRIDKEY + ["rel_impr_pct_maximal", "adds_holm"]].rename(columns={"adds_holm": "max_adds_holm"}), on=GRIDKEY)
         .merge(mB[GRIDKEY + ["rel_impr_pct_maximal", "adds_holm"]].rename(columns={"adds_holm": "max_adds_holm"}), on=GRIDKEY, suffixes=("_base", "_both"))
         .merge(iB[GRIDKEY + ["AND_full_holm", "AND_genuine_holm"]], on=GRIDKEY))
    assert len(t) == 69
    t.to_csv(T / "boundary_purge_both.csv", index=False)

    c6 = t[(t.disc == "event_driven") & (t.model == "C6_llmtext")].sort_values("h")
    zt = {k: int((v[2].groupby(["disc", "h"]).firm_beats_fR.sum() > 0).sum()) for k, v in variants.items()}
    first = t[t.model == t.groupby("disc").model.transform("first")]
    drops = {f"{d}/h{h}": int(g.n_val_base.iloc[0] - g.n_val_both.iloc[0]) for (d, h), g in first.groupby(["disc", "h"])}
    md = ["# Two-sided boundary purge of the validation window", "",
          f"Per horizon h, validation rows whose effective trading day is among the first h or last h of the {len(days)} "
          "validation trading days are dropped (first h: their labels overlap training labels; last h: their labels reach "
          "the 2022 test period); combiner, firm means and price pool are refitted; frozen forecasts and test rows untouched. "
          "Gate: the unpurged run reproduces the committed ladder (passed).", "",
          "| quantity (of 69) | " + " | ".join(variants) + " |", "|---|" + "--:|" * len(variants)]
    for k in summ["committed"]:
        md.append(f"| {k} | " + " | ".join(str(summ[v][k]) for v in variants) + " |")
    md.append("| zero-text firm mean beats f_R (of 6) | " + " | ".join(str(zt[v]) for v in variants) + " |")
    md += ["", f"Validation rows dropped (both edges; first model per channel): {drops}", "",
           "Verdict flips (committed -> both): primary_genuine "
           f"{int((t.primary_genuine_base != t.primary_genuine_both).sum())}, firm {int((t.adds_holm_base != t.adds_holm_both).sum())}, "
           f"pool {int((t.max_adds_holm_base != t.max_adds_holm_both).sum())}", "",
           "Max |change| in rel. QLIKE improvement (pp, committed -> both): " + json.dumps({
               "primary": round(float((t.vol_rel_impr_pct_both - t.vol_rel_impr_pct_base).abs().max()), 4),
               "firm": round(float((t.rel_impr_pct_firm_both - t.rel_impr_pct_firm_base).abs().max()), 4),
               "maximal": round(float((t.rel_impr_pct_maximal_both - t.rel_impr_pct_maximal_base).abs().max()), 4)}),
           "", "## C6 (prompted LLM) on 8-Ks vs firm identity, both edges purged", "",
           "| h | rel% committed | rel% both | DM | Holm p | adds |", "|---|--:|--:|--:|--:|---|"]
    for r in c6.itertuples():
        md.append(f"| {r.h} | {r.rel_impr_pct_firm_base:+.3f} | {r.rel_impr_pct_firm_both:+.3f} | {r.dm_q_clustered:+.2f} | "
                  f"{r.holm_p:.2e} | {bool(r.adds_holm_both)} |")
    md += ["", "Not covered: early stopping and the training of text models used the boundary rows; redoing them needs retraining."]
    (T / "boundary_purge_both.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
