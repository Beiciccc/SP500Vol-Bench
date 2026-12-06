"""Day-weighted intervals, zero-text Holm, and reference-specification sensitivity.

Arithmetic on committed tables only: no forecast is refitted or rescored.

1. Day-weighted relative improvement with a 95% interval for every cell of the
   three ladder references. The committed boot_lo/boot_hi columns are day-block
   bootstrap intervals of the mean daily loss differential d = L_U - L_R, so with
   the day-weighted reference loss qR_day held fixed the interval of
   rel_day = 100 * (-mean d) / qR_day is 100 * [-boot_hi, -boot_lo] / qR_day.
2. Holm adjustment over the six zero-text comparisons (firm-mean reference with no
   text against the recalibrated HAR, two channels by three horizons).
3. Cells that pass all three references when the firm term or the price pool is
   specified differently, from the committed per-cell Holm flags.

Gates (hard): the day-weighted 8-K h=5 drop interval in day_weighted_c6_levels.csv
and the full-sample post-cutoff interval in postcutoff_effects.csv are reproduced;
every point estimate lies inside its interval; the primary specification gives 0
cells passing all three on both seed bases.

Outputs: results/tables/day_weighted_cis_and_spec_sensitivity.{csv,md}

Run from the repo root:
    python scripts/analysis/day_weighted_cis_and_spec_sensitivity.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

T = Path("results/tables")
K = ["disc", "model", "h"]


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def cells(df, col):
    return set(map(tuple, df.loc[df[col].astype(bool), K].values))


def main():
    d = pd.read_csv(T / "day_weighted_effects.csv")
    m = pd.read_csv(T / "m1_ensemble_primary.csv").rename(
        columns={"vol_boot_lo_daily": "boot_lo", "vol_boot_hi_daily": "boot_hi"})
    f = pd.read_csv(T / "firm_identity_ensemble.csv")
    x = pd.read_csv(T / "maximal_reference_ensemble.csv")
    parts = []
    for rung, src in (("primary", m), ("firm", f), ("maximal", x)):
        j = d[d.rung == rung].merge(src[K + ["boot_lo", "boot_hi"]], on=K, validate="1:1")
        j["rel_day_lo"] = 100 * (-j.boot_hi) / j.qR_day
        j["rel_day_hi"] = 100 * (-j.boot_lo) / j.qR_day
        j["inside"] = (j.rel_day_lo <= j.rel_day) & (j.rel_day <= j.rel_day_hi)
        parts.append(j)
    a = pd.concat(parts, ignore_index=True)

    # ---- gates ----
    assert len(a) == 207 and a.inside.all(), "a point estimate falls outside its interval"
    lv = pd.read_csv(T / "day_weighted_c6_levels.csv")
    c = a[(a.rung == "firm") & (a.disc == "event_driven") & (a.model == "C6_llmtext") & (a.h == 5)].iloc[0]
    l5 = lv[lv.h == 5].iloc[0]
    assert abs(-c.boot_hi - l5.drop_ci_lo) < 1e-12 and abs(-c.boot_lo - l5.drop_ci_hi) < 1e-12, "drop CI not reproduced"
    pc = pd.read_csv(T / "postcutoff_effects.csv")
    pc = pc[(pc.disc == "event_driven") & (pc.h == 5) & (pc.ref == "fulltext_vs_har") & (pc.stratum == "full")].iloc[0]
    assert abs(100 * (-pc.ci_hi) / pc.qlike_R_daily - pc.rel_ci_lo) < 1e-9, "post-cutoff interval formula not reproduced"

    # ---- block 2: zero-text comparisons ----
    # The direction of a win is the sign of the day-clustered DM statistic, which tests the
    # day-weighted differential; the filing-weighted rel% is reported beside it and can differ.
    zt = f.groupby(["disc", "h"], as_index=False).first()[
        ["disc", "h", "rel_impr_firmMeanOnly_vs_fR", "dm_firmMeanOnly_vs_fR", "p_firmMeanOnly_vs_fR"]]
    zt["p_holm6"] = holm(zt.p_firmMeanOnly_vs_fR.values)
    zt["beats_raw"] = (zt.dm_firmMeanOnly_vs_fR < 0) & (zt.p_firmMeanOnly_vs_fR < 0.05)
    zt["beats_holm6"] = (zt.dm_firmMeanOnly_vs_fR < 0) & (zt.p_holm6 < 0.05)
    zt["sign_disagrees"] = (zt.dm_firmMeanOnly_vs_fR < 0) != (zt.rel_impr_firmMeanOnly_vs_fR > 0)

    # ---- block 3: specification sensitivity ----
    m1s = pd.read_csv(T / "m1_clustered.csv")
    bat = pd.read_csv(T / "firm_fe_battery.csv")
    pr = pd.read_csv(T / "maximal_pool_robustness.csv")
    harS, harE = cells(m1s, "genuine_clust"), cells(m, "genuine_ens_vol")
    firmE = cells(f, "adds_holm")
    pools = {(b, r): cells(g, "adds_holm") for (b, r), g in pr.groupby(["basis", "ref"])}
    rows = []
    for v, g in bat.groupby("variant"):
        F = cells(g, "survives_holm")
        for (b, r), P in pools.items():
            if b == "s26":
                rows.append({"basis": "single seed", "firm_term": v, "pool": r, "firm_survivors": len(F),
                             "pool_survivors": len(P), "all_three": len(harS & F & P)})
    for (b, r), P in pools.items():
        if b == "ens":
            rows.append({"basis": "seed ensemble", "firm_term": "valmean", "pool": r, "firm_survivors": len(firmE),
                         "pool_survivors": len(P), "all_three": len(harE & firmE & P)})
    spec = pd.DataFrame(rows).sort_values(["basis", "firm_term", "pool"]).reset_index(drop=True)
    prim = spec[(spec.firm_term == "valmean") & (spec.pool == "fitted_pool")]
    assert (prim.all_three == 0).all() and len(prim) == 2, "primary specification does not give 0 on both bases"

    out = a[["rung", "disc", "model", "h", "rel_file", "rel_day", "rel_day_lo", "rel_day_hi", "survives"]]
    out.to_csv(T / "day_weighted_cis_and_spec_sensitivity.csv", index=False)

    md = ["# Day-weighted intervals, zero-text Holm, and specification sensitivity", "",
          "Arithmetic on committed tables only. Gates passed: the 8-K h=5 drop interval and the post-cutoff interval "
          "are reproduced, every point estimate lies inside its interval, and the primary specification gives 0 cells "
          "passing all three references on both seed bases.", "",
          "## Day-weighted relative improvement (%), survivors", "",
          "| reference | survivors | median rel% (day) | intervals excluding 0 |", "|---|--:|--:|--:|"]
    for rung in ("primary", "firm", "maximal"):
        s = a[(a.rung == rung) & a.survives]
        md.append(f"| {rung} | {len(s)} | {s.rel_day.median():.2f} | {(s.rel_day_lo > 0).sum()} of {len(s)} |")
    md += ["", "Prompted Qwen3-32B on 8-Ks against the firm-identity reference:", "",
           "| h | rel% filing-weighted | rel% day-weighted | 95% interval |", "|---|--:|--:|---|"]
    for r in a[(a.rung == "firm") & (a.disc == "event_driven") & (a.model == "C6_llmtext")].sort_values("h").itertuples():
        md.append(f"| {r.h} | {r.rel_file:+.2f} | {r.rel_day:+.2f} | [{r.rel_day_lo:.2f}, {r.rel_day_hi:.2f}] |")
    md += ["", "## Zero-text firm mean against recalibrated HAR (six comparisons)", "",
           "| channel | h | rel% (filing-weighted) | clustered DM | raw p | Holm p (6) |", "|---|--:|--:|--:|--:|--:|"]
    for r in zt.itertuples():
        md.append(f"| {r.disc} | {r.h} | {r.rel_impr_firmMeanOnly_vs_fR:+.2f} | {r.dm_firmMeanOnly_vs_fR:+.2f} | "
                  f"{r.p_firmMeanOnly_vs_fR:.4f} | {r.p_holm6:.4f} |")
    md += ["", f"Better than recalibrated HAR on the day-clustered test (DM < 0) at raw p<.05: {int(zt.beats_raw.sum())} of 6; "
           f"after Holm over the six: {int(zt.beats_holm6.sum())} of 6. The filing-weighted rel% has the opposite sign in "
           f"{int(zt.sign_disagrees.sum())} of 6 comparisons ("
           + ", ".join(f"{r.disc} h={r.h}" for r in zt[zt.sign_disagrees].itertuples()) + ").",
           "", "## Cells passing all three references under other specifications", "",
           "| basis | firm term | price pool | firm survivors | pool survivors | all three |", "|---|---|---|--:|--:|--:|"]
    for r in spec.itertuples():
        md.append(f"| {r.basis} | {r.firm_term} | {r.pool} | {r.firm_survivors} | {r.pool_survivors} | {r.all_three} |")
    (T / "day_weighted_cis_and_spec_sensitivity.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
