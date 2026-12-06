"""Day-weighted effect sizes for the reference ladder.

Why. Every test in the ladder is a day-clustered DM test: per-filing loss differentials
are first averaged within each effective trading day and the test runs on that daily
series, so the tested estimand is the DAY-weighted mean differential. The reported
relative improvements, rel% = 100 (Q_R - Q_U) / Q_R, average losses over FILINGS. On
days with many filings the two weightings differ, so a reported effect size need not
describe the quantity the test adjudicates.

What this does. On the frozen predictions, with every committed choice unchanged, it
recomputes the three rungs (seed-ensemble primary vs recalibrated HAR, firm identity,
maximal five-price pool) and reports, per cell, both
  rel_file = 100 (mean_i L_R - mean_i L_U) / mean_i L_R      (committed effect size)
  rel_day  = 100 (mean_t D_R - mean_t D_U) / mean_t D_R      (the tested estimand)
where D_X(t) is the mean loss of the filings on day t. Because DM < 0 means the mean
daily differential is negative, every Holm survivor has rel_day > 0 by construction;
the question is whether rel_file agrees in sign and size. It also writes the 8-K C6
day-weighted loss levels that sit on the same basis as the daily bootstrap CI.

Gate (hard). rel_file, DM and p must reproduce m1_ensemble_primary.csv,
firm_identity_ensemble.csv and maximal_reference_ensemble.csv to < 1e-9, else abort.

Outputs: results/tables/day_weighted_effects.{csv,md}

Run from the repo root:  python scripts/analysis/day_weighted_effects.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/analysis")
sys.path.insert(0, "src")
import forecast_combination as fc  # noqa: E402
import m1_ensemble_primary as mep  # noqa: E402
from clustered_dm import daily_mean, dm_test_clustered, mbb_ci_daily  # noqa: E402
from maximal_reference_firm_control import (  # noqa: E402
    PRICE, build_price_panel, firm_mean_val, log_ols_frozen)

T = Path("results/tables")
KEY, SORT, HORIZONS = fc.KEY, fc.SORT, fc.HORIZONS
GRIDKEY = ["disc", "model", "h"]
TOL = 1e-9


def effects(lR, lU, days):
    """Filing- and day-weighted relative improvement of U over R (percent)."""
    qR, qU = float(lR.mean()), float(lU.mean())
    dR, dU = daily_mean(lR, days)[0].mean(), daily_mean(lU, days)[0].mean()
    return {"qR_file": qR, "qU_file": qU, "rel_file": 100.0 * (qR - qU) / qR,
            "qR_day": float(dR), "qU_day": float(dU), "rel_day": 100.0 * (dR - dU) / dR}


def primary_grid():
    """m1_ensemble_primary 'ens' path (vol units)."""
    rows = []
    for disc, models in mep.SETS.items():
        har = pd.read_parquet(mep.run_dir("A2_har_rv", disc, 2026))[
            ["split"] + KEY + ["prediction_realised_vol", "label_realised_vol",
                               "filing_time_utc", "effective_trading_day"]
        ].rename(columns={"prediction_realised_vol": "fhar"})
        for m in models:
            ens, _ = mep.ensemble_text(m, disc)
            d = har.merge(ens, on=KEY)
            for h in HORIZONS:
                dv = d[(d.horizon_days == h) & (d.split == "val")].sort_values(SORT, kind="mergesort")
                dt = d[(d.horizon_days == h) & (d.split == "test")].sort_values(SORT, kind="mergesort")
                if len(dv) < 100 or len(dt) < 30:
                    continue
                yt, days = dt.label_realised_vol.to_numpy(), dt.effective_trading_day.to_numpy()
                fR, fU, _ = fc.log_combo(dv.label_realised_vol.to_numpy(), dv.fhar.to_numpy(),
                                         dv.ftext.to_numpy(), dt.fhar.to_numpy(), dt.ftext.to_numpy())
                lR, lU = fc.qlike(yt, fR), fc.qlike(yt, fU)
                dm, p, nd = dm_test_clustered(lU, lR, days, h)
                rows.append({"rung": "primary", "disc": disc, "model": m, "h": h,
                             "n_test": len(dt), "n_days": nd, **effects(lR, lU, days),
                             "dm": dm, "p": p})
    return pd.DataFrame(rows)


def control_grids():
    """basis_alignment_ensemble.run_grids (firm identity and maximal pool), vol units."""
    rows, levels = [], []
    for disc, models in fc.SETS.items():
        panel = build_price_panel(disc)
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
                days = (dt.effective_trading_day.fillna(dt.filing_time_utc)).to_numpy()

                fR_a2, _, _ = fc.log_combo(yv, fhv, ftv, fhr, ftt)
                l_a2 = fc.qlike(yt, fR_a2)

                pv = [dv[c].to_numpy() for c in PRICE]
                pt = [dt[c].to_numpy() for c in PRICE]
                fRs, _ = log_ols_frozen(yv, pv, pt)
                fUs, _ = log_ols_frozen(yv, pv + [ftv], pt + [ftt])
                lRs, lUs = fc.qlike(yt, fRs), fc.qlike(yt, fUs)
                dm, p, nd = dm_test_clustered(lUs, lRs, days, h)
                rows.append({"rung": "maximal", "disc": disc, "model": m, "h": h,
                             "n_test": len(dt), "n_days": nd, **effects(lRs, lUs, days),
                             "dm": dm, "p": p})

                fmv, fmt = dv.firm_mean_val.to_numpy(), dt.firm_mean_val.to_numpy()
                fRf, _ = log_ols_frozen(yv, [fhv, fmv], [fhr, fmt])
                fUf, _ = log_ols_frozen(yv, [fhv, fmv, ftv], [fhr, fmt, ftt])
                lRf, lUf = fc.qlike(yt, fRf), fc.qlike(yt, fUf)
                dm, p, nd = dm_test_clustered(lUf, lRf, days, h)
                rows.append({"rung": "firm", "disc": disc, "model": m, "h": h,
                             "n_test": len(dt), "n_days": nd, **effects(lRf, lUf, days),
                             "dm": dm, "p": p})

                if m == "C6_llmtext" and disc == "event_driven":
                    _, lo, hi = mbb_ci_daily(lUf - lRf, days, h)
                    lv = {"disc": disc, "h": h, "n_test": len(dt), "n_days": nd,
                          "drop_ci_lo": -hi, "drop_ci_hi": -lo}
                    for tag, x in (("recal_HAR", l_a2), ("firm_ref", lRf),
                                   ("firm_ref_plus_C6", lUf), ("pool", lRs),
                                   ("pool_plus_C6", lUs)):
                        lv[f"{tag}_file"] = float(x.mean())
                        lv[f"{tag}_day"] = float(daily_mean(x, days)[0].mean())
                    levels.append(lv)
    return pd.DataFrame(rows), pd.DataFrame(levels)


def add_holm(df):
    out = []
    for _, g in df.groupby("rung", sort=False):
        g = g.copy()
        assert len(g) == 69, f"{g.rung.iloc[0]}: {len(g)} cells"
        g["holm_p"] = fc.holm(g.p.fillna(1.0).values)
        g["survives"] = (g.dm < 0) & (g.holm_p < 0.05)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def gate(df):
    ref = {
        "primary": (pd.read_csv(T / "m1_ensemble_primary.csv"),
                    {"rel_file": "vol_rel_impr_pct", "dm": "vol_dm_q_clu", "p": "vol_p_q_clu"}),
        "firm": (pd.read_csv(T / "firm_identity_ensemble.csv"),
                 {"rel_file": "rel_impr_pct_firm", "dm": "dm_q_clustered", "p": "p_q_clustered"}),
        "maximal": (pd.read_csv(T / "maximal_reference_ensemble.csv"),
                    {"rel_file": "rel_impr_pct_maximal", "dm": "dm_q_clustered", "p": "p_q_clustered"}),
    }
    rep = {}
    for rung, (c, cols) in ref.items():
        j = df[df.rung == rung].merge(c[GRIDKEY + list(cols.values())], on=GRIDKEY, validate="1:1")
        assert len(j) == 69, f"{rung}: joined {len(j)}"
        for mine, theirs in cols.items():
            rep[f"{rung}.{mine}"] = float((j[mine] - j[theirs]).abs().max())
    return rep


def main():
    prim = primary_grid()
    ctrl, levels = control_grids()
    df = add_holm(pd.concat([prim, ctrl], ignore_index=True))
    rep = gate(df)
    bad = {k: v for k, v in rep.items() if not v < TOL}
    print("GATE", "PASS" if not bad else f"FAIL {bad}", rep)
    if bad:
        sys.exit(1)

    df["sign_agree"] = np.sign(df.rel_file) == np.sign(df.rel_day)
    df.to_csv(T / "day_weighted_effects.csv", index=False)

    lines = ["# Day-weighted effect sizes for the reference ladder", "",
             "Tests are day-clustered DM on daily mean loss differentials, so the tested estimand is the "
             "day-weighted mean differential. rel_file = committed filing-weighted relative QLIKE "
             "improvement; rel_day = the same quantity with each effective trading day weighted equally "
             "(the tested estimand). Vol-unit QLIKE, seed-ensemble text, committed fits; nothing refitted. "
             f"Gate: rel_file, DM and p reproduce the committed tables (max abs diff {max(rep.values()):.1e}).",
             "", "| rung | Holm survivors | sign(rel_file) != sign(rel_day), all 69 | among survivors | "
             "survivors rel_file range | survivors rel_day range | max abs(rel_day - rel_file), all 69 | "
             "corr(rel_file, rel_day) |", "|---|--:|--:|--:|---|---|--:|--:|"]
    for rung in ("primary", "firm", "maximal"):
        g = df[df.rung == rung]
        s = g[g.survives]
        lines.append(
            f"| {rung} | {len(s)} | {int((~g.sign_agree).sum())} | {int((~s.sign_agree).sum())} | "
            f"{s.rel_file.min():+.2f} to {s.rel_file.max():+.2f}% | "
            f"{s.rel_day.min():+.2f} to {s.rel_day.max():+.2f}% | "
            f"{(g.rel_day - g.rel_file).abs().max():.2f} pp | {np.corrcoef(g.rel_file, g.rel_day)[0, 1]:.3f} |")
    c6 = df[(df.model == "C6_llmtext") & (df.disc == "event_driven")].sort_values(["rung", "h"])
    lines += ["", "## 8-K C6 (prompted Qwen3-32B) on both weightings", "",
              "| rung | h | rel_file | rel_day | DM | Holm p | survives |", "|---|--:|--:|--:|--:|--:|---|"]
    for r in c6.itertuples():
        lines.append(f"| {r.rung} | {r.h} | {r.rel_file:+.3f}% | {r.rel_day:+.3f}% | {r.dm:+.2f} | "
                     f"{r.holm_p:.2g} | {r.survives} |")
    lines += ["", "## 8-K C6 loss levels (mean test QLIKE, vol units), filing- and day-weighted", "",
              "drop CI = day-block bootstrap 95% CI of the day-weighted drop firm_ref - firm_ref_plus_C6 "
              "(committed mbb_ci_daily, B=2000, seed 2026).", "",
              "| h | weighting | recal HAR | firm ref | firm ref + C6 | pool | pool + C6 | drop 95% CI (day) |",
              "|--:|---|--:|--:|--:|--:|--:|---|"]
    for r in levels.itertuples():
        for w in ("file", "day"):
            ci = f"[{r.drop_ci_lo:.5f}, {r.drop_ci_hi:.5f}]" if w == "day" else ""
            lines.append(f"| {r.h} | {w} | {getattr(r, 'recal_HAR_' + w):.5f} | "
                         f"{getattr(r, 'firm_ref_' + w):.5f} | {getattr(r, 'firm_ref_plus_C6_' + w):.5f} | "
                         f"{getattr(r, 'pool_' + w):.5f} | {getattr(r, 'pool_plus_C6_' + w):.5f} | {ci} |")
    flips = df[~df.sign_agree & df.survives]
    lines += ["", "## Survivors whose filing-weighted effect has the opposite sign", ""]
    lines += ([f"- {r.rung} {r.disc} {r.model} h={r.h}: rel_file {r.rel_file:+.3f}%, "
               f"rel_day {r.rel_day:+.3f}%, DM {r.dm:+.2f}" for r in flips.itertuples()] or ["- none"])
    (T / "day_weighted_effects.md").write_text("\n".join(lines) + "\n")
    levels.to_csv(T / "day_weighted_c6_levels.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
