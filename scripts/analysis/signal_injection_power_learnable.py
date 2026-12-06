"""Learnable-signal power curve for the full conjunction.

Why. The committed calibration (signal_injection_power.py) injects a firm-orthogonal
signal into the TEST period only, on top of the real text forecast, with every combiner
weight frozen at its real validation fit. A stage transmits the injection with strength
(g_stage / g1) * kappa1; in 40 of the 69 cells the firm or pool combiner's validation
weight on the real text has the opposite sign to the HAR-stage weight (g_firm/g1 <= 0 in
37, g_star/g1 <= 0 in 7), so a test-only signal reaches that stage with a non-positive
effective weight. None of the 40 passes at any target (0/40 at 0.3-5%), while 28 of the
other 29 pass at 5%; the conjunction's recovery therefore plateaus (28/69 at 5%,
signal_injection_power_extended.md; counts in power_units_diagnostics.md). That measures power for a test-only increment, not
for the case the audit exists to detect: a text forecast whose extra signal is
learnable, i.e. present in validation as well as test.

Design (ORACLE INJECTION, power calibration only; never a forecast). Per cell,
    log f_synth = log f_R + delta * s + sigma * e          (validation and test)
where f_R is the recalibrated HAR reference (validation fit; in-sample on validation,
frozen on test), s = log y - log f_R demeaned within firm in each period (so no firm
mean can absorb it), e ~ N(0,1) i.i.d. per filing (seed 2026, keyed to the cell), and
sigma is the standard deviation of the real text forecast's log deviation from f_R on
the cell's validation rows (it only sets the scale of delta: at a fixed HAR-stage target
the stage DM statistics are invariant to sigma, checked x1/3 to x3). All three
references are refitted on validation with f_synth and frozen on test exactly as in the
committed ladder; delta >= 0 is bisected (committed calibrate_kappa) so that the
HAR-stage test rel-QLIKE improvement hits each target. Detection (clustered DM < 0 and
Holm p < .05 within each 69-cell (stage, target) family) and the
conjunction are as committed. delta = 0 (noise only) is a sanity check, not a size calibration.

This design is post hoc; the committed test-only calibration stays the primary
statement of power.

Gate (hard). The no-text references reproduce the committed reference losses
(m1_ensemble_primary vol_qlike_R, firm_identity_ensemble qlike_Rfirm,
maximal_reference_ensemble qlike_Rstar) to < 1e-10, else abort.

Outputs: results/tables/signal_injection_power_learnable.{csv,md}

Run from the repo root:  python scripts/analysis/signal_injection_power_learnable.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/analysis")
sys.path.insert(0, "src")
import forecast_combination as fc  # noqa: E402
import m1_ensemble_primary as mep  # noqa: E402
import signal_injection_power as sip  # noqa: E402
from clustered_dm import dm_test_clustered  # noqa: E402
from maximal_reference_firm_control import (  # noqa: E402
    PRICE, build_price_panel, firm_mean_val, log_ols_frozen)

T = Path("results/tables")
KEY, SORT, HORIZONS = fc.KEY, fc.SORT, fc.HORIZONS
GRIDKEY = ["disc", "model", "h"]
TARGETS = (0.3, 0.5, 1.0, 2.0, 3.0)
STAGES = ("har", "firm", "pool")
EPS = 1e-8
SEED = 2026


def lg(x):
    return np.log(np.clip(x, EPS, None))


def within_firm(x, firm):
    x = pd.Series(x)
    return (x - x.groupby(np.asarray(firm)).transform("mean")).to_numpy()


def prep_cells():
    cells, idx = [], 0
    for disc, models in fc.SETS.items():
        har = pd.read_parquet(mep.run_dir("A2_har_rv", disc, 2026))[
            ["split"] + KEY + ["prediction_realised_vol", "label_realised_vol",
                               "filing_time_utc", "effective_trading_day"]
        ].rename(columns={"prediction_realised_vol": "fhar"})
        panel = build_price_panel(disc)
        fmap, gmean, _, _ = firm_mean_val(panel)
        panel["firm_mean_val"] = panel.ticker.map(fmap).fillna(gmean).astype(float)
        for m in models:
            ens, _ = mep.ensemble_text(m, disc)
            d1 = har.merge(ens, on=KEY)
            d23 = panel.merge(ens, on=KEY, how="inner")
            for h in HORIZONS:
                dv = d1[(d1.horizon_days == h) & (d1.split == "val")].sort_values(SORT, kind="mergesort")
                dt = d1[(d1.horizon_days == h) & (d1.split == "test")].sort_values(SORT, kind="mergesort")
                if len(dv) < 100 or len(dt) < 30:
                    continue
                yv, fhv, ftv = dv.label_realised_vol.to_numpy(), dv.fhar.to_numpy(), dv.ftext.to_numpy()
                yt, fhr = dt.label_realised_vol.to_numpy(), dt.fhar.to_numpy()
                fRv, _ = log_ols_frozen(yv, [fhv], [fhv])          # in-sample on validation
                fRt, _ = log_ols_frozen(yv, [fhv], [fhr])          # frozen on test
                sv = within_firm(lg(yv) - lg(fRv), dv.ticker)
                st = within_firm(lg(yt) - lg(fRt), dt.ticker)
                sigma = float(np.std(lg(ftv) - lg(fRv)))
                rng = np.random.default_rng([SEED, idx])
                ev, et = rng.standard_normal(len(dv)), rng.standard_normal(len(dt))
                idx += 1

                # map validation/test components onto the 5-price-panel rows
                def mapper(src, vals, dst):
                    s = pd.Series(vals, index=pd.MultiIndex.from_arrays([src.ticker, src.accession]))
                    out = s.reindex(pd.MultiIndex.from_arrays([dst.ticker, dst.accession])).to_numpy()
                    assert not np.isnan(out).any(), "5-price-panel rows not a subset of A2 rows"
                    return out
                dv2 = d23[(d23.horizon_days == h) & (d23.split == "val")].sort_values(SORT, kind="mergesort")
                dt2 = d23[(d23.horizon_days == h) & (d23.split == "test")].sort_values(SORT, kind="mergesort")
                yv2, yt2 = dv2.label_realised_vol.to_numpy(), dt2.label_realised_vol.to_numpy()
                fhv2, fhr2 = dv2.A2_har_rv.to_numpy(), dt2.A2_har_rv.to_numpy()
                fmv, fmt = dv2.firm_mean_val.to_numpy(), dt2.firm_mean_val.to_numpy()
                pv = [dv2[c].to_numpy() for c in PRICE]
                pt = [dt2[c].to_numpy() for c in PRICE]
                fRf, _ = log_ols_frozen(yv2, [fhv2, fmv], [fhr2, fmt])
                fRs, _ = log_ols_frozen(yv2, pv, pt)
                cells.append({
                    "disc": disc, "model": m, "h": h, "n_test": len(dt), "n_test2": len(dt2), "sigma": sigma,
                    "yv": yv, "fhv": fhv, "yt": yt, "fhr": fhr, "days1": dt.effective_trading_day.to_numpy(),
                    "base_v": lg(fRv), "base_t": lg(fRt), "sv": sv, "st": st, "ev": ev, "et": et,
                    "lR1": fc.qlike(yt, fRt),
                    "yv2": yv2, "yt2": yt2, "fhv2": fhv2, "fhr2": fhr2, "fmv": fmv, "fmt": fmt, "pv": pv, "pt": pt,
                    "days2": (dt2.effective_trading_day.fillna(dt2.filing_time_utc)).to_numpy(),
                    "base_v2": mapper(dv, lg(fRv), dv2), "base_t2": mapper(dt, lg(fRt), dt2),
                    "sv2": mapper(dv, sv, dv2), "st2": mapper(dt, st, dt2),
                    "ev2": mapper(dv, ev, dv2), "et2": mapper(dt, et, dt2),
                    "lRf": fc.qlike(yt2, fRf), "lRs": fc.qlike(yt2, fRs)})
    return cells


def synth(c, delta, sfx=""):
    v = np.exp(c["base_v" + sfx] + delta * c["sv" + sfx] + c["sigma"] * c["ev" + sfx])
    t = np.exp(c["base_t" + sfx] + delta * c["st" + sfx] + c["sigma"] * c["et" + sfx])
    return v, t


def stage(c, name, delta):
    if name == "har":
        fv, ft = synth(c, delta)
        _, fU, _ = fc.log_combo(c["yv"], c["fhv"], fv, c["fhr"], ft)
        yt, lR, days = c["yt"], c["lR1"], c["days1"]
    else:
        fv, ft = synth(c, delta, "2")
        if name == "firm":
            fU, _ = log_ols_frozen(c["yv2"], [c["fhv2"], c["fmv"], fv], [c["fhr2"], c["fmt"], ft])
            lR = c["lRf"]
        else:
            fU, _ = log_ols_frozen(c["yv2"], c["pv"] + [fv], c["pt"] + [ft])
            lR = c["lRs"]
        yt, days = c["yt2"], c["days2"]
    lU = fc.qlike(yt, fU)
    qR = float(lR.mean())
    dm, p, _ = dm_test_clustered(lU, lR, days, c["h"])
    return {"rel": 100.0 * (qR - float(lU.mean())) / qR, "dm": dm, "p": p}


def main():
    t0 = time.time()
    cells = prep_cells()
    assert len(cells) == 69, f"expected 69 cells, got {len(cells)}"

    # ---- gate: no-text references reproduce the committed reference losses ----
    ref = (pd.read_csv(T / "m1_ensemble_primary.csv")[GRIDKEY + ["vol_qlike_R"]]
           .merge(pd.read_csv(T / "firm_identity_ensemble.csv")[GRIDKEY + ["qlike_Rfirm"]], on=GRIDKEY)
           .merge(pd.read_csv(T / "maximal_reference_ensemble.csv")[GRIDKEY + ["qlike_Rstar"]], on=GRIDKEY))
    mine = pd.DataFrame([{"disc": c["disc"], "model": c["model"], "h": c["h"], "q1": c["lR1"].mean(),
                          "qf": c["lRf"].mean(), "qs": c["lRs"].mean()} for c in cells])
    j = mine.merge(ref, on=GRIDKEY, validate="1:1")
    gd = max(float((j.q1 - j.vol_qlike_R).abs().max()), float((j.qf - j.qlike_Rfirm).abs().max()),
             float((j.qs - j.qlike_Rstar).abs().max()))
    print(f"GATE reference-loss max diff {gd:.2e} over {len(j)} cells")
    if len(j) != 69 or gd > 1e-10:
        raise SystemExit("GATE FAIL: references do not reproduce the committed tables; nothing written.")

    rows = []
    for c in cells:
        def rel_fn(delta, c=c):
            return stage(c, "har", delta)["rel"]
        for tgt in (0.0,) + TARGETS:
            if tgt == 0.0:
                delta, achieved, ok = 0.0, rel_fn(0.0), True
            else:
                delta, achieved, ok = sip.calibrate_kappa(rel_fn, tgt)
            row = {"disc": c["disc"], "model": c["model"], "h": c["h"], "target_pct": tgt, "delta": delta,
                   "converged": ok, "rel_har_achieved": achieved, "sigma": c["sigma"], "n_test": c["n_test"]}
            for s in STAGES:
                r = stage(c, s, delta)
                row.update({f"{s}_rel": r["rel"], f"{s}_dm": r["dm"], f"{s}_p": r["p"]})
            rows.append(row)
    out = pd.DataFrame(rows)
    for tgt in (0.0,) + TARGETS:
        m = out.target_pct == tgt
        for s in STAGES:
            out.loc[m, f"{s}_holm"] = fc.holm(out.loc[m, f"{s}_p"].fillna(1.0).values)
    for s in STAGES:
        out[f"{s}_detect"] = (out[f"{s}_dm"] < 0) & (out[f"{s}_holm"] < 0.05)
    out["all3_detect"] = out.har_detect & out.firm_detect & out.pool_detect
    out.to_csv(T / "signal_injection_power_learnable.csv", index=False)

    com = pd.read_csv(T / "signal_injection_power_extended.csv")
    md = ["# Learnable-signal power curve for the full conjunction (post hoc)", "",
          "ORACLE INJECTION, power calibration only. A synthetic text forecast log f_synth = log f_R + delta*s + sigma*e "
          "carries a firm-orthogonal signal s (within-firm demeaned log residual of recalibrated HAR) in validation AND "
          "test, with noise sigma*e matched to the real text's validation deviation from f_R; all references refitted on "
          "validation, frozen on test; delta bisected so the HAR-stage test improvement hits each target. Detection, Holm "
          f"families and conjunction as committed. Gate: no-text references reproduce the committed losses (max diff {gd:.1e}).",
          "", "| injected level | HAR stage | firm-identity stage | maximal pool | full conjunction | 8-K cells | 10-K/Q cells | "
          "committed test-only design: conjunction | converged |", "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for tgt in (0.0,) + TARGETS:
        m = out[out.target_pct == tgt]
        ed, lf = m[m.disc == "event_driven"], m[m.disc == "long_form"]
        cm = com[com.target_pct == tgt]
        cc = f"{int(cm.all3_detect.sum())}/69" if len(cm) else "—"
        lab = "0 (noise only: sanity check)" if tgt == 0.0 else f"{tgt:.1f}%"
        md.append(f"| {lab} | {int(m.har_detect.sum())}/69 | {int(m.firm_detect.sum())}/69 | {int(m.pool_detect.sum())}/69 | "
                  f"**{int(m.all3_detect.sum())}/69** | {int(ed.all3_detect.sum())}/{len(ed)} | {int(lf.all3_detect.sum())}/{len(lf)} | "
                  f"{cc} | {int(m.converged.sum())}/69 |")
    (T / "signal_injection_power_learnable.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
