"""Extended signal-injection power curve for the 0/69 conjunction.

Why. The committed power calibration (signal_injection_power.py) injects a known,
firm-orthogonal signal at 0.3/0.5/1.0% realised rel-QLIKE and reports how often each
stage and the full conjunction recover it (2/6/13 of 69 for the conjunction). The
curve beyond 1% shows what magnitude the procedure can reliably detect.

What this does. Reuses the committed machinery verbatim (prep_cells, calibrate_kappa,
stage_eval from signal_injection_power.py) and evaluates the targets
0.3/0.5/1.0/2.0/3.0/5.0%, one 69-cell Holm family per (stage, target) as in the committed run,
detection = clustered DM < 0 and Holm p < .05, conjunction = all three stages.
Recovery is also reported by disclosure channel.

ORACLE INJECTION. As in the committed script, the synthetic signal uses test labels by
design; it calibrates detection power and is never a forecast.

Gate (hard). The committed targets must reproduce signal_injection_power.csv exactly
(kappa and all three stage verdicts, every cell), else the script aborts.

Outputs: results/tables/signal_injection_power_extended.{csv,md}

Run from the repo root:  python scripts/analysis/signal_injection_power_extended.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/analysis")
sys.path.insert(0, "src")
import forecast_combination as fc  # noqa: E402
import signal_injection_power as sip  # noqa: E402

T = Path("results/tables")
GRIDKEY = ["disc", "model", "h"]
TARGETS = (0.3, 0.5, 1.0, 2.0, 3.0, 5.0)
COMMITTED = (0.3, 0.5, 1.0)
STAGES = ("har", "firm", "pool")


def main():
    t0 = time.time()
    cells = sip.prep_cells()
    assert len(cells) == 69, f"expected 69 cells, got {len(cells)}"
    print(f"[prep] 69 cells in {time.time() - t0:.1f}s")

    rows = []
    for c in cells:
        def rel_fn(kappa, c=c):
            fU = c["fU10"] if kappa == 0.0 else np.exp(c["luU10"] + kappa * c["s1"])
            return sip.rel_pct(c["qR1"], fc.qlike(c["yt"], fU))
        for tgt in TARGETS:
            kap1, achieved, ok = sip.calibrate_kappa(rel_fn, tgt)
            row = {"disc": c["disc"], "model": c["model"], "h": c["h"], "target_pct": tgt,
                   "kappa1": kap1, "converged": ok, "rel1_achieved": achieved,
                   "mde_rel_pct": c["mde_rel_pct"]}
            for stage in STAGES:
                r = sip.stage_eval(c, stage, kap1)
                row.update({f"{stage}_rel": r["rel"], f"{stage}_dm": r["dm"], f"{stage}_p": r["p"]})
            rows.append(row)
    inj = pd.DataFrame(rows)
    for tgt in TARGETS:
        m = inj.target_pct == tgt
        for stage in STAGES:
            inj.loc[m, f"{stage}_holm"] = fc.holm(inj.loc[m, f"{stage}_p"].fillna(1.0).values)
    for stage in STAGES:
        inj[f"{stage}_detect"] = (inj[f"{stage}_dm"] < 0) & (inj[f"{stage}_holm"] < 0.05)
    inj["all3_detect"] = inj.har_detect & inj.firm_detect & inj.pool_detect

    # ---- gate: committed targets reproduce the committed table cell for cell ----
    com = pd.read_csv(T / "signal_injection_power.csv")
    j = inj[inj.target_pct.isin(COMMITTED)].merge(
        com[GRIDKEY + ["target_pct", "kappa1", "har_detect", "firm_detect", "pool_detect", "all3_detect"]],
        on=GRIDKEY + ["target_pct"], suffixes=("", "_c"), validate="1:1")
    assert len(j) == 69 * len(COMMITTED), f"gate join {len(j)}"
    kdiff = float((j.kappa1 - j.kappa1_c).abs().max())
    vmis = int(sum((j[f"{s}_detect"].astype(bool) != j[f"{s}_detect_c"].astype(bool)).sum()
                   for s in ("har", "firm", "pool", "all3")))
    print(f"GATE kappa max diff {kdiff:.2e}; verdict mismatches {vmis}")
    if kdiff > 1e-12 or vmis:
        raise SystemExit("GATE FAIL: committed targets not reproduced; nothing written.")

    inj.to_csv(T / "signal_injection_power_extended.csv", index=False)

    n_by = inj[inj.target_pct == TARGETS[0]].groupby("disc").size().to_dict()
    md = ["# Extended signal-injection power curve for the full conjunction", "",
          "ORACLE INJECTION (test labels by design; power calibration, never a forecast). Same machinery as "
          "signal_injection_power.py; one 69-cell Holm family per (stage, target), the committed family rule (the 2/3/5% "
          "families were added post hoc); detection = "
          "clustered DM < 0 and Holm p < .05; conjunction = detected at all three stages. "
          f"Gate: the committed targets reproduce signal_injection_power.csv exactly (kappa max diff {kdiff:.1e}, "
          "0 verdict mismatches).", "",
          "| injected level (rel-QLIKE at the HAR stage) | HAR stage | firm-identity stage | maximal pool | "
          "full conjunction | conjunction, 8-K cells | conjunction, 10-K/Q cells | calibration converged |",
          "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for tgt in TARGETS:
        m = inj[inj.target_pct == tgt]
        ed, lf = m[m.disc == "event_driven"], m[m.disc == "long_form"]
        md.append(f"| {tgt:.1f}% | {int(m.har_detect.sum())}/69 | {int(m.firm_detect.sum())}/69 | "
                  f"{int(m.pool_detect.sum())}/69 | **{int(m.all3_detect.sum())}/69** | "
                  f"{int(ed.all3_detect.sum())}/{n_by.get('event_driven', 0)} | "
                  f"{int(lf.all3_detect.sum())}/{n_by.get('long_form', 0)} | {int(m.converged.sum())}/69 |")
    md += ["", "Per-cell 80%-power MDE at the HAR stage (committed, signal_injection_power.md): median "
           f"{inj[inj.target_pct == TARGETS[0]].mde_rel_pct.median():.2f}%."]
    (T / "signal_injection_power_extended.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
