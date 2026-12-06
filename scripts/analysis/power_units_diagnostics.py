"""Power and unit diagnostics: why the test-only power
calibration plateaus, and what the volatility-to-variance unit change does to the primary rung.

Reads committed tables only (no refitting):
  * signal_injection_power.csv / signal_injection_power_extended.csv: the committed design
    transmits the injection to a stage with strength (g_stage / g1) * kappa1, so cells where
    the firm or pool validation weight on the real text has the opposite sign to the
    HAR-stage weight cannot pass that stage with a test-only signal;
  * signal_injection_power_learnable.csv: HAR stage vs conjunction under the learnable design;
  * m1_ensemble_primary.csv: the 38 vol-unit genuine cells evaluated in variance units.

Output: results/tables/power_units_diagnostics.md

Run from the repo root:  python scripts/analysis/power_units_diagnostics.py
"""
from pathlib import Path

import pandas as pd

T = Path("results/tables")
GRIDKEY = ["disc", "model", "h"]


def main():
    c = pd.read_csv(T / "signal_injection_power.csv")
    g = c[c.target_pct == 1.0][GRIDKEY + ["g1", "g_firm", "g_star"]].copy()
    g["firm_blocked"] = g.g_firm / g.g1 <= 0
    g["pool_blocked"] = g.g_star / g.g1 <= 0
    g["blocked"] = g.firm_blocked | g.pool_blocked
    e = pd.read_csv(T / "signal_injection_power_extended.csv").merge(g, on=GRIDKEY, validate="m:1")
    lines = ["# Power and unit diagnostics", "",
             "## Why the test-only calibration plateaus", "",
             f"Cells whose firm (g_firm/g1 <= 0) or pool (g_star/g1 <= 0) validation weight on the real text has the "
             f"opposite sign to the HAR-stage weight: {int(g.blocked.sum())}/69 (firm {int(g.firm_blocked.sum())}, "
             f"pool {int(g.pool_blocked.sum())}, both {int((g.firm_blocked & g.pool_blocked).sum())}; "
             f"8-K {int(g[g.disc == 'event_driven'].blocked.sum())}, 10-K/Q {int(g[g.disc == 'long_form'].blocked.sum())}).", "",
             "| injected level | conjunction passes, blocked cells | conjunction passes, other cells |", "|---|--:|--:|"]
    for t, m in e.groupby("target_pct"):
        b, o = m[m.blocked], m[~m.blocked]
        lines.append(f"| {t:.1f}% | {int(b.all3_detect.sum())}/{len(b)} | {int(o.all3_detect.sum())}/{len(o)} |")

    l = pd.read_csv(T / "signal_injection_power_learnable.csv")
    lines += ["", "## Learnable design: HAR stage vs full conjunction", "",
              "| injected level | HAR stage | conjunction | 8-K HAR / conjunction | 10-K/Q HAR / conjunction |", "|---|--:|--:|--:|--:|"]
    for t, m in l[l.target_pct > 0].groupby("target_pct"):
        ed, lf = m[m.disc == "event_driven"], m[m.disc == "long_form"]
        lines.append(f"| {t:.1f}% | {int(m.har_detect.sum())}/69 | {int(m.all3_detect.sum())}/69 | "
                     f"{int(ed.har_detect.sum())} / {int(ed.all3_detect.sum())} of {len(ed)} | "
                     f"{int(lf.har_detect.sum())} / {int(lf.all3_detect.sum())} of {len(lf)} |")

    p = pd.read_csv(T / "m1_ensemble_primary.csv")
    gv = p[p.genuine_ens_vol.astype(bool)]
    lost = gv[~gv.genuine_ens_var.astype(bool)]
    new = p[p.genuine_ens_var.astype(bool) & ~p.genuine_ens_vol.astype(bool)]
    lines += ["", "## Volatility vs variance units on the primary rung (seed-ensemble, recalibrated HAR)", "",
              f"- vol-unit genuine cells: {len(gv)}; variance-unit genuine: {int(p.genuine_ens_var.astype(bool).sum())} "
              f"({len(gv) - len(lost)} shared, {len(new)} new).",
              f"- of the {len(gv)} vol-unit genuine cells: variance-unit rel% > 0 in {int((gv.var_rel_impr_pct > 0).sum())}, "
              f"variance-unit DM < 0 in {int((gv.var_dm_q_clu < 0).sum())}.",
              f"- median rel%: vol {gv.vol_rel_impr_pct.median():.3f}, var {gv.var_rel_impr_pct.median():.3f}; "
              f"median |DM|: vol {gv.vol_dm_q_clu.abs().median():.2f}, var {gv.var_dm_q_clu.abs().median():.2f}.",
              f"- the {len(lost)} that lose the flag in variance units: raw p < .05 in "
              f"{int(((lost.var_dm_q_clu < 0) & (lost.var_p_q_clu < 0.05)).sum())}; lost to the placebo gate "
              f"(|placebo DM| >= 2) in {int((lost.var_placebo_dm_clu.abs() >= 2).sum())}."]
    (T / "power_units_diagnostics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
