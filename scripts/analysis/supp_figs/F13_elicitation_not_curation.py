"""F13 -- Prompting versus embedding, and prompts without the document text.

Three panels on what prompted Qwen3-32B draws on.
(a) Prompting against embedding on 10-K/Q filings. Prompted Qwen3-32B is set
    against Qwen3-Embedding-8B with a ridge head reading the same curated
    excerpts, and against a probe trained on frozen Qwen3-Embedding-8B
    embeddings of the full input (three-seed average).
(b) Contamination checks on both channels. A prompt with only the filing date
    and a prompt with the date and ticker but no document text are drawn beside
    the full-text prompt.
(c) The date-and-ticker check run through Llama-3.1-70B on 8-K filings, with
    the full-text gain that remains once the date-and-ticker forecast is part
    of the reference.

All gains are filing-weighted relative QLIKE improvements, in per cent. The
bars show gains over recalibrated HAR.

Sources (read at run time, and only the evidence check holds fixed numbers)
---------------------------------------------------------------------------
* results/tables/c5x_input_parity.csv (+ .md)
    model, run, h, rel_impr_pct, dm_q_clu, p_q_clu, placebo_dm_clu,
    dmq_holm_clu, genuine
* results/tables/llm_contamination.csv (+ .md)
    block, disc, arm, h, rel_pct, dm_clu, p_raw, repro_frac_vs_fulltext,
    p_holm      -- block in {variant, joint, cutoff}. p_holm is computed
                   within each block, so the three blocks are separate
                   multiplicity families and no count is pooled across them.
                   repro_frac_vs_fulltext is a ratio, not a percentage.
* results/tables/crossfamily_llama70_probe.csv (+ .md)
    block in {probe_m1, fulltext_anchor_committed, probe_share,
    beyond_identity} -- four disjoint schemas in one file, filtered separately.

What the figure shows
---------------------
On 10-K/Q filings the prompted model gains at every horizon and is genuine in
3 of 3 cells, while Qwen3-Embedding-8B loses at every horizon, both on the
same excerpts and on the full input. The prompted model and the ridge head
read the same excerpts but differ in size, a 32B decoder against an 8B
embedding model. Holm correction runs over 12 cells, the nine drawn and a
single-seed run of the probe.

The date-only prompt gains significantly in 0 of 6 cells. Three of its gains
are zero to rounding, so this is a significance count rather than a sign
count, and its two negative 10-K/Q cells are drawn as measured. The
date-and-ticker prompt reproduces 31-77% of the full-text gain in the 3 of 6
cells where that share is well identified, meaning a full-text gain of at
least 1% that survives Holm correction. The 8-K full-text gain at h=10 is
0.998%, just below that threshold. The 10-K/Q share of 405% at h=20 rests on
a full-text gain of +0.27% and is not a meaningful share. With the
date-and-ticker forecast in the reference, the full text still gains in all
six cells after Holm correction.

Through Llama-3.1-70B the date-and-ticker prompt reproduces 5.2% and 7.3% of
the full-text gain at h=5 and h=10. In panel (c) a share counts as well
identified when the full-text gain is at least 1% and significant before
correction, a weaker rule than in panel (b). At h=10 the full-text gain does
not survive Holm correction over the model's six full-text tests (Holm
p = .077). With the date-and-ticker forecast in the reference, the full text
still gains at h=5 and h=10 after Holm correction, but not at h=20 (Holm
p = .45). The point estimates keep 94-98% of the full-text gain.

Shares are stored as ratios and printed as percentages (0.31 -> 31%).
"""
import os
import sys
import textwrap

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from supp_style import (BLUE, GREEN, GREY, LIGHT, PURPLE, REPO, SKY, TAB,
                        VERM, VERM_TXT, YELLOW, apply_style, finish, gate)

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

W, H = 6.5, 8.95                      # canvas inches (portrait supplement page)


def rect(x, y, w, h):
    return [x / W, y / H, w / W, h / H]


def para(text, width):
    return "\n\n".join("\n".join(textwrap.wrap(p, width))
                       for p in text.split("\n\n"))


# ----------------------------------------------------------------- evidence
PAR = pd.read_csv(os.path.join(TAB, "c5x_input_parity.csv"))
CON = pd.read_csv(os.path.join(TAB, "llm_contamination.csv"))
PRB = pd.read_csv(os.path.join(TAB, "crossfamily_llama70_probe.csv"))

HH = [5, 10, 20]


def parity(run, basis):
    s = PAR[(PAR.run == run) & (PAR.basis == basis)].sort_values("h")
    assert len(s) == 3, f"{run}/{basis}: {len(s)} rows"
    return s


c5 = parity("C5_qwen3", "ens")            # primary basis: three-seed average
c5x = parity("C5x_qwen3exc", "s26")       # single run by design
c6 = parity("C6_llmtext", "s26")          # single run by design

VAR = CON[CON.block == "variant"]
JNT = CON[CON.block == "joint"]


def arm(disc, a):
    s = VAR[(VAR.disc == disc) & (VAR.arm == a)].sort_values("h")
    assert len(s) == 3
    return s


CELLS = [("long_form", "10-K/Q"), ("event_driven", "8-K")]
date_only = {d: arm(d, "dateonly") for d, _ in CELLS}
date_firm = {d: arm(d, "datefirm") for d, _ in CELLS}
fulltext = {d: arm(d, "fulltext") for d, _ in CELLS}
joint = {d: JNT[JNT.disc == d].sort_values("h") for d, _ in CELLS}

# a share is well identified where the full-text gain is at least 1% and
# Holm-significant within the variant block
well_id = {}
for d, _ in CELLS:
    f = fulltext[d]
    well_id[d] = ((f.rel_pct.to_numpy() >= 1.0)
                  & (f.p_holm.to_numpy() < 0.05))
n_well = int(sum(w.sum() for w in well_id.values()))
repro_well = np.concatenate([100 * date_firm[d].repro_frac_vs_fulltext.to_numpy()[w]
                             for d, w in well_id.items()])

# date-only: significance, not sign.  A cell counts as significantly positive
# only if the point estimate is positive AND the clustered DM rejects.
do_sig_pos = 0
do_near_zero = []
for d, _ in CELLS:
    s = date_only[d]
    do_sig_pos += int(((s.rel_pct > 0) & (s.p_raw < 0.05)).sum())
    for v in s.rel_pct:
        if abs(float(v)) < 0.01:
            do_near_zero.append(float(v))
do_near_zero = sorted(do_near_zero, key=lambda v: -abs(v))

n_joint_holm = int(sum((joint[d].p_holm < 0.05).sum() for d, _ in CELLS))

probe = PRB[PRB.block == "probe_m1"].sort_values("h")
anchor = PRB[(PRB.block == "fulltext_anchor_committed")
             & (PRB.family == "llama70_awq_ens3")].sort_values("h")
share = PRB[PRB.block == "probe_share"].sort_values("h")
beyond = PRB[PRB.block == "beyond_identity"].sort_values("h")
assert len(probe) == len(anchor) == len(share) == len(beyond) == 3
retain = 100 * beyond.rel_pct.to_numpy() / anchor.rel_har.to_numpy()
well_h20 = bool(share.denominator_well_identified.iloc[-1])

# --------------------------------------------------------- evidence check
gate(
    {"c6_lf": [1.79, 2.25, 0.27], "c5x_lf": [-0.32, -3.74, -4.12],
     "c5_lf": [-1.02, -3.1, -6.39],
     "genuine": [3, 0, 0],
     "date_only_sig_pos": 0, "date_only_cells": 6,
     "date_only_near_zero": [0.0044, -0.0017, -0.0],
     "repro_ratio_lf": [0.3054, 0.3675, 4.0466],
     "repro_ratio_ed": [0.7708, 0.7158, 0.0137],
     "n_well_identified": 3, "repro_well_range": [30.5, 77.1],
     "joint_holm_lt05": 6,
     "probe_rel_har": [0.073, 0.085, 0.218],
     "probe_share_pct": [5.23, 7.31, 31.48],
     "probe_share_firm_pct": [0.1, 0.49, 5.7],
     "h20_well_identified": False,
     "beyond": [1.374, 1.136, 0.653],
     "beyond_holm": [0.0046, 0.0465, 0.4512],
     "retention_pct": [98.5, 97.7, 94.4]},
    {"c6_lf": [round(v, 2) for v in c6.rel_impr_pct],
     "c5x_lf": [round(v, 2) for v in c5x.rel_impr_pct],
     "c5_lf": [round(v, 2) for v in c5.rel_impr_pct],
     "genuine": [int(c6.genuine.sum()), int(c5x.genuine.sum()),
                 int(c5.genuine.sum())],
     "date_only_sig_pos": do_sig_pos,
     "date_only_cells": int(sum(len(date_only[d]) for d, _ in CELLS)),
     "date_only_near_zero": [round(v, 4) for v in do_near_zero],
     "repro_ratio_lf": [round(v, 4) for v in
                        date_firm["long_form"].repro_frac_vs_fulltext],
     "repro_ratio_ed": [round(v, 4) for v in
                        date_firm["event_driven"].repro_frac_vs_fulltext],
     "n_well_identified": n_well,
     "repro_well_range": [round(float(repro_well.min()), 1),
                          round(float(repro_well.max()), 1)],
     "joint_holm_lt05": n_joint_holm,
     "probe_rel_har": [round(v, 3) for v in probe.rel_har],
     "probe_share_pct": [round(v, 2) for v in share.share_har_pct],
     "probe_share_firm_pct": [round(v, 2) for v in share.share_firm_pct],
     "h20_well_identified": well_h20,
     "beyond": [round(v, 3) for v in beyond.rel_pct],
     "beyond_holm": [round(v, 4) for v in beyond.p_holm],
     "retention_pct": [round(float(v), 1) for v in retain]},
)

# ------------------------------------------------------------------ figure
apply_style(9)
fig = plt.figure(figsize=(W, H))

ax_a = fig.add_axes(rect(0.92, 7.40, 5.38, 1.08))
ax_b = fig.add_axes(rect(0.92, 4.24, 5.38, 1.22))
ax_c = fig.add_axes(rect(0.92, 1.26, 5.38, 0.98))

BW = 0.26

# --------------------------------------------- (a) input parity, 10-K/Q
xa = np.arange(3)
SER_A = [("Qwen3-Embedding-8B probe, full input, three-seed average", c5,
          PURPLE, "\\\\"),
         ("Qwen3-Embedding-8B with a ridge head, same excerpts", c5x,
          YELLOW, "//"),
         ("Prompted Qwen3-32B, curated excerpts", c6, BLUE, "")]
for i, (lab, s, col, hh) in enumerate(SER_A):
    v = s.rel_impr_pct.to_numpy()
    ax_a.bar(xa + (i - 1) * BW, v, width=BW, color=col, edgecolor="white",
             lw=0.7, hatch=hh, zorder=3)
    for xi, vi in zip(xa + (i - 1) * BW, v):
        # labels of negative bars hang from the bar end, so the deepest one
        # (-6.39 at h=20) stays clear of the x axis. A true minus sign
        # (U+2212) matches the tick labels.
        ax_a.annotate(f"{vi:+.2f}".replace("-", "\u2212"), (xi, vi),
                      textcoords="offset points",
                      xytext=(0, 3 if vi >= 0 else -1.5), ha="center",
                      va="baseline" if vi >= 0 else "top",
                      fontsize=9, color=GREY, zorder=6)
ax_a.axhline(0, color=GREY, lw=0.7, zorder=4)
ax_a.set_xticks(xa)
ax_a.set_xticklabels([f"h={v}" for v in HH])
ax_a.set_xlim(-0.55, 2.55)
ax_a.set_ylim(-7.8, 3.6)
ax_a.set_yticks([-6, -4, -2, 0, 2])
ax_a.set_ylabel("Filing-weighted\nQLIKE gain over\nrecalibrated\nHAR (%)")
fig.text(0.30 / W, 8.62 / H,
         "(a)  Prompting against embedding on 10-K/Q filings",
         fontsize=9.8, color=GREY, va="bottom", ha="left")

handles_a = [Patch(fc=col, ec="white", hatch=hh,
                   label=f"{lab} (genuine in {int(s.genuine.sum())} of 3)")
             for lab, s, col, hh in SER_A]
fig.legend(handles=handles_a[::-1], loc="upper left",
           bbox_to_anchor=(0.30 / W, 7.10 / H), ncol=1, handlelength=1.5,
           labelspacing=0.24, borderpad=0.0, handletextpad=0.5, fontsize=9)

note_a = (
    "A cell is genuine if its day-clustered DM statistic is negative, its Holm "
    "p is below .05 and its label-shuffle placebo DM lies within ±2. Holm "
    "correction covers the nine cells drawn and three cells of a single-seed "
    "probe run. The two models that read the same excerpts differ in size "
    "(32B and 8B)."
)
fig.text(0.30 / W, 6.54 / H, para(note_a, 101), fontsize=9, color=GREY,
         va="top", ha="left", linespacing=1.30)

# --------------------------------------------- (b) contamination checks
xb = np.arange(6)
lab_b, do_v, df_v, ft_v, rp_v = [], [], [], [], []
for d, nm in CELLS:
    for j, hh in enumerate(HH):
        lab_b.append(f"{nm}\nh={hh}")
        do_v.append(float(date_only[d].rel_pct.iloc[j]))
        df_v.append(float(date_firm[d].rel_pct.iloc[j]))
        ft_v.append(float(fulltext[d].rel_pct.iloc[j]))
        rp_v.append(100 * float(date_firm[d].repro_frac_vs_fulltext.iloc[j]))
well_flat = np.concatenate([well_id[d] for d, _ in CELLS])

ax_b.bar(xb - BW, do_v, width=BW, color=LIGHT, edgecolor=GREY, lw=0.6,
         hatch="..", zorder=3)
ax_b.bar(xb, df_v, width=BW, color=YELLOW, edgecolor="white", lw=0.7,
         hatch="//", zorder=3)
ax_b.bar(xb + BW, ft_v, width=BW, color=BLUE, edgecolor="white", lw=0.7,
         zorder=3)
ax_b.axhline(0, color=GREY, lw=0.7, zorder=4)
for xi, v, r, w in zip(xb, df_v, rp_v, well_flat):
    # nudged left so a share label clears the taller full-text bar beside it
    ax_b.annotate(f"{r:.0f}%", (xi, v), textcoords="offset points",
                  xytext=(-2.5, 3), ha="center", fontsize=9,
                  color=VERM_TXT if not w else GREY, zorder=6)
ax_b.annotate(f"{rp_v[2]:.0f}% of a {ft_v[2]:+.2f}% full-text gain\n"
              "is not a meaningful share",
              (xb[2], df_v[2]), textcoords="offset points", xytext=(6, 20),
              ha="left", va="bottom", fontsize=9, color=VERM_TXT,
              linespacing=1.28)
ax_b.set_xticks(xb)
ax_b.set_xticklabels(lab_b, linespacing=1.28)
ax_b.set_xlim(-0.62, 5.62)
ax_b.set_ylim(-2.0, 3.15)
ax_b.set_yticks([-2, -1, 0, 1, 2])
ax_b.set_ylabel("Filing-weighted\nQLIKE gain over\nrecalibrated\nHAR (%)")
fig.text(0.30 / W, 5.74 / H,
         "(b)  Contamination checks for prompted Qwen3-32B: prompts without "
         "the document text",
         fontsize=9.8, color=GREY, va="bottom", ha="left")

handles_b = [Patch(fc=LIGHT, ec=GREY, hatch="..", label="Date only"),
             Patch(fc=YELLOW, ec="white", hatch="//",
                   label="Date and ticker, no text"),
             Patch(fc=BLUE, ec="white", label="Full text")]
fig.legend(handles=handles_b, loc="upper left",
           bbox_to_anchor=(0.30 / W, 3.75 / H), ncol=3, handlelength=1.5,
           labelspacing=0.24, columnspacing=1.6, borderpad=0.0,
           handletextpad=0.5, fontsize=9)

note_b = (
    "The labels on the middle bars give the date-and-ticker gain as a share "
    "of the full-text gain. This share is well identified in "
    f"{n_well} of 6 cells ({repro_well.min():.0f}–{repro_well.max():.0f}%), "
    "those where the full-text gain is at least 1% and survives Holm "
    "correction. The other shares are printed in orange. On 8-Ks at h=10 the "
    f"full-text gain is {ft_v[4]:.3f}%. The date-only prompt gains "
    f"significantly in {do_sig_pos} of 6 cells. Three of its gains are zero "
    f"to rounding. On 10-K/Q filings it loses {abs(do_v[1]):.2f}% at h=10 "
    f"and {abs(do_v[2]):.2f}% at h=20. With the date-and-ticker forecast "
    "in the reference, the full text still gains in "
    f"{n_joint_holm} of 6 cells after Holm correction."
)
fig.text(0.30 / W, 3.52 / H, para(note_b, 101), fontsize=9, color=GREY,
         va="top", ha="left", linespacing=1.30)

# ------------------------------ (c) Llama-3.1-70B date-and-ticker check
xc = np.arange(3)
pv = probe.rel_har.to_numpy()
av = anchor.rel_har.to_numpy()
sv = share.share_har_pct.to_numpy()
hatches = ["", "", "xxx"]
for i, (v, col, base_h) in enumerate(((pv, VERM, "//"), (av, GREEN, ""))):
    for j in range(3):
        hh = "xxx" if j == 2 else base_h
        ax_c.bar(xc[j] + (i - 0.5) * BW * 1.15, v[j], width=BW * 1.15,
                 color=col, edgecolor="white", lw=0.7, hatch=hh, zorder=3)
# panel (c) takes its well-identified flag from the source table, where the
# full-text gain must be at least 1% and significant before correction. As in
# panel (b), only a poorly identified share is printed in orange.
sw = share.denominator_well_identified.to_numpy()
for j in range(3):
    # one line only: a three-line label above a 0.22%-high bar collides with
    # the neighbouring full-text bar's own value label at h=20
    ax_c.annotate(f"{sv[j]:.1f}%", (xc[j] - 0.5 * BW * 1.15, pv[j]),
                  textcoords="offset points", xytext=(0, 3), ha="center",
                  va="bottom", fontsize=9,
                  color=GREY if sw[j] else VERM_TXT, zorder=6)
    ax_c.annotate(f"{av[j]:+.2f}", (xc[j] + 0.5 * BW * 1.15, av[j]),
                  textcoords="offset points", xytext=(0, 3), ha="center",
                  fontsize=9, color=GREY, zorder=6)
ax_c.axhline(0, color=GREY, lw=0.7, zorder=4)
ax_c.set_xticks(xc)
ax_c.set_xticklabels([f"h={v}" for v in HH])
ax_c.set_xlim(-0.55, 2.55)
ax_c.set_ylim(0, 1.78)
ax_c.set_yticks([0, 0.5, 1.0, 1.5])
ax_c.set_ylabel("Filing-weighted\nQLIKE gain over\nrecalibrated\nHAR (%)")
fig.text(0.30 / W, 2.33 / H,
         "(c)  The date-and-ticker check through Llama-3.1-70B on 8-K filings",
         fontsize=9.8, color=GREY, va="bottom", ha="left")
handles_c = [Patch(fc=VERM, ec="white", hatch="//",
                   label="Date and ticker, no text"),
             Patch(fc=GREEN, ec="white",
                   label="Full text, three-run average"),
             Patch(fc="white", ec=GREY, hatch="xxx",
                   label="Share poorly identified")]
fig.legend(handles=handles_c, loc="upper left",
           bbox_to_anchor=(0.30 / W, 0.96 / H), ncol=3, handlelength=1.5,
           labelspacing=0.24, columnspacing=1.3, borderpad=0.0,
           handletextpad=0.5, fontsize=9)


def holm_p(p):
    # "Holm p = .046" with no-break spaces, so the wrap never splits it
    return "Holm\u00a0p\u00a0=\u00a0" + format(p, ".2g").lstrip("0")


note_c = (
    "The labels on the date-and-ticker bars give each gain as a share of the "
    "full-text gain. Here a share counts as well identified when the "
    "full-text gain is at least 1% and significant before correction. "
    "Neither condition holds at h=20. At h=10 the full-text gain does not "
    "survive Holm "
    f"correction ({holm_p(anchor.p_har_holm.iloc[1])}). With the "
    "date-and-ticker forecast in the reference, the full text still gains "
    f"{beyond.rel_pct.iloc[0]:+.2f}% at h=5 ({holm_p(beyond.p_holm.iloc[0])}) "
    f"and {beyond.rel_pct.iloc[1]:+.2f}% at h=10 "
    f"({holm_p(beyond.p_holm.iloc[1])}), but not at h=20 "
    f"({holm_p(beyond.p_holm.iloc[2])})."
)
fig.text(0.30 / W, 0.73 / H, para(note_c, 101), fontsize=9, color=GREY,
         va="top", ha="left", linespacing=1.30)

finish(fig, "F13_elicitation_not_curation")
