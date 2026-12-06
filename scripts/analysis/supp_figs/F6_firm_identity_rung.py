"""F6 -- gains over the firm-identity reference, and what the firm mean achieves
without text (Figure S6 of the technical supplement).

WHAT THIS DRAWS
  (a) All 69 cells of the combination grid against the firm-identity reference,
      on the seed-ensemble basis, sorted by the filing-weighted relative QLIKE
      improvement of text. The firm-identity reference is recalibrated HAR-RV
      plus one regressor, the log of the firm's mean validation-period realised
      volatility. The letter after each row label is the verdict of the
      day-clustered Diebold-Mariano test with Holm correction within the 69
      cells (A = text adds, H = text hurts, no letter = no significant
      difference in either direction).
  (b) The firm mean alone, without text, against recalibrated HAR-RV in the six
      channel x horizon comparisons, on the grid rows (the rows on which all
      five price models have forecasts).
  (c) The same comparisons on every row with a HAR-RV forecast.

SOURCES (every value and count printed in the figure is read from these tables
at run time. The only data values typed into the script are the expected
values passed to gate(), which stops the script if the tables no longer give
the counts reported in the paper.)
  results/tables/firm_identity_ensemble.csv
      disc, model, h, n_test, rel_impr_pct_firm, verdict, adds_holm, hurts_holm,
      firm_val_coverage, firm_val_coverage_test_obs,
      rel_impr_firmMeanOnly_vs_fR, dm_firmMeanOnly_vs_fR,
      p_firmMeanOnly_vs_fR, firm_beats_fR
  results/tables/firm_identity_control_zerotext.csv
      disc, h, n_test, rel_pct, dm_clustered, p_clustered
      (every row with a HAR-RV forecast)

WHAT IT SUPPORTS
  * The firm mean alone, with no text, is better than recalibrated HAR-RV on
    the day-clustered test in 4 of 6 channel-horizon comparisons at p < .05
    (panel b). Holm correction over the six leaves 3, which the caption
    states.
  * With the validation-period firm mean, most long-form cells are negative
    against the firm-identity reference (38 of 45 on the filing-weighted
    measure drawn in panel a).
  * Prompted Qwen3-32B passes the firm-identity reference on 8-K filings at
    every horizon (+0.52, +0.24 and +0.21%, filing-weighted, labelled in a).

DESIGN NOTES
  * Panel (b) uses the firmMeanOnly columns of the ensemble table. They take
    one value per (channel, horizon), so the denominator is 6 comparisons, not
    69 cells. The same flag expanded over the 69 cells (53 of 69) is not drawn.
  * Panel (c) shows the same test on the wider row set with its own count
    (3 of 6), so the dependence of the count on the row set stays visible.
    Each panel prints all six comparisons with the percentage, the DM
    statistic and p, next to its own row counts and its own count.
  * Channel means and the two labelled extremes are seed-ensemble values
    (-2.25% long-form, -0.27% event-driven; -11.4% for long-form Longformer at
    h=10 and -8.09% for long-form TF-IDF ridge at h=20). Single-seed values
    are not used.
  * Rows without a letter have an empty verdict column in the table: neither
    the "adds" nor the "hurts" test survives Holm correction.
  * No cell has a verdict that opposes the sign of its percentage, which the
    consistency check below confirms. Every percentage in the figure is
    filing-weighted, while the tests weight trading days equally. In panels
    (b) and (c) a percentage and its DM statistic can therefore point in
    opposite directions. At long-form h=20 the percentage is negative while
    the DM statistic favours the firm mean.
  * Negative numbers printed in the figure use the minus sign U+2212, as the
    automatic tick labels of panels (b) and (c) do.

CPU only, single-threaded, no model is re-fitted.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from supp_style import (BLUE, GREEN, GREY, LIGHT, PURPLE, REPO, SKY, TAB,
                        VERM, VERM_TXT, YELLOW, apply_style, finish, gate)

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --------------------------------------------------------------- evidence
ENS = pd.read_csv(os.path.join(TAB, "firm_identity_ensemble.csv"))
ZT = pd.read_csv(os.path.join(TAB, "firm_identity_control_zerotext.csv"))

ENS["verdict"] = ENS["verdict"].fillna("")
lf = ENS[ENS.disc == "long_form"]
ed = ENS[ENS.disc == "event_driven"]

# the six channel x horizon comparisons. The firmMeanOnly columns take exactly
# one value per (channel, horizon), so the denominator is 6.
SIX = (ENS.drop_duplicates(["disc", "h"])
          .sort_values(["disc", "h"], ascending=[False, True])
          [["disc", "h", "n_test", "rel_impr_firmMeanOnly_vs_fR",
            "dm_firmMeanOnly_vs_fR", "p_firmMeanOnly_vs_fR", "firm_beats_fR"]]
          .reset_index(drop=True))
assert len(SIX) == 6
beats_ens = int(((SIX.dm_firmMeanOnly_vs_fR < 0)
                 & (SIX.p_firmMeanOnly_vs_fR < 0.05)).sum())

ZT = ZT.sort_values(["disc", "h"], ascending=[False, True]).reset_index(drop=True)
beats_zt = int(((ZT.dm_clustered < 0) & (ZT.p_clustered < 0.05)).sum())

srt = ENS.sort_values("rel_impr_pct_firm", kind="mergesort").reset_index(drop=True)
c6ed = ENS[(ENS.disc == "event_driven") & (ENS.model == "C6_llmtext")] \
    .sort_values("h")
lf20 = SIX[(SIX.disc == "long_form") & (SIX.h == 20)].iloc[0]
ed10z = ZT[(ZT.disc == "event_driven") & (ZT.h == 10)].iloc[0]
# The only comparison whose status differs between panels (b) and (c) is
# long-form h=5 (p = .024 on the grid rows, .231 on all HAR-RV rows).
# Event-driven h=10 is not significant in either panel.
lf5z = ZT[(ZT.disc == "long_form") & (ZT.h == 5)].iloc[0]

# ------------------------------------------------ consistency with the paper
# The counts reported in the paper. If the tables no longer give them, gate()
# stops the script here instead of drawing.
gate(
    {
        "n_cells": 69,
        "adds_holm": 8,
        "hurts_holm": 35,
        "no_verdict": 26,
        "lf_cells": 45,
        "lf_negative": 38,
        "lf_mean_pct": -2.25,
        "ed_mean_pct": -0.27,
        "worst_pct": -11.38,
        "worst_cell": "long_form/C4_longformer/h10",
        "second_worst_pct": -8.09,
        "second_worst_cell": "long_form/B2_tfidf_ridge/h20",
        "cov_firm_lf": 0.629,
        "cov_firm_ed": 0.630,
        "cov_obs_lf": 0.915,
        "cov_obs_ed": 0.919,
        "c6_event_driven": [0.52, 0.24, 0.21],
        # firm mean alone beats recalibrated HAR-RV, the count reported in
        # the paper, on the grid rows
        "firm_beats_fR_flag": 4,
        "firm_beats_fR_recomputed": 4,
        # the same test on every row with a HAR-RV forecast gives another count
        "zerotext_full_panel_beats": 3,
        # bar colour and letter: no verdict opposes the sign of its percentage
        "adds_with_negative_pct": 0,
        "hurts_with_positive_pct": 0,
    },
    {
        "n_cells": len(ENS),
        "adds_holm": int(ENS.adds_holm.sum()),
        "hurts_holm": int(ENS.hurts_holm.sum()),
        "no_verdict": int((ENS.verdict == "").sum()),
        "lf_cells": len(lf),
        "lf_negative": int((lf.rel_impr_pct_firm < 0).sum()),
        "lf_mean_pct": round(float(lf.rel_impr_pct_firm.mean()), 2),
        "ed_mean_pct": round(float(ed.rel_impr_pct_firm.mean()), 2),
        "worst_pct": round(float(srt.rel_impr_pct_firm.iloc[0]), 2),
        "worst_cell": "{}/{}/h{}".format(*srt.loc[0, ["disc", "model", "h"]]),
        "second_worst_pct": round(float(srt.rel_impr_pct_firm.iloc[1]), 2),
        "second_worst_cell": "{}/{}/h{}".format(*srt.loc[1, ["disc", "model", "h"]]),
        "cov_firm_lf": round(float(lf.firm_val_coverage.iloc[0]), 3),
        "cov_firm_ed": round(float(ed.firm_val_coverage.iloc[0]), 3),
        "cov_obs_lf": round(float(lf.firm_val_coverage_test_obs.iloc[0]), 3),
        "cov_obs_ed": round(float(ed.firm_val_coverage_test_obs.iloc[0]), 3),
        "c6_event_driven": [round(float(v), 2) for v in c6ed.rel_impr_pct_firm],
        "firm_beats_fR_flag": int(SIX.firm_beats_fR.sum()),
        "firm_beats_fR_recomputed": beats_ens,
        "zerotext_full_panel_beats": beats_zt,
        "adds_with_negative_pct": int(((ENS.verdict == "text adds")
                                       & (ENS.rel_impr_pct_firm < 0)).sum()),
        "hurts_with_positive_pct": int(((ENS.verdict == "text HURTS")
                                        & (ENS.rel_impr_pct_firm > 0)).sum()),
    },
)

# --------------------------------------------------------------- geometry
apply_style()
W, H = 6.4, 8.45
LABW, BARW = 1.66, 1.46          # inches: y-label gutter, bar plotting width
A_BOT, A_HGT = 3.12, 4.80        # panel (a) axes box
B_BOT, B_HGT = 0.92, 0.95        # panels (b)/(c) axes box
BLABW, BBARW = 0.52, 1.45        # (b)/(c) label gutter, DM plotting width
LINE = 0.155                     # inter-line pitch for 9pt figure text

fig = plt.figure(figsize=(W, H))


def rect(x, y, w, h):
    return [x / W, y / H, w / W, h / H]


axL = fig.add_axes(rect(LABW, A_BOT, BARW, A_HGT))
axR = fig.add_axes(rect(W / 2 + LABW - 0.06, A_BOT, BARW, A_HGT))
axB = fig.add_axes(rect(BLABW, B_BOT, BBARW, B_HGT))
axC = fig.add_axes(rect(W / 2 + BLABW, B_BOT, BBARW, B_HGT))

SHORT = {"long_form": "LF", "event_driven": "ED"}
COL = {"text adds": BLUE, "text HURTS": VERM, "": LIGHT}
# Rows without a letter get three spaces in place of the letter. With the two
# spaces before them they are about as wide as two spaces and a letter, so
# every "h=..." ends at the same position in its right-aligned column.
CODE = {"text adds": "A", "text HURTS": "H", "": "   "}
# Row labels: short readable model names in place of the internal model codes
# that the evidence table uses as keys. Display text only. The names follow the
# model table of the supplement (Table S8), shortened so that every label fits
# on one line of the 1.66 in label gutter at 9 pt. The caption spells out the
# abbreviations. BERT-base and RoBERTa enter the grid with truncation only.
NAME = {
    "B1_bow_ridge": "bag-of-words",
    "B2_tfidf_ridge": "TF\u2013IDF ridge",
    "B3_lm_linear": "dictionary",
    "B4_lm_features": "dict. + features",
    "C1_bert_s1": "BERT-base",
    "C2_finbert_s1": "FinBERT (trunc.)",
    "C2_finbert_s2": "FinBERT (avg.)",
    "C2_finbert_s3": "FinBERT (attn.)",
    "C2_finbert_s4": "FinBERT (hier.)",
    "C3_roberta_s1": "RoBERTa",
    "C4_longformer": "Longformer",
    "C6_llmtext": "Qwen3-32B",
    "D1_concat_mlp": "concat. fusion",
    "D2_gated_fusion": "gated fusion",
    "D4_llmfused": "Qwen3-32B+lags",
}


def num(s):
    """Print the minus sign of a formatted number as U+2212 (display only)."""
    return s.replace("-", "\u2212")


XMIN, XMAX = -13.5, 2.6
NROW = 35                        # rows per sub-column (35 + 34 = 69)

# --------------------------------------------------------- panel (a) bars
for ax, block, rank0 in ((axL, srt.iloc[:NROW], 1), (axR, srt.iloc[NROW:], NROW + 1)):
    ypos = np.arange(len(block))
    vals = block.rel_impr_pct_firm.to_numpy()
    cols = [COL[v] for v in block.verdict]
    edges = [GREY if v == "text adds" else "none" for v in block.verdict]
    lws = [0.8 if v == "text adds" else 0.0 for v in block.verdict]
    ax.axvspan(-1, 1, color=LIGHT, alpha=0.16, lw=0, zorder=0)
    for b in (-1, 1):
        ax.axvline(b, color=GREY, lw=0.5, ls=(0, (1, 2)), zorder=1)
    ax.barh(ypos, vals, height=0.68, color=cols, edgecolor=edges,
            linewidth=lws, zorder=3)
    ax.axvline(0, color=GREY, lw=0.7, zorder=4)
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.15)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(NROW - 0.5, -0.7)
    ax.set_yticks(ypos)
    ax.set_yticklabels(
        ["{} {} h={}  {}".format(SHORT[r.disc], NAME[r.model], r.h,
                                  CODE[r.verdict])
         for r in block.itertuples()])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xticks([-10, -3, -1, 0, 1])
    # The -3 tick keeps its grid line but no label: with true minus signs the
    # labels -10 and -3 would almost touch.
    ax.set_xticklabels([num("-10"), "", num("-1"), "0", "+1"])
    ax.xaxis.grid(True, color=LIGHT, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.text(0.0, 1.006,
            f"cells {rank0}\u2013{rank0 + len(block) - 1} of {len(srt)}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=9,
            color=GREY)

# value labels: the two extremes and the three 8-K cells of prompted Qwen3-32B.
# The two extremes sit inside their own bar (there is no room outside), the
# small positive cells sit just past the bar tip. Values of 10 or more get one
# decimal, so every label has at most three significant figures. Labels past
# the bar tip get a white halo where they cross the dotted +1 guide. The white
# labels inside the two vermillion bars are set in bold to read more easily.
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]
NAMED = {(srt.disc[0], srt.model[0], srt.h[0]),
         (srt.disc[1], srt.model[1], srt.h[1])} | \
        {(r.disc, r.model, r.h) for r in c6ed.itertuples()}
for ax, block in ((axL, srt.iloc[:NROW]), (axR, srt.iloc[NROW:])):
    for i, r in enumerate(block.itertuples()):
        if (r.disc, r.model, r.h) not in NAMED:
            continue
        v = r.rel_impr_pct_firm
        inside = v < -3.0
        ax.annotate(num(f"{v:+.1f}" if abs(v) >= 10 else f"{v:+.2f}"), (v, i),
                    xytext=(4 if (inside or v > 0) else -3, 0),
                    textcoords="offset points",
                    ha="right" if (v < 0 and not inside) else "left",
                    va="center", fontsize=9,
                    fontweight="bold" if inside else "normal",
                    color="white" if inside else (VERM_TXT if v < 0 else BLUE),
                    path_effects=[] if inside else HALO,
                    zorder=6)

fig.text(0.5, (A_BOT - 0.33) / H,
         "Filing-weighted QLIKE improvement of text over the firm-identity "
         "reference (%), linear within \u00b11, logarithmic outside",
         ha="center", va="center", fontsize=9, color=GREY)

handles = [Patch(facecolor=BLUE, edgecolor=GREY, lw=0.8,
                 label="A = text adds after Holm ({})".format(
                     int(ENS.adds_holm.sum()))),
           Patch(facecolor=VERM, label="H = text hurts after Holm ({})".format(
               int(ENS.hurts_holm.sum()))),
           Patch(facecolor=LIGHT, label="no letter = not significant ({})".format(
               int((ENS.verdict == "").sum())))]
fig.legend(handles=handles, ncol=3, loc="lower center",
           bbox_to_anchor=(0.5, (A_BOT + A_HGT + 0.14) / H),
           handlelength=1.1, handletextpad=0.5, columnspacing=1.5,
           borderpad=0.0, fontsize=9)

fig.text(0.5, (A_BOT + A_HGT + 0.41) / H,
         "(a)  All {} cells against the firm-identity reference "
         "(seed-ensemble basis)".format(len(srt)),
         ha="center", va="center", fontsize=9.5, color=GREY, weight="bold")

note = [
    "Filing-weighted channel means are {lfm}% (LF) and {edm}% (ED), "
    "with {neg} of the {n} LF cells negative.".format(
        lfm=num("{:+.2f}".format(lf.rel_impr_pct_firm.mean())),
        edm=num("{:+.2f}".format(ed.rel_impr_pct_firm.mean())),
        neg=int((lf.rel_impr_pct_firm < 0).sum()), n=len(lf)),
    "The firm term covers {cf_lf:.1%} (LF) and {cf_ed:.1%} (ED) of firms but "
    "{co_lf:.1%} and {co_ed:.1%} of test rows.".format(
        cf_lf=lf.firm_val_coverage.iloc[0], cf_ed=ed.firm_val_coverage.iloc[0],
        co_lf=lf.firm_val_coverage_test_obs.iloc[0],
        co_ed=ed.firm_val_coverage_test_obs.iloc[0]),
]
for k, t in enumerate(note):
    fig.text(0.5, (A_BOT - 0.57 - LINE * k) / H, t, ha="center", va="center",
             fontsize=9, color=GREY)


# --------------------------------------------------- panels (b) and (c)
def lollipop(ax, rows, rel_key, dm_key, p_key):
    lab, dm, rel, pv = [], [], [], []
    for r in rows.itertuples():
        lab.append("{} h={}".format(SHORT[r.disc], r.h))
        dm.append(float(getattr(r, dm_key)))
        rel.append(float(getattr(r, rel_key)))
        pv.append(float(getattr(r, p_key)))
    y = np.arange(len(lab))
    ax.axvline(0, color=GREY, lw=0.7, zorder=4)
    for i, (d, p) in enumerate(zip(dm, pv)):
        sig = p < 0.05
        ax.plot([0, d], [i, i], color=PURPLE if sig else GREY,
                lw=1.6 if sig else 0.9, zorder=3, solid_capstyle="butt")
        ax.plot([d], [i], marker="o", ms=5.2, zorder=5,
                mfc=PURPLE if sig else "white",
                mec=PURPLE if sig else GREY, mew=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(lab)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(len(lab) - 0.5, -0.5)
    ax.set_xlim(-5.2, 0.9)
    ax.set_xticks([-4, -2, 0])
    ax.xaxis.grid(True, color=LIGHT, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    for i, (d, r, p) in enumerate(zip(dm, rel, pv)):
        ptxt = ("p < .001" if p < 0.0005
                else "p = " + "{:.3f}".format(p).lstrip("0"))
        ax.text(1.05, i, "{}%  {}".format(num("{:+.2f}".format(r)), ptxt),
                transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=9, color=GREY, clip_on=False, zorder=6)


lollipop(axB, SIX, "rel_impr_firmMeanOnly_vs_fR", "dm_firmMeanOnly_vs_fR",
         "p_firmMeanOnly_vs_fR")
lollipop(axC, ZT, "rel_pct", "dm_clustered", "p_clustered")

for ax in (axB, axC):
    ax.set_xlabel("Day-clustered DM", fontsize=9, labelpad=2)

n_lf = SIX[SIX.disc == "long_form"].n_test.tolist()
n_ed = SIX[SIX.disc == "event_driven"].n_test.tolist()
z_lf = ZT[ZT.disc == "long_form"].n_test.tolist()
z_ed = ZT[ZT.disc == "event_driven"].n_test.tolist()
# each range spans the three horizons and runs from the smallest row count to
# the largest
ROWS = "{}, LF n {:,}\u2013{:,}, ED n {:,}\u2013{:,}".format

blocks = [
    (0.0, "(b)  Firm mean alone vs recalibrated HAR: "
     "{} of {}".format(beats_ens, len(SIX)),
     ROWS("Grid rows", min(n_lf), max(n_lf), min(n_ed), max(n_ed))),
    (W / 2, "(c)  The same test on a wider row set: "
     "{} of {}".format(beats_zt, len(ZT)),
     ROWS("All HAR-RV rows", min(z_lf), max(z_lf), min(z_ed), max(z_ed))),
]
for x0, t1, t2 in blocks:
    for k, (t, sz, wt) in enumerate(((t1, 9.5, "bold"), (t2, 9, "normal"))):
        fig.text(x0 / W, (B_BOT + B_HGT + 0.32 - LINE * k) / H, t, ha="left",
                 va="center", fontsize=sz, color=GREY, weight=wt)

# Three short notes under (b) and (c). The second states the weighting of the
# printed percentages and of the tests, and why a percentage and its test can
# point in opposite directions. The block starts one full line pitch below the
# DM axis labels.
foot = [
    "Filled markers have p < .05. The firm mean beats recalibrated HAR when "
    "DM < 0 and p < .05.",
    "Percentages are filing-weighted and the tests are day-weighted. The two "
    "can disagree in direction (LF h={h}).".format(h=int(lf20.h)),
    "The two counts differ only at LF h=5, where p = {p} in panel (c).".format(
        p="{:.3f}".format(float(lf5z.p_clustered)).lstrip("0")),
]
for k, t in enumerate(foot):
    fig.text(0.5, (0.45 - LINE * k) / H, t, ha="center", va="center",
             fontsize=9, color=GREY)

# guard: the artefact must ship at ~1:1, otherwise every 9pt label shrinks when
# the supplement includes it at \linewidth (6.5in).
fig.canvas.draw()
bb = fig.get_tightbbox(fig.canvas.get_renderer())
if bb.width > 6.62 or bb.height > 8.70:
    sys.exit(f"LAYOUT GATE FAIL - tight bbox {bb.width:.2f} x {bb.height:.2f} in")

finish(fig, "F6_firm_identity_rung")
