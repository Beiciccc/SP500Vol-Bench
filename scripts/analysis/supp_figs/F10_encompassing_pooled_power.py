"""F10 -- Encompassing regressions and the pooled test over all 69 cells.

Two panels: (a) the fitted text coefficient g in all 48 forecast-encompassing
regressions, grouped by disclosure channel and sorted within each channel,
with the bar fill set by the sign and the 5% significance of g (significantly
positive bars shaded by the HAC t statistic, the significantly negative bar in
vermillion, the bar that is not significant open and tagged ns); (b) the
rejection rate of the pooled test over all 69 cells against the size of an
injected firm-orthogonal signal, with the real-data pooled statistics beside it.

Sources (parsed at run time; only the evidence check holds fixed numbers)
-------------------------------------------------------------------------
* results/tables/encompassing_regression.md -- 48 rows, no CSV companion
  exists, so the markdown tables are parsed here. Columns taken: model, h,
  g (text coef), HAC t, p. The source's per-row `verdict` column is
  deliberately not read or reproduced, because it attaches a verbal
  judgement to every row. The three bar classes are derived from p and the
  sign of g instead, and checked against the source's summary line. The
  parser is an exact match on the pipe tables, and the evidence check pins
  the row count, the class counts, the two rows that are not significantly
  positive, and the extreme g, t and p values, so an edit to the source stops
  the run instead of silently changing the figure.
* results/tables/omnibus_m1.csv -- section in {omnibus, power, mde}:
  subfamily, n_cells, n_days, approx_rel_pct, t, p, level_pct,
  n_kappa_negative, reject_rate, n_reps, mde_80_empirical_pct,
  mde_80_analytic_pct

What the figure shows
---------------------
Conditional on the raw HAR-RV forecast, most text forecasts carry detectable
information. Of the 48 encompassing regressions, 46 return g > 0 at p < .05.
Longformer on 10-K/Q filings at h=20 returns a significantly negative g
(t = -1.99, p = .047), and FinBERT with chunk averaging on 10-K/Q filings at
h=20 returns a g that is not significant (t = +0.28, p = .78). The
pooled test over all 69 cells detects a small systematic gain over
recalibrated HAR (t = +8.29), and its interpolated 80%-power minimum
detectable effect is 0.375% on the filing-weighted injection scale. Neither
panel credits any single cell. Detection by the pooled test and credit in a
cell are different claims.

Scope: a, b and g are fitted on the test sample itself, so panel (a) is an
in-sample conditional-correlation statistic. It is not a loss reduction from
weights fitted on validation and frozen for test.

Functional form, checked against the generator rather than assumed: the
source builds y = label_realised_vol and X = [1, f_HAR, f_text] with no log
transform anywhere (scripts/analysis/encompassing.py), and its own header
reads "RV = a + b*f_HAR + g*f_text + e (test, HAC lag h-1)". The regression
is therefore in levels. It is not the log-space forecast combination that
the audit fits on validation and freezes for test, which has a different
estimator, fitting sample and interpretation. The panel note says so.
"""
import os
import re
import sys
import textwrap

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from supp_style import (BLUE, GREEN, GREY, LIGHT, PURPLE, REPO, SKY, TAB,
                        VERM, VERM_TXT, YELLOW, apply_style, finish, gate)

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

W, H = 6.5, 9.0
MINUS = "\u2212"    # typographic minus sign for every negative number


def rect(x, y, w, h):
    """Axes rectangle from inches (origin bottom-left) to figure fractions."""
    return [x / W, y / H, w / W, h / H]


def signed(v, decimals):
    """Signed fixed-point value with the typographic minus sign."""
    return f"{v:+.{decimals}f}".replace("-", MINUS)


def sig3(v):
    """Signed value to at most three significant figures (two decimals from 1,
    one from 10), so the columns agree with the ranges quoted in the note."""
    a = abs(v)
    return signed(v, 1 if a >= 10 else 2 if a >= 1 else 3)


def tstat(v):
    """HAC t at the source's two decimals, one decimal from 10. Unlike sig3 it
    never adds a third decimal below 1, which the source does not hold."""
    return signed(v, 1 if abs(v) >= 10 else 2)


def pval(p):
    """p to two significant figures without the leading zero (.047, .78)."""
    return f"{p:.2g}".lstrip("0")


def sci_p(p):
    """A p-value in scientific notation for mathtext, kept on one line."""
    m, e = f"{p:.1e}".split("e")
    return "p\u00a0=\u00a0$" + m + r"\times10^{" + str(int(e)) + "}$"


def para(text, width):
    """Wrap a multi-paragraph string, keeping the blank line between paras."""
    return "\n\n".join("\n".join(textwrap.wrap(p, width))
                       for p in text.split("\n\n"))


# ------------------------------------------------- parse the markdown table
ENC = os.path.join(TAB, "encompassing_regression.md")
ROW = re.compile(r"^\|\s*([A-Za-z0-9_]+)\s*\|\s*(\d+)\s*\|\s*([+-][\d.]+)\s*\|"
                 r"\s*([+-][\d.]+)\s*\|\s*([\d.]+)\s*\|")
raw = open(ENC, encoding="utf-8").read()
rows, disc = [], None
for line in raw.splitlines():
    if line.startswith("## "):
        disc = line[3:].strip()
        continue
    m = ROW.match(line.strip())
    if m and disc:
        rows.append({"disc": disc, "model": m.group(1), "h": int(m.group(2)),
                     "g": float(m.group(3)), "t": float(m.group(4)),
                     "p": float(m.group(5))})
enc = pd.DataFrame(rows)
# the source's own summary counts, parsed rather than trusted from memory
summ = re.search(r"of (\d+) encompassing tests, (\d+) show a significantly "
                 r"positive text coefficient, (\d+) a significantly negative "
                 r"one and (\d+) no significant coefficient", raw)
if summ is None:
    sys.exit("GATE FAIL — summary line of encompassing_regression.md changed")
n_claimed, n_pos_claimed, n_neg_claimed, n_ns_claimed = (
    int(v) for v in summ.groups())
# Three classes at the 5% level, from p and the sign of g. The source's p is
# the two-sided normal value of the HAC t, so p < .05 is the same split as
# |t| > 1.96, which is what the colour key states; the gate checks every row.
SIG = enc.p < 0.05
enc["cls"] = np.where(SIG & (enc.g > 0), "pos",
                      np.where(SIG & (enc.g < 0), "neg", "ns"))
n_pos, n_neg, n_ns = (int((enc.cls == c).sum()) for c in ("pos", "neg", "ns"))
CHAN = {"long_form": "10-K/Q", "event_driven": "8-K"}


def row_ids(cls):
    """'long_form C4_longformer h=20' for every row of one class."""
    return [f"{r.disc} {r.model} h={r.h}"
            for r in enc[enc.cls == cls].itertuples()]


# ------------------------------- pooled test ("omnibus" section) and power
omn = pd.read_csv(os.path.join(TAB, "omnibus_m1.csv"))
om = omn[omn.section == "omnibus"].set_index("subfamily")
pw = omn[omn.section == "power"].sort_values("level_pct")
md = omn[omn.section == "mde"].iloc[0]

lev = pw.level_pct.to_numpy()
rate = pw.reject_rate.to_numpy()
kneg = pw.n_kappa_negative.to_numpy().astype(int)
n_reps = int(pw.n_reps.iloc[0])
mde_emp = float(md.mde_80_empirical_pct)
mde_ana = float(md.mde_80_analytic_pct)

# ---------------------------------------------------------- evidence check
# gate() stops the run if any value below has drifted from the source tables
gate(
    {"n_tests": 48, "n_claimed": 48,
     "n_pos": 46, "n_pos_claimed": 46, "n_neg": 1, "n_neg_claimed": 1,
     "n_ns": 1, "n_ns_claimed": 1,
     "neg_rows": ["long_form C4_longformer h=20"],
     "ns_rows": ["long_form C2_finbert_s2 h=20"],
     "p_vs_t_mismatch": 0,
     "n_long_form": 33, "n_event_driven": 15,
     "g_min": -0.33, "g_max": 2.882, "t_min": -1.99, "t_max": 22.05,
     "p_min": 0.0, "p_max": 0.7758, "p_max_sig": 0.0468,
     "t_all69": 8.286, "t_lf": 6.899, "t_ed": 4.565,
     "cells": [69, 45, 24], "days": [996, 809, 996],
     "rel_all69": 0.843,
     "levels": [0.1, 0.2, 0.3, 0.5, 1.0],
     "rates": [0.10, 0.46, 0.68, 1.00, 1.00],
     "kappa_negative": [51, 45, 40, 37, 32], "n_reps": 100,
     "mde_empirical": 0.375, "mde_analytic": 0.302},
    {"n_tests": len(enc), "n_claimed": n_claimed,
     "n_pos": n_pos, "n_pos_claimed": n_pos_claimed,
     "n_neg": n_neg, "n_neg_claimed": n_neg_claimed,
     "n_ns": n_ns, "n_ns_claimed": n_ns_claimed,
     "neg_rows": row_ids("neg"), "ns_rows": row_ids("ns"),
     "p_vs_t_mismatch": int((SIG != (enc.t.abs() > 1.96)).sum()),
     "n_long_form": int((enc.disc == "long_form").sum()),
     "n_event_driven": int((enc.disc == "event_driven").sum()),
     "g_min": round(float(enc.g.min()), 3),
     "g_max": round(float(enc.g.max()), 3),
     "t_min": round(float(enc.t.min()), 2),
     "t_max": round(float(enc.t.max()), 2),
     "p_min": round(float(enc.p.min()), 4),
     "p_max": round(float(enc.p.max()), 4),
     "p_max_sig": round(float(enc.p[SIG].max()), 4),
     "t_all69": round(float(om.loc["all_69", "t"]), 3),
     "t_lf": round(float(om.loc["long_form", "t"]), 3),
     "t_ed": round(float(om.loc["event_driven", "t"]), 3),
     "cells": [int(om.loc[k, "n_cells"])
               for k in ("all_69", "long_form", "event_driven")],
     "days": [int(om.loc[k, "n_days"])
              for k in ("all_69", "long_form", "event_driven")],
     "rel_all69": round(float(om.loc["all_69", "approx_rel_pct"]), 3),
     "levels": [round(float(v), 2) for v in lev],
     "rates": [round(float(v), 2) for v in rate],
     "kappa_negative": list(kneg), "n_reps": n_reps,
     "mde_empirical": round(mde_emp, 3), "mde_analytic": round(mde_ana, 3)},
)

# ------------------------------------------------------------------ figure
apply_style(9)
fig = plt.figure(figsize=(W, H))

PITCH = 0.150                      # inches per bar row, both sub-panels
BW = 0.90                          # inches, bar-axes width, both sub-panels
TOP = 8.50                         # inches, shared top edge of both columns
COL0, COL1 = 1.19, 4.46            # inches, left edge of each bar axes
# A stable sort, so the two 8-K bag-of-words rows tied at g = +0.054 keep the
# source order (h=5 below h=10) on every run.
lf = (enc[enc.disc == "long_form"].sort_values("g", kind="mergesort")
      .reset_index(drop=True))
ed = (enc[enc.disc == "event_driven"].sort_values("g", kind="mergesort")
      .reset_index(drop=True))

# Readable row labels in place of the source's model codes. The lookup is
# strict, so a code without a label stops the run instead of reaching the
# page. Dictionary is the Loughran-McDonald dictionary model, and Dict. +
# features adds four length and readability features. BERT-base, FinBERT and
# RoBERTa read input truncated to 512 tokens. FinBERT avg., attn. and hier.
# read up to eight 512-token chunks and combine them by averaging, attention
# pooling or a hierarchical encoder. Longformer reads up to 4,096 tokens.
# The figure caption gives the same key.
NAME = {"B1_bow_ridge": "Bag-of-words", "B2_tfidf_ridge": "TF–IDF",
        "B3_lm_linear": "Dictionary", "B4_lm_features": "Dict. + features",
        "C1_bert_s1": "BERT-base", "C2_finbert_s1": "FinBERT",
        "C2_finbert_s2": "FinBERT avg.", "C2_finbert_s3": "FinBERT attn.",
        "C2_finbert_s4": "FinBERT hier.", "C3_roberta_s1": "RoBERTa",
        "C4_longformer": "Longformer"}

ax_lf = fig.add_axes(rect(COL0, TOP - PITCH * len(lf), BW, PITCH * len(lf)))
ax_ed = fig.add_axes(rect(COL1, TOP - PITCH * len(ed), BW, PITCH * len(ed)))

# Bar fill by class at the 5% level. A significantly positive bar is shaded by
# its HAC t on a blue scale that starts at the 1.96 threshold; the scale runs
# from 1.96 to 23, so the largest t (+22.05) lies on the key. The significantly
# negative bar is vermillion, and the bar that is not significant is open and
# tagged ns, because its g is too small for the fill to show. The tag is "ns",
# the convention that F3_standalone_180_and_reference_strength.py prints and
# its caption defines. Colour is never the only channel: the sign of g, the tag
# and the printed t carry the same split.
T_SIG, T_TOP = 1.96, 23.0
_full = LinearSegmentedColormap.from_list(
    "hac_t", ["#D3E5F1", "#8FC0DC", SKY, BLUE, "#00456E"])
cmap = LinearSegmentedColormap.from_list(
    "hac_t_sig", _full(np.linspace(T_SIG / T_TOP, 1.0, 256)))
norm = Normalize(T_SIG, T_TOP)
FILL = {"neg": VERM, "ns": "white"}
EDGE_LW = {"pos": 0.25, "neg": 0.25, "ns": 0.6}
GX, TX = 1 + 0.50 / BW, 1 + 1.00 / BW     # axes-fraction x of the two number
                                          # columns printed beside the bars
XLIM = (-0.45, 3.05)    # room left of zero for the one negative bar (−0.330)

for ax, dat, ttl in ((ax_lf, lf, f"long-form 10-K/Q, {len(lf)} regressions"),
                     (ax_ed, ed, f"event-driven 8-K, {len(ed)} regressions")):
    y = np.arange(len(dat))
    ax.barh(y, dat.g, height=0.66,
            color=[cmap(norm(r.t)) if r.cls == "pos" else FILL[r.cls]
                   for r in dat.itertuples()],
            edgecolor=GREY, lw=[EDGE_LW[c] for c in dat.cls], zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{NAME[m]} h={h}" for m, h in zip(dat.model, dat.h)],
                       fontsize=9)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(-0.66, len(dat) - 0.34)
    ax.set_xlim(*XLIM)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("text coefficient g (levels)")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=GREY, lw=0.6, zorder=4)
    for r in dat[dat.cls == "ns"].itertuples():
        ax.annotate("ns", (max(r.g, 0.0), r.Index), textcoords="offset points",
                    xytext=(3, 0), ha="left", va="center", fontsize=9,
                    color=GREY, zorder=5)
    # g and the HAC t printed for every row, so nothing is read off colour
    tr = ax.get_yaxis_transform()
    for yi, gv, tv in zip(y, dat.g, dat.t):
        ax.text(GX, yi, sig3(gv), transform=tr, ha="right", va="center",
                fontsize=9, color=GREY, clip_on=False)
        ax.text(TX, yi, tstat(tv), transform=tr, ha="right", va="center",
                fontsize=9, color=GREY, clip_on=False)

for x0, ttl in ((COL0, f"long-form 10-K/Q, {len(lf)} regressions"),
                (COL1, f"event-driven 8-K, {len(ed)} regressions")):
    fig.text((x0 - 1.17) / W, (TOP + 0.07) / H, ttl, fontsize=9, color=GREY,
             va="bottom", ha="left")
    fig.text((x0 + BW * GX) / W, (TOP + 0.07) / H, "g", fontsize=9,
             color=GREY, va="bottom", ha="right")
    fig.text((x0 + BW * TX) / W, (TOP + 0.07) / H, "HAC t", fontsize=9,
             color=GREY, va="bottom", ha="right")

fig.text(0.10 / W, 8.82 / H,
         "(a)  Text coefficient g conditional on the raw HAR-RV forecast, all "
         f"{len(enc)} encompassing regressions",
         fontsize=9.6, color=GREY, va="bottom", ha="left")

# Colour key for the three classes. The two class swatches are stacked on the
# left, level with the blue scale and with its tick labels, so they add no
# height to the key. The band is written as an interval, because the outlined
# vertical bars of "|t|" read as the letter l. The blue scale ends under the
# HAC t column, which keeps its "1.96" tick clear of the interval label. The
# key sits high enough above the note below it that its tick labels do not
# read as part of the note.
KX = 3.29                         # inches, left edge of the key and the notes
fig.text(KX / W, 5.66 / H,
         "Bar colour: HAC t, with the 5% thresholds at ±1.96",
         fontsize=9, color=GREY, va="bottom", ha="left")
for yc, cls, lab in ((5.55, "neg", f"t < {MINUS}1.96"),
                     (5.385, "ns", f"{MINUS}1.96 < t < 1.96, ns")):
    fig.patches.append(Rectangle(
        (KX / W, (yc - 0.05) / H), 0.16 / W, 0.10 / H,
        transform=fig.transFigure, facecolor=FILL[cls], edgecolor=GREY,
        lw=EDGE_LW[cls]))
    fig.text((KX + 0.22) / W, yc / H, lab, fontsize=9, color=GREY,
             va="center", ha="left")
cax = fig.add_axes(rect(COL1 + BW * TX - 1.10, 5.50, 1.10, 0.10))
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                  orientation="horizontal")
cb.outline.set_linewidth(0.5)
cb.outline.set_edgecolor(GREY)
cb.set_ticks([1.96, 10, 20])
cb.ax.set_xticklabels(["1.96", "10", "20"], fontsize=9)
cb.ax.tick_params(length=2.2, width=0.6, color=GREY, pad=2)

disc_txt = (
    "Realised volatility is regressed on a constant, the raw HAR-RV forecast "
    "and the text forecast, all in levels. The HAC t statistics use "
    "Newey–West errors at lag h−1. The coefficients are fitted on the test "
    "sample, so g is an in-sample conditional-correlation loading. This "
    "regression is not the log-space combination that the audit fits on "
    "validation and freezes for test. A positive g is not a QLIKE improvement "
    "and does not enter any survivor count."
)
fig.text(3.29 / W, 5.28 / H, para(disc_txt, 54), fontsize=9, color=VERM_TXT,
         va="top", ha="left", linespacing=1.30)

NBSP = "\u00a0"     # glues a multi-word model name while the note is wrapped


def where(r):
    """'Longformer, 10-K/Q, h=20, p = .047', glued where a break would hurt."""
    return (f"{NAME[r.model].replace(' ', NBSP)}, {CHAN[r.disc]}, h={r.h}, "
            f"p{NBSP}={NBSP}{pval(r.p)}")


# The gate pins one row in each of the two minority classes, so "One" holds.
range_txt = (
    f"Of the {len(enc)} coefficients, {n_pos} are significantly positive at "
    f"the 5% level. One is significantly negative "
    f"({where(next(enc[enc.cls == 'neg'].itertuples()))}). One is not "
    f"significant ({where(next(enc[enc.cls == 'ns'].itertuples()))}). The "
    f"coefficient g runs from {sig3(enc.g.min())} to {sig3(enc.g.max())}."
)
# top edge set so that the five-line note ends level with the x-axis label
# of the long-form column, above the panel (b) heading
fig.text(3.29 / W, 3.87 / H, para(range_txt, 54).replace(NBSP, " "),
         fontsize=9, color=GREY, va="top", ha="left", linespacing=1.30)

# --------------------------------------------------- (b) pooled power curve
ax_b = fig.add_axes(rect(0.85, 1.20, 2.95, 1.50))
ax_b.axhline(0.80, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=2)
ax_b.plot([mde_emp, mde_emp], [0, 0.80], color=VERM, lw=1.2,
          ls=(0, (1, 1.6)), zorder=4)
ax_b.plot(lev, rate, color=BLUE, lw=1.3, marker="o", ms=4.6, mfc=BLUE,
          mec="white", mew=0.6, zorder=5)
ax_b.plot([mde_emp], [0.80], marker="D", ms=5.2, mfc=VERM, mec="white",
          mew=0.7, ls="none", zorder=6)
# Point labels sit where the curve is not: right of the first point (the y
# axis is too close on its left), upper left of the second, left of the third
# (below the 80% line), and above the two points on the plateau.
LABEL_POS = {0.1: ((6, 0), "left", "center"),
             0.2: ((-4, 3), "right", "bottom"),
             0.3: ((-6, 2), "right", "center")}
for xi, yi in zip(lev, rate):
    off, ha, va = LABEL_POS.get(round(float(xi), 2),
                                ((0, 7), "center", "baseline"))
    ax_b.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                  xytext=off, ha=ha, va=va, fontsize=9, color=BLUE,
                  bbox=dict(fc="white", ec="none", pad=0.6), zorder=7)
ax_b.annotate("80% power", (1.045, 0.80), textcoords="offset points",
              xytext=(0, 4), ha="right", va="bottom", fontsize=9, color=GREY)
ax_b.annotate(f"interpolated MDE {mde_emp:.3f}%\n(analytic {mde_ana:.3f}%)",
              (mde_emp, 0.03), textcoords="offset points", xytext=(7, 0),
              ha="left", va="bottom", fontsize=9, color=VERM_TXT,
              linespacing=1.30)
ax_b.set_xlim(0, 1.06)
ax_b.set_ylim(0, 1.14)
ax_b.set_xticks(list(lev))
ax_b.set_xticklabels([f"{v:g}" for v in lev])
ax_b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax_b.set_xlabel("injected gain over recalibrated HAR (%, filing-weighted)")
ax_b.set_ylabel(f"rejection rate\nover {n_reps} day-block\n"
                "bootstrap replications")
fig.text(0.10 / W, 2.86 / H,
         f"(b)  Power of the pooled test over all "
         f"{int(om.loc['all_69', 'n_cells'])} cells",
         fontsize=9.6, color=GREY, va="bottom", ha="left")

box = (
    "Real data, no injection. Pooled test against recalibrated HAR. "
    "Positive t favours the forecast with text.\n\n"
    f"All {int(om.loc['all_69', 'n_cells'])} cells: t = "
    f"{om.loc['all_69', 't']:+.2f}, {sci_p(om.loc['all_69', 'p'])}, "
    f"{int(om.loc['all_69', 'n_days'])} days. The mean daily gain is "
    f"{om.loc['all_69', 'approx_rel_pct']:+.2f}% (day-weighted, "
    "descriptive).\n\n"
    f"10-K/Q, {int(om.loc['long_form', 'n_cells'])} cells: t = "
    f"{om.loc['long_form', 't']:+.2f}, "
    f"{int(om.loc['long_form', 'n_days'])} days.\n\n"
    f"8-K, {int(om.loc['event_driven', 'n_cells'])} cells: t = "
    f"{om.loc['event_driven', 't']:+.2f}, "
    f"{int(om.loc['event_driven', 'n_days'])} days."
)
fig.text(4.05 / W, 2.70 / H, para(box, 40), fontsize=9, color=GREY,
         va="top", ha="left", linespacing=1.30)

# The counts are the cells with a negative calibrated coefficient, where signal
# is removed. A cell whose real gain lies within the calibration tolerance of
# the target keeps a zero coefficient, so these counts can fall short of the
# number of cells whose real gain exceeds the target.
foot = (
    "The calibration sets the gain in every cell to the injected level, so "
    "each point is a recovery rate at a fixed effect size. At the five "
    "levels it removes signal in "
    + ", ".join(str(k) for k in kneg[:-1]) + f" and {kneg[-1]}"
    + f" of the {int(om.loc['all_69', 'n_cells'])} cells. The rejection rates "
    "do not show which cells carry an effect. The injected signal is built "
    "from test labels and is not a forecast. Detection by the pooled test and "
    "credit in a cell are different claims."
)
fig.text(0.30 / W, 0.72 / H, para(foot, 105), fontsize=9, color=GREY,
         va="top", ha="left", linespacing=1.30)

finish(fig, "F10_encompassing_pooled_power")
