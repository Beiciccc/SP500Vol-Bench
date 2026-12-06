"""F15 -- Portability to Yelp reviews, where the identity term raises the loss.

Draws Figure S15 of the technical supplement (Section S18). The figure supports
the statement that the audit transfers to a public, non-financial dataset. On
Yelp, adding the entity mean (the identity term) to the recalibrated AR
reference raises its squared error by 9.5-10.6%. The TF-IDF ridge and a ridge
on frozen Qwen3-Embedding-8B embeddings both keep a gain of about 0.4% beyond
the identity term at one month (+0.365% and +0.376%), well above the TF-IDF
ridge's minimum detectable effect of 0.08% against AR + entity mean. These two
one-month gains are the only gains beyond the identity term that are claimed
on this dataset. At three months the within-month text-swap diagnostic is
borderline for both models, so their three-month gains are shown but not
claimed. A prompt without review text (the zero-content probe) reproduces the
combination gain of the prompted Llama-70B model in full (149% and 103% at one
and three months).

Evidence files read (every plotted number comes from one of these):
  results/tables/yelp_cascade.csv  -- row, arm, reference, h, mse,
      delta_rel_pct, dm_p (the five steps of the TF-IDF ridge at both
      horizons)
  results/tables/yelp_cascade.md   -- the minimum detectable effects (against
      recalibrated AR and against AR + entity mean, per horizon), the dataset
      size (businesses and business-months), the label-shuffle placebo summary
      of the TF-IDF ridge (steps 3 and 5), and the within-month text-swap
      diagnostic that makes the three-month step-5 gain borderline
  results/tables/yelp_multiarm.csv -- arm, h, text_alone, combiner, residual,
      res_dm, res_p2way, placebo_dm, placebo_p (four models x two horizons)
  results/tables/yelp_multiarm.md  -- the dataset description (businesses,
      business-months, period, chronological split)

Loss and weighting. The loss is squared error on star ratings (MSE). Every
percentage is a relative reduction in pooled MSE against the reference named
in the figure, so every test business-month carries equal weight, and the
reference changes from step to step. Inference uses month-clustered
Diebold-Mariano tests, with two-way clustering by business and month as a
robustness check. Both tests average the loss differences within each month
first, so every test month carries equal weight. Panel (b) prints the
month-clustered DM statistic beside the two-way p value, and the marker fill
follows the two-way p value. Because the two weightings differ, a small gain in
pooled MSE can sit beside a DM statistic that favours the reference, as for
the prompted Llama-70B model at one month. Nothing here is a QLIKE quantity,
and nothing shares a denominator with the SEC results.

What the figure does not show. The check of the pipeline on synthetic data with
a known injected effect is a separate analysis and not a Yelp result. The
three-month step-5 gain is drawn hatched because its within-month text-swap
diagnostic is borderline, and it is not claimed. It is the same number as the
three-month TF-IDF point of panel (b). The four rows of the prompted Llama-70B
model and its zero-content probe are scored on the business-months that have
Llama-70B forecasts, while the other four rows use the full test set. The
dashed line in panel (a) is the minimum detectable gain of the AR + text
combiner over recalibrated AR (step 3), drawn across the three steps that
share that reference. The dashed line in panel (b) is the TF-IDF ridge's
minimum detectable effect against AR + entity mean, not that of every model
drawn. The label-shuffle placebo summary in the closing note covers the TF-IDF
ridge only.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from supp_style import (apply_style, finish, gate, annot, note, BLUE, SKY,  # noqa: E402
                        VERM, VERM_TXT, GREEN, YELLOW, PURPLE, GREY, LIGHT,
                        INK, INK2, RULE, TAB, REPO)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# --------------------------------------------------------------- load evidence
CAS = pd.read_csv(os.path.join(TAB, "yelp_cascade.csv"))
ARM = pd.read_csv(os.path.join(TAB, "yelp_multiarm.csv"))
CAS_MD = open(os.path.join(TAB, "yelp_cascade.md")).read()
ARM_MD = open(os.path.join(TAB, "yelp_multiarm.md")).read()

# minimum detectable effects per horizon, against recalibrated AR and against
# AR + entity mean (the table calls them the AR and entity stages)
m = re.search(r"h=1m: AR stage ([\d.]+)%, entity stage ([\d.]+)%; "
              r"h=3m: AR stage ([\d.]+)%, entity stage ([\d.]+)%", CAS_MD)
MDE_AR = {1: float(m.group(1)), 3: float(m.group(3))}
MDE_ENT = {1: float(m.group(2)), 3: float(m.group(4))}

m = re.search(r"([\d,]+) entities, ([\d,]+) events", CAS_MD)
N_ENT, N_OBS = (int(m.group(1).replace(",", "")), int(m.group(2).replace(",", "")))
m = re.search(r"(\d{4})-(\d{4}); train<=(\d{4})/val (\d{4})/test (\d{4})-(\d{2})",
              ARM_MD)
YR0, YR1, TRAIN_TO, VAL_YR, TEST0, TEST1 = (int(g) for g in m.groups())
m = re.search(r"max \|mean DM\| = ([\d.]+) \(threshold ([\d.]+)\)", CAS_MD)
PLACEBO_MAX, PLACEBO_THR = float(m.group(1)), float(m.group(2))
m = re.search(r"h=3 row5_swap: mean DM ([+\-][\d.]+), mean p ([\d.]+) "
              r"\(BORDERLINE\)", CAS_MD)
SWAP_DM3, SWAP_P3 = float(m.group(1)), float(m.group(2))

H1 = CAS[CAS.h == 1].sort_values("row").reset_index(drop=True)
H3 = CAS[CAS.h == 3].sort_values("row").reset_index(drop=True)

ARMS = ["TF-IDF ridge", "Qwen3-Emb-8B", "Llama-70B prompt", "70B probe (0-text)"]
PROMPT_ROWS = ARM[ARM.arm == "Llama-70B prompt"].set_index("h")
PROBE_ROWS = ARM[ARM.arm == "70B probe (0-text)"].set_index("h")
# probe's combination gain as a share of the prompted model's combination gain
REPRO = {h: 100.0 * float(PROBE_ROWS.loc[h, "combiner"])
         / float(PROMPT_ROWS.loc[h, "combiner"]) for h in (1, 3)}

# ----------------------------------------------------------- consistency check
# The expected side of gate() is the only place a number is typed by hand. It
# stops the script if the results tables no longer hold the values that the
# supplement and the paper report.
gate(
    {
        "n_rungs": 5, "n_arm_rows": 8,
        "ladder_h1": (28.431, -24.702, 0.346, -10.581, 0.365),
        "ladder_h3": (36.638, -35.294, 0.871, -9.484, 0.612),
        "mde_ar": (0.18, 0.40), "mde_entity": (0.08, 0.08),
        "residual_h1": (0.365, 0.376, 0.025, -0.056),
        "residual_h3": (0.612, 0.786, 0.176, 0.057),
        "probe_h1_dm_p": (5.65, 0.00074),
        "reproduction_pct": (149, 103),
        "entities": 8474, "observations": 407385,
        "period": (2005, 2022), "split": (2016, 2017, 2018, 21),
        "placebo_max_abs_dm": 1.31, "placebo_threshold": 2.0,
        "swap_h3_row5_p": 0.047,
    },
    {
        "n_rungs": int(H1.row.nunique()), "n_arm_rows": int(len(ARM)),
        "ladder_h1": tuple(round(float(v), 3) for v in H1.delta_rel_pct),
        "ladder_h3": tuple(round(float(v), 3) for v in H3.delta_rel_pct),
        "mde_ar": (MDE_AR[1], MDE_AR[3]), "mde_entity": (MDE_ENT[1], MDE_ENT[3]),
        "residual_h1": tuple(round(float(ARM[(ARM.arm == a) & (ARM.h == 1)]
                                          .residual.iloc[0]), 3) for a in ARMS),
        "residual_h3": tuple(round(float(ARM[(ARM.arm == a) & (ARM.h == 3)]
                                          .residual.iloc[0]), 3) for a in ARMS),
        "probe_h1_dm_p": (round(float(PROBE_ROWS.loc[1, "res_dm"]), 2),
                          round(float(PROBE_ROWS.loc[1, "res_p2way"]), 5)),
        "reproduction_pct": (int(round(REPRO[1])), int(round(REPRO[3]))),
        "entities": N_ENT, "observations": N_OBS,
        "period": (YR0, YR1), "split": (TRAIN_TO, VAL_YR, TEST0, TEST1),
        "placebo_max_abs_dm": PLACEBO_MAX, "placebo_threshold": PLACEBO_THR,
        "swap_h3_row5_p": SWAP_P3,
    },
)

# ---------------------------------------------------------------- presentation
# Each step label names its own reference, because the reference changes from
# step to step and the five numbers are therefore not on one scale. Step 5 is
# measured against the step-4 forecast, AR + entity mean, which is the name
# panel (b)'s axis gives the same reference. The tick has no room for that name
# in full, so it points to step 4.
#
# Hue is semantic and shared with panel (b). Step 5 at h=1 (+0.365%) is the
# same number as panel (b)'s TF-IDF point at h=1, so both panels draw it in the
# same colour. Three hues, each with one meaning:
#   BLUE  the model gains over its own reference (panel b: DM favours the model)
#   VERM  the model loses to its own reference (panel b: DM favours reference)
#   GREY  the usual random-split design, shown but not claimed
# Sign is carried twice, by position about zero and by hue, and every bar is
# also labelled with its value, so colour is never the only channel.
RUNG = [("1 random split", "(usual design)", "vs pooled mean", GREY),
        ("2 text alone", "chronological", "vs recal. AR", VERM),
        ("3 AR + text", "combiner", "vs recal. AR", BLUE),
        ("4 AR + entity", "mean, no text", "vs recal. AR", VERM),
        ("5 AR + entity", "mean + text", "vs step 4", BLUE)]

# Panel (a)'s x limits, named once because the MDE line against recalibrated AR
# spans only steps 2 to 4 and is therefore given as a fraction of the axis. The
# right-hand margin (x > 4.3) is the only free space at the line's height, and
# it carries the line's label.
XLO, XHI = -0.62, 5.90


def xfrac(x):
    """Axes-fraction abscissa, for axhline's xmin/xmax."""
    return (x - XLO) / (XHI - XLO)


MINUS = "−"


def fmt(v):
    """Bar labels: one decimal down to 1% and three below it, true minus sign.

    This matches the precision of the values quoted in the supplement text.
    """
    s = f"{v:+.1f}" if abs(v) >= 1 else f"{v:+.3f}"
    return s.replace("-", MINUS)


def fmt_dm(v):
    """DM statistics to three significant figures, true minus sign."""
    s = f"{v:+.1f}" if abs(v) >= 10 else f"{v:+.2f}"
    return s.replace("-", MINUS)


def fmt_p(p):
    """p values as the supplement writes them: upright p, no leading zero.

    Two significant figures, and "< .001" below that, because powers of ten
    would need superscripts smaller than the 9 pt text size. The supplement
    text gives the exact values where it discusses them. The p is plain text
    rather than mathtext, because mathtext strings sit up to 1 pt off the
    baseline of the plain text beside them.
    """
    if p < 1e-3:
        return "< .001"
    s = f"{p:.2g}"
    return "= " + (s[1:] if s.startswith("0.") else s)


def marked(fig, x, y, letter, body, **kw):
    """A panel marker in primary ink, followed by its note in recessive ink.

    The note is shifted right by the measured width of the "(a)  " prefix, so it
    starts exactly where it would if marker and note were one string, and the
    tight bounding box is the same as for a single string.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()

    def measure(s):
        probe = fig.text(0.0, -1.0, s, fontsize=9)
        w = probe.get_window_extent(renderer=r).width
        probe.remove()
        return w

    first = body.split("\n")[0]
    dx = ((measure(f"({letter})  {first}") - measure(first))
          / (fig.dpi * fig.get_figwidth()))
    fig.text(x, y, f"({letter})", fontsize=9, fontweight="semibold", color=INK,
             ha="left", va="top")
    return note(fig, x + dx, y, body, rule=False, **kw)


def hairline(fig, x, y, w):
    """The 0.5 pt RULE hairline above the closing note.

    `note()` sets its own rule 0.012 of the figure height above the text, which
    is more space than this canvas has between panel (b)'s axis label and the
    closing note, so the offset is given here instead. The line is drawn in
    white space that the layout already reserves.
    """
    fig.lines.append(plt.Line2D([x, x + w], [y, y], transform=fig.transFigure,
                                color=RULE, linewidth=0.5, zorder=0.5))


apply_style(base_size=9)
# Vertical space is allocated top-down in inches so that no text block can drift
# into another, and every free-text line is kept under ~92 characters so the
# finished canvas stays 6.4 in wide.
H = 7.62
fig = plt.figure(figsize=(6.4, H))


def frac(inches_from_top):
    return 1.0 - inches_from_top / H


gs1 = fig.add_gridspec(1, 1, left=0.115, right=0.985,
                       top=frac(0.52), bottom=frac(1.92))
gs2 = fig.add_gridspec(1, 1, left=0.115, right=0.985,
                       top=frac(2.10), bottom=frac(3.50))
ax1 = fig.add_subplot(gs1[0, 0])
ax2 = fig.add_subplot(gs2[0, 0])

# --------------------------------------------- panel (a): the five-step design
# The five values span two orders of magnitude, so the y axis is symmetric-log
# with a linear zone below 1%. The zone is drawn as a shaded band so that the
# small gains cannot be mistaken for large ones.
for ax, dat, h in ((ax1, H1, 1), (ax2, H3, 3)):
    ax.axhspan(-1, 1, color=LIGHT, alpha=0.55, zorder=0, lw=0)
    ax.axhline(0.0, lw=0.9, color=GREY, zorder=2)
    for i, r in dat.iterrows():
        val = float(r.delta_rel_pct)
        hatch = (h == 3 and int(r.row) == 5)
        ax.bar(i, val, width=0.56, color=RUNG[i][3], zorder=3,
               edgecolor=("white" if hatch else RUNG[i][3]),
               hatch=("////" if hatch else None), linewidth=0.0)
        # Step 2 reaches so far down that a label below the bar would sit on
        # the bottom spine, with under 8 pt of clear axis left. Its label is
        # therefore set inside the bar's lower end, in white. Every other label
        # sits just outside its bar.
        deep = val <= -20.0
        up = val > 0 or deep
        ax.annotate(fmt(val), xy=(i, val), xycoords="data",
                    xytext=(0, 3 if up else -3), textcoords="offset points",
                    fontsize=9, color=("white" if deep else RUNG[i][3]),
                    ha="center", va=("bottom" if up else "top"), zorder=4)
    # The MDE against recalibrated AR is computed from step 3's loss differences
    # against that reference. The line is drawn across the three steps that
    # share it (2, 3 and 4). Step 1 is measured against the pooled mean. Step 5
    # is measured against AR + entity mean, and its MDE is the TF-IDF ridge's
    # value that panel (b) draws.
    ax.axhline(MDE_AR[h], xmin=xfrac(0.52), xmax=xfrac(3.52), lw=1.0,
               color=VERM_TXT, ls=(0, (4, 2)), zorder=4)
    # The label sits in the right-hand margin. Between the end of the line and
    # x = 4.32 the space at this height is taken by step 5's bar and its value
    # label, so the label cannot move towards the line. "(vs recal. AR)" names
    # the line's reference in the words of the tick labels of steps 2 to 4.
    annot(ax, 5.80, MDE_AR[h], f"MDE {MDE_AR[h]:.2f}%\n(vs recal. AR)",
          color=VERM_TXT, ha="right", va="bottom", linespacing=1.35)
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.85)
    ax.set_yticks([-30, -10, -1, 0, 1, 10, 30])
    ax.set_yticklabels([f"{MINUS}30", f"{MINUS}10", f"{MINUS}1", "0", "1", "10",
                        "30"], fontsize=9)
    ax.set_ylim(-72, 72)
    ax.set_xlim(XLO, XHI)
    # The tables report (reference MSE - model MSE) / reference MSE, so a
    # positive value is a gain.
    ax.set_ylabel("relative MSE\nreduction, %", fontsize=9, linespacing=1.35)
    ax.text(0.995, 0.96, f"$h = {h}$ month" + ("s" if h == 3 else ""),
            transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK,
            ha="right", va="top")

# The key for panel (a)'s hues, set in free space in the h=1 panel. It has two
# rows, because a third row would reach the "+0.346" value label. The dark fill
# is named by the note inside the step-1 cell instead.
key = ax1.legend(handles=[
    Patch(facecolor=BLUE, edgecolor="none",
          label="gains over its own reference"),
    Patch(facecolor=VERM, edgecolor="none",
          label="loses to its own reference")],
    loc="upper left", bbox_to_anchor=(0.185, 0.995), frameon=False, fontsize=9,
    handlelength=1.1, handleheight=0.85, handletextpad=0.55, labelspacing=0.32,
    borderpad=0.0, borderaxespad=0.0, labelcolor=INK2)
key.set_zorder(5)
# The third fill is named in its own ink inside the step-1 cell, below the
# shaded band and left of step 2's bar, which starts at x = 0.72. Without it a
# reader applying the two-row key would read the random-split bar as a gain
# over its own reference. The block fits the free space and covers no bar.
annot(ax1, -0.59, -1.05, "dark: usual design,\nshown, not claimed",
      color=INK, ha="left", va="top", linespacing=1.35)

ax1.set_xticks([])
ax2.set_xticks(range(5))
ax2.set_xticklabels([f"{a}\n{b}\n{c}" for a, b, c, _ in RUNG], fontsize=9,
                    linespacing=1.35)
# The note on the hatched bar sits inside the h=3 axes, in recessive ink and
# with a halo, so it reads as a note rather than as plotted content.
annot(ax2, 2.55, 30.0, f"Step 5 is hatched. Its within-month text-swap "
                       f"diagnostic\nis borderline (mean p {fmt_p(SWAP_P3)}), "
                       f"so it is not claimed.",
      color=INK2, ha="center", va="center", linespacing=1.35)

marked(fig, 0.022, frac(0.06), "a",
       "The five numbers are increments over three different baselines, so "
       "each bar names its own\n"
       "reference. The y axis is linear inside the shaded band and "
       "logarithmic outside it.")

# ------------------------- panel (b): four models, gain beyond the entity mean
gs3 = fig.add_gridspec(1, 1, left=0.255, right=0.985,
                       top=frac(5.00), bottom=frac(6.40))
ax3 = fig.add_subplot(gs3[0, 0])

# Reader-facing row names. The keys are the arm names in the results table and
# are used only to select rows. The names are plain text, and the horizon is a
# column of its own between the names and the axis (set below), because inside
# a mathtext string the en dash of "TF–IDF" is drawn as a short minus. Names,
# gap and horizon column together stay within the width the layout reserves,
# so the tight bounding box does not grow.
SHOW = {"TF-IDF ridge": "TF–IDF ridge", "Qwen3-Emb-8B": "Qwen3 embedding",
        "Llama-70B prompt": "Llama-70B prompt",
        "70B probe (0-text)": "zero-content probe"}
rows, labels = [], []
for a in ARMS:
    for h in (1, 3):
        rows.append((-float(len(rows)), a, h))
        labels.append(SHOW[a])

ax3.axvline(0.0, lw=0.9, color=GREY, zorder=2)
ax3.axvline(MDE_ENT[1], lw=1.0, color=VERM_TXT, ls=(0, (4, 2)), zorder=2)
# Marker shape and hue follow the sign of the month-clustered DM statistic, and
# the fill follows the two-way p value. The percentage on the x axis weights
# every test business-month equally, while both tests weight every test month
# equally, so a point can sit on the gain side while its DM statistic favours
# the reference (the prompted Llama-70B model at one month).
for yy, a, h in rows:
    r = ARM[(ARM.arm == a) & (ARM.h == h)].iloc[0]
    wrong_way = float(r.res_dm) > 0     # DM > 0: lower month-average loss for the reference
    sig = float(r.res_p2way) < .05      # two-way clustered p value
    col = VERM if wrong_way else BLUE
    ax3.plot([float(r.residual)], [yy], marker=("X" if wrong_way else "o"),
             ms=(7.0 if wrong_way else 6.0),
             mfc=(col if sig else "white"), mec=col, mew=1.1, zorder=4)
    # Baseline-centred, as the y tick labels are, so that each row's value
    # text sits on the same baseline as its row name.
    ax3.text(0.92, yy, f"DM {fmt_dm(float(r.res_dm))}, "
                       f"two-way p {fmt_p(float(r.res_p2way))}",
             fontsize=9, color=INK, ha="left", va="center_baseline")
# The line's label sits right of the line, between the two probe rows, where
# every marker lies left of the line and the value column starts at x = 0.92.
annot(ax3, 0.10, -6.5, f"MDE {MDE_ENT[1]:.2f}% (TF–IDF ridge)",
      color=VERM_TXT, ha="left", va="center")

ax3.set_yticks([yy for yy, *_ in rows])
ax3.set_yticklabels(labels, fontsize=9)
ax3.set_ylim(rows[-1][0] - 0.60, rows[0][0] + 0.60)
ax3.set_xlim(-0.16, 1.74)
ax3.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
# "AR + entity mean" is the name step 4 of panel (a) gives this reference.
ax3.set_xlabel("relative MSE reduction over AR + entity mean, %",
               fontsize=9, labelpad=1.5)
# The horizon column sits 3.5 pt from the axis. The names are set further left
# by the column's measured width plus a two-space gap, and the widest name
# still ends inside the width the layout reserves.
fig.canvas.draw()
_probe = fig.text(0.0, -1.0, "$h$ = 3m", fontsize=9)
_hcol = (_probe.get_window_extent(renderer=fig.canvas.get_renderer()).width
         * 72.0 / fig.dpi)
_probe.remove()
ax3.tick_params(axis="y", length=0, pad=3.5 + _hcol + 4.8)
for yy, a, h in rows:
    ax3.annotate(f"$h$ = {h}m", xy=(0.0, yy), xycoords=ax3.get_yaxis_transform(),
                 xytext=(-3.5, 0.0), textcoords="offset points", fontsize=9,
                 color=INK, ha="right", va="center_baseline",
                 annotation_clip=False)
# The axis label is pulled up towards its axis, and the white space this frees
# holds the hairline above the closing note. Nothing moves outward.
ax3.tick_params(axis="x", pad=2.5)
# The key separates the two encodings. Shape and hue give the sign of the DM
# statistic, which compares each model with its reference (the zero-content
# probe has no review text, so the key speaks of the model, not of text). The
# third entry shows both open markers, so the open X of a non-significant loss
# is keyed too. Its pair of markers fills the handle box up to the text, so two
# leading spaces give it the same gap to its text as the single markers have.
# All three labels are plain text, so they share one baseline.
fig.legend(handles=[
    Line2D([], [], ls="none", marker="o", ms=6, color=BLUE),
    Line2D([], [], ls="none", marker="X", ms=7, color=VERM),
    (Line2D([], [], ls="none", marker="o", ms=6, mfc="white", mec=BLUE),
     Line2D([], [], ls="none", marker="X", ms=7, mfc="white", mec=VERM,
            mew=1.1))],
    labels=["DM favours the model", "DM favours the reference",
            "  open: two-way p ≥ .05"],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
    loc="upper left", bbox_to_anchor=(0.022, frac(4.68)), ncol=3, fontsize=9,
    handletextpad=0.3, columnspacing=1.3, frameon=False, labelcolor=INK2)

# Only the two fitted models' one-month gains are claimed. At three months the
# within-month text-swap diagnostic is borderline for both. The three-month
# TF-IDF point is the same number as the hatched step-5 bar of panel (a), and
# the note says so, because the marker itself cannot carry the hatch. The
# caption states that DM is month-clustered.
marked(fig, 0.022, frac(4.10), "b",
       "The zero-content probe prompts Llama-70B without review text. It is "
       "a diagnostic, not a challenger.\n"
       "Only the one-month gains of the TF–IDF ridge and the Qwen3 "
       "embedding model are claimed. Both have a\n"
       "borderline text-swap diagnostic at three months, where the TF–IDF "
       "point is the hatched bar of panel (a).")

# The closing note gives the probe's reproduction share, the data and split,
# and the placebo, whose summary in the results table covers the TF-IDF
# ridge only. It has no panel marker of its own, so a hairline separates it
# from panel (b).
hairline(fig, 0.022, frac(6.836), 0.85)
note(fig, 0.022, frac(6.90),
     f"The zero-content probe reproduces {REPRO[1]:.0f}% ($h$ = 1m) and "
     f"{REPRO[3]:.0f}% ($h$ = 3m) of the prompted model's\n"
     f"combination gain. The data cover {N_ENT:,} businesses and "
     f"{N_OBS:,} business-months, split\n"
     f"chronologically into training through {TRAIN_TO}, validation in "
     f"{VAL_YR} and test over {TEST0}–{TEST1}. For the TF–IDF ridge,\n"
     f"a 20-seed label-shuffle placebo is clean at steps 3 and 5 (largest "
     f"absolute mean DM {PLACEBO_MAX:.2f}, threshold {PLACEBO_THR:.0f}).",
     rule=False)

finish(fig, "F15_yelp_portability")
