"""F16 -- Portability to MAEC earnings calls: the published gain reproduced,
then tested against a ticker mean.

Draws Figure S16 of the technical supplement (Section S8). The figure supports
the statement that the audit transfers to earnings calls. On 3,443 MAEC calls
the published gain reproduces, but it becomes undetectable once the reference
is recalibrated and includes a ticker mean. None of the 24 cells passes Holm
correction, and the minimum detectable effects (MDE) run from 3.0% to 12.8%.

Panel (a) reproduces the published convention. For the TF-IDF ridge and
prompted Qwen3-32B it draws the pooled mean squared error of the raw
past-volatility baseline and of the text forecast at horizons of 3, 7, 15 and
30 trading days, with each pair's gain as a percentage of the raw baseline.
The counts are over the 12 year x horizon cells of the published design. The
bars pool its three annual test sets (2015, 2016 and 2017-18) with equal weight
per call. These test sets differ from the audit's test window (2017-05 to
2018-06) in period and level, so the bars are descriptive and enter no test.

Panel (b) draws the residual for all 24 primary-alignment cells (three text
models x four horizons x two references). The reference already contains a
recalibrated price forecast (AR or HAR) and a same-ticker expanding mean. Each
cell shows its relative MSE reduction, its 95% date-block bootstrap interval
and its own MDE as a grey band. A dagger marks the four cells whose within-date
swap check is not clean. The closing note reports the two cells whose interval
excludes zero although the Holm-corrected test does not reject, and the two
shifted-alignment cells in which prompted Qwen3-32B is significantly harmful.

Evidence files read (every plotted number comes from one of these):
  results/tables/maec_audit.md  -- the published-convention block (raw and
      text pooled MSE, the gain as a percentage of raw, the 12/12 and 4/12
      counts) and the dataset shape (test rows, call dates, tickers and
      validation rows)
  results/tables/maec_audit.csv -- arm, alignment, horizon, ref, stage,
      rel_pct, p_raw, p_holm, mde_ent_pct, boot_ci and the check flags

Two outputs of the MAEC build under results/second_domain are local files and
not part of the repository, so neither is read here. build_report.json records
the number of calls, which this script sets to 3,443 (the count stated in
configs/prereg_maec_audit.md) and uses only in the consistency check.
published_readings.json is the upstream source of the published-convention
block, and the audit table already carries every value the figure plots.

Loss convention. Panel (a) is in squared log-volatility units, the published
convention. Panel (b) is a relative reduction in MSE, as a percentage of the
reference's own MSE. This is the denominator and unit of the MDE, so the band
and the estimate share one axis. Every call carries equal weight. Inference
uses call-date-clustered Diebold-Mariano tests with Holm correction over each
model's eight cells. Nothing here is a QLIKE quantity, and nothing shares a
denominator with the SEC results.

What the figure does not show. The ticker-mean ratio in the audit table is
relative to an already recalibrated reference. It is not plotted, and it is not
a share of the published-convention gain in panel (a).
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from supp_style import (apply_style, finish, gate, note, BLUE, SKY, VERM,  # noqa: E402
                        VERM_TXT, GREEN, YELLOW, PURPLE, GREY, LIGHT, INK,
                        INK2, RULE, TAB, REPO)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# --------------------------------------------------------------- load evidence
MD = open(os.path.join(TAB, "maec_audit.md")).read()
CSV = pd.read_csv(os.path.join(TAB, "maec_audit.csv"))

# section 1: the published-convention block (raw vs text pooled MSE, % of raw)
PUB = pd.DataFrame(
    [(a, int(h), float(raw), float(txt), float(dpub), float(pct))
     for a, h, raw, txt, dpub, pct in re.findall(
         r"\| (tfidf|prompted_qwen) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| "
         r"([+\-][\d.]+) \| ([+\-][\d.]+)% \|", MD)],
    columns=["arm", "h", "raw_mse", "text_mse", "d_pub", "pct_of_raw"])
m = re.search(r"tfidf (\d+)/(\d+) cells", MD)
G1_TFIDF = (int(m.group(1)), int(m.group(2)))
m = re.search(r"prompted_qwen (\d+)/(\d+) \(pooled", MD)
G1_PROMPT = (int(m.group(1)), int(m.group(2)))
# the number of calls in the MAEC panel, as stated in
# configs/prereg_maec_audit.md (used only in the consistency check)
N_CALLS = 3443
m = re.search(r"n_test=(\d+), (\d+) call-date clusters, (\d+) entities, "
              r"n_val=(\d+)", MD)
N_TEST, N_CLUST, N_ENT, N_VAL = (int(g) for g in m.groups())

# section 2/3: the 24 primary identity-controlled residual cells
R5 = CSV[(CSV.alignment == "primary") & (CSV.stage == "row5")
         & (CSV.arm != "identity_probe")].copy()
ORDER = {"tfidf": 0, "qwen_emb": 1, "prompted_qwen": 2}
R5["ao"] = R5.arm.map(ORDER)
R5["ro"] = R5.ref.map({"r_ar": 0, "r_har": 1})
R5 = R5.sort_values(["ao", "horizon", "ro"]).reset_index(drop=True)
CI = R5.boot_ci.str.strip("[]").str.split(",", expand=True).astype(float)
R5["ci_lo"], R5["ci_hi"] = CI[0], CI[1]
R5["dirty"] = R5.gate.str.contains("G4b:dirty")
R5["inside_mde"] = R5.rel_pct.abs() <= R5.mde_ent_pct
R5["ci_excludes_zero"] = (R5.ci_lo > 0) | (R5.ci_hi < 0)

# section 7: the two shifted-alignment prompted cells that are significantly
# harmful, kept in frame rather than dropped
SH = CSV[(CSV.alignment == "shifted") & (CSV.stage == "row5")
         & (CSV.arm == "prompted_qwen") & (CSV.gate.str.startswith("neg_sig"))]

# ----------------------------------------------------------- consistency check
# The expected side of gate() is the only place a number is typed by hand. It
# stops the script if the results tables no longer hold the values that the
# supplement and the paper report.
gate(
    {
        "n_published_cells": 8,
        "tfidf_pct_of_raw": (53.1, 38.0, 32.8, 13.6),
        "prompt_pct_of_raw": (27.2, -28.6, -50.0, -72.4),
        "g1_tfidf": (12, 12), "g1_prompt": (4, 12),
        "n_primary_cells": 24, "n_clear_holm": 0, "n_inside_mde": 24,
        "mde_lo_hi": (2.97, 12.80), "n_dirty_gate": 4,
        "n_ci_excludes_zero": 2,
        "n_shifted_neg_sig": 2, "shifted_neg_sig_h": (15, 15),
        "n_calls": 3443, "panel_shape": (672, 143, 461, 333),
    },
    {
        "n_published_cells": int(len(PUB)),
        "tfidf_pct_of_raw": tuple(
            round(float(v), 1) for v in
            PUB[PUB.arm == "tfidf"].sort_values("h", key=lambda s:
                                                s.map({3: 0, 7: 1, 15: 2, 30: 3})
                                                ).pct_of_raw),
        "prompt_pct_of_raw": tuple(
            round(float(v), 1) for v in
            PUB[PUB.arm == "prompted_qwen"].sort_values(
                "h", key=lambda s: s.map({3: 0, 7: 1, 15: 2, 30: 3})).pct_of_raw),
        "g1_tfidf": G1_TFIDF, "g1_prompt": G1_PROMPT,
        "n_primary_cells": int(len(R5)),
        "n_clear_holm": int((R5.p_holm < .05).sum()),
        "n_inside_mde": int(R5.inside_mde.sum()),
        "mde_lo_hi": (round(float(R5.mde_ent_pct.min()), 2),
                      round(float(R5.mde_ent_pct.max()), 2)),
        "n_dirty_gate": int(R5.dirty.sum()),
        "n_ci_excludes_zero": int(R5.ci_excludes_zero.sum()),
        "n_shifted_neg_sig": int(len(SH)),
        "shifted_neg_sig_h": tuple(int(v) for v in SH.horizon),
        "n_calls": N_CALLS,
        "panel_shape": (N_TEST, N_CLUST, N_ENT, N_VAL),
    },
)

# ---------------------------------------------------------------- presentation
ARM_LABEL = {"tfidf": "TF–IDF ridge", "qwen_emb": "Qwen3-Embedding-8B ridge",
             "prompted_qwen": "prompted Qwen3-32B"}
ARM_COL = {"tfidf": BLUE, "qwen_emb": SKY, "prompted_qwen": PURPLE}
REF_LABEL = {"r_ar": "AR", "r_har": "HAR"}
HORIZONS = [3, 7, 15, 30]

apply_style(base_size=9)
# Vertical space is allocated top-down in inches so that no text block can drift
# into another, and every free-text line ends inside panel (b)'s frame so the
# finished canvas stays 6.4 in wide.
H = 8.55
fig = plt.figure(figsize=(6.4, H))


def frac(inches_from_top):
    return 1.0 - inches_from_top / H


# ------------------------------------------------------------- apparatus band
# The three note blocks state the basis of each panel rather than its finding,
# so they are set in recessive ink (INK2), with a hairline closing the panel
# above them. The panel letter hangs in the left gutter in primary ink, so a
# reader can find "(a)" without reading the sentence.
#
# Two geometric constraints shape this. The figure is included height-bound, so
# the page scales it by the ratio of the float cap to the content box: any block
# that grows downward or upward lowers every printed point size in the figure.
# Hence (i) the marker stays at 9 pt -- panel() sets 10 pt, which would buy a
# findable marker by shrinking all the other type -- and (ii) the marker hangs
# into the gutter left of the text rather than occupying a line of its own,
# which would cost a whole line of height.
X_MARK = 0.0145          # hanging panel marker, flush with panel (a)'s y-label
X_BODY = 0.0535          # apparatus prose, indented clear of the marker


def hairline(inches_from_top, x0=0.0140, x1=0.9845):
    """note()'s own hairline, placed at a measured height instead of a fixed one.

    note() offsets its rule a fixed distance above the text anchor; for the foot
    block that offset lands on panel (b)'s x-label, so the two rules are drawn
    here in note()'s colour and weight at heights measured from the rendered
    figure. Both ends sit inside content that is already present -- panel (a)'s
    y-label on the left, panel (b)'s frame on the right -- so the tight bounding
    box, and with it every printed point size, is unchanged.
    """
    fig.lines.append(Line2D([x0, x1], [frac(inches_from_top)] * 2,
                            transform=fig.transFigure, color=RULE,
                            linewidth=0.5, zorder=0.5))


def marker(letter, inches_from_top):
    """The panel letter, in primary ink, on the first baseline of its note."""
    return fig.text(X_MARK, frac(inches_from_top), f"({letter})", fontsize=9,
                    fontweight="bold", color=INK, ha="left", va="top")


# ------------------------- panel (a): the published-convention reproduction ---
axa = [fig.add_axes([0.090, frac(2.74), 0.375, 1.60 / H]),
       fig.add_axes([0.580, frac(2.74), 0.375, 1.60 / H])]
for k, arm in enumerate(("tfidf", "prompted_qwen")):
    ax = axa[k]
    sub = PUB[PUB.arm == arm].set_index("h")
    for i, h in enumerate(HORIZONS):
        ax.bar(i - 0.19, float(sub.loc[h, "raw_mse"]), width=0.34, color=GREY,
               zorder=3)
        ax.bar(i + 0.19, float(sub.loc[h, "text_mse"]), width=0.34,
               color=ARM_COL[arm], zorder=3)
        top = max(float(sub.loc[h, "raw_mse"]), float(sub.loc[h, "text_mse"]))
        # A signed gain label. A loss prints with the U+2212 minus sign.
        gain = f"{float(sub.loc[h, 'pct_of_raw']):+.1f}%".replace("-", "−")
        ax.annotate(gain, xy=(i, top),
                    xytext=(0, 3), textcoords="offset points", fontsize=9,
                    color=(GREEN if float(sub.loc[h, "pct_of_raw"]) > 0
                           else VERM_TXT),
                    ha="center", va="bottom")
    ax.set_xticks(range(len(HORIZONS)))
    ax.set_xticklabels([f"{h}" for h in HORIZONS], fontsize=9)
    ax.set_xlabel("horizon, trading days", fontsize=9)
    ax.set_ylim(0, 1.72)
    ax.set_xlim(-0.62, 3.62)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5])
if True:
    axa[0].set_ylabel("pooled MSE of log volatility", fontsize=9)
    axa[1].set_yticklabels([])
# Each sub-panel's headline is set in its own model's hue, the way panel (b)
# labels its three model blocks. That is the only thing binding a headline to
# the bars it counts, and it costs no geometry: colour, not size. The right
# headline names the model without "prompted", which the legend directly above
# carries, so that each headline ends inside its own axes.
axa[0].text(0.0, 1.045,
            f"TF–IDF ridge beats raw in {G1_TFIDF[0]} of {G1_TFIDF[1]} cells",
            transform=axa[0].transAxes, fontsize=9, fontweight="bold",
            color=ARM_COL["tfidf"], ha="left", va="bottom")
axa[1].text(0.0, 1.045,
            f"Qwen3-32B beats raw in {G1_PROMPT[0]} of {G1_PROMPT[1]} cells",
            transform=axa[1].transAxes, fontsize=9, fontweight="bold",
            color=ARM_COL["prompted_qwen"], ha="left", va="bottom")

fig.legend(handles=[
    Line2D([], [], ls="none", marker="s", ms=7, color=GREY,
           label="raw past-volatility baseline"),
    Line2D([], [], ls="none", marker="s", ms=7, color=BLUE,
           label="TF–IDF ridge"),
    Line2D([], [], ls="none", marker="s", ms=7, color=PURPLE,
           label="prompted Qwen3-32B")],
    loc="upper left", bbox_to_anchor=(0.022, frac(0.46)), ncol=3, fontsize=9,
    handletextpad=0.3, columnspacing=1.4, frameon=False)

marker("a", 0.06)
note(fig, X_BODY, frac(0.06),
     f"The published convention reproduced. Counts are over the "
     f"{G1_TFIDF[1]} year $\\times$ horizon cells.\n"
     f"The bars pool the three annual test sets of the published design, "
     f"with equal weight per call.",
     rule=False)

# --------------------- panel (b): the identity-controlled residual, 24 cells ---
axb = fig.add_axes([0.200, frac(7.52), 0.785, (7.52 - 3.96) / H])
rows, labels, y = [], [], 0.0
blocks = []
for arm in ("tfidf", "qwen_emb", "prompted_qwen"):
    if rows:
        y -= 0.9
    blocks.append((arm, y))
    for _, r in R5[R5.arm == arm].iterrows():
        rows.append((y, r))
        labels.append(f"$h$={int(r.horizon)}  {REF_LABEL[r.ref]}"
                      + ("$^{\\dagger}$" if bool(r.dirty) else ""))
        y -= 1.0

axb.axvline(0.0, lw=0.9, color=GREY, zorder=3)
for yy, r in rows:
    mde = float(r.mde_ent_pct)
    col = ARM_COL[r.arm]
    axb.add_patch(Rectangle((-mde, yy - 0.34), 2 * mde, 0.68, facecolor=LIGHT,
                            edgecolor="none", zorder=1))
    # MDE values sit in a fixed right-hand column, never beside the band, so
    # they cannot collide with a bootstrap whisker that runs past the band.
    # The MDE column is set in recessive ink, the same register as the grey
    # band it quantifies, so the coloured point and its whisker read as the
    # finding and the band as what the design can resolve.
    axb.text(13.4, yy, f"$\\pm${mde:.1f}", fontsize=9, color=INK2,
             ha="left", va="center", zorder=4)
    axb.plot([float(r.ci_lo), float(r.ci_hi)], [yy, yy], lw=1.2, color=col,
             zorder=4, solid_capstyle="butt")
    for xx in (float(r.ci_lo), float(r.ci_hi)):
        axb.plot([xx, xx], [yy - 0.22, yy + 0.22], lw=1.0, color=col, zorder=4)
    axb.plot([float(r.rel_pct)], [yy], marker="o", ms=5.0, mfc=col, mec=col,
             zorder=5)
    if bool(r.ci_excludes_zero):
        axb.plot([float(r.rel_pct)], [yy], marker="o", ms=10.0, mfc="none",
                 mec=VERM, mew=1.2, zorder=6)

axb.set_yticks([yy for yy, _ in rows])
axb.set_yticklabels(labels, fontsize=9)
axb.set_ylim(rows[-1][0] - 0.75, rows[0][0] + 1.25)
axb.set_xlim(-14.6, 17.2)
axb.set_xticks([-10, -5, 0, 5, 10])
axb.set_xlabel("relative MSE reduction over the recalibrated reference plus "
               "the ticker mean, %", fontsize=9)
axb.tick_params(axis="y", length=0)
for arm, yy in blocks:
    axb.text(-14.3, yy + 0.80, ARM_LABEL[arm], fontsize=9, fontweight="bold",
             color=ARM_COL[arm], ha="left", va="center")
axb.text(13.4, rows[0][0] + 0.80, "MDE", fontsize=9, color=INK2, ha="left",
         va="center")

# The hairline closes panel (a). The block below it belongs to panel (b), which
# is drawn under it, and it sits in white space above the "TF–IDF ridge" label,
# inside the bounding box, so it costs no height.
hairline(3.186)
marker("b", 3.24)
note(fig, X_BODY, frac(3.24),
     f"All {len(R5)} primary-alignment cells (3 text models $\\times$ 4 "
     f"horizons $\\times$ 2 references), with equal weight\n"
     f"per call. The grey band is each cell's own minimum detectable effect "
     f"(MDE), {float(R5.mde_ent_pct.min()):.1f}% to "
     f"{float(R5.mde_ent_pct.max()):.1f}%. Whiskers\n"
     f"are 95% date-block bootstrap intervals. Every residual lies inside its "
     f"band and {int((R5.p_holm < .05).sum())} of {len(R5)} pass Holm\n"
     f"correction, so a residual below the MDE is not ruled out. "
     f"$\\dagger$ Within-date swap check not clean "
     f"({int(R5.dirty.sum())} cells).",
     rule=False)

ring = R5[R5.ci_excludes_zero]
# The ringed cells disagree with the test only after Holm correction. One of
# the two rejects at the raw 5% level (p = .027) and is removed by the 8-cell
# correction, so the note prints both the raw and the Holm p-values.

def p_(v, nd=3):
    """Format a p-value the way the supplement's tables do (no leading zero)."""
    return f"{float(v):.{nd}f}".lstrip("0")


# The second hairline closes panel (b). The block below it carries no panel
# letter because it is figure-level: the empty marker gutter is what says so.
hairline(7.944)
note(fig, X_BODY, frac(7.98),
     f"In the {len(ring)} ringed cells the bootstrap interval excludes zero "
     f"but the Holm-corrected test does not reject\n"
     f"(raw $p$ = "
     + " and ".join(p_(v) for v in ring.p_raw)
     + ", Holm $p$ = "
     + " and ".join(p_(v) for v in ring.p_holm)
     + "). Prompted Qwen3-32B is negative at three of four\n"
       "horizons. In the shifted alignment its two $h$="
     + "/".join(str(int(v)) for v in sorted(set(SH.horizon)))
     + " cells are significantly harmful (Holm $p$ = "
     + " and ".join(p_(v) for v in SH.p_holm) + ").",
     rule=False)

finish(fig, "F16_maec_reproduce_reprice")
