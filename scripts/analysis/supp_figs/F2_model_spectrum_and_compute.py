"""F2 -- The model spectrum: standalone skill across representations, and
accuracy against training compute (Figure S2 of the technical supplement).

Panel (a) draws the standalone long-form (10-K/Q) test R^2 of the 15 text-only
models at h = 5, 10 and 20. Models trained with three seeds are drawn as the
seed mean with +-1 across-seed standard deviation, which shows why the audit
averages three seeds instead of relying on a single trained run. Below a rule,
the panel draws the five single price models that have a long-form R^2 record.

Panel (b) sets the same models, plus the five trained fusion models, against
their recorded training compute.

Evidence read at run time (no number is hardcoded outside the gate() call):
  results/tables/seed_aggregate.csv
      disclosure=long_form; columns model, horizon, n_seeds, r2_mean, r2_std.
      Supplies the 15 long-form text-only models and four price models
      (historical volatility, GARCH, EGARCH and ARIMA; one deterministic fit
      each).
  results/tables/compare_full_long_form_test.md
      Supplies the HAR-RV row of panel (a), R-squared 0.1694/0.1808/0.2640 at
      h = 5/10/20. This is HAR-RV with the smearing correction, a
      deterministic fit that is absent from seed_aggregate.csv. The table's
      HAR-RV QLIKE (0.5564/0.4618/0.2970) is read only for the gate, which
      checks it against cost_accuracy.csv.
  results/tables/cost_accuracy.csv
      model, block, gpu_hours_total, best_qlike, on_pareto_frontier.
  results/tables/cost_accuracy.md
      The GPU-hour totals line and the CPU wall-clock seconds.

Design notes
  * Inside the text block only the four classical text models are single
    fits. The price models are drawn in a separate block below a rule.
  * Nine rows of cost_accuracy.csv sit at gpu_hours_total = 0 (five price
    models and four classical text models).
  * The price block shows every price model with a long-form R^2 record.
    HAR-RV is the only one above zero at every horizon. These five are not
    the members of the five-model price pool (HAR-RV, SHAR, GARCH, EGARCH and
    ARIMA), because SHAR has no long-form R^2 record and historical volatility
    is not a pool member. The audit uses the price pool because SHAR beats
    HAR-RV under QLIKE, not because of the R^2 ordering drawn here.
  * Inside panel (b)'s zero-GPU band the horizontal coordinate carries no
    information, so the nine models are dodged into three columns by QLIKE
    rank. The band's tick reads 0 and the footnote says the spread is not a
    cost. The nine names stand in one column right of the markers, each at a
    height set by hand, so that no leader passes a neighbouring marker. EGARCH
    and TF-IDF ridge sit in the left column at almost the same QLIKE as a
    model in another column, so their names stand above or below their group
    rather than in marker order.
  * QLIKE in cost_accuracy.csv is the filing-weighted test mean in variance
    units (the evaluation squares volatility before computing QLIKE).
  * HAR-RV's row in panel (a) and its marker in panel (b) come from the same
    evaluation. The gate requires the compare table and cost_accuracy.csv to
    give HAR-RV the same QLIKE at all three horizons, so a stale HAR-RV row
    in either table stops the script.
  * The R^2 axis of panel (a) ends at 0.29, so HAR-RV's h = 20 marker (0.264)
    sits inside the frame. The automatic ticks then stop at 0.2, and no tick
    label overhangs the right margin.
  * The footnotes under both panels hold two lines each. The height left over
    goes to panel (a), whose 21 rows are the densest part of the figure.
  * Every label in the figure uses a readable model name (NAME below). The
    ring annotations of panel (b) are carried by the panel heading so that
    the plot area holds only markers and their names.
  * Concatenation fusion and gated fusion nearly coincide in panel (b). Both
    are named, one name above and one beside the shared position, and the
    supplement caption says that they coincide.
  * Right of the break the horizontal axis ends at the gutter that holds the
    names of the fine-tuned encoders. The dashed rule that marks this gutter
    stops below its lowest name, so it crosses none of the names placed
    beside their markers.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from supp_style import (BLUE, GREEN, GREY, LIGHT, PURPLE, REPO, SKY, TAB,  # noqa: E402,F401
                        VERM, VERM_TXT, YELLOW, apply_style, finish, gate)

# ------------------------------------------------------------------ evidence
seed_agg = pd.read_csv(os.path.join(TAB, "seed_aggregate.csv"))
lf = seed_agg[seed_agg.disclosure == "long_form"].copy()

TEXT_ARMS = ["B1_bow_ridge", "B2_tfidf_ridge", "B3_lm_linear", "B4_lm_features",
             "C1_bert_s1", "C1_bert_s2", "C2_finbert_s1", "C2_finbert_s2",
             "C2_finbert_s3", "C2_finbert_s4", "C3_roberta_s1", "C4_longformer",
             "C5_e5mistral", "C5_gteqwen2", "C5_qwen3"]
PRICE_FROM_AGG = ["A1_hv", "A3_garch", "A4_egarch", "A5_arima"]
HORIZONS = [5, 10, 20]

# readable name for every model the figure labels (the keys are table row ids)
NAME = {"A1_hv": "Historical volatility", "A2_har_rv": "HAR-RV",
        "A3_garch": "GARCH", "A4_egarch": "EGARCH", "A5_arima": "ARIMA",
        "B1_bow_ridge": "Bag-of-words ridge", "B2_tfidf_ridge": "TF\u2013IDF ridge",
        "B3_lm_linear": "Dictionary model",
        "B4_lm_features": "Dictionary + features",
        "C1_bert_s1": "BERT-base, truncation",
        "C1_bert_s2": "BERT-base, chunk averaging",
        "C2_finbert_s1": "FinBERT, truncation",
        "C2_finbert_s2": "FinBERT, chunk averaging",
        "C2_finbert_s3": "FinBERT, chunk attention",
        "C2_finbert_s4": "FinBERT, hierarchical",
        "C3_roberta_s1": "RoBERTa, truncation", "C4_longformer": "Longformer",
        "C5_e5mistral": "e5-Mistral-7B probe", "C5_gteqwen2": "gte-Qwen2-7B probe",
        "C5_qwen3": "Qwen3-Embedding-8B probe",
        "D1_concat_mlp": "Concatenation fusion", "D2_gated_fusion": "Gated fusion",
        "D3_e5mistral": "e5-Mistral-7B fusion", "D3_gteqwen2": "gte-Qwen2-7B fusion",
        "D3_qwen3": "Qwen3-Embedding-8B fusion"}

text = lf[lf.model.isin(TEXT_ARMS)].copy()
price = lf[lf.model.isin(PRICE_FROM_AGG)].copy()

# A2_har_rv is not in seed_aggregate.csv; read it out of the compare table.
cmp_path = os.path.join(TAB, "compare_full_long_form_test.md")
a2_fields = None
for line in open(cmp_path):
    if line.startswith("A2_har_rv"):
        a2_fields = line.split()
        break
if a2_fields is None or len(a2_fields) != 13:
    sys.exit("could not parse the A2_har_rv row of compare_full_long_form_test.md")
# column order in that table: mae 5/10/20, qlike 5/10/20, r2 5/10/20, rmse 5/10/20
A2_R2 = [float(a2_fields[7]), float(a2_fields[8]), float(a2_fields[9])]
A2_QLIKE_CMP = [float(a2_fields[4]), float(a2_fields[5]), float(a2_fields[6])]

cost = pd.read_csv(os.path.join(TAB, "cost_accuracy.csv"))
cost_md = open(os.path.join(TAB, "cost_accuracy.md")).read()
tot = re.search(r"all C runs = (\d+\.\d+); all D runs = (\d+\.\d+); C\+D = (\d+\.\d+)",
                cost_md)
if tot is None:
    sys.exit("could not parse the GPU-hour totals line of cost_accuracy.md")
GPU_C, GPU_D, GPU_TOT = (float(tot.group(1)), float(tot.group(2)), float(tot.group(3)))

cpu_sec = {}
in_cpu = False
for line in cost_md.splitlines():
    if line.startswith("### CPU baselines"):
        in_cpu = True
        continue
    if in_cpu and line.startswith("|"):
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 3 and re.match(r"^[AB]\d", cells[0]):
            cpu_sec[cells[0]] = float(cells[2])

pareto = cost[cost.on_pareto_frontier == "yes"]
c4 = cost[cost.model == "C4_longformer"].iloc[0]
a2_cost = cost[cost.model == "A2_har_rv"].iloc[0]

# --------------------------------------------------------------------- gates
gate(
    {"n_text_arms": 15,
     "n_text_cells": 45,
     "n_text_cells_negative_r2": 45,
     "text_best_r2_mean": -0.0149,
     "n_single_seed_text_arms": 4,
     "A2_r2": (0.1694, 0.1808, 0.2640),
     "A2_qlike_compare_table": (0.5564, 0.4618, 0.2970),
     "A2_qlike_cost_table": (0.5564, 0.4618, 0.2970),
     "n_cost_rows": 25,
     "n_zero_gpu_rows": 9,
     "n_pareto": 1,
     "pareto_model": "A3_garch",
     "pareto_gpu_h": 0.0,
     "pareto_qlike": 0.2686,
     "c4_gpu_h": 254.715,
     "c4_qlike": 0.6051,
     "gpu_C_D_total": (566.7, 23.6, 590.4),
     "cpu_seconds_A2_A3_A5_B2": (3.9, 212.1, 2862.6, 4474.1)},
    {"n_text_arms": int(text.model.nunique()),
     "n_text_cells": int(len(text)),
     "n_text_cells_negative_r2": int((text.r2_mean < 0).sum()),
     "text_best_r2_mean": round(float(text.r2_mean.max()), 4),
     "n_single_seed_text_arms": int((text.groupby("model").n_seeds.max() == 1).sum()),
     "A2_r2": tuple(round(v, 4) for v in A2_R2),
     "A2_qlike_compare_table": tuple(round(v, 4) for v in A2_QLIKE_CMP),
     "A2_qlike_cost_table": tuple(round(float(a2_cost[f"qlike_long_form_h{h}"]), 4)
                                  for h in HORIZONS),
     "n_cost_rows": int(len(cost)),
     "n_zero_gpu_rows": int((cost.gpu_hours_total == 0).sum()),
     "n_pareto": int(len(pareto)),
     "pareto_model": str(pareto.iloc[0].model),
     "pareto_gpu_h": float(pareto.iloc[0].gpu_hours_total),
     "pareto_qlike": float(pareto.iloc[0].best_qlike),
     "c4_gpu_h": float(c4.gpu_hours_total),
     "c4_qlike": float(c4.best_qlike),
     "gpu_C_D_total": (GPU_C, GPU_D, GPU_TOT),
     "cpu_seconds_A2_A3_A5_B2": (cpu_sec["A2_har_rv"], cpu_sec["A3_garch"],
                                 cpu_sec["A5_arima"], cpu_sec["B2_tfidf_ridge"])},
)


# --------------------------------------------------------------- label helper
# Leaders are drawn darker than the LIGHT gridlines, so that a short leader
# still reads as a leader and a leader that runs along a gridline stays visible.
LEADER = "#A6A6A6"


def spread_labels(ax, pts, side="r", pad_px=8.0, bias_px=0.0, fontsize=9,
                  colour=GREY):
    """Place model names beside their markers, de-collided in display space.

    pts: iterable of (x_data, y_data, text). Labels keep their vertical order,
    are pushed apart to at least one line-height, re-centred on the group and
    then shifted by bias_px. A hairline leader joins the near end of each label
    to its marker.
    """
    fig = ax.figure
    fig.canvas.draw()
    tr = ax.transData
    inv = tr.inverted()
    disp = sorted(((tr.transform((x, y)), t) for x, y, t in pts),
                  key=lambda d: d[0][1])
    gap = fontsize * 1.45 * fig.dpi / 72.0
    ys, cur = [], -1e18
    for (px, py), _ in disp:
        cur = max(py, cur + gap)
        ys.append(cur)
    shift = (sum(d[0][1] for d in disp) - sum(ys)) / len(ys) + bias_px
    ys = [y + shift for y in ys]
    for ((px, py), t), ly in zip(disp, ys):
        lx = px + pad_px if side == "r" else px - pad_px
        ax.annotate(t, xy=inv.transform((px, py)), xytext=inv.transform((lx, ly)),
                    fontsize=fontsize, color=colour, va="center", zorder=2.5,
                    ha="left" if side == "r" else "right",
                    arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.6,
                                    shrinkA=1.5, shrinkB=3.0,
                                    relpos=(0.0, 0.5) if side == "r" else (1.0, 0.5)))


def spread_labels_gutter(ax, pts, x_anchor, fontsize=9, colour=GREY):
    """Name every point in a y-ordered column at x_anchor, with hairline leaders
    that meet each label at its left end.

    Used where the markers cluster too tightly for beside-the-point labels; the
    column preserves the vertical order of the markers, so a leader identifies
    its own point unambiguously.
    """
    fig = ax.figure
    fig.canvas.draw()
    tr = ax.transData
    inv = tr.inverted()
    disp = sorted(((tr.transform((x, y)), t) for x, y, t in pts),
                  key=lambda d: d[0][1])
    gap = fontsize * 1.42 * fig.dpi / 72.0
    ys, cur = [], -1e18
    for (px, py), _ in disp:
        cur = max(py, cur + gap)
        ys.append(cur)
    shift = (sum(d[0][1] for d in disp) - sum(ys)) / len(ys)
    ys = [y + shift for y in ys]
    lo_lim, hi_lim = ax.transData.transform((x_anchor, ax.get_ylim()[0]))[1], \
        ax.transData.transform((x_anchor, ax.get_ylim()[1]))[1]
    over = max(0.0, max(ys) - (hi_lim - gap * 0.4))
    ys = [y - over for y in ys]
    under = max(0.0, (lo_lim + gap * 0.4) - min(ys))
    ys = [y + under for y in ys]
    for ((px, py), t), ly in zip(disp, ys):
        ax.annotate(t, xy=inv.transform((px, py)),
                    xytext=(x_anchor, inv.transform((px, ly))[1]),
                    fontsize=fontsize, color=colour, va="center", ha="left",
                    zorder=2.5,
                    arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.6,
                                    shrinkA=1.5, shrinkB=3.0, relpos=(0.0, 0.5)))


def column_labels(ax, pts, x_anchor, fontsize=9, colour=GREY):
    """Name points in a column at x_anchor, each at a height set by hand.

    pts: iterable of (x_data, y_data, text, dy_pt). The centre line of a label
    sits dy_pt points above its marker (below for a negative value). Used for
    the dodged zero-GPU band, where a leader from the left column has to pass
    the other two columns: the heights keep every leader clear of every marker
    but its own, which an automatic marker-order column cannot guarantee.
    """
    fig = ax.figure
    fig.canvas.draw()
    tr = ax.transData
    inv = tr.inverted()
    for x, y, t, dy in pts:
        px, py = tr.transform((x, y))
        ly = inv.transform((px, py + dy * fig.dpi / 72.0))[1]
        ax.annotate(t, xy=(x, y), xytext=(x_anchor, ly), fontsize=fontsize,
                    color=colour, va="center", ha="left", zorder=2.5,
                    arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.6,
                                    shrinkA=1.5, shrinkB=3.0, relpos=(0.0, 0.5)))


def label_at(ax, x, y, text, dx, dy, ha="left", fontsize=9, colour=GREY):
    """Name one point, with the label's anchor (dx, dy) points from the marker.

    ha="left" anchors the label at its left end and ha="right" at its right
    end. The leader meets the label at that anchor.
    """
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=fontsize, color=colour, va="center", ha=ha, zorder=2.5,
                arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.6,
                                shrinkA=1.5, shrinkB=3.0,
                                relpos=(0.0, 0.5) if ha == "left" else (1.0, 0.5)))


# ------------------------------------------------------------------ plotting
apply_style()
fig = plt.figure(figsize=(6.4, 9.0))
gs_a = fig.add_gridspec(1, 1, left=0.27, right=0.988, top=0.935, bottom=0.582)
gs_b = fig.add_gridspec(1, 2, left=0.105, right=0.988, top=0.407, bottom=0.134,
                        width_ratios=[1.76, 3.78], wspace=0.04)
ax_a = fig.add_subplot(gs_a[0])

H_STYLE = {5: (BLUE, "o", "$h$ = 5"),
           10: (YELLOW, "^", "$h$ = 10"),
           20: (PURPLE, "s", "$h$ = 20")}
OFFSET = {5: -0.22, 10: 0.0, 20: 0.22}

order = (text.groupby("model").r2_mean.mean().sort_values(ascending=False)
         .index.tolist())
ypos = {m: i for i, m in enumerate(order)}
XLO, XHI = -0.53, 0.29


def draw_rows(models, ypos_map):
    for m in models:
        sub = text if m in TEXT_ARMS else price
        rows = sub[sub.model == m]
        for h in HORIZONS:
            r = rows[rows.horizon == h]
            if r.empty:
                continue
            r = r.iloc[0]
            col, mk, _ = H_STYLE[h]
            y = ypos_map[m] + OFFSET[h]
            if int(r.n_seeds) > 1:
                ax_a.errorbar(r.r2_mean, y, xerr=r.r2_std, fmt=mk, ms=3.9,
                              color=col, ecolor=col, elinewidth=0.8, capsize=1.8,
                              mec=col, mew=0.8, zorder=3)
            elif r.r2_mean < XLO:   # off-scale: the value is printed below the row
                ax_a.plot(XLO + 0.007, y, marker="<", ms=4.6, color=col,
                          mfc="white", mew=1.0, zorder=3)
            else:
                ax_a.plot(r.r2_mean, y, marker=mk, ms=4.1, color=col, mfc="white",
                          mew=1.0, zorder=3)


draw_rows(order, ypos)

# --- price block: the five single price models with a long-form R^2 record
ref_order = ["A2_har_rv", "A5_arima", "A3_garch", "A4_egarch", "A1_hv"]
GAP = 1.5
ref_y = {m: len(order) - 1 + GAP + i for i, m in enumerate(ref_order)}
for h, r2 in zip(HORIZONS, A2_R2):
    col, mk, _ = H_STYLE[h]
    ax_a.plot(r2, ref_y["A2_har_rv"] + OFFSET[h], marker=mk, ms=4.1, color=col,
              mfc="white", mew=1.0, zorder=3)
draw_rows(["A5_arima", "A3_garch", "A4_egarch", "A1_hv"], ref_y)

ax_a.axvline(0.0, color=GREY, lw=1.0, zorder=2)
ax_a.axhline(len(order) - 1 + GAP / 2, color=LIGHT, lw=0.8, zorder=1)

ax_a.set_yticks([ypos[m] for m in order] + [ref_y[m] for m in ref_order])
ax_a.set_yticklabels([NAME[m] for m in order + ref_order])
ax_a.set_ylim(len(order) - 1 + GAP + len(ref_order) + 1.05, -0.65)
ax_a.set_xlim(XLO, XHI)
ax_a.set_xlabel("long-form test $R^2$   (0 = predicting the sample mean)")
ax_a.tick_params(axis="y", length=0)

# historical volatility's off-scale values, at the two significant figures the
# supplement text uses for the price rows
a1 = price[price.model == "A1_hv"].set_index("horizon").r2_mean
a1_txt = {h: f"{a1[h]:.2g}".replace("-", "\u2212") for h in (5, 10)}
ax_a.text(XLO + 0.020, ref_y["A1_hv"] + 1.30,
          f"{NAME['A1_hv']} at $h$ = 5 and 10: {a1_txt[5]} and {a1_txt[10]}",
          fontsize=9, color=VERM_TXT, va="center", ha="left")
ax_a.text(XHI - 0.005, ref_y["A2_har_rv"] - 0.90, "five single price models",
          fontsize=9, color=GREY, ha="right", va="bottom", style="italic")

leg_h = [plt.Line2D([], [], color=H_STYLE[h][0], marker=H_STYLE[h][1], ls="none",
                    ms=4.1, label=H_STYLE[h][2]) for h in HORIZONS]
leg_h += [plt.Line2D([], [], color=GREY, marker="o", ls="none", ms=4.1,
                     label="3 seeds: mean $\\pm$ 1 s.d."),
          plt.Line2D([], [], color=GREY, marker="o", ls="none", ms=4.1, mfc="white",
                     mew=1.0, label="single deterministic fit")]
ax_a.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.32, -0.103),
            ncol=5, fontsize=9, handletextpad=0.35, columnspacing=1.1,
            borderpad=0.2)

fig.text(0.012, 0.992,
         "(a)  Standalone long-form test $R^2$. None of the 15 text-only models "
         "is above zero at any horizon.\n"
         "Only HAR-RV is above zero at every horizon.",
         fontsize=9, color=GREY, ha="left", va="top", linespacing=1.4)

fig.text(0.012, 0.520,
         "Below the rule are the five single price models with a long-form $R^2$ "
         "record. The price pool, which uses SHAR\n"
         "in place of historical volatility, is not drawn.",
         fontsize=9, color=GREY, ha="left", va="top", linespacing=1.4)

# ------------------------------------------------------------------- panel b
ax_b0 = fig.add_subplot(gs_b[0])
ax_b1 = fig.add_subplot(gs_b[1], sharey=ax_b0)

BLOCK = {"A": (GREY, "o"), "B": (YELLOW, "s"), "C": (VERM, "^"), "D": (BLUE, "D")}
BLOCK_LABEL = {"A": "price models", "B": "classical text models",
               "C": "neural text models", "D": "fusion models"}
zero = (cost[cost.gpu_hours_total == 0].sort_values("best_qlike")
        .reset_index(drop=True))
nz = cost[cost.gpu_hours_total > 0].sort_values("gpu_hours_total")

# Inside the zero-GPU band the horizontal coordinate carries no information --
# every one of these nine models is at 0 GPU-hours -- and seven of them lie
# within one marker width (4.8 pt) of a neighbour on the log QLIKE axis, so
# drawing them on one vertical merges nine models into four blobs and leaves
# the Pareto ring ambiguous. The rows are therefore dodged into three columns
# by QLIKE rank, which guarantees that any two vertically adjacent models sit
# in different columns. The band's tick label reads "0" and the footnote states
# that the spread only keeps the markers apart and is not a cost.
DODGE = (0.0, 0.30, 0.60)
zero["x_dodge"] = [DODGE[i % len(DODGE)] for i in range(len(zero))]

for _, r in zero.iterrows():
    col, mk = BLOCK[r.block]
    ax_b0.plot(r.x_dodge, r.best_qlike, marker=mk, ms=4.8, color=col, mfc=col,
               mec="white", mew=0.6, zorder=3)
for _, r in nz.iterrows():
    col, mk = BLOCK[r.block]
    ax_b1.plot(r.gpu_hours_total, r.best_qlike, marker=mk, ms=4.8, color=col,
               mfc=col, mec="white", mew=0.6, zorder=3)

ax_b1.set_xscale("log")
ax_b1.set_xlim(0.11, 2.5e5)
ax_b1.set_xticks([0.2, 1, 10, 100])
ax_b1.set_xticklabels(["0.2", "1", "10", "100"])
GUT = 420.0                     # model names live in a gutter right of the data
# The axis line and its ticks end at the gutter, so the space that holds the
# names does not read as more of the compute axis.
ax_b1.spines["bottom"].set_bounds(0.11, GUT)
ax_b1.set_xticks([m * 10.0 ** e for e in (-1, 0, 1, 2) for m in range(2, 10)
                  if m * 10.0 ** e < GUT], minor=True)
ax_b1.tick_params(axis="x", which="minor", labelbottom=False)
# The dashed gutter rule runs from just below the gutter's lowest name to the
# top, so it crosses none of the names placed beside their markers lower down.
ax_b1.plot([GUT, GUT], [0.42, 1.12], color=LIGHT, lw=0.7, ls=(0, (2, 2)),
           zorder=1)
ax_b0.set_xlim(-0.35, 2.55)
ax_b0.set_xticks([DODGE[1]])
ax_b0.set_xticklabels(["0"])
ax_b0.set_yscale("log")
ax_b0.set_ylim(0.235, 1.12)
ax_b0.set_yticks([0.25, 0.35, 0.5, 0.7, 1.0])
ax_b0.set_yticklabels(["0.25", "0.35", "0.50", "0.70", "1.00"])
ax_b0.minorticks_off()
ax_b0.set_ylabel("best long-form test QLIKE\n(log scale, lower is better)",
                 fontsize=9)
ax_b1.tick_params(axis="y", length=0, labelleft=False)
ax_b1.spines["left"].set_visible(False)
for ax in (ax_b0, ax_b1):
    ax.grid(axis="y", color=LIGHT, lw=0.5, zorder=0)

# Zero-GPU band: height of each name relative to its marker, in points. Names
# follow marker order except two. EGARCH (left column) sits just below
# historical volatility (middle column), so a leader to a name kept in order
# would cut through that marker. EGARCH is named above the group instead.
# TF-IDF ridge (left column) lies between the two dictionary models (middle
# and right columns) and is named below its group for the same reason.
ZERO_DY = {"A3_garch": -10.0, "A5_arima": 1.0, "A2_har_rv": 4.6,
           "A1_hv": 8.5, "A4_egarch": 24.0,
           "B2_tfidf_ridge": -15.0, "B3_lm_linear": 1.0,
           "B4_lm_features": 9.0, "B1_bow_ridge": -6.0}
column_labels(ax_b0, [(r.x_dodge, r.best_qlike, NAME[r.model], ZERO_DY[r.model])
                      for _, r in zero.iterrows()], x_anchor=0.75)
# The eight fine-tuned encoders above QLIKE 0.5 crowd together, so they are
# named in the gutter in marker order. The eight models below are named beside
# their markers. The three frozen-embedding fusions share one column of names
# below their markers. The other five names are placed one by one, as offsets
# in points from the marker, so that no name or leader crosses a neighbouring
# marker. The Qwen3-Embedding-8B probe lies just left of the gte-Qwen2-7B probe,
# so its name starts left of its marker and its leader rises to it. Concatenation
# fusion is named above the position it shares with gated fusion.
spread_labels_gutter(ax_b1, [(r.gpu_hours_total, r.best_qlike, NAME[r.model])
                             for _, r in nz[nz.best_qlike >= 0.5].iterrows()],
                     x_anchor=GUT * 1.12)
spread_labels(ax_b1, [(r.gpu_hours_total, r.best_qlike, NAME[r.model])
                      for _, r in nz[nz.gpu_hours_total < 1].iterrows()],
              side="r", pad_px=70, bias_px=-47.0)
for m, dx, dy, ha in (("C5_qwen3", -12.0, -13.0, "left"),
                      ("C5_gteqwen2", 5.0, -0.5, "left"),
                      ("C5_e5mistral", -4.5, 1.5, "right"),
                      ("D1_concat_mlp", -3.0, 21.0, "right"),
                      ("D2_gated_fusion", 5.0, 2.5, "left")):
    r = nz[nz.model == m].iloc[0]
    label_at(ax_b1, r.gpu_hours_total, r.best_qlike, NAME[m], dx, dy, ha=ha)

p = pareto.iloc[0]
p_x = float(zero.loc[zero.model == p.model, "x_dodge"].iloc[0])
ax_b0.plot(p_x, p.best_qlike, marker="o", ms=10.5, mfc="none", mec=GREEN, mew=1.2,
           zorder=5)
ax_b1.plot(c4.gpu_hours_total, c4.best_qlike, marker="o", ms=10.5, mfc="none",
           mec=VERM_TXT, mew=1.2, zorder=4)

leg_b = [plt.Line2D([], [], color=BLOCK[b][0], marker=BLOCK[b][1], ls="none", ms=4.8,
                    mec="white", mew=0.6, label=BLOCK_LABEL[b]) for b in "ABCD"]
fig.legend(handles=leg_b, loc="lower center", ncol=4, fontsize=9,
           columnspacing=1.6, handletextpad=0.4, bbox_to_anchor=(0.55, 0.061))

fig.text(0.012, 0.476,
         "(b)  Accuracy against training compute. "
         f"{NAME[p.model]} (ringed green) is the only model on the Pareto frontier.\n"
         f"{NAME[c4.model]} (ringed orange) has the largest budget, "
         f"{c4.gpu_hours_total:.0f} GPU-hours, and reaches a QLIKE of "
         f"{c4.best_qlike:.3f}.\n"
         f"Training used {GPU_TOT:.0f} GPU-hours, {GPU_C:.0f} for "
         "encoders and embedding probes. Prompted inference is not counted.",
         fontsize=9, color=GREY, ha="left", va="top", linespacing=1.4)

fig.text(0.105, 0.105,
         "total training GPU-hours over each model's runs (log scale right of "
         "the break)",
         fontsize=9, color=GREY, ha="left", va="top")
fig.text(0.012, 0.051,
         "The nine models without GPU use, five price and four classical text "
         "models, are spread over three columns\n"
         "only to keep the markers apart. Their CPU time over the three disclosure "
         f"sets ranges from about {cpu_sec['A1_hv']:.0f} s to "
         f"{round(cpu_sec['B2_tfidf_ridge'], -2):,.0f} s.",
         fontsize=9, color=GREY, ha="left", va="top", linespacing=1.4)

finish(fig, "F2_model_spectrum_and_compute", tight=False)
