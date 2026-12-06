"""Figure 2: Holm survivors against each reference, and the power of the rule.

The bars count Holm survivors among the 69 channel x model x horizon cells
against recalibrated HAR, the firm-identity reference and the five-model price
pool. The last slot counts the cells that pass all three references. Firm
identity and the price pool each nest recalibrated HAR but not each other.

The markers beside the last slot count cells in which a synthetic
firm-orthogonal signal, sized to improve test QLIKE over recalibrated HAR by
0.3, 0.5 or 1%, passes all three references.
  - Diamonds (test only): the signal is added to test forecasts and the
    weights fitted on validation stay frozen. This design cannot pass in the
    40 cells whose frozen firm or pool weight on the real text has the
    opposite sign to the HAR-stage weight.
  - Circles (learnable): the signal is also placed in validation and the
    references are refitted. This is a post hoc analysis with one noise draw.
The zero count therefore comes from a strict selection rule with stated power.

Sources (committed tables; the script aborts if a printed count drifts):
  results/tables/control_intersection_ensemble.csv
      seed-ensemble Holm survivors of 69: recalibrated HAR 38,
      firm identity 8, price pool 9, all three 0.
  results/tables/signal_injection_power.csv
      test-only design (all3_detect): 2 / 6 / 13 of 69 at 0.3 / 0.5 / 1%,
      and the 40 cells blocked by the sign of a frozen weight.
  results/tables/signal_injection_power_learnable.csv
      learnable design (all3_detect): 4 / 8 / 20 of 69, every run converged.

Output: results/figures/cascade_power.pdf and a 300-dpi preview PNG.
The figure is drawn at its printed size (2.385 x 1.40 in, 171.7 x 100.8 pt)
and included without scaling, so every label prints at 9 pt or more and every
stroke is at least 0.5 pt (grid 0.5 pt, all other lines 0.75 pt). Text is set
in TrueType (pdf.fonttype 42, never Type 3) and then converted to outlines
with ghostscript (-dNoOutputFonts), because the template requires the
CID/Identity-H fonts that matplotlib embeds to be outlined. The final PDF
therefore contains no fonts. Colours derive from the Okabe-Ito palette, the
two marker series differ in shape as well as colour, and every coloured label
has at least 4.5:1 contrast on white.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TAB = os.path.join(REPO, "results", "tables")
OUT = os.path.join(REPO, "results", "figures", "cascade_power.pdf")
LEVELS = (0.3, 0.5, 1.0)  # injected signal, % improvement over recalibrated HAR

# ---------------------------------------------------------------- load counts
ci = pd.read_csv(os.path.join(TAB, "control_intersection_ensemble.csv"))
n_cells = len(ci)
n_primary = int(ci.primary_holm.sum())      # 38
n_firm = int(ci.firm_holm.sum())            # 8
n_pool = int(ci.maximal_holm.sum())         # 9, five-model price pool
n_conj = int(ci.AND_full_holm.sum())        # 0, all three

# Test-only design: signal added to test forecasts, validation weights frozen.
sp = pd.read_csv(os.path.join(TAB, "signal_injection_power.csv"))
_t = sp.groupby("target_pct").all3_detect.sum()
test_only = {lvl: int(_t[lvl]) for lvl in LEVELS}                  # 2 / 6 / 13
# Blocked cells: the frozen firm (g_firm) or pool (g_star) weight on the real
# text has the opposite sign to the HAR-stage weight (g1).
_c = sp.drop_duplicates(["disc", "model", "h"])
n_blocked = int(((_c.g_firm / _c.g1 <= 0) | (_c.g_star / _c.g1 <= 0)).sum())  # 40

# Learnable design (post hoc, one noise draw): signal in validation and test,
# references refitted on validation.
ln = pd.read_csv(os.path.join(TAB, "signal_injection_power_learnable.csv"))
ln = ln[ln.target_pct.isin(LEVELS)]
_l = ln.groupby("target_pct").all3_detect.sum()
learnable = {lvl: int(_l[lvl]) for lvl in LEVELS}                  # 4 / 8 / 20

# ------------------------------------------ gates (counts printed in the paper)
expect = dict(n_cells=69, n_primary=38, n_firm=8, n_pool=9, n_conj=0,
              test_only={0.3: 2, 0.5: 6, 1.0: 13}, n_blocked=40,
              learnable={0.3: 4, 0.5: 8, 1.0: 20}, converged=True)
got = dict(n_cells=n_cells, n_primary=n_primary, n_firm=n_firm, n_pool=n_pool,
           n_conj=n_conj, test_only=test_only, n_blocked=n_blocked,
           learnable=learnable,
           converged=bool(sp.converged.all() and ln.converged.all()))
if got != expect:
    sys.exit(f"GATE FAIL — table counts drifted from paper: {got}")

# ------------------------------------------------------------------- palette
RAMP = ["#0072B2", "#3B8FC4", "#4796C8"]  # survivor bars, dark -> light as the
                                          # references strengthen (>= 3:1 on white)
TEST = "#A34700"   # test-only series, markers and text (6.1:1 on white)
LEARN = "#6A3D9A"  # learnable series, markers and text (7.7:1 on white)
INK = "#1A1A1A"    # count labels
TXT = "#333333"    # axis and legend text

FS = 9             # every label; the zero count is set larger for emphasis
LW = 0.75          # every stroke except the grid
LW_GRID = 0.5

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": FS,
    "axes.linewidth": LW,
    "xtick.major.width": LW,
    "ytick.major.width": LW,
    "lines.linewidth": LW,
    "pdf.fonttype": 42,   # TrueType, never Type 3 (outlined at the end)
    "ps.fonttype": 42,
})

W_IN, H_IN = 0.72 * 3.3125, 1.40   # printed size, 171.7 x 100.8 pt
fig, ax = plt.subplots(figsize=(W_IN, H_IN))

XS = [0, 1, 2, 2.9]                # last slot: all three (count 0, no bar)
ax.bar(XS[:3], [n_primary, n_firm, n_pool], width=0.6, color=RAMP,
       linewidth=0, zorder=3)
# label offsets are in points: one bar-label offset lifts "38" clear of the
# 40 grid line, and the zero count sits just above the axis
for x, v in zip(XS[:3], (n_primary, n_firm, n_pool)):
    ax.annotate(str(v), (x, v), xytext=(0, 5.2), textcoords="offset points",
                ha="center", va="baseline", fontsize=FS, fontweight="bold",
                color=INK)
ax.annotate(str(n_conj), (XS[3], 0), xytext=(0, 1.9),
            textcoords="offset points", ha="center", va="baseline",
            fontsize=11, fontweight="bold", color=INK)

# ---- injected-signal recovery beside the all-three slot --------------------
# one column per design, markers at 0.3 / 0.5 / 1%, the 1% count labelled
SERIES = ((3.30, test_only, "D", 13, TEST, "test only"),
          (3.66, learnable, "o", 16, LEARN, "learnable"))
for dx, counts, marker, size, col, _ in SERIES:
    ys = [counts[lvl] for lvl in LEVELS]
    ax.plot([dx, dx], [min(ys), max(ys)], lw=LW, color=col, zorder=4,
            solid_capstyle="butt")
    ax.scatter([dx] * len(ys), ys, marker=marker, s=size, facecolor="white",
               edgecolor=col, linewidth=LW, zorder=5)
    ax.annotate(str(max(ys)), (dx, max(ys)), xytext=(0, 4.4),
                textcoords="offset points", ha="center", va="baseline",
                fontsize=FS, color=col)

# legend block between the 20 and 40 grid lines, markers drawn as real glyphs
LX, LY, ROW_Y = 0.50, 38.3, (29.5, 23.1)
ax.text(LX, LY, "injected signal:", ha="left", va="top", fontsize=FS,
        color=TXT)
for y, (_, _, marker, size, col, label) in zip(ROW_Y, SERIES):
    ax.scatter([LX + 0.10], [y], marker=marker, s=size, facecolor="white",
               edgecolor=col, linewidth=LW, zorder=5)
    ax.text(LX + 0.25, y, label, ha="left", va="center", fontsize=FS,
            color=col)

# ------------------------------------------------------------------ cosmetics
ax.set_xlim(-0.55, 3.92)
ax.set_ylim(0, 46)
ax.set_yticks([0, 20, 40])
ax.set_ylabel("Holm survivors\n(of 69 cells)", fontsize=FS, color=TXT,
              linespacing=1.05)
ax.set_xticks(XS)
ax.set_xticklabels(["recalib.\nHAR", "firm\nidentity", "price\npool",
                    "all\nthree"], fontsize=FS, linespacing=1.0)
ax.tick_params(axis="x", length=0, pad=2)
ax.tick_params(axis="y", length=2.5, pad=1.5, labelsize=FS, colors=TXT)
ax.grid(axis="y", lw=LW_GRID, color="#DDDDDD")
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color("#595959")
ax.spines["bottom"].set_color("#333333")
fig.tight_layout(pad=0.15)

# ---------------------------------------------- gates (template compliance)
# every label sits inside the canvas (nothing hidden outside the crop) and
# prints at 9 pt or more
fig.canvas.draw()
_r = fig.canvas.get_renderer()
_labels = [t for t in (*ax.texts, ax.yaxis.label, *ax.get_xticklabels(),
                       *ax.get_yticklabels()) if t.get_visible() and t.get_text()]
for t in _labels:
    bb = t.get_window_extent(_r)
    if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > fig.bbox.x1 or bb.y1 > fig.bbox.y1:
        sys.exit(f"GATE FAIL — label {t.get_text()!r} falls outside the canvas")
    if t.get_fontsize() < 9:
        sys.exit(f"GATE FAIL — label {t.get_text()!r} is below 9 pt")

os.makedirs(os.path.dirname(OUT), exist_ok=True)

# ------------------------------------------- save + outline (zero-font PDF)
GS = next((g for g in (shutil.which("gs"), os.path.expanduser("~/.local/bin/gs"),
                       "/usr/local/bin/gs", "/opt/homebrew/bin/gs")
           if g and os.path.exists(g)), None)
if GS is None:
    sys.exit("GATE FAIL — ghostscript not found; cannot outline fonts "
             "(the committed figure must embed zero fonts)")

with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
    raw = tmp.name
try:
    fig.savefig(raw, metadata={"Creator": None, "Producer": None,
                               "CreationDate": None})
    # -dOmit* keep reruns byte-identical (no dates or document IDs)
    subprocess.run([GS, "-o", OUT, "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                    "-dOmitInfoDate", "-dOmitID", "-dOmitXMP",
                    "-dQUIET", "-dBATCH", "-dNOPAUSE", raw], check=True)
finally:
    os.unlink(raw)

fig.savefig(os.path.splitext(OUT)[0] + "_preview.png", dpi=300)
print(f"wrote {OUT} (fonts outlined via {GS})")
