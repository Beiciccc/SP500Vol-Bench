"""F12 -- The health screen's two terms: modal share (forecasts only), QLIKE (realised labels).

Panel (a) puts the screen's two terms in one plane: the share of a run's
forecasts on its modal two-decimal value (threshold 60%), which uses the
forecasts only, against the standalone variance-unit QLIKE of the same
forecasts (threshold 4), which uses the realised labels (test labels in full
runs, validation labels in the Gemma-3-27B pilot).  Panel (b) plots the
filing-weighted gains over recalibrated HAR on the same x-axis, so a reader can
see which gains each verdict keeps or discards.  A separate lower band carries
the Yi-1.5-34B 10-K/Q rows, truncated at 4K tokens, on their own scale.

Sources (every plotted number is read from these files at run time, and the
only numbers typed in this script are the expected values of the evidence check)
--------------------------------------------------------------------------------
* results/tables/crossfamily_llama70.csv
    disc, family, h, rel_har, qlike_var, mode_share_pct, parse_fail_rate,
    clipped_rate, flag        -- Qwen3-32B (both channels), Yi-1.5-34B (both
                                 channels), Phi-4-14B, Llama-3.1-70B-AWQ
* results/tables/crossfamily_gemma27.csv
    same columns              -- Mistral-Small-24B and Gemma-3-27B, bf16 and
                                 3-run-ensemble rows, plus the 70B ens3 rows
                                 whose health columns are NaN
* results/tables/crossfamily_mistral24.csv
    read only to assert that the Mistral and 70B rows agree row-for-row with
    crossfamily_gemma27.csv, so the union of the cross-family tables is
    unambiguous
* results/tables/crossfamily_standalone.csv
    context_flag              -- 4K-TRUNCATED (Yi long-form), PARTIAL(4K)
                                 (Yi combined)
* results/tables/crossfamily_gemma27_pilot.json
    JSON keys "gate" (the screen's threshold formula), "healthy" (the pilot
    verdict), max_qlike_var, max_mode_share_pct, n_docs, split
    The file also holds model_path_resolved (model id and snapshot), which is
    never read into any plotted or printed string.

Claims supported (the paper's Robustness and Portability section, supplement S2)
--------------------------------------------------------------------------------
A run fails the screen if, at any of its three horizons, at least 60% of its
forecasts share one 2-decimal value (the modal-share term, which uses the
forecasts only) or its mean variance-unit QLIKE reaches 4 (the QLIKE term, which
uses realised labels).  Four of the five cross-family probes fail.  On 8-Ks the
modal-share term alone decides every probe verdict: the four failing probes
exceed 70% modal share while Qwen3-32B and Llama-3.1-70B stay at 40--51%.  The
modal-share term discards the largest positive probe reading (Gemma-3-27B,
+2.97% filing-weighted over recalibrated HAR at h=20, three-run average).

Scope: the threshold axis in (a) is variance-unit QLIKE (a standalone
diagnostic) while the gain axis in (b) is filing-weighted volatility-unit
relative QLIKE against recalibrated HAR; the two conventions are labelled
separately and are never mixed on one axis.

Layout
------
finish() writes with bbox_inches="tight", so the PDF page is the bounding box of
the content.  A label that runs past the axes' right edge or left of the
flush-left text edge widens the page and scales every glyph down when the
figure is included at a fixed width, so every callout and note is kept inside
that horizontal extent.  Panel titles and data labels take primary ink (INK);
the three note blocks and the in-axes key take secondary ink (INK2).  Font
weight is not used, because the Helvetica face resolved here renders every
weight identically (see the note at panel (a)'s title).  The five in-axes
callouts go through annot(), which keeps them legible where they lie over data.
"""
import json
import os
import re
import sys
import textwrap

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from supp_style import (BLUE, GREEN, GREY, INK, INK2, LIGHT, PURPLE, REPO, SKY,
                        TAB, VERM, VERM_TXT, YELLOW, annot, apply_style, finish,
                        gate, note)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import NullFormatter
from matplotlib.transforms import offset_copy

W, H = 6.5, 8.80                      # canvas inches (portrait supplement page)

# Text colour for the three Gemma-3-27B callouts.  SKY is Gemma's MARK colour and
# measures 2.3:1 on white (2.1:1 on the shaded-quadrant tint), under the 4.5:1
# that text of any size needs.  A darker sky blue clears 4.5:1 only by landing on
# Qwen3-32B's BLUE, so the callouts take primary ink (11:1).  Gemma's identity
# stays on the SKY markers, the SKY arrow and the family name in the text.
GEM_TXT = INK


def rect(x, y, w, h):
    """Axes rectangle from inches (origin bottom-left) to figure fractions."""
    return [x / W, y / H, w / W, h / H]


def para(text, width):
    """Wrap a multi-paragraph string, keeping the blank line between paras."""
    return "\n\n".join("\n".join(textwrap.wrap(p, width))
                       for p in text.split("\n\n"))


# ----------------------------------------------------------------- evidence
l70 = pd.read_csv(os.path.join(TAB, "crossfamily_llama70.csv"))
gem = pd.read_csv(os.path.join(TAB, "crossfamily_gemma27.csv"))
mis = pd.read_csv(os.path.join(TAB, "crossfamily_mistral24.csv"))
std = pd.read_csv(os.path.join(TAB, "crossfamily_standalone.csv"))
with open(os.path.join(TAB, "crossfamily_gemma27_pilot.json")) as fh:
    pilot = json.load(fh)

# the figure uses the union of the three cross-family tables.  The Mistral and
# 70B rows are duplicated across gemma27.csv and mistral24.csv, so assert they
# agree rather than choosing arbitrarily between them
_key = ["disc", "family", "h"]
_shared = sorted(set(gem.family) & set(mis.family))
_a = gem[gem.family.isin(_shared)].sort_values(_key).reset_index(drop=True)
_b = mis[mis.family.isin(_shared)].sort_values(_key).reset_index(drop=True)
for _c in ("rel_har", "qlike_var", "mode_share_pct"):
    assert np.allclose(_a[_c].to_numpy(dtype=float),
                       _b[_c].to_numpy(dtype=float),
                       rtol=1e-12, equal_nan=True), f"union disagrees on {_c}"


def rows(df, family, disc):
    s = df[(df.family == family) & (df.disc == disc)].sort_values("h")
    assert len(s) == 3, f"{family}/{disc}: expected 3 horizons, got {len(s)}"
    return s


# panel (a): single-pass runs only -- these are the rows that carry the full
# set of health statistics (variance-unit QLIKE, modal share, parse-fail and
# clipped rate).  The Gemma-3-27B pilot was also a single pass, so the arrow
# below compares like with like.
HEALTH = [
    # key, label, colour, marker, frame (df), family tag, channel, hollow?
    ("qwen_ed", "Qwen3-32B", BLUE, "*", l70, "qwen3_32b", "event_driven", False),
    ("qwen_lf", "Qwen3-32B", BLUE, "*", l70, "qwen3_32b", "long_form", True),
    ("l70_ed", "Llama-3.1-70B", GREEN, "o", l70, "llama70_awq", "event_driven", False),
    ("yi_ed", "Yi-1.5-34B", VERM, "s", l70, "yi_34b", "event_driven", False),
    ("yi_lf", "Yi-1.5-34B", VERM, "s", l70, "yi_34b", "long_form", True),
    ("phi_ed", "Phi-4-14B", YELLOW, "^", l70, "phi4_14b", "event_driven", False),
    ("mis_ed", "Mistral-Small-24B", PURPLE, "v", gem, "mistral24_bf16",
     "event_driven", False),
    ("gem_ed", "Gemma-3-27B", SKY, "D", gem, "gemma27_bf16", "event_driven", False),
]
health = {}
for key, lab, col, mk, df, fam, disc, hollow in HEALTH:
    s = rows(df, fam, disc)
    health[key] = dict(label=lab, colour=col, marker=mk, hollow=hollow,
                       x=s.mode_share_pct.to_numpy(dtype=float),
                       y=s.qlike_var.to_numpy(dtype=float),
                       h=s.h.to_numpy(dtype=int))

# The two thresholds are PARSED out of the screen's formula as the pilot JSON
# states it, so they have a source outside this script and a silent edit of
# either number here cannot pass the evidence check below.
_gate_str = str(pilot["gate"])
_m_q = re.search(r"QLIKE\s*<\s*([0-9.]+)", _gate_str)
_m_m = re.search(r"modal share[^<]*<\s*([0-9.]+)\s*%", _gate_str)
assert _m_q and _m_m, "pilot JSON no longer states the screen's threshold formula"
GATE_QLIKE = float(_m_q.group(1))
GATE_MODE = float(_m_m.group(1))
for k, d in health.items():
    d["pass"] = bool(d["x"].max() < GATE_MODE and d["y"].max() < GATE_QLIKE)

# the 70B's three-run average rows carry no health statistics at all, so they
# cannot be placed in panel (a)
ens70 = gem[gem.family == "llama70_awq_ens3"]
ens70_health_missing = bool(ens70[["qlike_var", "mode_share_pct",
                                   "parse_fail_rate", "clipped_rate"]]
                            .isna().all().all())

# how far the three-run averages of Mistral and Gemma sit from their single-pass
# rows, so the last note can state what the single-run choice in panel (a) costs
ens_drift_mode, ens_drift_qlike = 0.0, 0.0
for single, ens in (("mistral24_bf16", "mistral24_ens3"),
                    ("gemma27_bf16", "gemma27_ens3")):
    a, b = rows(gem, single, "event_driven"), rows(gem, ens, "event_driven")
    ens_drift_mode = max(ens_drift_mode,
                         float(np.abs(a.mode_share_pct.to_numpy()
                                      - b.mode_share_pct.to_numpy()).max()))
    ens_drift_qlike = max(ens_drift_qlike,
                          float(np.abs(a.qlike_var.to_numpy()
                                       - b.qlike_var.to_numpy()).max()))

# panel (b): increments on exactly the basis of the cross-family rows in the
# paper's Table 4 -- Gemma on its three-run average, Mistral on its single bf16
# run, the 70B on its single run, Yi and Phi-4 on their single runs.  Yi is
# quoted on the context-clean 8-K channel; its 10-K/Q rows go to the truncated
# band below.
INCR = [
    ("qwen_ed", "Qwen3-32B", BLUE, "*", l70, "qwen3_32b", "event_driven", True),
    ("qwen_lf", "Qwen3-32B", BLUE, "*", l70, "qwen3_32b", "long_form", False),
    ("l70_ed", "Llama-3.1-70B", GREEN, "o", l70, "llama70_awq", "event_driven", True),
    ("yi_ed", "Yi-1.5-34B", VERM, "s", l70, "yi_34b", "event_driven", False),
    ("phi_ed", "Phi-4-14B", YELLOW, "^", l70, "phi4_14b", "event_driven", False),
    ("mis_ed", "Mistral-Small-24B", PURPLE, "v", gem, "mistral24_bf16",
     "event_driven", False),
    ("gem_ed", "Gemma-3-27B", SKY, "D", gem, "gemma27_ens3", "event_driven", False),
]
incr = {}
for key, lab, col, mk, df, fam, disc, healthy in INCR:
    s = rows(df, fam, disc)
    incr[key] = dict(label=lab, colour=col, marker=mk, healthy=healthy,
                     long_form=(disc == "long_form"),
                     x=s.mode_share_pct.to_numpy(dtype=float),
                     y=s.rel_har.to_numpy(dtype=float),
                     h=s.h.to_numpy(dtype=int))
# the Gemma ensemble rows carry modal share but the screen verdict is the run's,
# so re-derive it from the same rows rather than inheriting the bf16 verdict
for key in incr:
    if key in health:
        incr[key]["healthy"] = health[key]["pass"]
incr["gem_ed"]["healthy"] = bool(
    rows(gem, "gemma27_ens3", "event_driven").mode_share_pct.max() < GATE_MODE
    and rows(gem, "gemma27_ens3", "event_driven").qlike_var.max() < GATE_QLIKE)

yi_lf = rows(l70, "yi_34b", "long_form")
band_x = yi_lf.mode_share_pct.to_numpy(dtype=float)
band_y = yi_lf.rel_har.to_numpy(dtype=float)

# context and precision flags, read rather than typed; the evidence check below
# pins all three, so the plain-language wording of the truncation in the band
# callout and the last note cannot drift from them
flag_yi_lf = std[(std.family == "yi_34b")
                 & (std.disc == "long_form")].context_flag.unique()
flag_yi_cb = std[(std.family == "yi_34b")
                 & (std.disc == "combined")].context_flag.unique()
flag_l70 = l70[l70.family == "llama70_awq"].flag.unique()
assert len(flag_yi_lf) == len(flag_yi_cb) == len(flag_l70) == 1

# Two QLIKE rankings answer different questions: the lowest maximum-over-horizons
# value (the screen's own statistic) and the lowest single-cell value.  They can
# name different models, so the note names both explicitly rather than picking
# one and leaving the reader to guess.
probe_maxq = {"Llama-3.1-70B": health["l70_ed"]["y"].max(),
              "Yi-1.5-34B": max(health["yi_ed"]["y"].max(),
                                health["yi_lf"]["y"].max()),
              "Phi-4-14B": health["phi_ed"]["y"].max(),
              "Mistral-Small-24B": float(gem[gem.family.str.startswith("mistral24")]
                                         .qlike_var.max()),
              "Gemma-3-27B": float(gem[gem.family.str.startswith("gemma27")]
                                   .qlike_var.max())}
lowest_maxq = min(probe_maxq, key=probe_maxq.get)

# The lowest SINGLE CELL is an argmin over every probe row in the source tables,
# never a typed model name: Gemma-3-27B holds it (0.377, three-run average,
# h=20), below Mistral-Small-24B's 0.421, under both the all-rows and the
# plotted single-pass reading, as Table S11 reports.
PROBE_LABEL = {"llama70_awq": "Llama-3.1-70B", "yi_34b": "Yi-1.5-34B",
               "phi4_14b": "Phi-4-14B",
               "mistral24_bf16": "Mistral-Small-24B",
               "mistral24_ens3": "Mistral-Small-24B",
               "gemma27_bf16": "Gemma-3-27B", "gemma27_ens3": "Gemma-3-27B"}
all_probe_q = pd.concat([
    l70[l70.family.isin(["yi_34b", "phi4_14b", "llama70_awq"])],
    gem[gem.family.str.startswith(("mistral24", "gemma27"))]],
    ignore_index=True)
all_probe_q = all_probe_q[all_probe_q.qlike_var.notna()]
_lo = all_probe_q.loc[all_probe_q.qlike_var.astype(float).idxmin()]
lowest_cell_fam = PROBE_LABEL[str(_lo.family)]
lowest_cell_q = float(_lo.qlike_var)
# the same argmin restricted to the single-pass rows panel (a) actually plots
_plotted = all_probe_q[~all_probe_q.family.astype(str).str.endswith("_ens3")]
_lo_p = _plotted.loc[_plotted.qlike_var.astype(float).idxmin()]
lowest_cell_plotted_q = float(_lo_p.qlike_var)
assert PROBE_LABEL[str(_lo_p.family)] == lowest_cell_fam, \
    "plotted and all-rows single-cell minima name different families"

pilot_x = float(pilot["max_mode_share_pct"])
pilot_y = float(pilot["max_qlike_var"])
gem_bf16 = rows(gem, "gemma27_bf16", "event_driven")
arrow_x = float(gem_bf16[gem_bf16.h == 5].mode_share_pct.iloc[0])
arrow_y = float(gem_bf16[gem_bf16.h == 5].qlike_var.iloc[0])

# The probe count is per FAMILY, not per run: the screen's verdict attaches to
# a (family, channel) run, and Yi-1.5-34B contributes two of them, so summing
# over runs returns 5 where the paper says 4.  Both readings are derived from
# the plotted health columns and asserted equal, so a drifting column moves the
# printed count instead of being papered over by a literal.
PROBE_ED = {"yi": "yi_ed", "phi": "phi_ed", "mis": "mis_ed",
            "gem": "gem_ed", "l70": "l70_ed"}
PROBE_ALL = {"yi": ("yi_ed", "yi_lf"), "phi": ("phi_ed",), "mis": ("mis_ed",),
             "gem": ("gem_ed",), "l70": ("l70_ed",)}
n_probes = len(PROBE_ED)
n_probe_fail = sum(1 for k in PROBE_ED.values() if not health[k]["pass"])
assert n_probe_fail == sum(1 for ks in PROBE_ALL.values()
                           if not all(health[k]["pass"] for k in ks)), \
    "8-K-channel and all-runs probe counts disagree"

# --------------------------------------------------------- evidence check
# The counts and values that the paper and Table S11 state.  Any drift in the
# source tables aborts the run instead of silently re-rendering.
gate(
    {"n_probes": 5, "n_probes_failing": 4, "n_probes_healthy": 1,
     "gate_mode_pct": 60.0, "gate_qlike_var": 4.0,
     "pilot": [True, 3.66, 45.22, 2000, "val (no test rows read)"],
     "gemma_full_h5": [71.54, 0.9005],
     "qwen_ed_mode": [49.2, 50.3], "qwen_lf_mode": [45.5, 76.8],
     "l70_ed_mode": [40.4, 51.2],
     "yi_ed_rel": [0.37, 0.07, -0.62], "yi_lf_rel": [-0.64, -2.71, -9.86],
     "phi_ed_rel": [0.38, 0.18, -0.12],
     "mis_ed_rel": [0.27, 0.14, 0.14],
     "gem_ens3_rel": [1.84, 2.59, 2.97],
     "qwen_ed_rel": [1.21, 1.0, 0.66], "l70_ed_rel": [1.39, 1.17, 0.7],
     "lowest_max_qlike": ["Phi-4-14B", 0.677],
     "lowest_cell_qlike": ["Gemma-3-27B", 0.377, 0.378],
     "ens70_health_missing": True,
     "flags": ["4K-TRUNCATED", "PARTIAL(4K)", "AWQ-INT4"]},
    {"n_probes": n_probes, "n_probes_failing": n_probe_fail,
     "n_probes_healthy": n_probes - n_probe_fail,
     "gate_mode_pct": GATE_MODE, "gate_qlike_var": GATE_QLIKE,
     "pilot": [bool(pilot["healthy"]), round(pilot_y, 2), round(pilot_x, 2),
               int(pilot["n_docs"]), str(pilot["split"])],
     "gemma_full_h5": [round(arrow_x, 2), round(arrow_y, 4)],
     "qwen_ed_mode": [round(health["qwen_ed"]["x"].min(), 1),
                      round(health["qwen_ed"]["x"].max(), 1)],
     "qwen_lf_mode": [round(health["qwen_lf"]["x"].min(), 1),
                      round(health["qwen_lf"]["x"].max(), 1)],
     "l70_ed_mode": [round(health["l70_ed"]["x"].min(), 1),
                     round(health["l70_ed"]["x"].max(), 1)],
     "yi_ed_rel": [round(v, 2) for v in incr["yi_ed"]["y"]],
     "yi_lf_rel": [round(v, 2) for v in band_y],
     "phi_ed_rel": [round(v, 2) for v in incr["phi_ed"]["y"]],
     "mis_ed_rel": [round(v, 2) for v in incr["mis_ed"]["y"]],
     "gem_ens3_rel": [round(v, 2) for v in incr["gem_ed"]["y"]],
     "qwen_ed_rel": [round(v, 2) for v in incr["qwen_ed"]["y"]],
     "l70_ed_rel": [round(v, 2) for v in incr["l70_ed"]["y"]],
     "lowest_max_qlike": [lowest_maxq, round(probe_maxq[lowest_maxq], 3)],
     "lowest_cell_qlike": [lowest_cell_fam, round(lowest_cell_q, 3),
                           round(lowest_cell_plotted_q, 3)],
     "ens70_health_missing": ens70_health_missing,
     "flags": [str(flag_yi_lf[0]), str(flag_yi_cb[0]), str(flag_l70[0])]},
)

# ------------------------------------------------------------------ figure
# Per-run verdicts are DERIVED from the plotted columns, never typed, so the
# legend cannot drift away from the markers it labels.
def verdict(d):
    bad = []
    if d["y"].max() >= GATE_QLIKE:
        bad.append("QLIKE")
    if d["x"].max() >= GATE_MODE:
        bad.append("modal share")
    return "passes" if not bad else "fails " + " and ".join(bad)


# One legend row per run (one model on one channel), with the verdict in the
# words of Table S11's verdict column: "passes", "fails modal share", "fails
# QLIKE", "fails QLIKE and modal share".  The 10-K/Q rows carry hollow markers,
# so the legend shows the fill convention directly and needs no separate fill
# key.  The pilot's verdict comes from the same function, applied to the
# maxima the pilot JSON records.
LAB = {
    "qwen_ed": "Qwen3-32B (primary model), 8-K: %s" % verdict(health["qwen_ed"]),
    "qwen_lf": "Qwen3-32B, 10-K/Q: %s" % verdict(health["qwen_lf"]),
    "l70_ed": ("Llama-3.1-70B (%s), 8-K: %s"
               % (flag_l70[0], verdict(health["l70_ed"]))),
    "yi_ed": "Yi-1.5-34B, 8-K: %s" % verdict(health["yi_ed"]),
    "yi_lf": "Yi-1.5-34B, 10-K/Q: %s" % verdict(health["yi_lf"]),
    "phi_ed": "Phi-4-14B, 8-K: %s" % verdict(health["phi_ed"]),
    "mis_ed": "Mistral-Small-24B, 8-K: %s" % verdict(health["mis_ed"]),
    "gem_ed": "Gemma-3-27B, 8-K: %s" % verdict(health["gem_ed"]),
    "pilot": ("Gemma-3-27B pilot, 8-K validation: %s"
              % verdict({"x": np.array([pilot_x]), "y": np.array([pilot_y])})),
}

apply_style(9)
fig = plt.figure(figsize=(W, H))

ax_a = fig.add_axes(rect(0.98, 6.40, 5.32, 1.96))
ax_b = fig.add_axes(rect(0.98, 2.58, 5.32, 1.20))
ax_c = fig.add_axes(rect(0.98, 2.02, 5.32, 0.46))

XLO, XHI = 20.0, 95.0

# ---------------------------------------- (a) the screen's two terms
ax_a.add_patch(plt.Rectangle((XLO, 0.30), GATE_MODE - XLO, GATE_QLIKE - 0.30,
                             color=GREEN, alpha=0.09, lw=0, zorder=0))
# The two threshold rules sit ABOVE the marks (zorder 6.5 against 5 for the
# model markers and 6 for the pilot plus), which the rest of this figure does
# not do.  The reason is the Gemma-3-27B pilot at (45.2, 3.66): its plus is 8pt
# tall, so its top arm crosses y = 4, and with the rule underneath the marker
# would hide the dashes across its stem, so the one point that passes would
# look as if it broke the threshold it clears.  Raising the rule prints it
# continuously across the plus instead.  A smaller marker was rejected: at
# ms 6.5 the half-height still meets the rule, and a smaller glyph would make a
# narrow pass look roomier than the evidence says it is.  In (b) and the band
# below, the rules stay UNDER the callouts: there the crossings land inside
# printed text, where the halo and the plate are what keep digits readable.
ax_a.axvline(GATE_MODE, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=6.5)
ax_a.axhline(GATE_QLIKE, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=6.5)

for key, d in health.items():
    fc = "none" if d["hollow"] else d["colour"]
    ms = 9.0 if d["marker"] == "*" else 5.2
    ax_a.plot(d["x"], d["y"], ls="none", marker=d["marker"], ms=ms,
              mfc=fc, mec=d["colour"], mew=1.0, zorder=5)

# the Gemma-3-27B pilot point and the arrow to the full-panel h=5 row.  The
# endpoint is pinned to ONE row (gemma27_bf16, h=5) rather than mixing a modal
# share from one horizon with a QLIKE from another; the pilot was a single
# inference pass, so the single-run full-panel row is the like-for-like
# comparator.  The pilot carries a glyph of its own -- a filled plus, which is
# no model's marker and is not a hollow copy of one -- because fill on this
# plane encodes channel: a hollow SKY diamond here would read as a Gemma
# 10-K/Q run when it is a 2,000-filing 8-K validation pass.
ax_a.plot([pilot_x], [pilot_y], ls="none", marker="P", ms=8.0, mfc=SKY,
          mec=SKY, mew=1.0, zorder=6)
ax_a.add_patch(FancyArrowPatch((pilot_x, pilot_y), (arrow_x, arrow_y),
                               connectionstyle="arc3,rad=-0.30",
                               arrowstyle="-|>", mutation_scale=9,
                               color=SKY, lw=1.0, zorder=4))
# The pilot block sits in the bottom-left of the shaded quadrant, the only empty
# rectangle in this panel wide enough for three lines and the region where a
# passing verdict belongs.  Higher up, the tail of its last line ran under the
# Llama-3.1-70B marker at (40.41, 1.403).  annot() carries a white halo so a
# later data shift degrades legibility instead of destroying it.  The pilot
# followed a dated specification and read validation filings and labels only.
annot(ax_a, 21.0, 0.72,
      "Gemma-3-27B pilot\n"
      f"{pilot['n_docs']:,} validation filings\n"
      f"{pilot_x:.1f}% and {pilot_y:.2f}: passes",
      size=9, color=GEM_TXT, va="top", ha="left", linespacing=1.28, zorder=6)
# The block sits 4pt right of and 13pt above the arrow head; offset_copy places
# it there and annot() adds the halo, which keeps the text legible where the
# arrow's tail passes under it.  The modal share prints at one decimal, like the
# pilot block and the threshold label, and the QLIKE pair is at three
# significant figures (3.66, 0.900).  The block ends inside the axes.
annot(ax_a, arrow_x, arrow_y,
      "full 8-K test panel, h=5\n"
      f"{arrow_x:.1f}% and {arrow_y:.3f}: fails",
      size=9, color=GEM_TXT, ha="left", va="bottom", linespacing=1.28, zorder=6,
      transform=offset_copy(ax_a.transData, fig=fig, x=4 / 72.0, y=13 / 72.0,
                            units="inches"))

ax_a.set_yscale("log")
ax_a.set_xlim(XLO, XHI)
ax_a.set_ylim(0.30, 9.6)
ax_a.set_yticks([0.4, 0.6, 1.0, 2.0, 4.0, 8.0])
ax_a.set_yticklabels(["0.4", "0.6", "1.0", "2.0", "4.0", "8.0"])
# The log axis keeps its minor tick marks but not their labels.  Current
# matplotlib labels the minor ticks at 0.3, 3 and 6 in scientific notation beside
# the fixed decimal labels above; earlier builds of this figure printed none.
ax_a.yaxis.set_minor_formatter(NullFormatter())
ax_a.set_xticks([20, 30, 40, 50, 60, 70, 80, 90])
ax_a.set_xlabel("modal share of two-decimal forecasts (%)")
ax_a.set_ylabel("standalone variance-unit QLIKE\n(log scale)")
ax_a.text(94.2, 4.22, "threshold 4", fontsize=9, color=GREY, va="bottom",
          ha="right")
ax_a.text(60.9, 9.3, "threshold 60%", fontsize=9, color=GREY, va="top",
          ha="left")
# The quadrant label sits in the empty top-left corner of the shaded region,
# about 4pt under the QLIKE threshold rule.  At the region's bottom right it
# shared a baseline with the pilot block's last line and read as part of it.
ax_a.text(21.0, 3.6, "below both thresholds", fontsize=9, color=GREY,
          va="top", ha="left")

# Marker and title are one string on one baseline already, which is what panel()
# exists to guarantee, so this keeps its own call and takes panel()'s INK.  Not its
# size: panel() sets 10pt, and finish() writes with bbox_inches="tight", so every
# point added to a title widens the page box and scales every glyph in the figure
# DOWN at inclusion.  And NOT its weight, because weight does not exist in this
# environment: with font.sans-serif = Helvetica, findfont returns the same
# Helvetica.ttc for normal, medium, semibold, bold and heavy (matplotlib addresses
# face 0 of a .ttc), and the rendered width is identical at every one of them --
# measured, not assumed.  A fontweight= here would read as hierarchy in the source
# and print none, so rank is carried entirely by ink: titles at INK, every
# apparatus block at INK2, and nothing in between competing with either.
fig.text(0.30 / W, 8.44 / H,
         "(a)  The screen's two terms: modal share uses forecasts only, "
         "QLIKE uses realised labels", fontsize=9.8, color=INK, va="bottom",
         ha="left")

keys = [Line2D([], [], ls="none", marker="*", ms=9.0, mfc=BLUE, mec=BLUE,
               label=LAB["qwen_ed"]),
        Line2D([], [], ls="none", marker="*", ms=9.0, mfc="none", mec=BLUE,
               mew=1.0, label=LAB["qwen_lf"]),
        Line2D([], [], ls="none", marker="o", ms=5.2, mfc=GREEN, mec=GREEN,
               label=LAB["l70_ed"]),
        Line2D([], [], ls="none", marker="s", ms=5.2, mfc=VERM, mec=VERM,
               label=LAB["yi_ed"]),
        Line2D([], [], ls="none", marker="s", ms=5.2, mfc="none", mec=VERM,
               mew=1.0, label=LAB["yi_lf"]),
        Line2D([], [], ls="none", marker="^", ms=5.2, mfc=YELLOW, mec=YELLOW,
               label=LAB["phi_ed"]),
        Line2D([], [], ls="none", marker="v", ms=5.2, mfc=PURPLE, mec=PURPLE,
               label=LAB["mis_ed"]),
        Line2D([], [], ls="none", marker="D", ms=5.2, mfc=SKY, mec=SKY,
               label=LAB["gem_ed"]),
        Line2D([], [], ls="none", marker="P", ms=8.0, mfc=SKY, mec=SKY,
               label=LAB["pilot"])]
# Nine run rows in two columns: the two-channel models (Qwen3-32B, Yi-1.5-34B)
# and Llama-3.1-70B fill the left column, the 8-K-only probes and the pilot the
# right.  Every row names a run, so all rows keep primary ink.
leg = fig.legend(handles=keys, loc="upper left",
                 bbox_to_anchor=(0.30 / W, 5.98 / H), ncol=2, handlelength=1.0,
                 labelspacing=0.22, columnspacing=1.4, borderpad=0.0,
                 handletextpad=0.5, fontsize=9)

note_a = (
    "Five probes from other model families are plotted with the primary model, "
    "Qwen3-32B, which is not counted as a probe. Counted per model family, "
    f"{n_probe_fail} of {n_probes} probes fail, and Yi-1.5-34B fails on both "
    "of its plotted runs. The screen takes the maximum over a run's three "
    "horizons, so a verdict belongs to a run and not to a single marker. "
    "Qwen3-32B's 10-K/Q run fails the modal-share term at "
    f"h={health['qwen_lf']['h'][0]} and {health['qwen_lf']['h'][1]} "
    f"({health['qwen_lf']['x'][0]:.1f}% and {health['qwen_lf']['x'][1]:.1f}%), "
    "one reason the residual is confined to 8-Ks. The arrow spans two data "
    "splits and two sample sizes, so it compares screen values and not effect "
    f"sizes. QLIKE falls from {pilot_y:.2f} to {arrow_y:.3f} while the modal "
    "share crosses its threshold, so the full-panel failure rests on the modal "
    "share alone."
)
# Apparatus ink (INK2), not data ink: this block is the basis statement for
# panel (a).
#
# rule=False for all three note blocks, deliberately.  This block's first line
# sits just under the legend's last row and the two lower blocks sit just under
# ax_c's axis label and close above each other, so note()'s hairline (12pt above
# the block's top) would strike through the type above rather than separate
# anything.  A rule in one of the three positions and not the others would
# assert a boundary the layout does not have, so the ink alone carries the
# distinction.  The top at 5.06 in leaves about 11pt under the legend's last row
# and a few points above the (b) heading.
_t = note(fig, 0.30 / W, 5.06 / H, para(note_a, 101), rule=False, size=9)
# note() sets 1.32.  1.28 is this figure's own leading -- every callout and key in
# it is set at 1.28 -- and taking it here does three things at once: it unifies the
# figure's leading, it lifts each block's last line a fraction so the two blocks at
# the foot of the page stop touching, and because the bottom block's descender is
# what the tight bounding box rests on, it makes the page 0.8pt SHORTER rather than
# taller.  Anything above 1.30 would have grown the page and scaled the type down.
_t.set_linespacing(1.28)

# ------------------------------- (b) the gains the screen keeps or discards
ax_b.axvspan(XLO, GATE_MODE, color=GREEN, alpha=0.09, lw=0, zorder=0)
ax_b.axvline(GATE_MODE, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax_b.axhline(0.0, color=GREY, lw=0.7, zorder=2)

# Fill means the SAME thing here as in (a) -- the channel -- because the two
# panels share an x-axis and a reader carries the (a) legend down it.  The
# health verdict rides entirely on the 'x' overlay, keyed inside the axes.
for key, d in incr.items():
    ms = 9.0 if d["marker"] == "*" else 5.2
    fc = "none" if d["long_form"] else d["colour"]
    ax_b.plot(d["x"], d["y"], ls="none", marker=d["marker"], ms=ms,
              mfc=fc, mec=d["colour"], mew=1.0, zorder=5)
    # The cross is CLIPPED TO THE MARKER'S OWN BOX (ms, not ms + 2.4) and
    # stroked thin.  Oversized and heavy, it hid the channel this panel's key
    # points at: a hollow 10-K/Q star under a larger cross whose arms crossed
    # the open centre printed as a solid dark blob, so 8-K and 10-K/Q points
    # looked alike in (b).  That included the Qwen3-32B 10-K/Q points the blue
    # callout names and the unlabelled 10-K/Q star on the zero line inside the
    # shaded quadrant, which read as a failing 8-K point although (a) shows
    # that the 8-K run passes.  At the marker's own size the white quadrants
    # between the arms survive.
    if not d["healthy"]:
        ax_b.plot(d["x"], d["y"], ls="none", marker="x", ms=ms,
                  mec=GREY, mew=0.7, zorder=7)

# Both callouts are offset from their data points and carry annot()'s halo.  The
# Gemma-3-27B callout reaches back across the modal-share threshold rule; a halo
# breaks the dashed rule around the glyphs instead of hiding it behind an opaque
# box, so the rule still reads as continuous.
#
# Colour.  The Gemma-3-27B callout takes GEM_TXT (primary ink, see its
# definition).  VERM_TXT would point at Yi-1.5-34B, whose markers are
# vermillion, SKY text fails the 4.5:1 contrast floor, and a darker blue lands
# on Qwen3-32B's hue.
#
# Separators.  The callout uses a colon and commas only.  A dash-like separator
# where the dashed threshold rule crosses the line would print a dash segment
# above and below it and read as a division sign applied to the value.
#
# Wording of the second line.  The block is right-aligned, so the rule crosses
# the second line at a fixed distance from its end.  "from a failing run" puts
# that crossing in the word space after "from".  The earlier "screened out" put
# it between two letters of "screened", where the rule printed a short dash
# above and below the word.  "failing run" uses the words of the in-axes key.
gmax_i = int(np.argmax(incr["gem_ed"]["y"]))
annot(ax_b, incr["gem_ed"]["x"][gmax_i], incr["gem_ed"]["y"][gmax_i],
      f"Gemma-3-27B h={incr['gem_ed']['h'][gmax_i]}: "
      f"{incr['gem_ed']['y'][gmax_i]:+.2f}%, the largest\n"
      "probe gain, from a failing run",
      size=9, color=GEM_TXT, ha="right", va="center", linespacing=1.28,
      zorder=6, transform=offset_copy(ax_b.transData, fig=fig, x=-9 / 72.0,
                                      y=0.0, units="inches"))
# Three short lines, so the callout ends well inside the axes' right edge,
# which also sets the page's right edge under the tight bounding box.
annot(ax_b, incr["qwen_lf"]["x"][1], incr["qwen_lf"]["y"][1],
      "Qwen3-32B,\n10-K/Q: fails\nmodal share",
      size=9, color=BLUE, ha="left", va="center", linespacing=1.28, zorder=6,
      transform=offset_copy(ax_b.transData, fig=fig, x=8 / 72.0, y=0.0,
                            units="inches"))

ax_b.set_xlim(XLO, XHI)
ax_b.set_ylim(-1.15, 3.75)
ax_b.set_yticks([-1, 0, 1, 2, 3])
ax_b.set_xticks([20, 30, 40, 50, 60, 70, 80, 90])
ax_b.set_xticklabels([])
ax_b.set_ylabel("filing-weighted\nQLIKE gain over\nrecalibrated HAR (%)")
# A key, not a reading, so it takes apparatus ink.
#
# It sits in the empty upper-left interior of the axes.  At the bottom left the
# solid zero rule ran through the ascenders of its first line, which then read
# as struck through.  The nearest ink above is the Gemma-3-27B callout's first
# line, no lower than y = 2.97, and the nearest ink below is the Llama-3.1-70B
# h=10 circle at (40.41, 1.17), whose top reaches y = 1.32.  The first line is
# kept short: a longer one would run further under the Gemma-3-27B callout's
# first line, which begins just before this line ends.
ax_b.text(20.9, 2.75,
          "fill = channel, as in (a)\nx = run fails the health screen",
          fontsize=9, color=INK2, va="top", ha="left", linespacing=1.28)

fig.text(0.30 / W, 3.84 / H,
         "(b)  Gains the screen keeps or discards, on the same horizontal axis",
         fontsize=9.8, color=INK, va="bottom", ha="left")

# ------------------------------------- (b, lower band) truncated-context rows
ax_c.axvspan(XLO, GATE_MODE, color=GREEN, alpha=0.09, lw=0, zorder=0)
ax_c.axvline(GATE_MODE, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax_c.axhline(0.0, color=GREY, lw=0.7, zorder=2)
ax_c.plot(band_x, band_y, ls="none", marker="s", ms=5.2, mfc="none", mec=VERM,
          mew=1.0, zorder=5)
# Same cross as the sub-axis above, at the same size and weight relative to the
# marker it crosses, so the one key line ("x = run fails the health screen")
# covers two identical marks.
ax_c.plot(band_x, band_y, ls="none", marker="x", ms=5.2, mec=GREY, mew=0.7,
          zorder=7)
# Offset 9pt right of and 1pt above the h=20 square and routed through annot()
# like the other four callouts -- but this is the one that KEEPS its opaque
# plate, halo=False.  It is the only callout whose crossing of the modal-share
# threshold rule lands inside a printed number: with a halo, a dash of the (4,3)
# pattern would sit between two digits and print as punctuation inside the
# value.  A rule interrupted by a label is a cosmetic cost; a digit string that
# can be misread is not, so the plate stays and the rule gives way.
#
# The string ends inside the axes, so it cannot widen the tight bounding box.
# "truncated at 4K tokens" is the plain wording of the 4K-TRUNCATED context flag
# that the evidence check pins, and the last note states that these rows are
# not used for the model-family claim.  The values take a true minus sign
# (U+2212), as the tick labels do.  Left-aligning the callout to the axes was
# rejected: its opaque plate would then cover the two band markers at modal
# shares of 26.1 and 28.6.
annot(ax_c, band_x[2], band_y[2],
      "Yi-1.5-34B, 10-K/Q, truncated at 4K tokens: "
      + " / ".join(f"{v:+.2f}" for v in band_y).replace("-", "\u2212") + "%",
      size=9, color=VERM_TXT, ha="left", va="center", zorder=8, halo=False,
      bbox=dict(fc="white", ec="none", pad=0.8),
      transform=offset_copy(ax_c.transData, fig=fig, x=9 / 72.0, y=1 / 72.0,
                            units="inches"))
ax_c.set_xlim(XLO, XHI)
ax_c.set_ylim(-12.5, 2.5)
ax_c.set_yticks([-10, -5, 0])
ax_c.set_xticks([20, 30, 40, 50, 60, 70, 80, 90])
ax_c.set_xlabel("modal share of two-decimal forecasts (%)")
ax_c.set_ylabel("own scale")

# This block wraps to seven lines at the 101-character measure, and the space
# under it is the gap above the indented last block.  Starting that block one
# line lower would add figure height and scale every glyph down, so the prose
# is kept to seven lines instead.  Every line ends inside the axes' right edge,
# so the block cannot widen the page.  The single-cell minimum over all probe
# rows comes from a three-run average: it is below the minimum over the
# single-pass rows, which the evidence check pins, and those single-pass rows
# are the only other rows in the pool.
note_b = (
    "The gains in (b) are filing-weighted relative improvements in "
    "volatility-unit QLIKE over recalibrated HAR, so they cannot be compared "
    "with the variance-unit values in (a). The screen discards the largest "
    "probe gain and keeps Llama-3.1-70B, whose gains run from "
    f"{incr['l70_ed']['y'].min():+.2f}% to {incr['l70_ed']['y'].max():+.2f}%. "
    "A filter that selected for agreement with Qwen3-32B would have kept "
    "Gemma-3-27B. The screened-out probes have mixed signs. Ranking by QLIKE "
    f"alone would reverse the verdict. {lowest_maxq} has the lowest "
    "maximum-over-horizons variance-unit QLIKE of the five probes "
    f"({probe_maxq[lowest_maxq]:.3f}). {lowest_cell_fam} has the lowest single "
    f"cell ({lowest_cell_q:.3f} in its three-run average and "
    f"{lowest_cell_plotted_q:.3f} in the single run plotted in (a)). Both fail "
    "on the modal share alone."
)
_t = note(fig, 0.30 / W, 1.60 / H, para(note_b, 101), rule=False, size=9)
_t.set_linespacing(1.28)

# The foot reports the largest single-run gaps as rounded values and not as a
# "within ..." limit, because rounding the QLIKE maximum to four decimals can
# round it down, and a rounded-down limit would understate the gap.
foot = (
    "Panel (a) plots single runs. For Mistral-Small-24B and Gemma-3-27B, the "
    "largest gaps between single runs and three-run averages are "
    f"{ens_drift_mode:.1f} percentage points of modal share and "
    f"{ens_drift_qlike:.4f} of variance-unit QLIKE. The three-run average of "
    "Llama-3.1-70B has no health "
    "statistics. Panel (b) plots the three-run average for Gemma-3-27B and "
    "single runs for the other models. Yi-1.5-34B's 10-K/Q rows in the lower "
    "band were truncated at 4K tokens and are not used for the model-family "
    "claim."
)
# The basis block takes apparatus ink, like the other notes.  Vermillion text is
# kept for one meaning only, the truncated-context band, so the hue agrees with
# the Yi-1.5-34B squares in the legend.
#
# It is indented 0.14 in from the flush-left edge every other block shares.  Both
# blocks are in the same ink and the leading above this block is nearly all the
# canvas has left to give, so the indent is what tells the reader a new,
# subordinate block starts here.  Indenting moves the block INWARD, so the tight
# bounding box does not notice.
_t = note(fig, 0.44 / W, 0.40 / H, para(foot, 101), rule=False, size=9)
_t.set_linespacing(1.28)

finish(fig, "F12_health_screen_orthogonality")
