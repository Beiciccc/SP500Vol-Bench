"""Shared house style for Technical Supplement figures.

Every supplement figure imports this so the whole set reads as one system and
matches the main paper's two figures (Okabe-Ito colour-blind-safe palette,
Helvetica-family sans, >= 9pt text at 1:1 inclusion scale, hairline axes).

Usage
-----
    from supp_style import (BLUE, VERM, GREY, SKY, GREEN, YELLOW, PURPLE,
                            apply_style, finish, gate)

    gate({"n_primary": 38}, {"n_primary": int(df.primary_holm.sum())})
    apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ...
    finish(fig, "fig_name")     # writes results/figures/supplementary/fig_name.pdf

Design rules this module enforces
---------------------------------
* Colour is never the only channel: callers must also vary hatch, marker, or
  label. The palette is Okabe-Ito-derived. SKY has a 2.25:1 contrast ratio on
  white, so every series is also carried by marker shape or a direct label,
  never by colour alone.
* Fonts are outlined by ghostscript (-dNoOutputFonts) on write, so the PDFs
  embed no fonts at all and no glyph can be substituted on a reader's machine.
* `gate()` aborts the build if a source table's counts have drifted from the
  values the paper states. A figure that silently re-renders against changed
  evidence is worse than no figure.
"""
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TAB = os.path.join(REPO, "results", "tables")
OUTDIR = os.path.join(REPO, "results", "figures", "supplementary")

# ------------------------------------------------------------------ palette
BLUE = "#0072B2"     # primary series / survivors
SKY = "#56B4E9"      # secondary series, different denominator (Okabe-Ito sky blue;
#   deltaE 20.4 against BLUE for normal vision)
VERM = "#C85800"     # attention: injected signal, failures, the residual
VERM_TXT = "#A34700"  # vermillion for text (6.07:1 on white)
GREEN = "#009E73"    # "survives" / passes the health screen (marks only: 3.42:1)
GREEN_TXT = "#00734F"  # green for TEXT (5.89:1 on white; GREEN itself is 3.42:1,
#   under the 4.5:1 a 9 pt line needs)
YELLOW = "#B87E00"   # third series (darkened Okabe-Ito orange, >= 3:1 on white)
PURPLE = "#8055A6"   # fourth series (darkened Okabe-Ito reddish purple)
GREY = "#3A3A3A"     # rules, annotations, runs that fail the health screen

# The palette is panel-local, not document-global: YELLOW and PURPLE are
# positional ("third series", "fourth series") with no shared meaning across
# figures. Where one hue carries two categories inside a figure, a second
# channel (fill, marker, hatch or error bars) separates them, and every legend
# key must match a mark that appears on the page.
LIGHT = "#D9D9D9"    # inactive background bars


def apply_style(base_size=9):
    """Set the rcParams every supplement figure shares."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": base_size,
        "axes.linewidth": 0.6,
        "axes.edgecolor": GREY,
        "axes.labelcolor": GREY,
        "text.color": GREY,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.labelsize": base_size,
        "ytick.labelsize": base_size,
        "legend.fontsize": base_size,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 150,
    })


def gate(expected, got):
    """Abort unless the source tables still hold the values the paper states.

    expected/got are dicts of the same keys; any mismatch exits non-zero with
    the drift printed, so a stale evidence table can never be plotted silently.
    """
    if expected != got:
        diff = {k: (expected[k], got.get(k)) for k in expected
                if expected[k] != got.get(k)}
        sys.exit(f"GATE FAIL — evidence drifted from the paper: {diff}")



# ---------------------------------------------------------------- hierarchy
# Hierarchy is carried mainly by colour and rules, not by size. finish() writes
# with bbox_inches="tight", so the PDF page is the content's bounding box: larger
# or bolder text widens that box, forces a harder down-scale and lowers the
# printed point size of every glyph. Bold is used only where a figure has
# measured horizontal room. INK is deliberately equal to GREY.
INK = GREY            # primary: titles, data labels, axis labels
INK2 = "#5A5A5A"      # secondary: apparatus notes, basis statements (7.0:1 on white)
RULE = "#C8C8C8"      # hairline separating apparatus from data


def panel(ax, letter, title=None, dy=1.10, dx=0.0):
    """Draw a panel marker, and its title on the same baseline.

    One call replaces the two-or-three-call idiom the generators grew
    independently, where the marker and a wrapped title were placed separately
    and drifted out of alignment.
    """
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=10,
            fontweight="semibold", color=INK, ha="left", va="bottom")
    if title:
        ax.text(dx + 0.038, dy, title, transform=ax.transAxes, fontsize=10,
                fontweight="semibold", color=INK, ha="left", va="bottom")


def note(fig, x, y, text, width=None, rule=True, ha="left", va="top", size=9):
    """An apparatus note: recessive grey, optional hairline above it.

    The rule and the lighter ink are what let a reader tell at a glance which
    text is the figure's argument and which is its basis statement, without
    either one shrinking. Every word of these notes is load-bearing -- they carry
    the row support, the denominator and the does-not-show clause -- so nothing
    here abbreviates them.
    """
    if rule:
        w = width if width is not None else 0.42
        fig.lines.append(plt.Line2D([x, x + w], [y + 0.012, y + 0.012],
                                    transform=fig.transFigure, color=RULE,
                                    linewidth=0.5, zorder=0.5))
    return fig.text(x, y, text, fontsize=size, color=INK2, ha=ha, va=va,
                    linespacing=1.32)


def annot(ax, x, y, text, size=9, color=None, halo=True, **kw):
    """An in-axes callout that survives being drawn over data.

    Several panels put multi-line explanation inside the plot area where it
    collided with marks. A white halo is cheaper than moving the block out and
    reflowing the canvas, and unlike a filled bbox it does not hide the data
    underneath.
    """
    t = ax.text(x, y, text, fontsize=size, color=color or INK, **kw)
    if halo:
        import matplotlib.patheffects as pe
        t.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])
    return t

def finish(fig, name, tight=True):
    """Write `name`.pdf into the supplement figure dir with fonts outlined."""
    os.makedirs(OUTDIR, exist_ok=True)
    raw = os.path.join(OUTDIR, f"_{name}_raw.pdf")
    out = os.path.join(OUTDIR, f"{name}.pdf")
    if tight:
        fig.savefig(raw, bbox_inches="tight", pad_inches=0.02)
    else:
        fig.savefig(raw)
    plt.close(fig)

    gs = shutil_which_gs()
    subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
                    "-dNoOutputFonts", "-o", out, raw], check=True)
    os.remove(raw)

    fonts = subprocess.run(["pdffonts", out], capture_output=True, text=True)
    n = len([ln for ln in fonts.stdout.splitlines()[2:] if ln.strip()])
    if n:
        sys.exit(f"FONT GATE FAIL — {out} still embeds {n} font(s)")
    print(f"wrote {os.path.relpath(out, REPO)} (0 fonts embedded)")


def shutil_which_gs():
    import shutil
    for cand in ("gs", "gswin64c"):
        p = shutil.which(cand)
        if p:
            return p
    sys.exit("ghostscript not found — required to outline figure fonts")
