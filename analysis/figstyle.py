"""One look for every paper figure (author 2026-12-09: restyle after a reference figure). Presentation only: nothing
here changes a series, a count or a threshold, and no number in the papers depends on it.

The look: Linux Biolinum (the sans of the ACM class the papers use) where it can be found, else DejaVu Sans; text and
ticks in dark grey; light spines and a faint grid; phases shaded in warm grey with their names written inside the
plot; panel titles "(a) …" above each panel; one legend above the panels, without a frame.

Second pass (author 2026-12-09, a second reference figure): open axes (left and bottom spines only) and a grid on the
value axis only; each panel title names its quantity and then states what the panel shows, in words the caption
already uses; series named once more inside the plot, next to their lines (`callout`); run counts in the legend where
a series pools runs; an arrow on a y label where one direction is better (↑ higher, ↓ lower). A callout is written in
its series' colour only where that colour reaches 4.5:1 contrast on white (`text_color`); otherwise in the text ink.

Role colours stay those the captions name (red: the arm that stays cold; blue: the arm that stays or returns warm;
orange: the cap of 40; purple: the cap at the control's peak). The set was checked with the dataviz validator
(`validate_palette.js --mode light --pairs all`, 2026-12-09): lightness, chroma and normal-vision floor pass; the
blue-purple pair is in the CVD 6-8 band, legal with secondary encoding, which every figure has (each arm has its own
line style and a legend); the orange is below 3:1 contrast, so it is never the only cue either.
"""
from __future__ import annotations

import glob
import os
from functools import lru_cache

STYLE = {
    # Fonts: the first file found wins; the searched folders are the Tectonic bundle cache (the papers' TeX engine,
    # which ships Linux Biolinum) and the usual TeX and system font folders.
    "font_files": {"regular": "LinBiolinum_R.otf", "bold": "LinBiolinum_RB.otf", "italic": "LinBiolinum_RI.otf"},
    "font_dirs": ("~/Library/Caches/TectonicProject.Tectonic/bundles/data/*",
                  "~/.cache/Tectonic/bundles/data/*",
                  "/usr/share/fonts/*/*", "/usr/share/fonts/*",
                  "/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine",
                  "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/libertine"),
    "fallback_font": "DejaVu Sans",
    # A Times face for figures in a Times layout (author 2026-12-15: the preprint in the closest prior preprints' style,
    # Times body text; their figures use serif labels). TeX Gyre Termes X ships with Tectonic's bundle (newtx).
    "font_files_serif": {"regular": "TeXGyreTermesX-Regular.otf", "bold": "TeXGyreTermesX-Bold.otf",
                         "italic": "TeXGyreTermesX-Italic.otf"},
    "ink": "#404040",            # text, tick labels
    "ink_soft": "#6b6b6b",       # annotations, band names
    "spine": "#b8b8b8",
    "grid": "#ececec",
    "band_dark": "#e4e1da",      # the burst (the captions' "dark band")
    "band_light": "#f2f1ed",     # the window tested, the drop (the captions' "light band")
    "band_neutral": "#dcdcdc",   # a range that is not a phase (the sessions figure's pool band: the caption's "grey band")
    "neutral": "#a8a8a8",        # reference lines, turn 1 in the schematic
    "color": {"closed": "#c8403a", "open": "#3b6fc9", "cap40": "#e8902c", "cap": "#a04ca8"},
}


FACE = {"face": "sans"}   # "sans": Linux Biolinum (the default, every figure); "serif": Termes, set by set_face()


def set_face(face: str) -> None:
    """Choose the face that rc() uses from now on: "sans" (Biolinum, the default) or "serif" (Termes, for Times layouts)."""
    if face not in ("sans", "serif"):
        raise ValueError(face)
    FACE["face"] = face


@lru_cache(maxsize=2)
def font_family(face: str = "sans") -> str:
    """Register Linux Biolinum (or, for face "serif", TeX Gyre Termes X) with matplotlib if its files can be found and
    return the family name to use."""
    import matplotlib.font_manager as fm
    files = STYLE["font_files_serif" if face == "serif" else "font_files"]
    for pattern in STYLE["font_dirs"]:
        for d in sorted(glob.glob(os.path.expanduser(pattern))):
            reg = os.path.join(d, files["regular"])
            if os.path.isfile(reg):
                for f in files.values():
                    p = os.path.join(d, f)
                    if os.path.isfile(p):
                        fm.fontManager.addfont(p)
                return fm.FontProperties(fname=reg).get_name()
    return STYLE["fallback_font"]


def rc(font_size: float) -> dict:
    """The rc parameters of the look at one font size (points), for `plt.rc_context` or `rcParams.update`."""
    ink, spine = STYLE["ink"], STYLE["spine"]
    return {
        "pdf.fonttype": 42, "ps.fonttype": 42,   # no Type 3 fonts in vector PDFs (ACM font checks; 2026-11-27)
        "font.family": font_family(FACE["face"]), "font.size": font_size,
        "axes.labelsize": font_size, "axes.titlesize": font_size, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "axes.titlepad": font_size * 0.35, "axes.titlecolor": ink,
        "axes.labelcolor": ink, "axes.edgecolor": spine, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": STYLE["grid"], "grid.linewidth": 0.7, "grid.linestyle": "-",
        "xtick.color": spine, "ytick.color": spine, "xtick.labelcolor": ink, "ytick.labelcolor": ink,
        "xtick.labelsize": font_size * 0.92, "ytick.labelsize": font_size * 0.92,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": font_size * 0.3, "ytick.major.size": font_size * 0.3,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.visible": False,
        "legend.frameon": False, "legend.fontsize": font_size * 0.95, "legend.handlelength": 2.4,
        "legend.labelcolor": ink, "text.color": ink,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "butt",
    }


def panel_title(ax, letter: str | None, text: str, finding: str | None = None) -> None:
    """"(a) Quantity: what it shows". `fit_titles` breaks the line after the colon if it is wider than the axes."""
    head = f"({letter}) {text}" if letter else text
    ax.set_title(f"{head}: {finding}" if finding else head)


def fit_titles(fig, layout) -> None:
    """Run `layout()` (e.g. tight_layout); break any panel title wider than the room right of its axes' left edge,
    first after its first colon, then between words, and lay out again."""
    layout()
    r = fig.canvas.get_renderer()
    fig_w = fig.get_window_extent(r).width
    changed = False
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            s = t.get_text()
            if not s or "\n" in s:
                continue
            room = 0.97 * (fig_w - ax.get_window_extent(r).x0)   # margin: the second layout can move the axes
            if t.get_window_extent(r).width <= room:
                continue
            head, sep, rest = s.partition(": ")
            lines = [head + sep.rstrip()] if sep else []
            line = ""
            for w in (rest if sep else s).split(" "):   # greedy: as many words as fit on each line
                trial = f"{line} {w}".strip()
                t.set_text(trial)
                if line and t.get_window_extent(r).width > room:
                    lines.append(line)
                    line = w
                else:
                    line = trial
            lines.append(line)
            t.set_text("\n".join(lines))
            changed = True
    if changed:
        layout()


def _luminance(hex_color: str) -> float:
    rgb = [int(hex_color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(hex_color: str, background: str = "#ffffff") -> float:
    """WCAG 2 contrast ratio of two colours."""
    a, b = sorted((_luminance(hex_color), _luminance(background)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def text_color(role: str | None) -> str:
    """A role's colour for text when it reaches 4.5:1 on white (WCAG AA), else the text ink (the orange, 2026-12-09)."""
    c = STYLE["color"].get(role) if role else None
    return c if c and contrast(c) >= 4.5 else STYLE["ink"]


def callout(ax, x: float, y: float, text: str, role: str | None = None, ha: str = "left", va: str = "center",
            coords: str = "data", size: float | None = None, weight: str = "bold") -> None:
    """A series named inside the plot, next to its line, in its colour where that colour is legible as text."""
    tr = {"data": ax.transData, "axes": ax.transAxes, "xaxis": ax.get_xaxis_transform(),
          "yaxis": ax.get_yaxis_transform()}[coords]
    ax.text(x, y, text, transform=tr, ha=ha, va=va, color=text_color(role), fontweight=weight,
            fontsize=size or ax.xaxis.label.get_size() * 0.9, zorder=5)


def band(ax, lo: float, hi: float, kind: str = "dark", label: str | None = None, y: float = 0.95,
         size: float | None = None, after: bool = False) -> None:
    """A shaded phase on x, with its name written inside the plot at axes height `y`: at the band's left edge, or
    with `after` just right of it (a band too narrow for its name)."""
    ax.axvspan(lo, hi, color=STYLE[f"band_{kind}"], lw=0, zorder=0)
    if label:
        ax.text(hi if after else lo, y, " " + label.replace("\n", "\n "), transform=ax.get_xaxis_transform(),
                ha="left", va="center", color=STYLE["ink_soft"], linespacing=1.1,
                fontsize=size or ax.xaxis.label.get_size() * 0.85, zorder=1, clip_on=True)


def top_legend(fig, handles, labels, ncol: int | None = None, y: float = 1.0) -> None:
    """One legend above all panels, centred, in one row unless `ncol` says otherwise."""
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol or len(labels),
               frameon=False, columnspacing=1.6, handletextpad=0.6, borderaxespad=0.2)


def note(ax, x: float, y: float, text: str, ha: str = "left", va: str = "bottom", coords: str = "data",
         size: float | None = None) -> None:
    """A direct annotation in the soft ink (a threshold's value, a phase's name)."""
    tr = {"data": ax.transData, "axes": ax.transAxes, "xaxis": ax.get_xaxis_transform(),
          "yaxis": ax.get_yaxis_transform()}[coords]
    ax.text(x, y, text, transform=tr, ha=ha, va=va, color=STYLE["ink_soft"],
            fontsize=size or ax.xaxis.label.get_size() * 0.85)
