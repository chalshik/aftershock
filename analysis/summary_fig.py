"""All-seeds summary figure (not in the paper). Every burst run of
the turn-release cells of the full paper's Table 9 (§4.3), one dot per seed,
with the count above each cell. Runs already seen, nothing judged: the cold/warm label per run is K1's
readout (`turn_release.cold_backlogged`, each run's own windows and thresholds), the readout the cells' tables apply; this module
counts it per cell and prints each count beside the count Table 9 gives (`TABLE9`), so a difference shows rather
than being hidden.

    uv run --extra analysis --frozen python -m analysis.summary_fig

Cells and runs (each the counted run: the earliest valid one, `figures.counted_run`):
  closed loop, λ 2.0        REG-19's burst runs, seeds 15-19          `turn_release.closed_pattern`
  open loop, λ 2.0          REG-20 arm A                             `turn_release.open_pattern(2.0, s)`
  open loop, λ 2.5          REG-20 arm B, seeds 15-17                `turn_release.open_pattern(2.5, s)`
  open loop, λ 2.73         TR arm H                                 `turn_release_arms.run_pattern("burst", s)`
  closed loop, later kernel T1 arm U                                 `pause_cap_test.run_pattern("U", s)`
  open loop, later kernel   TR arm O                                 `open_release_repeat.run_pattern("burst", s)`
  held, λ 2.0               TR arm D (AIPerf's default release)      `held_release.run_pattern("burst", s)`
Per run: end-window follow-up hit rate (`reuse["end"]`), its baseline (`reuse["base"]`), and the end window's mean server
queue (`end["q"]`) against the baseline's (`base["q"]`), all from the same readout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from analysis import held_release as aiperf_arm, open_release_repeat as armo, figstyle, turn_release as k1, pause_cap_test as t1, turn_release_arms as tr
from analysis.figures import OUT, counted_run
from analysis.tables import provenance

SEEDS = (15, 16, 17, 18, 19)
CELLS = [  # key, label (two lines), role, seeds, pattern
    ("closed", "closed loop\nλ 2.0", "closed", SEEDS, k1.closed_pattern),
    ("open", "open loop\nλ 2.0", "open", SEEDS, lambda s: k1.open_pattern(2.0, s)),
    ("open25", "open loop\nλ 2.5", "open", (15, 16, 17), lambda s: k1.open_pattern(2.5, s)),
    ("open273", "open loop\nλ 2.73", "open", SEEDS, lambda s: tr.run_pattern("burst", s)),
    ("closed_later", "closed loop\nλ 2.0\nlater kernel", "closed", SEEDS, lambda s: t1.run_pattern("U", s)),
    ("open_later", "open loop\nλ 2.0\nlater kernel", "open", SEEDS, lambda s: armo.run_pattern("burst", s)),
    ("held", "held\nλ 2.0", "cap", SEEDS, lambda s: aiperf_arm.run_pattern("burst", s)),
]
# Table 9's cold counts, for the check printed beside each cell.
TABLE9 = {"closed": (5, 5), "open": (0, 5), "open25": (0, 3), "open273": (0, 5), "closed_later": (5, 5),
          "open_later": (0, 5), "held": (5, 5)}
FIGS = {"figsize": (6.5, 4.6), "font": 9, "dpi": 200}


def cells() -> dict:
    out = {}
    for key, _label, _role, seeds, pat in CELLS:
        rows = {}
        for s in seeds:
            r, later = counted_run(pat(s))
            if r is None:
                rows[s] = {"run": None}
                continue
            c = k1.cold_backlogged(r)
            rows[s] = {"run": r["dir"].name, "later_valid": later, "cold": c["cold_backlogged"],
                       "recovered": c["recovered"], "hit_end": c["reuse"]["end"], "hit_base": c["reuse"]["base"],
                       "q_end": c["end"]["q"], "q_base": c["base"]["q"]}
        k = sum(1 for v in rows.values() if v.get("cold") is True)
        n = sum(1 for v in rows.values() if v.get("run"))
        out[key] = {"rows": rows, "k": k, "n": n, "table9": TABLE9[key], "matches_table9": (k, n) == TABLE9[key]}
    return out


def draw(res: dict, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = figstyle
    fs = FIGS["font"]
    plt.rcParams.update(S.rc(fs))
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=FIGS["figsize"])
    xs = np.arange(len(CELLS))
    rng = np.random.default_rng(0)   # horizontal jitter of the dots only (presentation)
    for i, (key, _label, role, _s, _p) in enumerate(CELLS):
        rows = [v for v in res[key]["rows"].values() if v.get("run")]
        col = S.STYLE["color"][role]
        hit = np.array([v["hit_end"] for v in rows], float)
        base = np.array([v["hit_base"] for v in rows], float)
        q = np.array([v["q_end"] for v in rows], float)
        jit = rng.uniform(-0.12, 0.12, len(rows))
        for a, vals in ((ax[0], hit), (ax[1], q)):
            a.bar(i, float(np.nanmedian(vals)), width=0.62, color=col, alpha=0.9, lw=0, zorder=2)
            a.hlines(0, i - 0.31, i + 0.31, color=col, lw=3, zorder=2)   # a bar at 0 keeps its colour visible
            a.scatter(i + jit, vals, s=14, facecolor="white", edgecolor=S.STYLE["ink"], lw=0.7, zorder=4)
        b = float(np.nanmedian(base))   # the cell's baseline: dotted, as the reference's "no overload" line
        ax[0].hlines(b, i - 0.36, i + 0.36, color=S.STYLE["ink"], lw=0.9, ls=":", zorder=3)
        k, n = res[key]["k"], res[key]["n"]
        top = max(float(np.nanmedian(hit)), float(np.nanmax(hit)), b)
        ax[0].text(i, top + 0.05, f"{k}/{n} cold", ha="center", va="bottom", fontsize=fs * 0.9,
                   color=S.text_color(role) if k else S.STYLE["ink"], fontweight="bold" if k else "normal")
    ax[0].set_ylim(0, 1.25)
    ax[0].set_yticks([0, 0.5, 1])
    ax[0].set_yticklabels(["0", "0.5", "1"])
    ax[0].set_ylabel("hit rate ↑")
    ax[1].set_ylabel("requests ↓")
    S.panel_title(ax[0], "a", "Follow-up hit rate in the end window",
                  "turns that wait for the reply stay cold; turns on schedule recover")
    S.panel_title(ax[1], "b", "Server queue in the end window", "the cold runs keep a backlog")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels([f"{c[1]}\n({res[c[0]]['n']} runs)" for c in CELLS])
    ax[1].tick_params(axis="x", length=0)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(color=S.STYLE["color"]["closed"], label="closed loop"),
         Patch(color=S.STYLE["color"]["open"], label="open loop"),
         Patch(color=S.STYLE["color"]["cap"], label="held"),
         Line2D([], [], ls="", marker="o", mfc="white", mec=S.STYLE["ink"], label="one run (seed); bar: median"),
         Line2D([], [], ls=":", color=S.STYLE["ink"], label="baseline, before the burst")]
    S.top_legend(fig, h, [x.get_label() for x in h], ncol=3)
    S.fit_titles(fig, lambda: fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.8))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary_cells_draft.png"
    fig.savefig(path, dpi=FIGS["dpi"])
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path


def main(argv: list[str]) -> int:
    print(f"# summary_fig | {provenance()}")
    res = cells()
    for key, v in res.items():
        print(f"{key}: {v['k']} of {v['n']} cold; Table 9 {v['table9'][0]} of {v['table9'][1]}; "
              f"{'match' if v['matches_table9'] else 'MISMATCH'}; "
              + json.dumps({s: {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in r.items()
                                if kk in ("run", "cold", "hit_end", "hit_base", "q_end", "q_base")}
                            for s, r in v["rows"].items()}))
    print("wrote", draw(res, OUT))
    return 0 if all(v["matches_table9"] for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
