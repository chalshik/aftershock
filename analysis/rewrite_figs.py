"""Three descriptive figures for the 2026-11-25 rewrite (author's change list, part 1 items 2-4). 0 GPU h, runs
already seen, nothing judged: no label, threshold or count here decides anything, and every quantity is computed
by a committed function named below.

    uv run --extra analysis --frozen python -m analysis.rewrite_figs all | reuse | sessions | capacity

1. `reuse_by_x`: later-turn reuse against idle age in units of the free queue's turnover time, x = A / F
   (`m.ages`: idle age from the previous turn's end to this turn's first token, A the newly allocated tokens over
   it, F the free pool at its start), pooled per arm and x bucket (`m.profile`), for three sets of cold runs after
   the burst: REG-19's five closed-loop burst runs and REG-20 arm A's five open-loop burst runs (reading M's arms,
   `m.M["arms"]`), and D1b's three cap-40 runs (`b1.ARMS["cold"]`, the runs B1 read by think gap). M's buckets and
   window are reused unchanged; a bucket is drawn when it holds at least FIGS["min_turns"] turns (presentation).
   B1 read the cap-40 runs by the drawn think gap, a different axis; this figure puts them on M's axis.
2. `sessions`: sessions in service over time (`d1.in_service_steps`) for one seed's uncapped burst run (REG-19),
   D1's capped run, D1b's cap-40 run and REG-20 arm A's open-loop burst run, with the band of session counts whose
   latest prompts fill the 96,656-token pool: pool / longest prompt (3968 tokens, turn 8) to pool / mean prompt
   (3072 tokens): 24.4 to 31.5 sessions (DERIVED; prompts 2176 + 256 k, k = 0..7, FILE(configs/l1_base.yaml)).
   Seed: the lowest in 15-17 with a counted valid run in all four arms (`figures.counted_run`).
3. `capacity`: completions per second (`load.summarize` `throughput`) against the swept rate for seed 0's four
   sweeps at 350 W: open-loop turns cache on and off (REG-8), closed-loop turns cache on (REG-13) and off (E1).
   Shaded: the closed-loop window from the cache-off saturated rate (E1's 1.798 req/s, `e1.observed`) to the
   cache-on keep-up rate on that schedule (2.4, REG-13); the line marks λ = 2.0.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from analysis import b1, d1, figstyle, k1, m
from analysis import load as L
from analysis.figures import OUT, counted_run
from analysis.tables import provenance

FIGS = {
    "min_turns": 20,                       # presentation: buckets with fewer turns are not drawn (listed in the table)
    "pool_tokens": m.M["pool_tokens"],     # 96,656
    "prompt_longest": 2176 + 256 * 7,      # 3968 tokens, turn 8 (FILE(configs/l1_base.yaml): 2048 + 128 + 256 k)
    "prompt_mean": 2176 + 256 * 3.5,       # 3072 tokens
    "session_seeds": (15, 16, 17),
    "sweeps": {"open, cache on": "*_sweep_l1pl350_pc_on_r*", "open, cache off": "*_sweep_l1pl350_pc_off_r*",
               "closed, cache on": "*_sweep_l1pl350cl_pc_on_r*", "closed, cache off": "*_sweep_l1pl350cl_pc_off_r*"},
    "window": (1.798, 2.4),                # E1's closed-loop cache-off rate; REG-13's keep-up rate (seed 0)
    "lam": 2.0,
    # One colour per role, as figures.FIG["arm_color"] (validated set, dataviz validator: CVD and normal-vision PASS;
    # the orange is below 3:1 contrast, so every series is also direct-labelled and has its own line style).
    "color": figstyle.STYLE["color"],      # the roles' colours, validated in analysis/figstyle.py (2026-12-09)
    "figsize": (6.5, 4.0), "dpi": 200, "font": 9,
    "column_figsize": (3.4, 2.6), "column_font": 7,   # the workshop's one-column variant (review 2026-11-26): drawn at print size
    "sessions_ymax": 90,                   # presentation: the uncapped run is clipped and its peak annotated
}
ARM_LABEL = {"closed": "closed-loop turns", "open": "open-loop turns",   # REG-19, REG-20 arm A, D1b, D1 (no ids in the paper)
             "cap40": "closed-loop, session cap 40", "cap": "closed-loop, cap at the control's peak"}


# The sessions figure's legend names, shorter so five entries fit above the plot (2026-12-09; the caption names each
# arm in full).
SESSION_LABEL = {"closed": "closed loop, uncapped", "cap40": "closed loop, cap 40",
                 "cap": "closed loop, cap at control's peak", "open": "open loop"}


def save(fig, path, foot: str) -> None:
    """KEY.pdf/png with the provenance footer; KEY_paper.png/pdf without it, the copies the paper builds use."""
    t = fig.text(0.01, 0.005, foot, fontsize=5, color="#777777")
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=FIGS["dpi"])
    t.remove()
    fig.savefig(path.with_name(path.stem + "_paper.png"), dpi=FIGS["dpi"])
    fig.savefig(path.with_name(path.stem + "_paper.pdf"))   # vector, for the PDF builds (2026-12-09)


def footer(run_ids: list[str]) -> str:
    pv = provenance()
    return f"commit {pv['commit']}{' (dirty)' if pv['dirty'] else ''} · analysis/rewrite_figs.py · {len(run_ids)} runs"


def _x_mid(bk: str) -> float:
    lo, hi = (float(v) for v in bk.strip("[)").split(","))
    return math.sqrt(max(lo, 0.25) * hi) if math.isfinite(hi) else 24.0   # log-midpoint; [0, .5) at 0.35; [16, inf) at 24


def gap_series(pooled: dict) -> tuple[list[float], list[float]]:
    """(x, reuse) over every x bucket from the first drawn to the last, NaN at a bucket that is not drawn
    (fewer than FIGS["min_turns"] turns), so a line drawn through it breaks there instead of crossing it."""
    xs, ys = [], []
    for bk in m.X_BUCKETS:
        ok = pooled[bk]["n"] >= FIGS["min_turns"] and np.isfinite(pooled[bk]["reuse"])
        xs.append(_x_mid(bk))
        ys.append(float(pooled[bk]["reuse"]) if ok else math.nan)
    drawn = [i for i, y in enumerate(ys) if np.isfinite(y)]
    if not drawn:
        return [], []
    return xs[drawn[0]:drawn[-1] + 1], ys[drawn[0]:drawn[-1] + 1]


def reuse_by_x() -> dict:
    """Per arm: pooled reuse and turns per bucket (`m.profile`), per-run profiles, and the runs read."""
    arms = {"closed": m.M["arms"]["closed"], "open": m.M["arms"]["open"], "cap40": b1.ARMS["cold"]}
    out = {}
    for arm, pat in arms.items():
        runs = L.find_runs(pat)
        qs, names = [], []
        for r in runs:
            q = m.ages(r)
            if q is not None:
                qs.append(q)
                names.append(r["dir"].name)
        out[arm] = {"runs": names, "pooled": m.profile(qs),
                    "per_run": {n: m.profile([q]) for n, q in zip(names, qs)}}
    return out


def sessions(seed: int | None = None) -> dict:
    pats = {"closed": lambda s: b1.ARMS["uncapped"].replace("s1[5-9]", f"s{s}"),
            "cap": lambda s: f"*_burst_l1pl350cl_r2.0_w3000_s{s}_cap",
            "cap40": lambda s: f"*_burst_l1pl350cl_r2.0_w3000_s{s}_cap40",
            "open": lambda s: k1.open_pattern(FIGS["lam"], s)}
    for s in ([seed] if seed else FIGS["session_seeds"]):
        runs = {a: counted_run(p(s))[0] for a, p in pats.items()}
        if all(runs.values()):
            series = {a: d1.in_service_steps(r) for a, r in runs.items()}
            band = (FIGS["pool_tokens"] / FIGS["prompt_longest"], FIGS["pool_tokens"] / FIGS["prompt_mean"])
            return {"seed": s, "runs": {a: r["dir"].name for a, r in runs.items()}, "series": series, "band": band,
                    "peaks": {a: int(v[1].max()) for a, v in series.items()}}
    raise ValueError("no seed with all four arms")


def capacity() -> dict:
    rows = {}
    for name, pat in FIGS["sweeps"].items():
        rs = sorted((L.summarize(r) for r in L.find_runs(pat)), key=lambda x: x["rate"])
        rows[name] = [{"run": x["run"], "rate": float(x["rate"]), "throughput": x["throughput"],
                       "planned_rate": x["planned_rate"]} for x in rs]
    return rows


# ---------------------------------------------------------------- drawing (presentation only)

def _plt(font: float = 9.0):
    """pyplot with the look of `analysis/figstyle.py` at `font` points (author 2026-12-09)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis import figstyle as S
    plt.rcParams.update(S.rc(font))
    return plt


def _legend_top(fig, ax, column: bool, ncol: int | None = None, order: list | None = None) -> float:
    """One frameless legend above the axes; returns the top of the room left for the axes (figure fraction)."""
    from analysis import figstyle as S
    h, n = ax.get_legend_handles_labels()
    if order is not None:
        h, n = [h[i] for i in order], [n[i] for i in order]
    ncol = ncol or (2 if column else len(n))
    S.top_legend(fig, h, n, ncol=ncol)
    rows = math.ceil(len(n) / ncol)
    fs = plt_font(column)
    return 1 - (rows * 1.45 * fs / 72 + 0.05) / fig.get_size_inches()[1]


def plt_font(column: bool) -> float:
    return FIGS["column_font"] if column else FIGS["font"]


def _save(fig, out: Path, key: str, column: bool, runs: list[str]) -> Path:
    """KEY.pdf/png (with footer) and KEY_paper.png/pdf, or KEY_column.png/pdf for the one-column variant."""
    if column:
        path = out / f"{key}_column.png"
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".pdf"))   # vector, for the two-column builds (review 2026-11-26)
        return path
    path = out / f"{key}.pdf"
    save(fig, path, footer(runs))
    return path


def draw_reuse(res: dict, out: Path, column: bool = False) -> Path:
    """The paper's figure, or with `column` the one-column variant KEY_column.png: same data, drawn at 3.4 in with
    7 pt type. Both print each drawn bucket's turn count beside its point (author's second list, 2026-12-03: the
    counts show where the open-loop line is thin), in the text ink; the legend sits above the plot."""
    from analysis import figstyle as S
    fs = plt_font(column)
    plt = _plt(fs)
    fig, ax = plt.subplots(figsize=FIGS["column_figsize"] if column else FIGS["figsize"])
    styles = {"closed": "-o", "open": "--s", "cap40": ":^"}
    for arm in ("open", "cap40", "closed"):          # closed last, so its points sit on top at reuse 0
        p = res[arm]["pooled"]
        pts = [(_x_mid(bk), p[bk]["reuse"], p[bk]["n"]) for bk in m.X_BUCKETS
               if p[bk]["n"] >= FIGS["min_turns"] and np.isfinite(p[bk]["reuse"])]
        if not pts:
            continue
        x, y, n = zip(*pts)
        # The line breaks at a bucket that is not drawn (LTB review 2026-11-26): every bucket gets a slot, NaN where
        # it is not drawn, so no segment spans a gap.
        gx, gy = gap_series(p)
        ax.plot(gx, gy, styles[arm], color=FIGS["color"][arm], lw=1.3 if column else 1.8,
                ms=(4.5 if column else 6.5) if arm == "closed" else (3.8 if column else 5.5),
                mec="white", mew=0.6, label=f"{ARM_LABEL[arm]} ({len(res[arm]['runs'])} runs)",
                zorder=3 if arm == "closed" else 2)
        dy = {"open": 4, "cap40": -9, "closed": 12}[arm]   # three heights, so labels at reuse 0 do not overlap
        dx, ha = (-5, "right") if arm == "cap40" else (0, "center")   # the cap arm's counts below left, off its line
        for xi, yi, ni in zip(x, y, n):
            ax.annotate(f"{ni:,}", (xi, yi), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        fontsize=fs * 0.78, color=S.STYLE["ink_soft"])
    ax.axvline(1.0, color=S.STYLE["neutral"], lw=0.9, ls="-")
    S.note(ax, 1.03, 1.10, "one turnover time", va="top", size=fs * 0.85)
    ax.set_xscale("log")
    ax.set_xticks([0.35, 0.7, 1.4, 2.8, 5.7, 11.3, 24])
    ax.set_xticklabels(["<0.5", "0.5–1", "1–2", "2–4", "4–8", "8–16", "≥16"])
    ax.minorticks_off()
    ax.set_ylim(-0.14, 1.15)   # room for the cap arm's counts below its points and the top count (LTB review)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    # The same words in both variants; the column variant breaks the label in two.
    ax.set_xlabel("idle time before the turn, in turnover times\nof the free pool (x = A / F)" if column
                  else "idle time before the turn, in turnover times of the free pool (x = A / F)")
    ax.set_ylabel("follow-up hit rate ↑")
    S.panel_title(ax, None, REUSE_FINDING)
    closed = [bk for bk in m.X_BUCKETS if res["closed"]["pooled"][bk]["n"] > 0]
    if closed and closed[0] == "[8,16)":   # the callout states what the counts show: no closed-loop turn below 8
        S.callout(ax, _x_mid("[8,16)"), 0.2, "every closed-loop\nturn: x ≥ 8", "closed", ha="center", va="bottom",
                  size=fs * 0.9)
    top = _legend_top(fig, ax, column, ncol=3 if not column else 2, order=[0, 2, 1])
    S.fit_titles(fig, lambda: fig.tight_layout(rect=(0, 0 if column else 0.03, 1, top)))
    path = _save(fig, out, "reuse_by_x", column, sum((res[a]["runs"] for a in res), []))
    plt.close(fig)
    return path


# What each figure shows, in its caption's words (presentation; author 2026-12-09, second reference figure); the same
# words in the full-width and the column variant.
REUSE_FINDING = "Reuse falls off within two turnover times"
SESSIONS_FINDING = "the cap at the control's peak keeps them where the pool fits"
CAPACITY_FINDING = "Caching on keeps up beyond λ = 2.0; caching off saturates below it"


def draw_sessions(res: dict, out: Path, column: bool = False) -> Path:
    from analysis import figstyle as S
    fs = plt_font(column)
    plt = _plt(fs)
    fig, ax = plt.subplots(figsize=FIGS["column_figsize"] if column else FIGS["figsize"])
    lo, hi = res["band"]
    ax.axhspan(lo, hi, color=S.STYLE["band_neutral"], lw=0, zorder=0,
               label=f"prompts fill the pool ({lo:.0f}–{hi:.0f})")
    S.band(ax, 0, 180, "dark")
    S.note(ax, 0, 0.95, "burst ", ha="right", va="center", coords="xaxis", size=fs * 0.85)
    styles = {"closed": "-", "cap": "-.", "cap40": ":", "open": "--"}
    for arm in ("closed", "cap40", "cap", "open"):
        t, n = res["series"][arm]
        ax.step(t - 900.0, n, where="post", ls=styles[arm], color=FIGS["color"][arm], lw=1.0 if column else 1.4,
                label=SESSION_LABEL[arm])
    ymax = FIGS["sessions_ymax"]
    peak = res["peaks"]["closed"]
    if peak > ymax:   # the uncapped run leaves the axis: say where it goes instead of flattening the others
        t, n = res["series"]["closed"]
        t_out = float(t[np.argmax(n >= ymax)]) - 900.0     # where the line leaves the axis
        txt = f"uncapped closed loop:\n{peak} sessions by the window's end"   # one text in both variants
        ax.annotate(txt, (t_out, ymax - 1), xytext=(t_out + 120, ymax - 6), fontsize=fs * 0.9, va="top",
                    color=S.text_color("closed"), fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": S.STYLE["neutral"], "lw": 0.8})
    ax.set_ylim(0, ymax)
    ax.set_xlim(-600, 3180)
    ax.set_xlabel("seconds from the burst's start")
    ax.set_ylabel("sessions in service")
    S.panel_title(ax, None, f"Sessions in service, seed {res['seed']}", SESSIONS_FINDING)
    top = _legend_top(fig, ax, column, ncol=2 if column else 3, order=[1, 2, 3, 4, 0])   # arms, then the band
    S.fit_titles(fig, lambda: fig.tight_layout(rect=(0, 0 if column else 0.03, 1, top)))
    path = _save(fig, out, "sessions_in_service", column, list(res["runs"].values()))
    plt.close(fig)
    return path


def draw_capacity(res: dict, out: Path, column: bool = False) -> Path:
    from analysis import figstyle as S
    fs = plt_font(column)
    plt = _plt(fs)
    fig, ax = plt.subplots(figsize=FIGS["column_figsize"] if column else FIGS["figsize"])
    a, b = FIGS["window"]
    ax.axvspan(a, b, color=S.STYLE["band_light"], lw=0, zorder=0)
    S.note(ax, a + 0.03, 0.12, "closed-loop\nvulnerable range", size=fs * 0.85)   # the caption's term
    ax.axvline(FIGS["lam"], color=S.STYLE["neutral"], lw=0.9)
    top_rate = max(x["rate"] for v in res.values() for x in v)
    ax.plot([0, top_rate], [0, top_rate], color=S.STYLE["neutral"], lw=0.9, zorder=1)
    S.note(ax, top_rate * 0.80, top_rate * 0.86, "completions = planned", size=fs * 0.8)
    style = {"open, cache on": ("--s", "open", "white"), "open, cache off": ("--s", "open", None),
             "closed, cache on": ("-o", "closed", "white"), "closed, cache off": ("-o", "closed", None)}
    for name, rows in res.items():
        if not rows:
            continue
        mk, arm, face = style[name]
        x = [r["rate"] for r in rows]
        y = [r["throughput"] for r in rows]
        ax.plot(x, y, mk, color=FIGS["color"][arm], lw=1.1 if column else 1.5, ms=3.5 if column else 5,
                mfc=face or FIGS["color"][arm], label=name, zorder=3)
        # Every line named at its end, in both variants; the two cache-off lines end
        # at the same rate, so the lower one's name goes below its point.
        low = name == "open, cache off"
        S.callout(ax, x[-1], y[-1], ("\n  " if low else "  ") + name, arm, va="top" if low else "center",
                  size=fs * 0.8, weight="normal")
    ax.set_xlabel("planned rate λ (requests/s)")   # the caption's term (review 2026-11-26)
    ax.set_ylabel("completions/s ↑")
    ax.set_xlim(0.8, top_rate + (1.3 if column else 0.9))
    ax.set_ylim(0, None)
    ax.set_xticks(range(1, math.floor(top_rate) + 1))
    S.panel_title(ax, None, CAPACITY_FINDING)
    top = _legend_top(fig, ax, column, ncol=2 if column else 4)
    S.fit_titles(fig, lambda: fig.tight_layout(rect=(0, 0 if column else 0.03, 1, top)))
    path = _save(fig, out, "capacity", column, [r["run"] for v in res.values() for r in v])
    plt.close(fig)
    return path


def main(argv: list[str]) -> int:
    import json
    what = argv[1] if len(argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    if what in ("all", "reuse"):
        r = reuse_by_x()
        draw_reuse(r, OUT)
        draw_reuse(r, OUT, column=True)
        res["reuse"] = {a: {"runs": v["runs"], "pooled": v["pooled"]} for a, v in r.items()}
    if what in ("all", "sessions"):
        r = sessions()
        draw_sessions(r, OUT)
        draw_sessions(r, OUT, column=True)
        res["sessions"] = {k: v for k, v in r.items() if k != "series"}
    if what in ("all", "capacity"):
        r = capacity()
        draw_capacity(r, OUT)
        draw_capacity(r, OUT, column=True)
        res["capacity"] = r
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
