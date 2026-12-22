# analysis

Reads run folders from `runs/` and never writes there. The commands behind each figure and table are in [docs/REPRODUCE.md](../docs/REPRODUCE.md).

Start with these:

- `load.py`: reads a run folder; the shared metrics and the run verdict
- `turn_release.py`: the turn-release criterion, cold or recovered
- `figures.py`, `paper_figures.py`, `summary_fig.py`: figures, written to `analysis/figures/`
- `stats.py`: exact binomial bounds
- `withheld.py`: kept a test's runs unreadable until its result was recorded; everything is readable in this release

Most other modules hold one test. [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md) maps the test ids to the names in the paper, and [docs/MODULE_NAMES.md](../docs/MODULE_NAMES.md) lists the files' older names.
