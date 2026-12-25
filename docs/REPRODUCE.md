# Reproducing the figures and tables

No GPU is needed. Everything here is recomputed from the published run folders. Figure and table numbers follow version 1 of the paper, https://arxiv.org/abs/2612.37815v1.

Times were measured on a 10-core Apple-silicon laptop with 16 GB of memory that was also running other work. Run one command at a time: each loads large metric files.

## Try this first: Figure 5

This needs two of the data archives: 306 MB to download, 4.0 GB unpacked.

```bash
uv sync --extra analysis
curl -LO https://zenodo.org/records/24478010/files/runs_20261112.tar.zst
curl -LO https://zenodo.org/records/24478010/files/runs_20261115.tar.zst
for a in runs_*.tar.zst; do zstd -dc "$a" | tar -x; done
uv run python -m analysis.figures matched
```

Output: `analysis/figures/matched_arms_s15_paper.png`, in 35 s. The printed labels should be `K1 recovered` for the open-loop run and `verdict stuck; K1 cold-backlogged` for the closed-loop run. In the figure, the closed-loop hit rate falls to 0 in the burst and stays there, and the open-loop hit rate returns to 1.

## All the data

The [dataset](https://doi.org/10.5281/zenodo.24478010) is 4.2 GB to download and about 55 GB unpacked. Unpack every archive from the repository root as above, then check the files:

```bash
python3 tools/manifest.py verify runs
```

## Figures

Figures 1 and 3 are drawings, not data. The others go to `analysis/figures/`.

| Figure | Command | Output file | What to expect |
|---|---|---|---|
| 2 | `uv run python -m analysis.figures rewarm` | `rewarm_s61_paper.png` | `near_drain, lead -20 s`: reuse returns 20 s after the backlog drains |
| 4 | `uv run python -m analysis.paper_figures capacity` | `capacity_paper.png` | closed loop: at most 1.85 req/s with the cache off, 2.53 with it on (at λ = 2.8) |
| 5 | `uv run python -m analysis.figures matched` | `matched_arms_s15_paper.png` | as above |
| 6 | `uv run python -m analysis.paper_figures reuse` | `reuse_by_x_paper.png` | closed loop: 23 turns in 8–16 and 21,672 beyond 16, none reused; open loop: 13,267 turns below 0.5, all reused |
| 7 | `uv run python -m analysis.paper_figures sessions` | `sessions_in_service_paper.png` | peaks 296 (uncapped), 29 (cap at the control's peak), 40 (cap of 40), 59 (open loop) |

`analysis.paper_figures all` took 1.5 minutes.

## Tables

Each command prints its result.

### Table 6: the main results

| Rows | Command | What to expect |
|---|---|---|
| Replication, 3000 s window | `uv run python -m analysis.gate reg19` | `supports`, 5 of 5; the earlier per-span test gives 3 of 5 on the same runs |
| 4500 s window, drop and return | `uv run python -m analysis.long_window_replication reg27` | `confirms` on seeds 61, 68, 72 and 79 |
| Turn release, all seven rows | `uv run python -m analysis.summary_fig` | cold in 5 of 5, 0 of 5, 0 of 3 (λ = 2.5), 0 of 5 (λ = 2.73), 5 of 5 and 0 of 5 (later kernel), 5 of 5 (held) |

They took 3 minutes, 6 minutes and 1 minute.

### Tables 7 and 20: latency and goodput (post hoc)

```bash
uv run python -m analysis.latency_tables table > ltb.json
uv run python -m analysis.latency_tables summary ltb.json > ltb_summary.json
uv run python -m analysis.latency_tables paper ltb_summary.json
```

The first command took 2 minutes. Expect a closed-loop median time to first token of 159–211 s in the last 600 s of the 4500 s window, and 0.11 s with open-loop turns.

### Table 13: the 600 s before the burst

`uv run python -m analysis.paper_tables baseline_pairs`. For seed 15, expect SLO attainment 1.000 (control) and 0.984 (burst run), and hit rate 0.833 in both.

### Table 14: capacities

| Rows | Command | All-miss capacity (req/s) | Warm capacity (req/s) |
|---|---|---|---|
| 8 turns, seed 0: closed loop (`floor`) and open loop (`floor_ol`) | `uv run python -m analysis.cache_off_sweep floor` | 1.798 and 1.681 | |
| seed 0, budget 2048 / 8192 | `uv run python -m analysis.token_budget_sweep table` | 1.789 / 1.931 | 2.2 / 2.4 |
| seed 1 | `uv run python -m analysis.second_seed_sweep table` | 1.799 | 2.8 |

The seed-1 command prints 1.799 under `floors`. Its `floor_s1`, 1.819, averages both seeds over the same rates, which is how the test compared them. The budget sweep took 10 minutes.

### Table 16: re-warming after the load drops

`uv run python -m analysis.rewarming reg30`. Expect `near_drain` in 5 of 5: reuse returns within 40 s of the drain.

### Table 17: surges without a burst

| Rows | Command | What to expect |
|---|---|---|
| Peak of 3.4 or more, and the calm schedules | `uv run python -m analysis.surge_test table` | `supports`: 4 of 5 went cold, 0 of 5 calm schedules did |
| Peaks in between | `uv run python -m analysis.surge_band_test table` | `band_warm`: 0 of 9 counted went cold; seed 914 went cold just outside the time window and is not counted |

### Table 18: session caps

`uv run python -m analysis.figures boundary` writes `boundary_table.md`. Expect 0 of 5 stuck with the cap at the control's peak, and 2 of 3 with the cap of 40. It also recomputes the replication and the first turn-release rows of Table 6.

The pausing cap (1 of 3) cannot be recomputed here: `analysis.pause_cap_test table` needs the output of an earlier step that is not published. Its saved result is `docs/probe/t1_result/table_529cc9e_20261123T205125Z.txt`.

## Other numbers

[PROVENANCE.md](PROVENANCE.md) gives the runs and the function behind the other numbers in the paper. Its section and table numbers follow an earlier version of the text. [EXPERIMENTS.md](EXPERIMENTS.md) maps the experiment names to their ids.

No tolerance was set for comparing a rerun of the experiments on other hardware with these numbers. The analysis itself uses no randomness on recorded runs, so it should print the same values.
