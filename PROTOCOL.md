# Protocol

What the study asks, what would count for and against, and how runs were done. The working rules are in `docs/rules.md`; each test's own question, thresholds and outcome rule are in its card in `registrations/`. Where a card and this file differ, the card holds for that test.

## 1. Question

After a short shock to a healthy vLLM server with prefix caching, with the load returned to its earlier level, can the server stay slow after the shock has ended, because the lost cache keeps itself lost?

## 2. Hypothesis

- **C1, the symptom:** at some load λ between μ_off (the most the server completes with caching off) and μ_warm (with caching on), percent fast stays low after the trigger has ended, while the same load without a trigger stays healthy.
- **C2, the cause:** a sustaining loop. Cache lost → slow requests → big running batch → KV memory full → cached prefixes evicted before their session's next turn → cache stays lost.

C1 and C2 had been reported in three preprints (Lu et al., arXiv 2611.02543; Valse and Jannesari, arXiv 2611.08902; Huang and Liu, arXiv 2611.13412). The study replicates them and then asks its own questions, K1–K5, which are stated in the paper; each card in `registrations/` names the claim it tests. The control that cuts C2's loop is a session cap at the load generator (registration D1).

## 3. What counts for and against

**A run's verdict** (`analysis/load.py`, `verdict`):

| Item | Rule |
|---|---|
| Baseline | The 600 s before the trigger starts |
| Judged window | The last 600 s of a 1500 s watch after the trigger ends, against the baseline |
| bad_baseline | Baseline percent fast < 0.98. The run says nothing |
| recovered | Percent fast ≥ baseline − 0.02, hit ≥ baseline − 0.06, mean waiting ≤ baseline + 1 |
| slow_drain | Any one sign of recovery: hit up ≥ 0.06, percent fast up ≥ 0.05, or a queue that would empty within 3600 s |
| stuck | Percent fast ≤ baseline − 0.10 and hit ≤ baseline − 0.06, with no sign of recovery. A queue that shrinks too slowly to empty within 3600 s counts as stuck |
| unclear | Anything else; never rounded to another verdict |

The later registrations judge with their own per-seed rules, built on these (for example `gate.reg19_seed_outcome` for the replication); each card names its function.

**Support for a metastable failure at one load: all six must hold.**
1. The trigger has ended, and the load is unchanged.
2. The no-trigger control at that load is `recovered`.
3. Most seeds are `stuck`.
4. A memory-limited loop: mean KV ≥ 0.80, mean N ≥ 2 × baseline, N below the 256 cap, and the traces follow the loop's order.
5. Persistence: a confirmation run with a 4500 s watch is also `stuck`.
6. Two states at one load: in that confirmation run, after the watch, λ drops to 1 req/s, then returns to the original λ for 1500 s. The last 600 s must be `recovered` against the original baseline, and the queue must have reached 0 during the drop; if it did not, this item is inconclusive, not passed.

**The ramp test:** a gap is a down-step with percent fast ≤ up − 0.10 and hit ≤ up − 0.06, at a load that was healthy going up (≥ 0.98). It counts only if it appears at both the 300 s and the 600 s dwell.

**Against the hypothesis.** A negative result is stated only for the conditions tested: setups, triggers, sizes, loads and seeds. It never says "vLLM cannot fail this way". A result is negative for a setup when every valid trigger run at its healthy loads is `recovered` or `slow_drain`, none is `stuck`, and the ramp shows no gap. Before a negative is stated, a feasibility check (the memory model M2, from existing or cheap runs) says whether a stuck state was possible at the loads tested at all; if it was not, the negative says only that those loads recover. This rule was written after the first results existed.

## 4. System setup

| Item | Value |
|---|---|
| Hardware | One RTX 3090, 24 GiB, power limit 350 W for setup L1 (420 W for the early setups); Proxmox VM, Ubuntu 24.04, 8 cores, 31 GB RAM; the GPU host was shared with another user |
| Software | vLLM 0.32.0, torch 2.13.0 (CUDA 13.0), driver 595.99.02, Python 3.12.13, all pinned in `pyproject.toml` and `uv.lock` |
| Model | Qwen/Qwen3-4B, bf16; 147,456 bytes of KV per token |
| Server | Single replica, served directly. Flags: `--enable-prefix-caching`, `--kv-cache-metrics`, `--enable-prompt-tokens-details`, `--seed 0`, `--max-num-seqs 256`; everything else at vLLM defaults. Development mode (`VLLM_SERVER_DEV_MODE=1`) is set per config: on in the shock runs and their controls, off in the capacity sweeps; registration G2 measured its effect on capacity |
| KV pool | Default 96,656 tokens; one early setup at 72,480 tokens (`--kv-cache-memory-bytes 10687610880`) |
| Workload (setup L1) | Sessions of 8 turns with a 2048-token system prompt (`configs/l1_base.yaml`), 5 s mean turn gaps, session starts at λ/8, and closed-loop turns: each turn is sent a think time after the previous reply. The turn-release arms change only how follow-up turns are released (open loop, or the later of planned time and the reply) |
| Early setups | 512-token system prompt, open-loop turns, 20 s or 5 s mean gaps, 420 W; their results are in the first cards of `registrations/` and in §7 |
| Client | No retries, no timeouts, unlimited connection pool, gateway off |
| CPU pinning | vLLM cores 0–5, load generator 6, recorder 7 |
| SLO | Time to first token ≤ 1.0 s, measured from the planned arrival |
| Config | Every setting lives in `configs/*.yaml`. Each run saves its resolved config, `env.json` (versions, git commit, dirty flag) and its checks |

## 5. Procedure

1. **Capacity per setup:** 900 s sweeps with caching on and off. μ is the highest λ with a valid run, throughput ≥ 0.95 λ and a waiting slope ≤ 0.01 req/s. Sweeps whose config has a `capacity:` block (REG-7 on) compare throughput with the planned rate realized in the window instead of λ; with `monotone: true`, every lower swept rate must pass too.
2. **Test loads:** λ inside μ_off < λ < μ_warm whose no-trigger control is `recovered`.
3. **Shock runs:** the trigger at t = 900 s, each burst run paired with a control on the same schedule without the burst. Setup L1's burst is 2.4 req/s of one-off 2944-token prompts for 180 s (`configs/burst_l1pl350_r2.4_s1.yaml`). Early setups also used a cache wipe (`POST /reset_prefix_cache?reset_running_requests=true`). Seeds, run lengths and watch windows are set per registration.
4. **A run is valid only if every check passes:**
   - client lag p99 ≤ 50 ms
   - no errors, and request accounting matches vLLM's counters
   - recorder intact: no counter decrease, no failed scrape, scrape gap ≤ 2 s; from 2026-11-12 also good scrapes from t = 0 to the end of the load
   - GPU steady: no hardware-throttle sample, software thermal ≤ 5 %, busy SM-clock CV ≤ 5 %; from 2026-11-12 also samples covering the measured window
   - arrival rate within tolerance
   - clean git tree
   - the trigger fired as specified

   Invalid runs are kept, never counted, and rerun unchanged.
5. **Before any run:** its config, thresholds and outcome rule are committed and registered. A config used by a run is never edited.

## 6. Deviations from the original plan

| Deviation | Why | Date |
|---|---|---|
| The wipe preempts running requests | The non-preempting reset fails whenever a request runs | 2026-10-31 |
| "Stuck" needs six conditions, not just low percent fast | Low percent fast alone cannot tell stuck from a backlog | 2026-11-01 |
| Preemptions are compared with controls, not required to be few | Memory pressure causes them anyway | 2026-11-01 |
| The baseline ends at the trigger start | Corrected after seeing the λ = 3 bursts | 2026-11-02 |
| λ = 4 dropped | Its control was `bad_baseline` | 2026-11-02 |
| The wipe matrix stopped at λ = 3 and 3.5; the `idle` comparison not run | The author's decision after 0 of 6 | 2026-11-02 |
| One-off burst requests, not extra sessions | Gives the shock a clean end | 2026-11-02 |
| Burst runs are 2520 s against 2400 s controls (early setups) | A stuck burst run would need a matching control | 2026-11-02 |
| The caching-off burst control is undefined (early setups) | λ = 3 with caching off already fails | 2026-11-01 |
| VM copies of runs removed after a checksum-verified copy | Disk space; the copy holds the canonical runs | 2026-11-04 |
| `slow_drain` needs any one sign, not all three; `stuck` accepts a queue too slow to empty within 3600 s | Single signs are noisy; a slowly shrinking queue is not recovery. Set before any Stage 2 verdict | 2026-11-01 |
| `throughput` is completions per second, not arrivals that completed | The plan's definition; changed after the first sweep, μ_warm unchanged | 2026-10-30 |
| `accounting` allows requests cut off after a first token | Changed after `sweep_pc_on_r8` failed it; that run stays invalid | 2026-10-30 |
| `base.yaml` edited after the first smoke run used it | `gpu_steady` refined while debugging the harness; that run stays invalid | 2026-10-23 |
| One no-trigger control per load, seed 1 only (early setups) | Cost; shock seeds 2–3 have no same-schedule control | 2026-11-01 |
| No ramp at the 72,480-token pool or with 5 s gaps | Not registered; so neither setup is negative by §3 | 2026-11-04 |
| Setup L1 at a 350 W power limit, not 420 W | Software-thermal slowdown invalidated every cache-off L1 run at 420 W | 2026-11-06 |
| Condition 6's drop at λ = 2.0 lasts 9000 s, not 1800 s (REG-24, REG-27) | Under closed-loop turns the queue at the watch's end needs about 2130–4080 s at λ = 1 to empty; REG-15's 1800 s drop was inconclusive | 2026-11-15 |

## 7. Results

The results are in the paper (README) and, test by test, in `registrations/`: each card gives the question, runs, outcome rule, prediction and decisions fixed before the runs, and then the result. In short: on the early open-loop setups no run got stuck (0 of 3 in each of 10 cells, each with a one-sided 95 % upper bound of 0.63), and the default pool's ramp showed no gap. On setup L1 with closed-loop turns, the replication found the cold, backlogged state in 5 of 5 seeds at λ = 2.0 (REG-19), and it lasted the full 4500 s watch on the seed that fixed the design (REG-24) and on 4 of 4 in the pre-specified repeat (REG-27).
