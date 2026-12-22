# REG-9

*Registered 2026-11-07 · GPU runs · result 2026-11-09*

| | |
|---|---|
| **Question** | REG-6's question, at a 350 W power limit: is λ = 3 below the default pool's sustained cache-off capacity? Carried to 420 W in one direction only (assumption P: capacity at 420 W without thermal slowdown is at least that at 350 W). It decides whether the 6 default-pool λ = 3 shock runs (420 W) count as tests of C1. |
| **Runs** | As amended: `configs/long_pl350fc_pc_off_r3_s0.yaml` and `_s1.yaml` (REG-6's configs plus the 350 W check and `loadgen_force_close: true`), λ = 3, 3600 s, seeds 0 and 1, cache off, default pool. Valid runs `20261108-190906_long_pl350fc_pc_off_r3_s0` and `20261108-201227_long_pl350fc_pc_off_r3_s1`. Before them, a coverage check on the 6 shock runs (`floor.shock_heat_table`). |
| **Outcome rule** | `floor.reg9_table`, then `floor.reg9_outcome`, with REG-6's measurement and labels unchanged (`unclear_data`, `sustainable_no_backlog`, `sustainable` c_b ≥ 1.05 λp, `not_sustainable` c_b < λp, `unclear`). Outcome precedence: `first_edge` (both seeds `sustainable` or `sustainable_no_backlog`), then `not_decided_at_420W` (any seed `not_sustainable`), then `no_change`. A shock run is `covered` if valid, with SW-thermal share ≤ 0.05 and no HW-slowdown sample from the baseline's start to the watch's end; if none is covered REG-9 is not run. Seed 1 starts only if seed 0 is `sustainable` or `sustainable_no_backlog`. |
| **Prediction** | Each run valid p ≈ 0.8. Seed 0: c_b ≈ 3.2–3.45; `sustainable` ≈ 0.5, `unclear` ≈ 0.3, `not_sustainable` ≈ 0.2. Seed 1: `sustainable_no_backlog` ≈ 0.55, `sustainable` ≈ 0.25, otherwise ≈ 0.2. Both seeds sustainable or sustainable_no_backlog: ≈ 0.4. Amendment: 0 client errors in the next runs. |
| **Decision under each outcome** | `first_edge`: REG-6's first edge applies to the covered shock runs: they were not tests of C1, μ_off = 2 is recorded as an underestimate, no further shocks at the default pool with 20 s gaps; a write-up change only. `not_decided_at_420W`: no statement changes (P runs one way). `no_change`: no statement changes. |
| **Result** | `no_change`. Seed 0 `sustainable`: c_b 3.2712 against 1.05 λp = 3.2011 (λp 3.0487; 1036 s backlogged, 7 stretches, 3389 completions). Seed 1 `unclear`: c_b 3.1153 against 3.1840 (λp 3.0323; 451 s, 7 stretches, 1405 completions). All 6 shock runs were `covered`. REG-6's first edge is not applied. Connection overhead: median 0.547 / 0.560 ms per request. |
| **Prediction held** | no (`no_change` had no stated prior; the joint outcome `first_edge` ≈ 0.4 did not occur, and seed 1's likeliest label `sustainable_no_backlog` ≈ 0.55 missed; seed 0's `sustainable` ≈ 0.5 hit) |
| **Not separated** | c_b noise (both seeds within about 2–3 % of their thresholds) against a cache-off capacity only 3–8 % above λ = 3 at 350 W; also, shorter backlogs giving lower c_b (two points, not a test). |
| **In the paper** | Not named in the text (Appendix A: no change). |
| **Notes** | Amended on 2026-11-09 (Amendment to REG-9 and REG-10): a new client connection per request (`loadgen_force_close`), after two seed-0 runs were invalid on `no_errors` (2 and 1 client errors) from a keep-alive race between client and server; reading the error rows was a deviation approved by the author, the rerun count restarted for the new configs, and the carry to 420 W now crosses power limit and connection mode. The closest covered shock run had a SW-thermal share of 0.0457. |

[All registrations](README.md)
