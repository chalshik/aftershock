# Module names

Commit `31f060c`, which the paper and the dataset cite, used short internal names for some files in `analysis/`. This table gives their current names. `tests/test_<name>.py` follows the same change. The comments in some configs still give the old names, because a config is never edited after its run.

| At `31f060c` | Now |
|---|---|
| `a28.py` | `sweep_surges.py` |
| `aiperf_arm.py` | `held_release.py` |
| `armo.py` | `open_release_repeat.py` |
| `b1.py` | `reuse_by_gap.py` |
| `b3.py` | `batch_bound_gate.py` |
| `c2.py` | `loop_links.py` |
| `cap.py` | `session_cap.py` |
| `confirm.py` | `long_window.py` |
| `d1.py` | `session_cap_test.py` |
| `d1b.py` | `loose_cap_test.py` |
| `d1r.py` | `late_cap_design.py` |
| `e1.py` | `cache_off_sweep.py` |
| `g1.py` | `second_seed_sweep.py` |
| `g2.py` | `dev_mode_check.py` |
| `k1.py` | `turn_release.py` |
| `k2.py` | `window_by_turns.py` |
| `k3.py` | `model_f_floors.py` |
| `k3b.py` | `served_mix_test.py` |
| `k3w.py` | `token_work.py` |
| `k4.py` | `surge_test.py` |
| `k4e.py` | `surge_band_test.py` |
| `k5.py` | `early_warning.py` |
| `ltb.py` | `latency_tables.py` |
| `m.py` | `reuse_by_idle_age.py` |
| `p8192.py` | `budget_8192_test.py` |
| `pw.py` | `ten_seed_count.py` |
| `reg25.py` | `cache_wipe.py` |
| `reg27.py` | `long_window_replication.py` |
| `reg28.py` | `session_share_test.py` |
| `reg30.py` | `rewarming.py` |
| `reg31.py` | `extra_readouts.py` |
| `rewrite_figs.py` | `paper_figures.py` |
| `swipe_design.py` | `wipe_design.py` |
| `t1.py` | `pause_cap_test.py` |
| `t2.py` | `cache_off_burst.py` |
| `t4.py` | `token_budget_sweep.py` |
| `tr.py` | `turn_release_arms.py` |
| `uniform.py` | `common_criterion.py` |
