"""analysis/d1.py (D1 draft 3, C2's session-cap arm) on configs and synthetic runs only; one end-to-end pair against
tests/fake_vllm.py and one end-to-end table on fake run folders under a temporary RUNS. No test reads runs/."""
import fnmatch
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import analysis.d1 as D
from analysis import cap as capa
from analysis import load as L
from analysis import withheld as W
from analysis.stats import cp_upper

VERDICT = {"baseline_s": 600, "watch_s": 3000, "end_s": 600, "min_baseline_pf": 0.98, "recovered_pf_drop": 0.02,
           "recovered_hit_drop": 0.06, "recovered_q_excess": 1.0, "stuck_pf_drop": 0.10, "stuck_hit_drop": 0.06,
           "pf_climb": 0.05, "hit_climb": 0.06, "drain_horizon_s": 3600}


def make_run(reuse_after=1.0, q_after=0.0, kv_after=0.5, wait=lambda t: 0.0, hit_after=None, base_pf=1.0,
             reuse_prev=None, gauge_gap=None, reuse_fn=None, burst=False, capped=True):
    """Sessions start every 4 s (0.25/s), 8 turns 5 s apart (2 req/s); before the burst's end (1080 s) every later turn
    reuses its whole previous prompt; after it, `reuse_after` (`reuse_prev` in the previous window [2880, 3480) if
    given; `reuse_fn(t)` of the first-token time overrides both). Turn 0 of the session arriving at t waits `wait(t)` s
    at the cap (np.inf: never admitted); `capped=False` drops t_arrived and t_admitted (a run without a cap).
    `burst=True` adds 432 burst requests (2.4/s over [900, 1080), 2944-token prompts, 30 s each: the last ends 1109.6 s).
    Server: hit 0.8, no line, KV 0.5 before; after, `hit_after` (default reuse_after), `q_after`, `kv_after`."""
    t = np.arange(0.0, 4081.0)
    after = t >= 1080
    h = reuse_after if hit_after is None else hit_after
    m = pd.DataFrame({"t": t, "vllm:prefix_cache_hits_total": np.cumsum(np.where(after, 100 * h, 80.0)),
                      "vllm:prefix_cache_queries_total": 100.0 * (t + 1),
                      "vllm:num_requests_waiting": np.where(after, q_after, 0.0), "vllm:num_requests_running": 20.0,
                      "vllm:kv_cache_usage_perc": np.where(after, kv_after, 0.5)})
    if gauge_gap is not None:
        m.loc[(m.t > gauge_gap[0]) & (m.t < gauge_gap[1]), "vllm:kv_cache_usage_perc"] = np.nan
    rows, rid = [], 0
    for sid, t0 in enumerate(np.arange(0.0, 4040.0, 4.0)):
        w = wait(t0)
        for k in range(8):
            ts = t0 + 5 * k
            prev = 2176 + 256 * (k - 1)
            tf = ts + 0.3
            if reuse_fn is not None:
                share = 1.0 if tf < 1080 else reuse_fn(tf)
            else:
                share = 1.0 if tf < 1080 else (reuse_prev if reuse_prev is not None and 2880 <= tf < 3480
                                               else reuse_after)
            ok = not (ts < 900 and rid % 10 == 0 and base_pf < 1.0)
            r = {"request_id": rid, "session_id": sid, "turn": k, "t_planned": ts, "t_sent": ts, "t_first_token": tf,
                 "t_end": ts + 2.0, "status": "ok", "ttft": 0.3 if ok else 5.0, "prompt_tokens": 2176 + 256 * k,
                 "prompt_tokens_planned": 2176 + 256 * k, "cached_tokens": 0 if k == 0 else int(share * prev)}
            if k == 0 and capped:
                r["t_arrived"], r["t_admitted"] = t0, (np.nan if np.isinf(w) else t0 + w)
            rows.append(r)
            rid += 1
    if burst:
        for j, tb in enumerate(np.arange(900.0, 1080.0, 1 / 2.4)):
            rows.append({"request_id": rid, "session_id": 100000 + j, "turn": 0, "t_planned": tb, "t_sent": tb,
                         "t_first_token": tb + 1.0, "t_end": tb + 30.0, "status": "ok", "ttft": 1.0,
                         "prompt_tokens": 2944, "prompt_tokens_planned": 2944, "cached_tokens": 0})
            rid += 1
    cfg = {"trigger": {"kind": "burst", "at_s": 900, "duration_s": 180, "prompt_tokens": 2944}, "verdict": VERDICT,
           "slo": {"ttft_s": 1.0}, "checks": {"max_scrape_gap_s": 2.0}, "workload": {"duration_s": 4080}}
    return {"cfg": cfg, "metrics": m, "requests": pd.DataFrame(rows), "dir": Path("synthetic")}


# ---------------------------------------------------------------- configs (no run)

def test_capped_config_is_reg19s_burst_config_with_the_cap_alone():
    for sd in D.D1["seeds"]:
        assert D._diff_keys(D._burst_cfg(sd), D.resolved(sd, 27)) == ["name", "workload.sessions.cap"]
        k = D.resolved(sd, 27)
        assert k["name"] == D.config_name(sd) and k["workload"]["sessions"]["cap"] == 27 and k["seed"] == sd
        assert k["workload"]["sessions"]["closed_loop"] is True and k["trigger"]["kind"] == "burst"


def test_capped_schedule_equals_the_burst_runs_and_its_sessions_the_controls():
    rows = D.inputs()["seeds"]
    assert [r["seed"] for r in rows] == list(D.D1["seeds"])
    assert all(r["capped_equals_burst"] and r["sessions_equal_control"] for r in rows)
    assert all(r["differs"] == ["name", "workload.sessions.cap"] for r in rows)


def test_config_chain_is_every_file_the_capped_config_resolves_from():
    from harness.config import load_config
    for sd in D.D1["seeds"]:
        ch = D.config_chain(sd)
        assert ch[0] == f"configs/{D.config_name(sd)}.yaml" and ch[1] == f"configs/burst_l1pl350cl_r2.0_w3000_s{sd}.yaml"
        assert ch[-2:] == ["configs/base.yaml", "configs/defaults.yaml"] and "configs/stage2_cap_base.yaml" in ch
        assert all((D.REPO / f).exists() for f in ch[1:]) and len(ch) == len(set(ch))
        merged = {}                                   # the chain's files, merged by hand, give load_config's result
        for f in reversed(ch[1:-1]):
            raw = yaml.safe_load((D.REPO / f).read_text())
            raw.pop("extends", None)
            from harness.config import _merge
            merged = _merge(merged, raw)
        assert merged == load_config(D.CONFIGS / f"burst_l1pl350cl_r2.0_w3000_s{sd}.yaml")


@pytest.mark.parametrize("seed, cap", [(14, 20), (15, 0), (15, -3), (15, 2.5), (15, True), (15, "20")])
def test_config_text_refuses_other_seeds_and_bad_caps(seed, cap):
    with pytest.raises(ValueError):
        D.config_text(seed, cap)


def test_write_configs_writes_new_files_only(tmp_path):
    caps = {15: 26, 16: 25, 17: 28, 18: 24, 19: 27}
    f = tmp_path / "caps.txt"
    f.write_text('{"seed": 15, "cap": 26}\n' + json.dumps({"caps": {str(k): v for k, v in caps.items()}}) + "\n")
    assert D.caps_from_file(f) == caps
    paths = D.write_configs(D.caps_from_file(f), tmp_path)
    assert [p.name for p in paths] == [f"burst_l1pl350cl_r2.0_w3000_s{s}_cap.yaml" for s in D.D1["seeds"]]
    assert [p.read_text() for p in paths] == [D.config_text(s, caps[s]) for s in D.D1["seeds"]]
    with pytest.raises(FileExistsError):
        D.write_configs(caps, tmp_path)
    with pytest.raises(ValueError):
        D.write_configs({15: 26}, tmp_path / "x")


def test_the_capped_folders_match_no_other_registrations_pattern():
    from analysis import gate, k1, k3, k3w
    names = [f"20261120-000000_{D.config_name(s)}" for s in D.D1["seeds"]]
    others = ([gate.reg19_spec(s)[k] for s in D.D1["seeds"] for k in ("control", "burst")]
              + [k1.closed_pattern(s) for s in D.D1["seeds"]] + [k1.open_pattern(2.0, s) for s in D.D1["seeds"]]
              + [k3.REG21["batch2_pattern"], k3w.REG21["batch2_pattern"]] + [p for reg, p, _ in W.SEALS if reg != "D1"]
              + [D.D1["drift_pattern"]])
    assert not [(n, p) for n in names for p in others if fnmatch.fnmatchcase(n, p)]
    assert all(fnmatch.fnmatchcase(n, D.run_pattern(s)) for n, s in zip(names, D.D1["seeds"]))
    for sd, name in D.D1["controls"].items():                                 # REG-19's ten are not D1's
        assert not fnmatch.fnmatchcase(name, D.run_pattern(sd))
        assert not fnmatch.fnmatchcase(D.D1["uncapped"][sd], D.run_pattern(sd))


def test_which_broad_globs_take_in_the_capped_folders_once_d1s_seal_lifts():
    """Rule F d1 r1, DG-O6, stated as a test: `gate.SURGE["pattern"]` (surge_table) and k3.reg21_table(1)'s
    `*_l1pl350cl_*` match the capped names; k3's batch 1 and REG-22's batch 1 keep only their listed run ids, so their
    tables do not change; `gate.sweep_rows` and `tables.sweep_table` keep sweep runs only (no `sweep_parent` here)."""
    from analysis import c2, gate, k3
    names = [f"20261120-000000_{D.config_name(s)}" for s in D.D1["seeds"]]
    assert all(fnmatch.fnmatchcase(n, gate.SURGE["pattern"]) for n in names)
    assert all(fnmatch.fnmatchcase(n, "*_l1pl350cl_*") for n in names)
    assert not set(names) & (set(k3.REG21["batch1"]) | set(c2.REG22["runs"]))
    assert "sweep_parent" not in D.resolved(15, 27) or D.resolved(15, 27)["sweep_parent"] is None


def _seal_env(tmp_path, monkeypatch, headings):
    d = tmp_path / "decisions.md"
    d.write_text("".join(h + "\n" for h in headings))
    monkeypatch.setattr(W, "DECISIONS", d)
    monkeypatch.delenv("AFTERSHOCK_UNSEAL", raising=False)
    return d


def test_d1_seal_covers_its_five_names_and_lifts_only_on_its_result(tmp_path, monkeypatch):
    """Rule F d1 r1, DG3 (trace T3): the caps entry's heading, `[RESULT] D1 caps ...`, `[RESULT] D1: ...` and
    `[RESULT] D1-caps` lift nothing; only `## <date> · [RESULT] D1 (C2, session cap)...` does."""
    d = _seal_env(tmp_path, monkeypatch, [
        "## 2026-11-14 · [REG] D1 (C2, session cap): draft", "- names [RESULT] D1 (C2, session cap) in a body line",
        "## 2026-11-15 · [RESULT] D1 caps (registered computation on REG-19's five controls): 26, 25, 28, 24, 27",
        "## 2026-11-15 · [RESULT] D1 caps: 26, 25, 28, 24, 27", "## 2026-11-15 · [RESULT] D1: cap values",
        "## 2026-11-15 · [RESULT] D1-caps", "## 2026-11-15 · [OPS] D1: caps computed",
        "## 2026-11-15 · [RESULT] D10: x", "## 2026-11-15 · [RESULT] D2 (C2, caching off): x",
        "## 2026-11-16 · [CORR] [RESULT] D1 (C2, session cap) quoted"])
    names = [f"20261120-000000_{D.config_name(s)}" for s in D.D1["seeds"]]
    assert [W.sealed_by(n) for n in names] == ["D1"] * 5
    assert W.sealed_by("20261120-000000_burst_l1pl350cl_r2.0_w3000_s14_cap") is None
    assert W.sealed_by("20261112-061951_burst_l1pl350cl_r2.0_w3000_s15") != "D1"
    monkeypatch.setenv("AFTERSHOCK_UNSEAL", "D1")
    assert W.sealed_by(names[0]) is None
    monkeypatch.delenv("AFTERSHOCK_UNSEAL")
    assert W.sealed_by(names[0]) == "D1"
    d.write_text(d.read_text() + "## 2026-11-20 · [RESULT] D1 (C2, session cap): supports, 5 of 5\n")
    assert W.sealed_by(names[0]) is None


def test_pinned_runs_are_reg19s_counted_ten():
    assert D.D1["seeds"] == (15, 16, 17, 18, 19)
    for sd in D.D1["seeds"]:
        assert D.D1["controls"][sd].endswith(f"_stage2_control_l1pl350cl_r2.0_w3000_s{sd}")
        assert D.D1["uncapped"][sd].endswith(f"_burst_l1pl350cl_r2.0_w3000_s{sd}")
    assert D.D1["controls"][18] == "20261113-165516_stage2_control_l1pl350cl_r2.0_w3000_s18"   # attempt 3, not 2


def test_constants_are_the_ones_on_record():
    from analysis.k2 import E0
    from analysis.c2 import C2
    assert D.D1["floor_ol"] == E0["floor_8"] and D.D1["warm_cl"] == E0["warm_cl_8"] and C2["min_kv"] == 0.80
    assert D.D1["reg19_k_n"] == (5, 5) and D._cp_lower(5, 5) == pytest.approx(0.05 ** 0.2, abs=1e-6)   # 0.549


def test_first_order_bound():
    f = D.first_order(26)
    assert f["think"] == pytest.approx(8.75) and f["kv_max"] == pytest.approx((26 - 8.75) * 0.951 / 30)
    assert f["cap_kv_080"] == pytest.approx(8.75 + 0.80 * 30 / 0.951) and 33.9 < f["cap_kv_080"] < 34.1
    assert 38.6 < f["cap_kv_095"] < 38.8 and D.first_order(5)["kv_max"] == 0.0


# ---------------------------------------------------------------- the cap's value

def _q(rows):
    q = pd.DataFrame(rows, columns=["request_id", "session_id", "turn", "t_sent", "t_end", "t_arrived", "t_admitted"])
    q["prompt_tokens_planned"] = np.where(q.session_id >= 90, 64, 2176)
    return {"requests": q, "cfg": {"trigger": {"kind": "burst", "at_s": 10.0, "prompt_tokens": 64},
                                   "workload": {"duration_s": 20.0}}, "dir": Path("synthetic")}


SMALL = _q([[1, 0, 0, 0.0, 1.0, 0.0, 0.0], [2, 0, 1, 2.0, 3.0, None, None],     # session 0: [0, 3)
            [3, 1, 0, 1.0, 2.0, 1.0, 1.0], [4, 1, 1, 3.0, 4.0, None, None],     # session 1: [1, 4)
            [5, 2, 0, 2.5, None, 2.5, 2.5],                                     # session 2: [2.5, inf)
            [6, 3, 0, 12.0, 12.5, 11.0, 12.0],                                  # session 3: waited 1 s, [12, 12.5)
            [7, 4, 0, None, None, 12.2, None],                                  # session 4: never admitted
            [8, 90, 0, 1.5, 1.6, None, None]])                                  # a burst request


def test_peak_is_cap_max_with_its_time_and_the_pre_burst_peak():
    p = D.peak(SMALL, before=10.0)
    assert p["value"] == capa.max_sessions_in_service(SMALL) == 3 and p["t_first"] == 2.5 and p["before"] == 3
    assert D.peak(SMALL, before=2.0)["before"] == 2


def test_cap_value_refuses_a_run_without_sessions():
    empty = _q([[8, 90, 0, 1.5, 1.6, None, None]])
    with pytest.raises(ValueError):
        D.cap_value(empty)


def test_cap_queue_counts_sessions_between_arrival_and_admission():
    x = D.cap_queue(SMALL, np.array([0.5, 11.5, 12.1, 12.3, 19.0]))
    assert list(x) == [0, 1, 0, 1, 1]          # session 3 waits [11, 12); session 4 from 12.2 to the end
    assert np.isnan(D.cap_queue({**SMALL, "requests": SMALL["requests"].drop(columns=["t_arrived"])}, [1.0])).all()


def test_slots_invariant_and_idle_share():
    s = D.slots(SMALL, cap=3)
    assert s["max_held"] == 3 and s["holds"] is True
    assert D.slots(SMALL, cap=2)["holds"] is False
    assert 0.0 <= s["idle_share"] <= 1.0
    # DJ-O1 / DM3: session 3 waits [11, 12) with one slot held; session 4 waits from 12.2 to the record's end (20 s)
    # while at most two slots are held: the longest stretch is 7.8 s, exact on the event sweep
    assert s["max_idle_stretch_s"] == pytest.approx(7.8)
    assert D.slots({**SMALL, "requests": SMALL["requests"].drop(columns=["t_arrived"])}, 3)["max_idle_stretch_s"] == 0
    assert D.harness_fault(s) is (s["idle_share"] > D.D1["max_idle_share"])
    assert D.harness_fault({"holds": False, "idle_share": 0.0}) is True                 # over the cap
    assert D.harness_fault({"holds": True, "idle_share": 0.2}) is True                  # a slot left free while waiting
    assert D.harness_fault({"holds": True, "idle_share": 0.01}) is False


def test_waits_apart_before_the_burst():
    w = D.waits(SMALL)
    assert w["all"]["n_sessions"] == 5 and w["all"]["n_never_admitted"] == 1 and w["all"]["max_s"] == 1.0
    assert w["before_burst"]["n_sessions"] == 3 and w["before_burst"]["n_waited"] == 0


def test_cap_queue_at_the_bursts_end_and_at_the_exit():
    """DJ-O4 / DM3: values at two moments, not a span's mean; NaN when the exit is unknown."""
    got = D.cap_queue_at(SMALL, 11.5, math.nan)
    assert got["burst_end"] == 1.0 and math.isnan(got["exit"])
    assert D.cap_queue_at(SMALL, 0.5, 12.3) == {"burst_end": 0.0, "exit": 1.0}


# ---------------------------------------------------------------- the label

def lab(**kw):
    return D.label(make_run(**kw))["label"]


GROW = lambda t: 0.4 * (t - 900.0) if t >= 900 else 0.0      # the cap's queue grows from the burst on
DRAIN = lambda t: max(0.0, 400.0 - 350.0 * (t - 900.0) / 3180.0) if t >= 900 else 0.0   # a queue that shrinks


def test_warm_server_and_empty_cap_queue_is_recovered():
    out = D.label(make_run(wait=lambda t: 300.0 if 900 <= t < 1500 else 0.0))
    assert out["label"] == "recovered" and out["cap_queue"]["end"]["mean"] == 0.0
    assert out["windows"] == {"base": (300.0, 900.0), "end": (3480.0, 4080.0)}


def test_warm_server_with_a_shrinking_cap_queue_is_recovered_cap_draining():
    out = D.label(make_run(wait=DRAIN))
    assert out["label"] == "recovered_cap_draining" and out["cap_queue"]["end"]["slope"] < 0


def test_warm_server_with_a_growing_cap_queue_is_server_only():
    assert lab(wait=GROW) == "server_only"
    assert lab(wait=lambda t: np.inf if t >= 3000 else 0.0) == "server_only"     # never admitted from 3000 s


def test_cold_reuse_needs_the_caps_backlog_to_be_stuck():
    """Rule F d1 r1, DG1: the cap holds the server's line near 0, so a cold reuse with no line at the server or at the
    cap is `partial` (the system carries its load at a lower reuse), never stuck and never recovered."""
    out = D.label(make_run(reuse_after=0.0, q_after=0.0, kv_after=0.6))
    assert out["label"] == "partial" and out["cap_queue"]["end"]["mean"] == 0.0 and out["cap_backlogged"] is False
    assert lab(reuse_after=0.0, q_after=0.0, kv_after=0.6, wait=GROW) == "stuck"
    assert lab(reuse_after=0.0, q_after=5.0, kv_after=0.95, wait=GROW) == "stuck"
    assert lab(reuse_after=0.0, kv_after=0.95, wait=DRAIN) == "partial"           # backlogged, but draining


def test_trace_t1_lower_reuse_without_any_backlog_is_partial():
    """T1: reuse 0.93 after the burst against 1.00 before, no line anywhere, KV 0.5: not stuck (was stuck_kv_free)."""
    out = D.label(make_run(reuse_after=0.93, q_after=0.0, kv_after=0.5))
    assert out["reuse"]["base"] == pytest.approx(1.0) and out["reuse"]["end"] == pytest.approx(0.93, abs=1e-3)
    assert out["label"] == "partial"
    assert D.outcome(["partial"] * 3 + ["recovered"] * 2)["decision"] == "mixed"


def test_trace_t1c_cold_reuse_with_a_growing_cap_queue_is_stuck():
    """T1c: reuse 0, the cap's queue growing to an end mean of tens of sessions: stuck, KV class `free` at KV 0.5."""
    out = D.label(make_run(reuse_after=0.0, q_after=0.0, kv_after=0.5, wait=lambda t: 0.1 * (t - 900.0) if t >= 900
                           else 0.0))
    assert out["cap_queue"]["end"]["mean"] > 50 and out["cap_queue"]["end"]["slope"] > 0
    assert out["cap_backlogged"] is True and out["label"] == "stuck" and out["kv_class"] == "free"


def test_the_kv_gauge_is_a_readout_not_part_of_the_stuck_label():
    """Author, the study log 2026-11-14 (D1 goes behind D2): under caps below ~34 the gauge cannot reach 0.80, so its
    class would follow the cap's value. One `stuck` label; `kv_class` is reported (full, free, or None when missing),
    and a missing gauge no longer turns a stuck seed into `unclear`."""
    for kv, cls in ((0.95, "full"), (0.5, "free"), (math.nan, None)):
        out = D.label(make_run(reuse_after=0.0, kv_after=kv, wait=GROW))
        assert out["label"] == "stuck" and out["kv_class"] == cls
    assert D.label(make_run())["kv_class"] in ("free", "full")       # reported on every label, not only stuck


def test_backlogged_needs_a_slope_only_above_the_baseline():
    v = VERDICT
    lvl = lambda base, end, slope: {"base": {"mean": base, "slope": 0.0}, "end": {"mean": end, "slope": slope}}
    assert D._backlogged(lvl(0.0, 0.5, math.nan), v) is False          # at its baseline: no slope needed
    assert D._backlogged(lvl(0.0, 5.0, math.nan), v) is None           # above it, whether it drains is unknown
    assert D._backlogged(lvl(0.0, 5.0, 0.01), v) is True
    assert D._backlogged(lvl(0.0, 5.0, -0.01), v) is False             # empties in 500 s <= 3600 s
    assert D._backlogged(lvl(0.0, 100.0, -0.01), v) is True            # 10,000 s > 3600 s: not draining


def test_a_climb_rules_out_stuck():
    assert lab(reuse_after=0.5, reuse_prev=0.3, kv_after=0.6, wait=GROW) == "rewarming"
    assert lab(reuse_after=0.3, reuse_prev=0.3, kv_after=0.6, wait=GROW) == "stuck"


def test_rewarming_and_partial_seeds_with_a_cap_backlog_are_possibly_stuck():
    """Rule F d1 r2, DJ-O3, and design review d1 r2, DM3 / R16: `cap_backlogged` is computed in the rewarming branch too,
    and a rewarming or partial seed whose cap queue ends above its baseline + 1.0 (draining or not) is "possibly stuck";
    a reported readout, never a label change."""
    as_row = lambda out, label=None: {"label": label or out["label"], "label_values": out}
    out = D.label(make_run(reuse_after=0.5, reuse_prev=0.3, kv_after=0.6, wait=GROW))
    assert out["label"] == "rewarming" and out["cap_backlogged"] is True and out["cap_above_base"] is True
    assert D.possibly_stuck(as_row(out))
    out = D.label(make_run(reuse_after=0.5, reuse_prev=0.3, kv_after=0.6))
    assert out["label"] == "rewarming" and out["cap_backlogged"] is False and out["cap_above_base"] is False
    assert not D.possibly_stuck(as_row(out))
    out = D.label(make_run(reuse_after=0.0, kv_after=0.95, wait=DRAIN))         # partial because it drains
    assert out["label"] == "partial" and out["cap_backlogged"] is False and out["cap_above_base"] is True
    assert D.possibly_stuck(as_row(out))
    out = D.label(make_run(reuse_after=0.0, kv_after=0.6))
    assert out["label"] == "partial" and out["cap_above_base"] is False and not D.possibly_stuck(as_row(out))
    out = D.label(make_run(reuse_after=0.0, kv_after=0.6, wait=GROW))
    assert out["label"] == "stuck" and out["cap_above_base"] is True and not D.possibly_stuck(as_row(out))
    assert D.label(make_run())["cap_above_base"] is False
    out = D.label(make_run(reuse_after=0.0, kv_after=0.95, wait=DRAIN))         # a flagged seed is listed apart
    assert not D.possibly_stuck(as_row(out, "unclear"))


def test_the_label_reads_reuse_not_the_hit_counter():
    assert lab(hit_after=0.6) == "recovered"                       # extra first turns lower hit, not reuse
    assert lab(reuse_after=0.0, hit_after=0.85, kv_after=0.6, wait=GROW) == "stuck"


def test_a_server_line_above_baseline_is_not_recovered():
    assert lab(q_after=3.0) == "unclear"


def test_bad_baseline_and_missing_values():
    assert lab(base_pf=0.9) == "bad_baseline"
    # KV misses the window: since the author's 2026-11-14 decision the gauge is a readout, so the seed stays stuck
    out = D.label(make_run(reuse_after=0.0, kv_after=0.6, wait=GROW, gauge_gap=(3500, 3600)))
    assert out["label"] == "stuck" and out["kv_class"] is None
    r = make_run()
    r["requests"] = r["requests"].drop(columns=["t_arrived", "t_admitted"])
    assert D.label(r)["label"] == "unclear"                                     # no cap queue: not a capped run


# ---------------------------------------------------------------- readouts

def test_spans_and_the_load_reading():
    r = make_run(reuse_after=1.0)
    sp = D.spans(r)
    assert len(sp) == 10 and sp[0]["span"] == (1080.0, 1380.0) and sp[-1]["span"] == (3780.0, 4080.0)
    assert sp[3]["server_rate"] == pytest.approx(2.0, abs=0.02) and sp[3]["reuse"] == pytest.approx(1.0)
    v = r["cfg"]["verdict"]
    cold = lambda rate: {"reuse": 0.0, "server_rate": rate}
    warm = {"reuse": 1.0, "server_rate": 2.0}
    assert D.load_reading([warm] * 10, None, 1.0, v)["reading"] == "never_cold"
    assert D.load_reading([cold(1.75)] * 2 + [warm] * 8, [cold(1.8)] * 10, 1.0, v)["reading"] == "in_window"
    got = D.load_reading([cold(1.75), cold(1.5)] + [warm] * 8, [cold(1.8)] * 10, 1.0, v)
    assert got["reading"] == "below_floor" and got["rewarm_span"] == 2 and got["cold"][0]["uncapped_server_rate"] == 1.8
    assert D.load_reading([cold(1.75)] * 10, None, 1.0, v)["reading"] == "no_rewarm"
    assert D.load_reading([{"reuse": math.nan, "server_rate": 1.7}] + [warm] * 9, None, 1.0, v)["reading"] == "undefined"
    assert D.load_reading([warm] * 10, None, math.nan, v)["reading"] == "undefined"


def test_preemptions_per_span():
    """Rule F d1 r2, DJ-O4 / DM3: the rise of vllm:num_preemptions_total over a span, first to last scrape inside it
    (as tables._preemptions); NaN without the counter, with a scrape gap, or when it goes down (a restart)."""
    r = make_run()
    assert math.isnan(D.preemptions(r, 1080.0, 1380.0)) and math.isnan(D.spans(r)[0]["preemptions"])
    m = r["metrics"]
    m[D.PREEMPT] = np.cumsum(np.where(m.t >= 1080, 0.1, 0.0))
    sp = D.spans(r)
    assert sp[0]["preemptions"] == pytest.approx(29.9) and sp[5]["preemptions"] == pytest.approx(29.9)
    assert D.preemptions(r, 300.0, 900.0) == 0.0
    gap = {**r, "metrics": m[(m.t < 1200) | (m.t > 1220)]}
    assert math.isnan(D.preemptions(gap, 1080.0, 1380.0)) and D.preemptions(gap, 1380.0, 1680.0) == pytest.approx(29.9)
    m2 = m.copy()
    m2.loc[m2.t == 1500, D.PREEMPT] = 0.0
    assert math.isnan(D.preemptions({**r, "metrics": m2}, 1380.0, 1680.0))


def test_clear_time_is_the_first_60s_window_from_the_exit_back_near_the_baseline():
    """Rule F d1 r2, DJ-O5 / DM3: windows of clear_s from the exit, reuse within recovered_hit_drop of the baseline over
    at least min_turns turns; None if none is, or if the exit is unknown."""
    ex = 1109.5833
    assert D.D1["clear_s"] == 60.0
    assert D.clear_time(make_run(), ex) == pytest.approx(ex)
    assert D.clear_time(make_run(reuse_fn=lambda t: 0.0 if t < 2000 else 1.0), ex) == pytest.approx(ex + 15 * 60)
    assert D.clear_time(make_run(reuse_fn=lambda t: 0.0 if t < 1300 else 1.0), ex) == pytest.approx(ex + 4 * 60)
    assert D.clear_time(make_run(reuse_after=0.0), ex) is None
    assert D.clear_time(make_run(), math.nan) is None
    assert D.clear_time(make_run(reuse_after=0.95), ex) == pytest.approx(ex)          # within 0.06 of 1.0


def test_planned_end_rates_from_the_configs_alone():
    """Rule F d1 r2, DJ-O2 / DM3: planned session starts per second over [3480, 4080) s and its halves, from the
    schedule alone; the values rule F round 2 tabled from the configs (rulef-d1-draft2-r2.md, section 1)."""
    want = {15: (0.2567, 0.2633, 0.2500), 16: (0.2550, 0.2233, 0.2867), 17: (0.2417, 0.2200, 0.2633),
            18: (0.2350, 0.2067, 0.2633), 19: (0.2683, 0.2800, 0.2567)}
    for sd in D.D1["seeds"]:
        got = D.planned_end_rates(D.resolved(sd, 27))
        assert (got["end"], got["first_half"], got["second_half"]) == pytest.approx(want[sd], abs=5e-5)
        assert got == D.planned_end_rates(D._burst_cfg(sd))                   # the cap does not enter the schedule


def test_onset_class_separates_the_bursts_own_transient_from_a_formed_cold_state():
    """Rule F d1 r1, DG10: a cut seed is `never_cold`, `burst_only` (cold only in spans that start before the last
    burst request ended), `formed_then_cleared` (a cold span starting at or after the exit), or `undefined`."""
    v = VERDICT
    sp = lambda i, reuse: {"span": (1080.0 + 300 * i, 1380.0 + 300 * i), "reuse": reuse, "server_rate": 1.75}
    warm = [sp(i, 1.0) for i in range(10)]
    assert D.onset_class(D.load_reading(warm, None, 1.0, v, 1200.0)) == "never_cold"
    burst_only = [sp(0, 0.0)] + warm[1:]
    assert D.onset_class(D.load_reading(burst_only, None, 1.0, v, 1200.0)) == "burst_only"
    formed = [sp(0, 0.0), sp(1, 0.0), sp(2, 0.0)] + warm[3:]
    lr = D.load_reading(formed, None, 1.0, v, 1200.0)
    assert lr["reading"] == "in_window" and [c["after_exit"] for c in lr["cold"]] == [False, True, True]
    assert D.onset_class(lr) == "formed_then_cleared"
    assert D.onset_class(D.load_reading(formed, None, 1.0, v, math.nan)) == "undefined"      # exit unknown
    assert D.onset_class(D.load_reading([sp(i, 0.0) for i in range(10)], None, 1.0, v, 1200.0)) == "undefined"
    # rule F d1 r2, DJ2: every span counts, not only those before the first re-warm
    late = [sp(0, 1.0)] + [sp(i, 0.2) for i in (1, 2, 3)] + [sp(i, 1.0) for i in range(4, 10)]
    lr = D.load_reading(late, None, 1.0, v, 1200.0)
    assert lr["reading"] == "never_cold" and D.onset_class(lr) == "formed_then_cleared"
    gap = [sp(0, 0.0), sp(1, 0.95), sp(2, 0.5), sp(3, 0.6)] + [sp(i, 1.0) for i in range(4, 10)]
    lr = D.load_reading(gap, None, 1.0, v, 1200.0)
    assert lr["rewarm_span"] == 1 and D.onset_class(lr) == "formed_then_cleared"
    tail = [sp(i, 1.0) for i in range(9)] + [sp(9, 0.5)]                     # cold again in the last span
    assert D.onset_class(D.load_reading(tail, None, 1.0, v, 1200.0)) == "undefined"
    holes = burst_only[:5] + [{**sp(5, 1.0), "reuse": math.nan}] + burst_only[6:]   # a NaN span after the re-warm
    assert D.onset_class(D.load_reading(holes, None, 1.0, v, 1200.0)) == "undefined"
    rows = [{"label": "recovered", "onset": "never_cold"}, {"label": "recovered_cap_draining", "onset": "burst_only"},
            {"label": "recovered", "onset": "formed_then_cleared"}, {"label": "partial", "onset": "never_cold"}]
    assert D.onset_split(rows) == {"never_cold": 1, "burst_only": 1, "formed_then_cleared": 1, "undefined": 0}


# ---------------------------------------------------------------- the matrix

@pytest.mark.parametrize("labels, want", [
    (["recovered"] * 5, "supports"),
    (["recovered", "recovered", "recovered_cap_draining", "unclear", "rewarming"], "supports"),
    (["recovered"] * 4 + ["stuck"], "mixed"),                     # one seed stuck under the cap blocks `supports`
    (["stuck"] * 3 + ["recovered"] * 2, "refutes"),
    (["server_only"] * 3 + ["recovered"] * 2, "admission_only"),
    (["recovered", "recovered", "unclear", "unclear", "bad_baseline"], "mixed"),
    (["recovered", "recovered", "partial", "partial", "partial"], "mixed"),
    (["recovered", "recovered", "recovered", "partial", "partial"], "supports"),
    (["recovered", "recovered"], "too_few"),
    # design review d1 r2, DM2: a run flagged by harness_fault comes in as `unclear` and stays in n (these two cases had
    # harness_fault labels, which left n: `supports` and `too_few`)
    (["recovered", "recovered", "unclear", "unclear", "recovered"], "supports"),
    (["recovered", "unclear", "unclear", "unclear", "recovered"], "mixed"),
    # rule F d1 r2, DJ1's point kept under one stuck label (author 2026-11-14): most seeds stuck is never `mixed`
    (["stuck"] * 3 + ["partial", "recovered"], "refutes"),
    (["stuck"] * 4 + ["recovered"], "refutes"),
    (["stuck"] * 5, "refutes"),
    (["stuck"] * 2 + ["recovered"] * 3, "mixed"),
    (["stuck"] * 3 + ["unclear"] * 2, "refutes"),
    (["stuck", "stuck", "server_only", "server_only", "server_only"], "admission_only"),
])
def test_outcome_rules(labels, want):
    assert D.outcome(labels)["decision"] == want


def test_outcome_refuses_a_harness_fault_label():
    """design review d1 r2, DM2: no path of the registered computation takes a valid capped run out of n, so `outcome`
    refuses the old harness_fault label (and any label outside LABELS)."""
    with pytest.raises(ValueError, match="harness_fault"):
        D.outcome(["harness_fault"] + ["recovered"] * 4)
    with pytest.raises(ValueError):                         # the two KV classes are no longer labels (author 2026-11-14)
        D.outcome(["recovered"] * 4 + ["stuck_kv_free"])
    with pytest.raises(ValueError):
        D.outcome(["recovered"] * 4 + ["stuck_kv_full"])
    assert "harness_fault" not in D.LABELS and "harness_faults" not in D.outcome(["recovered"] * 5)


def test_outcome_bounds():
    o = D.outcome(["recovered"] * 5)
    assert o["k_cut"] == 5 and o["k_stuck"] == 0 and o["n"] == 5
    assert o["cp_upper_stuck"] == pytest.approx(1 - 0.05 ** 0.2, abs=1e-6)          # 0.451
    assert o["cp_upper_not_cut"] == pytest.approx(1 - 0.05 ** 0.2, abs=1e-6) and o["below_reg19"] is True
    assert o["cp_lower_cut"] == pytest.approx(0.05 ** 0.2, abs=1e-6) and o["mcnemar_p"] == pytest.approx(1 / 32)
    o = D.outcome(["recovered"] * 4 + ["stuck"])
    assert o["cp_upper_stuck"] == pytest.approx(0.6574, abs=1e-3) and o["mcnemar_p"] == pytest.approx(1 / 16)
    o = D.outcome(["recovered"] * 4, n_seeds=5)                     # a seed not run (DM2: a flagged run stays in n)
    assert o["n"] == 4 and o["n_seeds"] == 5
    assert o["cp_upper_not_cut"] == pytest.approx(1 - 0.05 ** 0.25, abs=1e-6) and o["below_reg19"] is True   # 0.527
    o = D.outcome(["unclear"] + ["recovered"] * 4)                  # a flagged run: 1 of 5 not cut, 0.657
    assert o["n"] == 5 and o["below_reg19"] is False
    o = D.outcome(["server_only"] * 3 + ["recovered", "recovered_cap_draining"])
    assert o["decision"] == "admission_only" and o["k_cut"] == 2 and o["k_cut_server_side"] == 5


def test_trace_t4_undecided_seeds_do_not_separate_the_cells():
    """T4: 3 recovered and 2 unclear is `supports` with k_stuck 0 of 5 (0.451), but the seeds not cut may be stuck:
    cp_upper(2, 5) = 0.811 is not below REG-19's 0.549, so the cells are not said to separate."""
    o = D.outcome(["recovered"] * 3 + ["unclear"] * 2)
    assert o["decision"] == "supports" and o["cp_upper_stuck"] == pytest.approx(0.451, abs=1e-3)
    assert o["cp_upper_not_cut"] == pytest.approx(cp_upper(2, 5), abs=1e-9) == pytest.approx(0.811, abs=1e-3)
    assert o["below_reg19"] is False and o["reg19_lower"] == pytest.approx(0.549, abs=1e-3)
    assert D.outcome(["recovered"] * 4 + ["partial"])["below_reg19"] is False             # 1 of 5 not cut: 0.657
    assert D.outcome(["recovered"] * 3)["below_reg19"] is False                           # 0 of 3: 0.632


def test_predicted_matrix_is_the_exact_enumeration():
    p = D.D1["prediction"]
    assert set(p) == set(D.LABELS) | {"harness_fault"} and sum(p.values()) == pytest.approx(1.0)
    m = D.predicted_matrix()
    assert sum(m["decision"].values()) == pytest.approx(1.0) and sum(m["p_k_cut"]) == pytest.approx(1.0)
    from itertools import product                         # brute force over ordered draws, n = 3
    labs, brute = sorted(p), {}
    for combo in product(labs, repeat=3):
        w = math.prod(p[x] for x in combo)
        d = D.outcome(["unclear" if x == "harness_fault" else x for x in combo])["decision"]   # DM2: flagged = unclear
        brute[d] = brute.get(d, 0.0) + w
    small = D.predicted_matrix(n=3)["decision"]
    assert set(small) == set(brute) and all(small[k] == pytest.approx(brute[k]) for k in brute)
    with pytest.raises(ValueError):
        D.predicted_matrix({"recovered": 0.5})
    assert D.D1["prediction"]["harness_fault"] == 0.01                  # the belief is kept; only its counting changed
    # the draft's DERIVED prediction numbers (d1_draft3.md, "Prediction"), from D1["prediction"] (BELIEF) alone
    dec = m["decision"]
    assert "too_few" not in dec                                         # a flagged seed stays in n: P(too_few) = 0
    assert {k: round(v, 4) for k, v in dec.items()} == {"supports": 0.7628, "mixed": 0.2364, "refutes": 0.0006,
                                                       "admission_only": 0.0003}
    # one stuck label (author 2026-11-14): refutes takes the old refutes, cap_did_not_cut and stuck_split together
    assert dec["refutes"] == pytest.approx(0.000602, abs=5e-7)
    assert m["p_supports_below_reg19"] == pytest.approx(0.2536, abs=5e-5)
    assert m["e_k_cut"] == pytest.approx(3.80, abs=5e-3) and m["e_k_stuck"] == pytest.approx(0.20, abs=5e-3)
    assert [round(x, 4) for x in m["p_k_cut"]] == [0.0008, 0.0126, 0.0798, 0.2529, 0.4003, 0.2536]


# ---------------------------------------------------------------- end to end: fake run folders, `cap_values` and `table`

def _write(folder: Path, cfg: dict, run: dict | None, valid: bool, failed=()):
    """A run folder as harness/run.py leaves it, from a synthetic run (None: an invalid attempt's empty records)."""
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump({**cfg, "run_id": folder.name}))
    (folder / "checks.json").write_text(json.dumps({"valid": valid, "failed": list(failed)}))
    (folder / "env.json").write_text("{}")
    for f in ("events.jsonl", "trigger.jsonl"):
        (folder / f).write_text("")
    if run is None:
        for f in ("requests.jsonl", "metrics.jsonl", "gpu.jsonl"):
            (folder / f).write_text("")
        return
    q = run["requests"].drop(columns=["ttft"])
    with open(folder / "requests.jsonl", "w") as out:
        for rec in q.to_dict("records"):
            out.write(json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items()})
                      + "\n")
    with open(folder / "metrics.jsonl", "w") as out:
        for rec in run["metrics"].to_dict("records"):
            vals = {k: v for k, v in rec.items() if k != "t" and not (isinstance(v, float) and math.isnan(v))}
            out.write(json.dumps({"t": rec["t"], "values": vals}) + "\n")
    with open(folder / "gpu.jsonl", "w") as out:
        for t in np.arange(0.0, 4081.0, 5.0):
            out.write(json.dumps({"t": float(t), "util_pct": 90, "sm_clock_mhz": 1800.0, "power_w": 340.0,
                                  "temp_c": 60.0}) + "\n")


def _cfg(name: str) -> dict:
    from harness.config import load_config, with_defaults
    from harness.run import expand
    return expand(with_defaults(load_config(D.CONFIGS / f"{name}.yaml")))[0]


CAP = 10          # make_run's sessions: one every 4 s, each in service for 37 s, so at most 10 at once


@pytest.fixture(scope="module")
def fake_runs(tmp_path_factory):
    """Per seed REG-19's control and uncapped burst run under their pinned names, and capped runs:
    15 recovered, never cold; 16 recovered after a cold state that outlasted the burst's exit (1109.6 s);
    17 an invalid attempt, then a valid run, cold only in the first span (the burst's own transient);
    18 a cap that left a slot free while sessions waited (flagged by harness_fault: unclear, in n, DM2); 19 two invalid
    attempts only (not run)."""
    runs = tmp_path_factory.mktemp("runs")
    for sd in D.D1["seeds"]:
        _write(runs / D.D1["controls"][sd], _cfg(f"stage2_control_l1pl350cl_r2.0_w3000_s{sd}"),
               make_run(capped=False), True)
        _write(runs / D.D1["uncapped"][sd], _cfg(f"burst_l1pl350cl_r2.0_w3000_s{sd}"),
               make_run(reuse_after=0.0, q_after=100.0, kv_after=0.95, burst=True, capped=False), True)
    capped = lambda sd, stamp: runs / f"2026112{stamp}_{D.config_name(sd)}"
    _write(capped(15, "0-150000"), D.resolved(15, CAP), make_run(burst=True), True)
    _write(capped(16, "0-160000"), D.resolved(16, CAP),
           make_run(burst=True, reuse_fn=lambda t: 0.0 if t < 2000 else 1.0), True)
    _write(capped(17, "0-170000"), D.resolved(17, CAP), None, False, ["gpu_steady"])
    _write(capped(17, "0-180000"), D.resolved(17, CAP),
           make_run(burst=True, reuse_fn=lambda t: 0.0 if t < 1300 else 1.0), True)
    _write(capped(18, "1-180000"), D.resolved(18, CAP),
           make_run(burst=True, wait=lambda t: 50.0 if 2000 <= t < 2400 else 0.0), True)
    _write(capped(19, "1-190000"), D.resolved(19, CAP), None, False, ["recorder"])
    _write(capped(19, "1-200000"), D.resolved(19, CAP), None, False, ["recorder"])
    return runs


@pytest.fixture
def at_fake_runs(fake_runs, tmp_path, monkeypatch):
    _seal_env(tmp_path, monkeypatch, ["## 2026-11-13 · [RESULT] REG-19 (P0 at λ = 2.0): supports"])
    monkeypatch.setattr(L, "RUNS", fake_runs)
    monkeypatch.setenv("AFTERSHOCK_UNSEAL", "D1")
    return fake_runs


def test_cap_values_end_to_end_on_fake_controls(at_fake_runs):
    res = D.cap_values()
    assert res["caps"] == {sd: CAP for sd in D.D1["seeds"]}
    r = res["rows"][0]
    assert r["control"] == D.D1["controls"][15] and r["peak_before_burst"] == CAP and r["t_peak"] < 900
    assert r["mean_in_service_baseline"] == pytest.approx(37 / 4, abs=0.3)
    assert r["first_order"]["kv_max"] == pytest.approx((CAP - 8.75) * 0.951 / 30)


def test_table_end_to_end_on_fake_folders(at_fake_runs):
    """Rule F d1 r1, DG9: the invalid attempt is skipped, the spent seed is in `not_run`, every readout of `row`
    returns, and the seed with a slot left free counts in n as unclear with harness_fault True (design review d1 r2,
    DM2); DM3's readouts return in every row."""
    t = D.table()
    assert [r["seed"] for r in t["rows"]] == [15, 16, 17, 18] and t["not_run"] == [19]
    by = {r["seed"]: r for r in t["rows"]}
    assert by[17]["run"] == f"20261120-180000_{D.config_name(17)}" and by[17]["later_valid"] == []
    assert [by[s]["label"] for s in (15, 16, 17, 18)] == ["recovered", "recovered", "recovered", "unclear"]
    assert [by[s]["harness_fault"] for s in (15, 16, 17, 18)] == [False, False, False, True]
    assert by[18]["label_values"]["label"] == "recovered" and by[18]["slots"]["idle_share"] > 0.05
    assert by[18]["slots"]["max_idle_stretch_s"] >= 50.0 > by[15]["slots"]["max_idle_stretch_s"]
    assert [by[s]["onset"] for s in (15, 16, 17)] == ["never_cold", "formed_then_cleared", "burst_only"]
    assert t["onset_split"] == {"never_cold": 1, "burst_only": 1, "formed_then_cleared": 1, "undefined": 0}
    assert t["decision"] == "supports" and t["n"] == 4 and t["harness_faults"] == [18] and t["n_seeds"] == 5
    assert t["decision_underlying"] == "supports" and t["possibly_stuck"] == []
    assert t["below_reg19"] is False and t["cp_upper_not_cut"] == pytest.approx(cp_upper(1, 4), abs=1e-9)
    assert t["drift"] == {"status": "none"} and t["later_valid"] == {}
    ex = 1079.5833 + 30
    assert [by[s]["clear_60s"] for s in (15, 16, 17, 18)] == pytest.approx([ex, ex + 15 * 60, ex + 4 * 60, ex],
                                                                           abs=0.01)
    keys = {"seed", "cap", "run", "later_valid", "control", "uncapped", "label", "harness_fault", "label_values",
            "verdict", "verdict_uncapped", "load_reading", "onset", "spans", "uncapped_spans", "slots", "waits", "exit",
            "exit_uncapped", "planned_end", "cap_queue_at", "clear_60s", "clear_60s_uncapped", "levels", "shock",
            "shock_uncapped", "baseline_pair", "eviction"}
    for r in t["rows"]:
        assert set(r) == keys and r["cap"] == CAP
        assert len(r["spans"]) == len(r["uncapped_spans"]) == D.D1["n_spans"]
        assert all("preemptions" in s for s in r["spans"] + r["uncapped_spans"])
        assert r["planned_end"] == D.planned_end_rates(D.resolved(r["seed"], CAP))
        assert r["cap_queue_at"] == {"burst_end": 0.0, "exit": 0.0} and r["clear_60s_uncapped"] is None
        assert r["exit"] == pytest.approx(1079.5833 + 30, abs=0.01) and r["exit_uncapped"] == pytest.approx(r["exit"])
        assert isinstance(r["verdict"], str) and isinstance(r["verdict_uncapped"], str)
        assert set(r["eviction"]) == {"baseline", "after"} and "order_flag" in r["baseline_pair"]
        assert {"outstanding", "backlog_s"} <= set(r["shock"]) and {"kv", "n", "ok"} <= set(r["levels"])
        assert r["waits"]["all"]["n_sessions"] == 1010
    json.dumps(t, default=str)                       # the CLI's output is serialisable


def test_table_refuses_while_the_capped_folders_are_sealed(at_fake_runs, monkeypatch):
    monkeypatch.delenv("AFTERSHOCK_UNSEAL")
    with pytest.raises(W.WithheldError):
        D.table()


def harness_like(cap, s_warm=0.5, s_cold=2.0, kv_after=0.5, handover=0.002):
    """Rule F d1 r2, DJ3: a capped run whose records have the shape harness/loadgen.py writes when the cap binds and
    the server stays cold. Sessions every 4 s, 8 closed-loop turns 5 s apart (planned), FIFO slots (`SessionCap`),
    handed over `handover` s after the last reply; a request sent from 900 s on takes s_cold s (else s_warm) and a
    later turn sent then reuses nothing; the burst (2.4/s over [900, 1080), 30 s each) bypasses the cap. Deadline =
    last planned + 300 s. A session never admitted keeps only `t_arrived` on turn 0 and sends nothing; a turn not sent
    by the deadline is an 'unfinished' placeholder (t_sent None); one in flight at the deadline is 'unfinished' with
    t_sent set."""
    import heapq
    arrivals = np.arange(0.0, 4080.0, 4.0)
    deadline = arrivals[-1] + 35.0 + 300.0
    free, rows, rid, prev_admit = [0.0] * cap, [], 0, 0.0
    blank = lambda sid, k, a: dict(request_id=rid, session_id=sid, turn=k, t_planned=a + 5 * k, t_released=None,
                                   prompt_tokens_planned=2176 + 256 * k, output_tokens_planned=128, t_sent=None,
                                   t_first_token=None, t_end=None, prompt_tokens=None, output_tokens=None,
                                   cached_tokens=None, status="unfinished", error=None)
    for sid, a in enumerate(arrivals):
        e = heapq.heappop(free)
        admit = max(a, e + (handover if e > 0 else 0.0), prev_admit)
        prev_admit = admit
        if admit > deadline:
            for k in range(8):
                r = blank(sid, k, a)
                if k == 0:
                    r["t_arrived"] = a
                rows.append(r)
                rid += 1
            heapq.heappush(free, e)
            continue
        t_rel, last = admit, deadline
        for k in range(8):
            r = blank(sid, k, a)
            if k == 0:
                r["t_arrived"], r["t_admitted"] = a, admit
            if t_rel <= deadline:
                svc = s_cold if t_rel >= 900 else s_warm
                tf, te = t_rel + 0.3 * svc, t_rel + svc
                r.update(t_released=t_rel, t_sent=t_rel)
                if te <= deadline:
                    share = 1.0 if t_rel < 900 else 0.0
                    r.update(t_first_token=tf, t_end=te, prompt_tokens=2176 + 256 * k, output_tokens=128,
                             cached_tokens=0 if k == 0 else int(share * (2176 + 256 * (k - 1))), status="ok")
                    last, t_rel = te, te + 5.0
                else:
                    r["t_first_token"] = tf if tf <= deadline else None
                    last, t_rel = deadline, math.inf
            else:
                last = deadline          # the chain sleeps past the deadline and holds its slot until the cancel
            rows.append(r)
            rid += 1
        heapq.heappush(free, last)
    for j, tb in enumerate(np.arange(900.0, 1080.0, 1 / 2.4)):
        rows.append({**blank(100000 + j, 0, tb), "prompt_tokens_planned": 2944, "t_sent": tb, "t_first_token": tb + 1.0,
                     "t_end": tb + 30.0, "prompt_tokens": 2944, "output_tokens": 128, "cached_tokens": 0,
                     "status": "ok"})
        rid += 1
    q = pd.DataFrame(rows)
    q["ttft"] = q.t_first_token - q.t_released.fillna(q.t_planned).astype(float)
    t = np.arange(0.0, deadline + 1.0)
    burst, after = (t >= 900) & (t < 1080), t >= 1080
    m = pd.DataFrame({"t": t, "vllm:prefix_cache_hits_total": np.cumsum(np.where(after, 0.0, 80.0)),
                      "vllm:prefix_cache_queries_total": 100.0 * (t + 1),
                      "vllm:num_requests_waiting": np.where(burst, 40.0, 0.0), "vllm:num_requests_running": 10.0,
                      "vllm:kv_cache_usage_perc": np.where(burst, 0.97, np.where(after, kv_after, 0.15))})
    return {"cfg": None, "metrics": m, "requests": q, "dir": None}


def test_table_end_to_end_on_stuck_seeds_written_like_the_harness(tmp_path, monkeypatch):
    """Rule F d1 r2, DJ3 (DG9 completed): the outcome that changes C2's status the other way goes through `row` and
    `table` on records of the harness's shape (never-admitted sessions, unsent placeholders, turns cut at the
    deadline): the labels are stuck, the slot invariant holds, the hand-over gaps are no harness_fault, and three
    stuck seeds give `refutes` whatever their KV classes (2 free, 1 full: rule F's DJ1 case, one label since the
    author's 2026-11-14 decision), with the classes reported in `stuck_kv_class`."""
    runs = tmp_path / "runs"
    for sd in D.D1["seeds"]:
        _write(runs / D.D1["controls"][sd], _cfg(f"stage2_control_l1pl350cl_r2.0_w3000_s{sd}"),
               make_run(capped=False), True)
        _write(runs / D.D1["uncapped"][sd], _cfg(f"burst_l1pl350cl_r2.0_w3000_s{sd}"),
               make_run(reuse_after=0.0, q_after=100.0, kv_after=0.95, burst=True, capped=False), True)
    for sd, kv in ((15, 0.5), (16, 0.95), (17, 0.5)):
        _write(runs / f"20261120-1{sd}000_{D.config_name(sd)}", D.resolved(sd, CAP), harness_like(CAP, kv_after=kv),
               True)
    for sd in (18, 19):
        _write(runs / f"20261120-1{sd}000_{D.config_name(sd)}", D.resolved(sd, CAP), make_run(burst=True), True)
    _seal_env(tmp_path, monkeypatch, ["## 2026-11-13 · [RESULT] REG-19 (P0 at λ = 2.0): supports"])
    monkeypatch.setattr(L, "RUNS", runs)
    monkeypatch.setenv("AFTERSHOCK_UNSEAL", "D1")
    t = D.table()
    by = {r["seed"]: r for r in t["rows"]}
    assert [by[s]["label"] for s in D.D1["seeds"]] == ["stuck", "stuck", "stuck", "recovered", "recovered"]
    assert t["stuck_kv_class"] == {15: "free", 16: "full", 17: "free"}
    for s in (15, 16, 17):
        assert by[s]["slots"]["holds"] and by[s]["slots"]["idle_share"] < 0.01 and by[s]["slots"]["max_held"] == CAP
        assert by[s]["label_values"]["cap_backlogged"] is True and by[s]["waits"]["all"]["n_never_admitted"] > 0
        assert by[s]["onset"] == "undefined"
    assert t["decision"] == "refutes" and t["k_stuck"] == 3 and t["below_reg19"] is False
    json.dumps(t, default=str)


def test_a_flagged_stuck_seed_counts_as_unclear_and_decision_underlying_counts_it_stuck(tmp_path, monkeypatch):
    """design review d1 r2, DM2 (and rule F d1 r2, DJ-O1's margin): seed 15's records have the harness's shape with a
    0.6 s hand-over, so harness_fault flags it (rule F's section 1 table: idle_share 0.118 at 0.6 s); it stays in n as
    unclear, `label_values` keeps stuck, and `decision_underlying` gives refutes where the decision is mixed.
    Seeds 16 and 17 hand over in 2 ms and are not flagged; `max_idle_stretch_s` is the hand-over (DM3)."""
    runs = tmp_path / "runs"
    for sd in D.D1["seeds"]:
        _write(runs / D.D1["controls"][sd], _cfg(f"stage2_control_l1pl350cl_r2.0_w3000_s{sd}"),
               make_run(capped=False), True)
        _write(runs / D.D1["uncapped"][sd], _cfg(f"burst_l1pl350cl_r2.0_w3000_s{sd}"),
               make_run(reuse_after=0.0, q_after=100.0, kv_after=0.95, burst=True, capped=False), True)
    for sd, ho in ((15, 0.6), (16, 0.002), (17, 0.002)):
        _write(runs / f"20261120-1{sd}000_{D.config_name(sd)}", D.resolved(sd, CAP),
               harness_like(CAP, kv_after=0.5, handover=ho), True)
    for sd in (18, 19):
        _write(runs / f"20261120-1{sd}000_{D.config_name(sd)}", D.resolved(sd, CAP), make_run(burst=True), True)
    _seal_env(tmp_path, monkeypatch, ["## 2026-11-13 · [RESULT] REG-19 (P0 at λ = 2.0): supports"])
    monkeypatch.setattr(L, "RUNS", runs)
    monkeypatch.setenv("AFTERSHOCK_UNSEAL", "D1")
    t = D.table()
    by = {r["seed"]: r for r in t["rows"]}
    assert [by[s]["label"] for s in D.D1["seeds"]] == ["unclear", "stuck", "stuck", "recovered", "recovered"]
    assert by[15]["harness_fault"] is True and by[15]["label_values"]["label"] == "stuck"
    assert by[15]["slots"]["holds"] and by[15]["slots"]["idle_share"] > D.D1["max_idle_share"]
    assert by[15]["slots"]["max_idle_stretch_s"] == pytest.approx(0.6, abs=0.01)
    assert by[16]["harness_fault"] is False and by[16]["slots"]["max_idle_stretch_s"] < 0.01
    assert t["harness_faults"] == [15] and t["n"] == 5 and t["n_seeds"] == 5
    assert t["decision"] == "mixed" and t["k_stuck"] == 2 and t["counts"]["unclear"] == 1
    assert t["decision_underlying"] == "refutes"
    assert t["cp_upper_not_cut"] == pytest.approx(cp_upper(3, 5), abs=1e-9) and t["possibly_stuck"] == []
    for s in (15, 16, 17):                     # the cap's queue grows from the burst on: it is not empty at the exit
        assert by[s]["cap_queue_at"]["exit"] >= by[s]["cap_queue_at"]["burst_end"] >= 0
        assert by[s]["clear_60s"] is None
    json.dumps(t, default=str)


def test_two_valid_runs_of_one_seed_the_earliest_counts(monkeypatch):
    """DG-O4, as E1's `first_valid`: both are listed, the earliest counts, nothing raises."""
    mk = lambda name: {"dir": Path(name), "cfg": {**D.resolved(15, CAP), "run_id": name}, "checks": {"valid": True}}
    got = [mk(f"20261121-000000_{D.config_name(15)}"), mk(f"20261120-000000_{D.config_name(15)}")]
    monkeypatch.setattr(L, "find_runs", lambda pattern="*", valid_only=True: list(got))
    run, later = D.capped_run(15, CAP)
    assert run["dir"].name.startswith("20261120-") and later == [f"20261121-000000_{D.config_name(15)}"]
    with pytest.raises(ValueError):                  # the counted run must carry D1's config at that cap
        D.capped_run(15, CAP + 1)
    monkeypatch.setattr(L, "find_runs", lambda pattern="*", valid_only=True: [])
    assert D.capped_run(15, CAP) == (None, [])


def test_drift_readout_waits_for_reg20s_seal(tmp_path, monkeypatch):
    """DG-O2: REG-20's drift rerun is named while sealed and read only after REG-20's [RESULT]; D1 never unseals it."""
    monkeypatch.setattr(L, "RUNS", tmp_path / "runs")
    (tmp_path / "runs").mkdir()
    d = _seal_env(tmp_path, monkeypatch, ["## 2026-11-13 · [RESULT] REG-19: supports"])
    monkeypatch.setenv("AFTERSHOCK_UNSEAL", "D1")
    assert D.drift_readout() == {"status": "none"}
    name = "20261121-000000_burst_l1pl350cl_r2.0_w3000_s15_drift"
    _write(tmp_path / "runs" / name, _cfg("burst_l1pl350cl_r2.0_w3000_s15_drift"),
           make_run(reuse_after=0.0, q_after=100.0, kv_after=0.95, burst=True, capped=False), True)
    assert D.drift_readout() == {"status": "sealed", "by": ["REG-20"], "folders": 1}
    d.write_text(d.read_text() + "## 2026-11-22 · [RESULT] REG-20 (K1, open loop): x\n")
    got = D.drift_readout()
    assert got["status"] == "read" and got["run"] == name and isinstance(got["verdict"], str)
    assert got["cold_backlogged"] in (True, False, None)


# ---------------------------------------------------------------- end to end against fake_vllm

def test_end_to_end_cap_from_a_fake_control_then_a_capped_burst_run(tmp_path):
    from analysis.load import load_run
    from tests.test_e2e_fake import run_fake
    wl = {"rate": 12.0, "duration_s": 24, "warmup_s": 5, "output_tokens": 8,
          "sessions": {"turns": 3, "closed_loop": True, "turn_gap_s": {"dist": "exponential", "mean": 2.0}}}
    verdict = {**VERDICT, "baseline_s": 3, "watch_s": 10, "end_s": 3, "control_t_s": 10}
    common = {"slo": {"ttft_s": 1.0}, "verdict": verdict}
    (tmp_path / "c").mkdir()
    (tmp_path / "b").mkdir()
    control = load_run(run_fake(tmp_path / "c", workload=wl, **common))
    cap = D.cap_value(control)
    assert isinstance(cap, int) and cap >= 1
    burst = {"kind": "burst", "at_s": 8, "duration_s": 2, "rate": 6.0, "prompt_tokens": 64}
    run_dir = run_fake(tmp_path / "b", workload={**wl, "sessions": {**wl["sessions"], "cap": cap}}, trigger=burst,
                       **common)
    assert json.loads((run_dir / "checks.json").read_text())["valid"]
    run = load_run(run_dir)
    assert D.label(run)["label"] in D.LABELS
    assert D.slots(run, cap)["holds"] and not D.harness_fault(D.slots(run, cap))
    assert D.cap_queue(run, np.array([0.0]))[0] == 0
    w = D.waits(run)
    assert w["all"]["n_sessions"] >= w["before_burst"]["n_sessions"] >= 1
    assert len(D.spans(run)) == D.D1["n_spans"]
    from analysis.load import verdict            # `row`'s readout: load.verdict runs on a capped run's records
    assert isinstance(verdict(run)["verdict"], str)
