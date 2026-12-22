import math

import pandas as pd

from analysis.reply_waits import reply_waits


def test_wait_runs_from_release_else_plan_and_skips_failures():
    q = pd.DataFrame({"status": ["ok", "ok", "error"], "t_planned": [0.0, 10.0, 0.0],
                      "t_released": [math.nan, 700.0, math.nan], "t_end": [5.0, 720.0, 999.0]})
    assert reply_waits({"requests": q}) == {"n": 2, "not_ok": 1, "max_s": 20.0}   # not 710: lag is no wait
    assert reply_waits({"requests": q.drop(columns="t_released")})["max_s"] == 710.0
