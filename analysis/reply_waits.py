"""How long a client waited for a reply: from a turn's release (its planned time when it has none) to the reply's end.

The lag behind the planned schedule (`gate.release_delay`) is not a wait that a client timeout would see; this is.
Usage: uv run python -m analysis.reply_waits <run folder> [...]
"""
import sys

from analysis.load import load_run


def reply_waits(run: dict) -> dict:
    """Longest wait over the requests that got a reply, in seconds, with their number and the number that did not."""
    q = run["requests"]
    ok = q[q.status == "ok"]
    start = ok.t_planned.astype(float)
    if "t_released" in ok:
        start = ok.t_released.astype(float).fillna(start)
    return {"n": len(ok), "not_ok": len(q) - len(ok), "max_s": float((ok.t_end - start).max())}


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        run = load_run(folder)
        w = reply_waits(run)
        print(f"{run['dir'].name}: {w['n']} replies, {w['not_ok']} without; longest wait {w['max_s']:.1f} s")
