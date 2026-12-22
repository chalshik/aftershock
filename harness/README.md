# harness

Runs one experiment: starts vLLM, sends the load, records, and checks the run.

```bash
uv run python -m harness.run configs/<name>.yaml
```

This needs a Linux host with an RTX 3090 and the setup in `env/setup_vm.sh`. The schedule is written before the load starts, and everything goes into a new folder under `runs/`. A run from a dirty git tree is refused; `--allow-dirty` lets it start but marks it invalid.

- `run.py`: entry point
- `workload.py`: session schedule from the config's seed
- `loadgen.py`: sends the requests (open-loop, closed-loop or held turns, and the session caps)
- `recorder.py`: server metrics and GPU samples, once a second
- `checks.py`: the automatic validity checks, written to `checks.json`
- `config.py`, `env_snapshot.py`, `trigger.py`: config merging, the recorded environment, and the cache wipe (the burst is part of the schedule)
