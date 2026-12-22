# tests

```bash
uv sync --extra analysis
uv run pytest
```

The tests run against a simulated vLLM server (`fake_vllm.py`) and need no GPU and no run data. Tests that need run folders or unpublished files are skipped.

The end-to-end tests check request timing. On a busy machine they can fail with `client_lag`; rerun them with nothing else running.
