# aftershock

Code for *Short Prompts, Still Trapped: A Metastable Prefix-Cache Failure in vLLM* ([paper](https://arxiv.org/abs/2612.37815), [data](https://doi.org/10.5281/zenodo.24478010)).

A short burst of requests can leave a vLLM server running without its prefix cache long after the burst ends. This repository has the load generator, configs and analysis behind that result.

## Setup

Needs [uv](https://docs.astral.sh/uv/). No GPU is needed for the tests or the analysis.

```bash
uv sync --extra analysis
uv run pytest -q tests/test_load.py tests/test_turn_release.py tests/test_workload.py   # 84 passed
```

## Reproduce

See [docs/REPRODUCE.md](docs/REPRODUCE.md). Start with Figure 5, a 306 MB download.

New runs need a Linux host with an RTX 3090 (we used vLLM 0.32.0 and Qwen3-4B, at 350 W):

```bash
bash env/setup_vm.sh
uv run python -m harness.run configs/<name>.yaml
```

## Folders

- `harness/`: load generator
- `configs/`: one file per run or sweep
- `analysis/`: tables and figures
- `registrations/`: what each test fixed in advance, and its result
- `docs/`: reproduction, definitions, sources of the numbers

## Limits

One model, one GPU, one vLLM version, synthetic sessions, and one to five seeds per cell. Tests were pre-specified in our own commits, not in a third-party registry, and some results are post hoc. Details are in [docs/LIMITS.md](docs/LIMITS.md).

## Citation

```bibtex
@misc{kalmamatov2026short,
  title         = {Short Prompts, Still Trapped: A Metastable Prefix-Cache Failure in {vLLM}},
  author        = {Kalmamatov, Nurmukhammed and Tolubaeva, Munara},
  year          = {2026},
  eprint        = {2612.37815},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  doi           = {10.5281/zenodo.24752320}
}
```

## License

Code: MIT. Data, configs and docs: CC BY 4.0.
