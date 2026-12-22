# configs

One YAML file per run or sweep. Each file extends a parent through `extends`; `defaults.yaml` sits beneath the chain. A run folder holds the fully resolved config. A config is not edited once a run has used it.

Parts of the names:

| Part | Meaning |
|---|---|
| `burst`, `stage2_control`, `sweep` | burst run, the same schedule without a burst, sweep over request rates |
| `confirm` | burst with a long watch, then a lower load and a return |
| `l1` | the setup used in the paper |
| `pl350` | 350 W power limit |
| `cl`, `ol`, `dr` | closed-loop, open-loop, held turns |
| `r2.0` | planned rate, requests per second |
| `w3000` | seconds watched after the burst |
| `s15` | workload seed |
| `pc_on`, `pc_off` | prefix caching on or off |
| `b2048`, `b8192` | `--max-num-batched-tokens` |
