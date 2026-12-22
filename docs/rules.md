# Study rules

Code comments and configs cite these rules by letter or number.

## Working rules

- **A. Runs.** Each run had a numeric prediction and a decision that depended on its outcome. Thresholds were not chosen or widened after seeing the data they judge (A5).
- **B. Evidence tags.** `RUN(run, function)`: computed from a run. `SOURCE(path:symbol)`: vLLM 0.32.0 source. `FILE(path:line)`: a file. `PROBE(path)`: saved output. `DERIVED`: arithmetic shown in place. `BELIEF`: an assumption, not evidence.
- **C. Decisions.** Changes to the protocol, thresholds, checks, workload or seeds, and marking a run invalid beyond the automatic checks, were the author's decisions and were dated.
- **D. Log.** Results, corrections and decisions were kept in an append-only log, which is not published.
- **E. Registrations.** Each test was registered before its runs or, for runs already made, before its analysis. REG-21 and REG-22 are retrospective: their first thresholds were set after results of the same runs had been reported, as their cards say. `analysis/withheld.py` kept the runs sealed until the result was recorded; nothing is sealed in this release.
- **F. Review.** Each registration and its code were reviewed internally before the runs were made or read. The limit became two rounds; some early registrations took more (see `registrations/README.md`).
- **G. Feasibility.** Before a set of burst runs, a check on existing or cheap runs that a stuck state was possible, with its pass condition fixed first.
- **H. Statistics.** Counts are k of n per cell with a one-sided 95 % Clopper–Pearson bound. Cells are not pooled without a stated assumption, and single-seed controls are labelled.
- **I. Numbers.** Every number comes from a function in `analysis/` applied to named runs.
- **J. Definitions.** Terms are defined in `docs/definitions.md`; those with more than one computation are marked.

## Research rules

1. One trigger at a time; the gateway stays off.
2. One replica, served directly; open-loop session arrivals, with the release of later turns set per config; no client retries or timeouts; no KV offload or sharing.
3. vLLM is pinned and was not upgraded during the study.
4. Raw data in `runs/` is never changed. Failed runs are kept and marked invalid.
5. Every parameter lives in a config, and a config is not edited after a run has used it.
6. Seeds are fixed and the schedule is written before the run. A run from a dirty git tree is invalid.
7. Thresholds and tolerances are fixed before the results they judge are read.
8. Figures come only from run folders, through `analysis/`.
9. Open questions are answered from saved output, the pinned vLLM source or a run.
10. Invalid runs, surprising numbers and deviations are recorded.
