# Study rules

The rules the study ran under. Code comments and docs cite them by letter (rule F, rule H) or by number (research rule 5). `PROTOCOL.md` describes the design; this file describes how the work was done.

## A. Before and after a run
1. Before any run: a numeric prediction, the decision that changes under each outcome, and the cost in GPU hours. A run whose outcomes would change no decision is not done.
2. Every result lists at least two alternative explanations and the evidence that would separate them.
3. Observed, derived and conjectured statements are kept apart.
4. A position changes only for new evidence or a better argument, and the record says which.
5. No threshold is chosen or widened after seeing the data it judges.
6. Errors are recorded as corrections, never fixed silently.

## B. Evidence tags
Factual statements in the docs carry a tag naming their evidence: `RUN(run_id, function)` · `SOURCE(vLLM 0.32.0 path:symbol)` · `FILE(path:line)` · `PROBE(path)` · `DERIVED` (the computation is shown) · `BELIEF` (not evidence; if it can be checked, it was listed as an open question).

## C. Decisions
Each of these was a dated decision of the author, recorded before it took effect: any GPU run; a change to the protocol, verdict code, thresholds, checks, workload or seeds; marking a run invalid beyond the automatic checks; a vLLM or `uv.lock` change; deleting anything; any change to a paper claim.

## D. Records
Every registration, result, correction and decision was recorded, dated, in the study's working log, which only ever grew; the log is not published. `registrations/` gives each registration's fixed facts and its result. Comments in the code that mention "the study log", "the study plan" or "the study's working notes" refer to these unpublished working files.

## E. Registrations
Every run is registered before it runs (`[REG]`); its result (`[RESULT]`) and any correction (`[CORR]`) are separate, later entries. A registration's runs are sealed in the analysis code (`analysis/withheld.py`) until its result is recorded; in this release every registration has its result, so nothing is sealed.

## F. Adversarial review
Before a registration was fixed, it was reviewed adversarially from the registration text and the code diff alone. The review builds a trace on which the verdict would be wrong, gives the strongest alternative explanation, and says whether the run can change any decision. Its findings are part of the registration (each card's *Adversarial review* row). At most two rounds per registration.

## G. Feasibility gate
Before any shock matrix, compute from existing or cheap runs whether a stuck state is possible at all (the memory model M2). The pass condition is registered before it is computed.

## H. Statistics
Report k of n per cell with its one-sided 95 % Clopper–Pearson bound. Cells are not pooled without a stated assumption. A control with a single seed is labelled as such.

## I. Provenance
Every number in the docs comes from a named function in `analysis/` applied to named run ids.

## J. Definitions
`docs/definitions.md` holds one definition per term with its code, and the code matches it. A term with more than one computation is marked, and the choice is the author's.

## Research rules
1. **Scope.** One trigger at a time; later triggers only after earlier ones work. The gateway stays off (`gateway.enabled: false`).
2. **Fixed choices:** a single replica, served directly; open-loop session arrivals, with the release of follow-up turns (open loop, closed loop, or the later of planned time and the reply) set per config and registered; no client retries or timeouts; no KV offload, and no KV sharing between replicas.
3. **Pinned versions.** vLLM is pinned in `pyproject.toml` and was never upgraded during the study. Any `uv.lock` change was recorded.
4. **Raw data is immutable.** Nothing in `runs/` is edited, rewritten or deleted. A failed run is kept and marked invalid in its `checks.json`.
5. **Every parameter lives in config.** No magic numbers in code. Once a run has used a config, the config is never edited; it is copied to a new file.
6. **Reproducible.** Seeds are fixed and the schedule is written before the run; a run from a dirty git tree is invalid.
7. **Pre-specify** thresholds, tolerances and SLOs in config or in the registration *before* looking at the results they judge.
8. **Figures** come only from run folders, through `analysis/`.
9. **Evidence, not recollection** (rule B). Open questions are answered only with probe output, the pinned vLLM source, or a run id.
10. **Report honestly.** An invalid run, a surprising number or a deviation is recorded.
