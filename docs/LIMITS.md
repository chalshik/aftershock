# Results and limits

At 1.11 times the rate the engine completes without its cache:

- After the burst, the engine stayed without its cache for the full 75 minutes in 4 of 4 runs on screened schedules. The same schedules without the burst stayed warm.
- Lowering the load drained the backlog and brought the cache back. The original load then ran normally.
- Turns that wait for the previous reply stayed cold in 5 of 5 seeds. Turns sent on a fixed schedule recovered in 5 of 5.

Read these with the following in mind:

- One model, one GPU, one engine version, synthetic sessions, one to five seeds per cell. The setup was chosen after 30 trigger runs on earlier setups had produced no cold run.
- Tests were pre-specified in the author's own commits, not in a third-party registry. The replication's test was written after an earlier matrix had been seen. It gives 5 of 5; the earlier test gives 3 of 5 on the same runs.
- A later count over ten seeds passed 10 of 10 as recorded, but 0 of 10 under its own rule for requests still unserved at the end.
- The fixed-schedule turns could start before the previous reply ended. How much of their recovery that explains is not known.
- One of the six conditions set in advance for a metastable failure did not hold: the order in which the signals changed.
- Some comparisons span a kernel update on the host. The turn-release comparison was repeated with both arms on the later kernel.
- The latency table and the hit rate against idle time were not pre-specified.

Section 7 of the paper has the full list. Failed predictions are in [PREDICTIONS.md](PREDICTIONS.md), and invalid runs are kept in the dataset and marked.

The runs used Qwen/Qwen3-4B without pinning a model revision. The host's only cached snapshot was `1cfa9a7208912126459214e8b04321603b3df60c`.
