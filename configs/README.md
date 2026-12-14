# Experiment settings

[submission.json](submission.json) drives `python -m experiments run`. Each ID lists its data splits, models, policies, iteration counts and mean penalties (rho). A dictionary of penalties assigns values per denoiser. Split-specific overrides restrict held-out comparisons to the transferred settings. The E11 rho of 1 is the dominance control only. E13 sweeps the grid on development and evaluates the selected scalar and pooled settings at 0.35 on test.

Use `--config PATH` with a separate copy for exploration. The [original protocols](followups) include the larger selection grids, timing rules, source locks and historical deadlines. Keep those records unchanged when comparing with [reported results](../results).
