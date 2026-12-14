# Test guide

After [installation](../README.md#run-offline-after-installation), run these commands from the repository root.

```sh
python -m unittest discover -s tests
python -m unittest discover -s tests/core
python -m unittest discover -s tests/studies/spatial_placement
```

| Directory | Coverage |
| --- | --- |
| [core](core/) | Solver updates, diagnostics and penalty maps |
| [models](models/) | FFDNet conditioning, encoding and tensor shapes |
| [baselines](baselines/) | Training behavior |
| [studies](studies/) | Experiment-specific comparisons, split restrictions, scoring and replay |
| [integration](integration/) | Submission commands, report checks and source file lookup |

The [source guide](../src/) links each study to the matching tests. Study names match across both directory trees. The [experiment guide](../experiments/README.md#tests) explains which checks depend on archived data.
