# Experiment guide

Run from the repository root. Follow the [two-archive setup](../README.md#archives) before verification or report generation. Fresh inference uses the assets archive. Use `python -m experiments list` to see the study IDs. The JSON printed by `python -m experiments run E13 --dry-run` includes the development grid and the narrower test settings. See [configuration conventions](../configs).

## Fresh measurements

```sh
python -m experiments run E03 --limit 1
python -m experiments run E10 --model frozen --limit 1
python -m experiments run E11 --seed 62026 --limit 1
python -m experiments run E12 --model mixed-spatial --seed 62026 --limit 1
python -m experiments run E14 --limit 1
```

Each example uses at most one observation per listed split. Remove `--limit` for the entire configured comparison. Omit `--seed` for all three E09 fits. Choose a single model for studies with native backends if only CPU dependencies are installed. Each run records the study settings and one CSV row per prediction. The input stem identifies sample count and repeat. Group by split, model, policy, penalty, steps and layout before aggregating. The E14 JSON files additionally report signed transitions and region counts.

A trajectory shares its first denoising call with the one-pass baseline. The solver time column excludes rendering and map preparation. Table 8 uses the archived complete timed trials. E07 in this interface measures inference on recorded inputs. The original timing code is linked below.

## Training and rendering

```sh
python -m experiments train --seed 62026 --limit 1 --output runs/training-check
python -m experiments train --device cuda --output runs/full-training
python -m experiments render --device cuda --limit 1 --output runs/render-check
```

Training uses only the 240 train-v2 observations. The limit sets the number of updates per arm, up to 1,000. Each distribution saves both conditioning states together. The mixed arm samples raw observations and inputs to the third and seventh frozen calls. Newly trained weights remain separate from the report checkpoints. Rendering uses the E05 seed ledger, provided meshes, six observations per layout and two independent adaptive references. The render limit counts layouts. The full run is expensive. Earlier pilot scene generation and training are in [render_dataset.py](../src/admmdenoising/render_dataset.py) and [training.py](../src/admmdenoising/training.py).

### Optional backends

Install the required extras during the online setup step.

- For GPU PyTorch, install the matching CUDA build of PyTorch 2.10.0. CPU inference uses PyTorch in place of the original Windows DirectML exports. Expect small numerical differences across devices.
- For v2 rendering install `mitsuba==3.7.1` and `drjit==1.2.0`. CPU rendering uses LLVM. OptiX requires a compatible NVIDIA driver and GPU with the CUDA Mitsuba variant, originally run on Linux. The original timing and training studies used different accelerators.
- For guided CPU inference install Open Image Denoise 2.3.3 and set `OIDN_LIBRARY` to the absolute shared library path with its runtime dependencies available.
- For BM3D obtain version 3.0.9 from its publisher under its own license. The adapter uses that release's native color interface. Third-party binaries are excluded from the ZIP.

## Study index

The source links lead to the original method or design. The runner uses common data readers and scoring for the configured subset. Each summary explains the comparison and links its evidence to the corresponding folder in the results ZIP.

| Study | Comparison | Report section | Method | Design | Findings |
| --- | --- | --- | --- | --- | --- |
| E01 | Matched inference | 5.1 | [followup_e01](../src/admmdenoising/followup_e01.py) | [JSON](../configs/followups/e01.json) | [Summary](../results/studies/E01.md) |
| E02 | Iteration and convergence | 5.1 | [followup_e02](../src/admmdenoising/followup_e02.py) | [JSON](../configs/followups/e02.json) | [Summary](../results/studies/E02.md) |
| E03 | Sample statistics and placement | 5.1 | [e03_maps](../src/admmdenoising/e03_maps.py) | [JSON](../configs/followups/e03.json) | [Summary](../results/studies/E03.md) |
| E04 | Input preprocessing | 5.1 | [e04_methods](../src/admmdenoising/e04_methods.py) | [JSON](../configs/followups/e04.json) | [Summary](../results/studies/E04.md) |
| E05 | Geometry aware pooling | 5.2 | [e05_maps](../src/admmdenoising/e05_maps.py) | [JSON](../configs/followups/e05.json) | [Summary](../results/studies/E05.md) |
| E06 | Denoiser transfer | 5.2 | [e06_adapters](../src/admmdenoising/e06_adapters.py) | [JSON](../configs/followups/e06.json) | [Summary](../results/studies/E06.md) |
| E07 | Rendering and inference time | 9 | [e07_worker](../src/admmdenoising/e07_worker.py) | [JSON](../configs/followups/e07.json) | [Summary](../results/studies/E07.md) |
| E08 | Regional error audit | 8 | [e08_metrics](../src/admmdenoising/e08_metrics.py) | [JSON](../configs/followups/e08.json) | [Summary](../results/studies/E08.md) |
| E09 | Matched fine tuning | 5.3 | [e09_worker](../src/admmdenoising/e09_worker.py) | [JSON](../configs/followups/e09.json) | [Summary](../results/studies/E09.md) |
| E10 | Held out evaluation | 6 | [e10_infer](../src/admmdenoising/e10_infer.py) | [JSON](../configs/followups/e10.json) | [Summary](../results/studies/E10.md) |
| E11 | Trained penalty comparison | 7.1 | [e11](../src/admmdenoising/e11.py) | [JSON](../configs/followups/e11.json) | [Summary](../results/studies/E11.md) |
| E12 | Placement and RGB controls | 7.2–7.3 | [e12_maps](../src/admmdenoising/e12_maps.py) | [JSON](../configs/followups/e12.json) | [Summary](../results/studies/E12.md) |
| E13 | Independent penalty tuning | 7.4 | [e13_select](../src/admmdenoising/e13_select.py) | [JSON](../configs/followups/e13.json) | [Summary](../results/studies/E13.md) |
| E14 | Fog and smoke diagnostics | 8.1 | [e14_metrics](../src/admmdenoising/e14_metrics.py) | [JSON](../configs/followups/e14.json) | [Summary](../results/studies/E14.md) |

See the [CPU timing findings](../results/studies/E07-CPU.md), the [E07 CPU schedule](../configs/followups/e07cpu.json) and [E09 penalty sweep](../configs/followups/e09s.json). The [archive builder](../scripts/build_archive.py) is for the original data owner with all job outputs and the extracted results archive available.

## Tests

Run `python -m unittest discover -s tests` from the root. The mesh check uses the default extracted asset directory. Four historical E12 integration cases require the original immutable checkout, its source digests and the full E10 prediction cache. The portable suite tests their scalar and spatial conditioning contracts with in-memory receipts. The old lock remains strict.
