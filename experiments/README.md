# Experiment guide

Run from the repository root. Follow the [two-archive setup](../README.md#archives) before verification or report generation. Fresh inference uses the assets archive. Use `python -m experiments list` to see the study names. The JSON printed by `python -m experiments run penalty_tuning --dry-run` includes the development grid and the narrower test settings. See [configuration conventions](../configs).

## Fresh measurements

```sh
python -m experiments run sample_statistics --limit 1
python -m experiments run held_out_test --model frozen --limit 1
python -m experiments run trained_penalties --seed 62026 --limit 1
python -m experiments run spatial_placement --model mixed-spatial --seed 62026 --limit 1
python -m experiments run fog_and_smoke --limit 1
```

Each example uses at most one observation per listed split. Remove `--limit` for the entire configured comparison. Omit `--seed` for all three training fits. Choose a single model for studies with native backends if only CPU dependencies are installed. Each run records the study settings and one CSV row per prediction. The input stem identifies sample count and repeat. Group by split, model, policy, penalty, steps and layout before aggregating. The fog and smoke JSON files additionally report signed transitions and region counts.

A trajectory shares its first denoising call with the one-pass baseline. The solver time column excludes rendering and map preparation. Table 8 uses the archived complete timed trials. The `rendering_cost` command measures inference on recorded inputs. The original timing code is linked below.

## Training and rendering

```sh
python -m experiments train --seed 62026 --limit 1 --output runs/training-check
python -m experiments train --device cuda --output runs/full-training
python -m experiments render --device cuda --limit 1 --output runs/render-check
```

Training uses only the 240 observations from the main training split (`train-v2`). The limit sets the number of updates per arm, up to 1,000. Each distribution saves both conditioning states together. The mixed arm samples raw observations and inputs to the third and seventh frozen calls. Newly trained weights remain separate from the report checkpoints. Rendering uses the [main scene seeds](../results/records/pooled_variance/split-seeds.json), provided meshes, six observations per layout and two independent adaptive references. The render limit counts layouts. The full run is expensive. Earlier pilot scene generation and training are in [render_dataset.py](../src/admmdenoising/rendering/render_dataset.py) and [training.py](../src/admmdenoising/baselines/training.py).

### Optional backends

Install the required extras during the online setup step.

- For GPU PyTorch, install the matching CUDA build of PyTorch 2.10.0. CPU inference uses PyTorch in place of the original Windows DirectML exports. Expect small numerical differences across devices.
- For main dataset rendering install `mitsuba==3.7.1` and `drjit==1.2.0`. CPU rendering uses LLVM. OptiX requires a compatible NVIDIA driver and GPU with the CUDA Mitsuba variant, originally run on Linux. The original timing and training studies used different accelerators.
- For guided CPU inference install Open Image Denoise 2.3.3 and set `OIDN_LIBRARY` to the absolute shared library path with its runtime dependencies available.
- For BM3D obtain version 3.0.9 from its publisher under its own license. The adapter uses that release's native color interface. Third-party binaries are excluded from the ZIP.

## Study index

Use the command name after `python -m experiments run`. The same name identifies the source and test folders, protocol and results page. Archive IDs identify the matching folders under `evidence/results/detailed/` and also work as command aliases. The portable runner evaluates selected comparisons from each study.

| Paper | Command | Method | Protocol | Results | Archive ID |
| --- | --- | --- | --- | --- | --- |
| §5.1 | `pilot_checkpoints` | [Pilot FFDNet checkpoints](../src/admmdenoising/studies/pilot_checkpoints/run.py) | [JSON](../configs/protocols/pilot_checkpoints.json) | [Summary](../results/studies/pilot_checkpoints.md) | E01 |
| §5.1 | `iteration_count` | [Iteration count](../src/admmdenoising/studies/iteration_count/run.py) | [JSON](../configs/protocols/iteration_count.json) | [Summary](../results/studies/iteration_count.md) | E02 |
| §5.1 | `sample_statistics` | [Sample statistics](../src/admmdenoising/studies/sample_statistics/maps.py) | [JSON](../configs/protocols/sample_statistics.json) | [Summary](../results/studies/sample_statistics.md) | E03 |
| §5.1 | `input_preprocessing` | [Input preprocessing](../src/admmdenoising/studies/input_preprocessing/methods.py) | [JSON](../configs/protocols/input_preprocessing.json) | [Summary](../results/studies/input_preprocessing.md) | E04 |
| §5.2 | `pooled_variance` | [Pooled variance transfer](../src/admmdenoising/studies/pooled_variance/maps.py) | [JSON](../configs/protocols/pooled_variance.json) | [Summary](../results/studies/pooled_variance.md) | E05 |
| §5.2 | `denoiser_transfer` | [Denoiser transfer](../src/admmdenoising/studies/denoiser_transfer/adapters.py) | [JSON](../configs/protocols/denoiser_transfer.json) | [Summary](../results/studies/denoiser_transfer.md) | E06 |
| §5.3 | `intermediate_training` | [Training on intermediate inputs](../src/admmdenoising/studies/intermediate_training/worker.py) | [JSON](../configs/protocols/intermediate_training.json) | [Summary](../results/studies/intermediate_training.md) | E09 |
| §6 | `held_out_test` | [Held-out test](../src/admmdenoising/studies/held_out_test/infer.py) | [JSON](../configs/protocols/held_out_test.json) | [Summary](../results/studies/held_out_test.md) | E10 |
| §7.1 | `trained_penalties` | [Trained penalties](../src/admmdenoising/studies/trained_penalties/run.py) | [JSON](../configs/protocols/trained_penalties.json) | [Summary](../results/studies/trained_penalties.md) | E11 |
| §7.2–7.3 | `spatial_placement` | [Spatial placement and the RGB rule](../src/admmdenoising/studies/spatial_placement/maps.py) | [JSON](../configs/protocols/spatial_placement.json) | [Summary](../results/studies/spatial_placement.md) | E12 |
| §7.4 | `penalty_tuning` | [Separate penalty tuning](../src/admmdenoising/studies/penalty_tuning/select.py) | [JSON](../configs/protocols/penalty_tuning.json) | [Summary](../results/studies/penalty_tuning.md) | E13 |
| §8 | `bright_dark_errors` | [Bright and dark errors](../src/admmdenoising/studies/bright_dark_errors/metrics.py) | [JSON](../configs/protocols/bright_dark_errors.json) | [Summary](../results/studies/bright_dark_errors.md) | E08 |
| §8.1 | `fog_and_smoke` | [Fog and smoke](../src/admmdenoising/studies/fog_and_smoke/metrics.py) | [JSON](../configs/protocols/fog_and_smoke.json) | [Summary](../results/studies/fog_and_smoke.md) | E14 |
| §9 | `rendering_cost` | [Rendering cost and additional samples](../src/admmdenoising/studies/rendering_cost/worker.py) | [JSON](../configs/protocols/rendering_cost.json) | [Summary](../results/studies/rendering_cost.md) | E07 |

The [CPU rendering cost study](../results/studies/cpu_rendering_cost.md) has a separate [schedule](../configs/protocols/cpu_rendering_cost.json) and archive ID `E07-CPU`. See also the [sample estimators](../configs/protocols/sample_estimators.json) and the [training penalty sweep](../configs/protocols/training_penalty_sweep.json). The [archive builder](../scripts/build_archive.py) requires the original job outputs and the extracted results archive.

## Tests

Run `python -m unittest discover -s tests` from the root. The mesh check uses the default extracted asset directory. Four spatial placement tests require the original source hashes and full held-out prediction cache. The portable tests check scalar and spatial conditioning with in-memory records.
