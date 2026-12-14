# Source guide

The [experiment commands](../experiments/) use the Python package in [admmdenoising](admmdenoising/). For the central comparison, start with the [ADMM update](admmdenoising/core/solver.py), the [sample statistics](admmdenoising/core/weights.py) and the [map controls](admmdenoising/studies/pooled_variance/maps.py). The runner keeps the denoiser's conditioning fixed while varying the solver penalty.

| Directory | Contents |
| --- | --- |
| [core](admmdenoising/core/) | ADMM, penalty maps, linear HDR metrics, data records and reporting |
| [models](admmdenoising/models/) | Color FFDNet, HDR encoding and the native Open Image Denoise interface |
| [rendering](admmdenoising/rendering/) | Pilot scenes, sample generation and bundle validation |
| [baselines](admmdenoising/baselines/) | Development sweeps, frozen inference, training data, fine-tuning and evaluation |
| [studies](admmdenoising/studies/) | Study designs, implementations, metrics, figures and verification |

## Study index

Each row follows the paper. For the main experiment, see [the held-out comparison](../results/studies/held_out_test.md) and [the selected settings](../configs/experiments.json).

The [experiment guide](../experiments/README.md#study-index) links each study to its report section, settings and results. CPU timing is part of the rendering cost study. The training penalty sweep is part of the intermediate training study.

| Paper section | Source | Tests |
| --- | --- | --- |
| §5.1 | [Pilot FFDNet checkpoints](admmdenoising/studies/pilot_checkpoints/) | [Tests](../tests/studies/pilot_checkpoints/) |
| §5.1 | [Iteration count](admmdenoising/studies/iteration_count/) | [Tests](../tests/studies/iteration_count/) |
| §5.1 | [Sample statistics](admmdenoising/studies/sample_statistics/) | [Tests](../tests/studies/sample_statistics/) |
| §5.1 | [Input preprocessing](admmdenoising/studies/input_preprocessing/) | [Tests](../tests/studies/input_preprocessing/) |
| §5.2 | [Pooled variance transfer](admmdenoising/studies/pooled_variance/) | [Tests](../tests/studies/pooled_variance/) |
| §5.2 | [Denoiser transfer](admmdenoising/studies/denoiser_transfer/) | [Tests](../tests/studies/denoiser_transfer/) |
| §5.3 | [Training on intermediate inputs](admmdenoising/studies/intermediate_training/) | [Tests](../tests/studies/intermediate_training/) |
| §6 | [Held-out test](admmdenoising/studies/held_out_test/) | [Tests](../tests/studies/held_out_test/) |
| §7.1 | [Trained penalties](admmdenoising/studies/trained_penalties/) | [Tests](../tests/studies/trained_penalties/) |
| §7.2–7.3 | [Spatial placement and the RGB rule](admmdenoising/studies/spatial_placement/) | [Tests](../tests/studies/spatial_placement/) |
| §7.4 | [Separate penalty tuning](admmdenoising/studies/penalty_tuning/) | [Tests](../tests/studies/penalty_tuning/) |
| §8 | [Bright and dark errors](admmdenoising/studies/bright_dark_errors/) | [Tests](../tests/studies/bright_dark_errors/) |
| §8.1 | [Fog and smoke](admmdenoising/studies/fog_and_smoke/) | [Tests](../tests/studies/fog_and_smoke/) |
| §9 | [Rendering cost and additional samples](admmdenoising/studies/rendering_cost/) | [Tests](../tests/studies/rendering_cost/) |

[File lookup](admmdenoising/paths.py) resolves filenames used by experiment checksums. Historical records retain the paths and digests from the original runs.
