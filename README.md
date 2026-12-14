# Sample-Dependent Penalties for Monte Carlo Denoising

*Separating spatial weighting from iteration in plug-and-play ADMM*

[Final report (PDF)](report/paper.pdf) · [Code](src/) · [Tests](tests/) · [Experiments](experiments) · [Study summaries](results/) · [Tables](results/tables.md) · [Figures](results/figures/) · [Downloads (Google Drive)][archives-drive]

[archives-drive]: https://drive.google.com/drive/folders/1O6eCg910q0T7aPoV_afH3Nf2bvS8DAmZ?usp=sharing

Does the location of a large ADMM penalty matter when the denoiser stays fixed? Across 20 held-out scenes, the eight-step frozen FFDNet solver reduced relative RGB error by **3.87%** over scalar ADMM. It improved 18 scenes. The comparison with one call depended on the sample budget. Guided OptiX had the lowest mean error among the one-pass baselines.

| Held-out comparison | Mean relative error ↓ |
| --- | ---: |
| Frozen FFDNet, one call | 0.55128 |
| Frozen FFDNet, scalar ADMM | 0.55735 |
| Frozen FFDNet, dominance-weighted ADMM | 0.53577 |
| Mixed-training spatial FFDNet, scalar ADMM | 0.42931 |
| Same trained model, pooled ADMM | 0.41062 |
| Guided OptiX, one call | 0.25603 |

Each observation's linear RGB RMSE is divided by its noisy input's RMSE. Repeats, sample counts and scenes receive equal weight. The trained comparison averages three fits at mean penalty 0.5. [See Tables 3 and 5 and the placement controls](results).

## Get the project

On GitHub, choose **Code → Download ZIP**, extract the ZIP and open the project folder. To use Git instead, run

```sh
git clone --single-branch https://github.com/vikram-menon/admmdenoising.git
cd admmdenoising
```

The repository includes the paper, code, tables and figures. To reproduce the results, download the two [experiment archives](#archives) separately.

## Read the code

The [source guide](src/) maps the shared modules and the fourteen studies to their [tests](tests/). For example, [spatial placement (§7.2)](src/admmdenoising/studies/spatial_placement/) and [its tests](tests/studies/spatial_placement/) use the same directory name.

1. [ADMM](src/admmdenoising/core/solver.py) implements the data update, denoising step, scaled dual update and residual diagnostics.
2. [Sample statistics](src/admmdenoising/core/weights.py) estimate uncertainty from individual rays. [Map construction](src/admmdenoising/studies/pooled_variance/maps.py) separates the solver penalty from the noise field supplied to [FFDNet](src/admmdenoising/models/ffdnet.py).
3. [Experiment runner](experiments/reproduce.py) applies a common scoring protocol to the [configured comparisons](configs/experiments.json). [Training](experiments/training.py) pairs draws across four training arms.
4. [Paired analysis](experiments/paired.py) matches observations by scene and checks evidence before aggregation. [Tables](experiments/tables.py) and [figures](experiments/figures.py) turn those measurements into the report outputs.

## Archives

[Download both ZIP files from Google Drive][archives-drive] to regenerate the report. For individual cases and study-level comparisons, download only `admm-results.zip`. You can also browse the [Markdown results](results/) and [paper figures](results/figures/) directly in the repository.

| Download | Size | Extract into | Contents |
| --- | ---: | --- | --- |
| `admm-assets.zip` | 10.51 GB | `assets/` | 17 pilot and 90 main layouts, 856 render bundles, meshes, pretrained and fine-tuned weights, 128 prediction bundles |
| `admm-results.zip` | 508.83 MB | `evidence/` | 503 measurement tables, per-study write-ups, 165 comparison images, six paper figures and supporting records |

### SHA-256 checksums

```text
9d75fab961aaec95ff6c3196eb60d262561f0e3ee9444bf3e18103fc3e1bcf43  admm-assets.zip
be693900fff9e880b37d3827677fee78c2af7edcbf952a16e31f5f90fb2a94f4  admm-results.zip
```

The results archive opens with a README. The [study index](experiments/README.md#study-index) maps paper sections to the short IDs used inside both downloads. The archive index is at `evidence/results/detailed/README.md`. It preserves the precision of the raw tables. Pandas infers gzip or XZ compression when reading a filename ending in `.csv.gz` or `.csv.xz`. See [scene attribution](data/main_scenes.md) and [rendering notes](data/pilot_scenes.md).

## Run offline after installation

Use Python 3.12 in a fresh virtual environment at the checkout root. Install once while online. The [experiment guide](experiments) lists additional software for native filters and rendering.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 in PowerShell or source .venv/bin/activate on Linux.
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m experiments list
```

Extract each ZIP into its own empty folder at the repository root. Check that `assets/manifest.json` and `evidence/manifest.json` exist. Keep the results folder in that location. To store the dataset elsewhere, pass `--assets PATH` to each command. Use Python with assertions enabled.

```sh
python -m experiments verify
python -m experiments report
python -m experiments run held_out_test --model frozen --limit 1
python -m unittest discover -s tests
```

Verification checks both manifests and each extracted file. The report command regenerates eight CSVs and six PDFs in `runs/report/` using archived pixels and recorded measurements, including timing trials. The held-out test example performs fresh CPU inference and writes per-frame scores to `runs/held_out_test/scores.csv`. For another run, choose a new directory with `--output`. Neither operation requires cloud access.

## Reproduction scope

[Experiments](experiments) maps the paper sections to the scientific code, settings and evidence. The portable runner covers selected contrasts. The recorded tables retain their original rendering budgets, hardware timings and model selections. Recreating every historical job requires the original source locks, hardware and intermediate files. Use the commands above for review. The submission excludes historical job launchers and intermediate caches.

[Results](results) is the starting point for grading. [Study protocols](configs/protocols/) describe the comparisons. [Run records](results/records/) preserve the original selections and checksums. Numerical evidence lives in the separate results archive.

## Method references

- [Mitsuba 3 documentation](https://mitsuba.readthedocs.io/en/stable/) and [render API](https://mitsuba.readthedocs.io/en/v3.7.0/src/api_reference.html)
- [Chan et al., Plug-and-Play ADMM for Image Restoration](https://arxiv.org/abs/1605.01710)
- [Le Pendu and Guillemot, Preconditioned PnP-ADMM with Locally Adjustable Denoiser](https://arxiv.org/abs/2110.00493)
- [FFDNet](https://github.com/cszn/FFDNet) and [Intel Open Image Denoise](https://www.openimagedenoise.org/documentation.html)
