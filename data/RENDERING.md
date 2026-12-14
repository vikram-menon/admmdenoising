# Part 1 synthetic renders

The dataset has 17 procedural Mitsuba layouts. Development has one layout per family. Training has four distinct geometry, lighting, and material variants per family. Held-out evaluation has one glossy layout and one connected-rooms layout. `dataset.json` indexes the splits by layout and includes luminance agreement between the two references for each layout.

Under `data/renders`, `development`, `training`, and `held_out` hold the render bundles for their respective splits. `development` includes the glossy layout used for the pilot. The `pilot` folder holds its preview, crops, and metrics. The dataset index sits at `data/renders/dataset.json` and resolves paths relative to `data/renders`.

## Run on Colab

Use an ADC-authenticated `colab` CLI and local Python 3.11 or newer with Mitsuba 3.7.1, NumPy, and Pillow. Run from the repository root. The controller uses one T4, validates the glossy pilot before expanding to the other layouts, checks each exported bundle locally, and stops the runtime on exit. The output directory persists on the workstation across Colab sessions. Use the same arguments to resume.

```sh
python scripts/colab_render.py --phase all --gpu T4 --minutes 35 \
  --reference-spp 1024 --output data/renders
```

Use `--phase pilot` to run just the glossy development layout. An interrupted layout can be regenerated using the same seeds. The Colab controller skips complete local layouts whose hashes and arguments match. The underlying renderer also checks individual bundle hashes and reuses valid records when pointed at a persistent output directory.

## Inspect the output

Each layout directory contains an independent pair of reference bundles and six input bundles, with three repeats at each of 8 and 32 spp. The image arrays are float32. The axes for `samples` are `[sample, y, x, RGB]`. The sample mean in float64, rounded to float32, reproduces the corresponding `beauty` exactly. RGB is linear. The guides use Mitsuba's diffuse-reflectance albedo, signed world-space shading normals averaged over the input samples, and mean distance along the camera ray in scene units. At edges the averaged normal may be shorter than unit length. Reference bundles include separate reference-side guides for diagnostics.

The layout manifest records the ordered seeds, sample counts, layout variant, renderer and dependency versions, scene source hash, and bundle hashes. `glossy-pilot.json` holds luminance RMSE, firefly counts, and the sample contributions and reference values at representative outliers. `glossy-pilot.png` contains the paired previews and crops using a shared display transform. The glossy pilot gate requires reference disagreement at most half of the noisy error both globally and in the dim quartile, at least 80% agreement in the brightest percentile within a 25% tolerance, and sample-dominated positive outliers in at least two observations. The verifier reports agreement for every layout in the dataset index.

The connected-rooms development recess was checked with an 80 × 80, 96-spp CPU render at seed 4021. Using the world-position AOV, the check selected back-wall pixels with z above 5.98, x from −0.40 to 0.60, and y from 1.12 to 1.84. All 108 selected pixels registered indirect illumination with path depth 12 and zero direct illumination to a tolerance of 1e−7 with path depth 2.

Run the full verifier with the same local environment used by the controller.

```sh
PYTHONPATH=src python -m admmdenoising.validate_dataset data/renders
```
