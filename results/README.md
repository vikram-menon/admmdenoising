# Experimental results

[Final report](../report/paper.pdf) · [All eight paper tables](tables.md) · [Six paper figures](figures/) · [Download and verification guide](../README.md#archives)

**The strongest evidence for spatial weighting is the matched solver comparison.** With the same frozen network and eight calls, the dominance penalty reduced relative RGB error by 3.87% on the 20 held-out scenes. At 8 samples per pixel, one frozen call still had lower mean error. For the mixed spatial fits, iteration explained most of the gain over one pass. Pooled weighting added 4.35% over the scalar loop at the same penalty center. Guided OptiX remained the strongest one-pass baseline.

## Reading the studies

Sections 5.1–5.3 cover the 17 pilot layouts, transfer to the main dataset and training on intermediate inputs. Section 6 reports the comparisons selected before evaluating the 20 held-out scenes. Sections 7 and 8 include exploratory analyses of the same scenes. Section 9 compares denoising time with the cost of more samples.

| Paper section and study | Question | Main observation |
| --- | --- | --- |
| [§5.1 Pilot overview](studies/pilot_overview.md) | Does a spatial penalty help on simple layouts? | Full-frame training at 1,000 updates beat both the crop model and the longer fit. |
| [§5.1 Pilot FFDNet checkpoints](studies/pilot_checkpoints.md) | Does iteration help a fixed checkpoint? | Spatial training reversed the apparent benefit of iteration on the pilot test scenes. |
| [§5.1 Iteration count](studies/iteration_count.md) | How much does weighting add at a fixed iteration count? | Eight-call weighting helped frozen FFDNet and hurt guided OIDN. |
| [§5.1 Sample statistics](studies/sample_statistics.md) | Which sample statistics predict useful corrections? | Pooling won all 12 spatial FFDNet pairs against each matched control at both budgets. |
| [§5.1 Input preprocessing](studies/input_preprocessing.md) | Can preprocessing replace additional calls? | Two pooled calls beat the best spatial preprocessing shortcut by 11.23%. |
| [§5.2 Pooled variance transfer](studies/pooled_variance.md) | Does pooled weighting transfer to new scenes? | Tuned pooling improved q on 19 of 20 audit scenes. |
| [§5.2 Denoiser transfer](studies/denoiser_transfer.md) | Which denoisers benefit from pooling? | Three of five denoiser families improved under pooling. |
| [§5.3 Training on intermediate inputs](studies/intermediate_training.md) | Which gains come from training and which from the solver? | One of three seeds drove the mean raw-only spatial training gain. |
| [§6 Held-out test](studies/held_out_test.md) | How well did the preselected comparisons transfer to 20 held-out scenes? | Frozen weighting improved q on 18 of 20 held-out scenes. |
| [§7.1 Trained penalties](studies/trained_penalties.md) | How much does spatial weighting add after fine-tuning? | Scalar iteration explained 85.1% of the gain from a single call to pooled ADMM. |
| [§7.2–7.3 Spatial placement and the RGB rule](studies/spatial_placement.md) | Is the location of the weights important? | Aligned weights beat a fixed diagonal shift by 5.37%. |
| [§7.4 Separate penalty tuning](studies/penalty_tuning.md) | Does independent tuning close the gap? | Scalar and pooled solvers both chose ρ = 0.35, preserving a 3.69% pooled gain. |
| [§8 Bright and dark errors](studies/bright_dark_errors.md) | How does the solver change visible errors? | Fewer persistent bright errors came with more newly introduced ones. |
| [§8.1 Fog and smoke](studies/fog_and_smoke.md) | Why do fog and smoke reverse the average? | Fog and smoke explained 91.3% of the extra bright errors versus one pass. |
| [§9 Rendering cost and additional samples](studies/rendering_cost.md) | What does the extra computation buy on the T4? | Guided OptiX once beat the eight-call pipelines on both time and error. |
| [§9 CPU rendering cost](studies/cpu_rendering_cost.md) | Do timing conclusions change on CPU? | RGB-only OIDN gave the best mean quality at the measured CPU budgets. |

## Run records

The [selection and verification records](records/) preserve the original settings, file paths and checksums. Use the [study index](../experiments/README.md#study-index) to match the paper sections to the IDs in the downloads.

## Metrics

- **q** divides each prediction’s linear RGB RMSE by the noisy input’s RMSE for the same observation. Lower is better. The main comparison weights repeats, sample counts and scenes equally. **e** denotes absolute linear RGB RMSE.
- **K** counts denoiser calls. **ρ** is the mean penalty. **C** denotes network conditioning and **W** the solver penalty. A parent is one scene layout. The repeats and sample counts from that layout are paired measurements.
- **O** or **D** denotes one direct call, **S** scalar ADMM, **F** dominance weighting (also called firefly), **F1** dominance at ρ = 1, and **P** pooled relative uncertainty. In the held-out test, W denotes the weighted frozen solver.
- **Gain** is the percentage reduction from the stated baseline. A positive gain favors the candidate. A negative candidate-minus-baseline error difference favors the candidate. W/T/L counts wins, ties and losses. Intervals and counts retain the unit of comparison used in each study.
- **spp** means samples per pixel. **1k** denotes 1,000 training updates. The pilot used the first independent high-sample reference for its main comparisons. The main analysis averages the two independent linear RGB references.

## Figures

1. [Figure 1 · Held-out test crops](figures/figure_01_test_crops.pdf)
2. [Figure 2 · Sample dominance](figures/figure_02_sample_dominance.pdf)
3. [Figure 3 · Scene differences](figures/figure_03_scene_differences.pdf)
4. [Figure 4 · Spatial placement](figures/figure_04_spatial_placement.pdf)
5. [Figure 5 · Penalty tuning](figures/figure_05_penalty_tuning.pdf)
6. [Figure 6 · Bright and dark errors in smoke](figures/figure_06_bright_dark_errors.pdf)
