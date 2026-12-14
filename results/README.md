# Experimental results

[Final report](../report/reportv9.pdf) · [All eight paper tables](tables.md) · [Six paper figures](paper_figures/) · [Download and verification guide](../README.md#archives)

**The strongest evidence for spatial weighting is the matched solver comparison.** With the same frozen network and eight calls, the dominance penalty reduced relative RGB error by 3.87% on the 20 held-out scenes. At 8 samples per pixel, one frozen call still had lower mean error. For the mixed spatial fits, iteration explained most of the gain over one pass. Pooled weighting added 4.35% over the scalar loop at the same penalty center. Guided OptiX remained the strongest one-pass baseline.

## Reading the studies

The pilot and E01–E04 examine a small legacy dataset. E05–E09 use the larger development and audit sets to test transfer and choose comparisons. E10 freezes the analysis before evaluation. E11–E14 reuse those 20 scenes for diagnostics, so their results are exploratory.

| Study | Question | Main observation |
| --- | --- | --- |
| [Pilot](studies/pilot.md) | Pilot • Does a spatial penalty help on simple layouts? | Full-frame training at 1,000 updates beat both the crop model and the longer fit. |
| [E01](studies/E01.md) | Does iteration help a fixed checkpoint? | Spatial training reversed the apparent benefit of iteration on the legacy scenes. |
| [E02](studies/E02.md) | Separate weighting from iteration | Eight-call weighting helped frozen FFDNet and hurt guided OIDN. |
| [E03](studies/E03.md) | Which sample statistics predict useful corrections? | Pooling won all 12 spatial FFDNet pairs against each matched control at both budgets. |
| [E04](studies/E04.md) | Can preprocessing replace additional calls? | Two pooled calls beat the best spatial preprocessing shortcut by 11.23%. |
| [E05](studies/E05.md) | Does pooled weighting transfer to new scenes? | Tuned pooling improved q on 19 of 20 audit scenes. |
| [E06](studies/E06.md) | Which denoisers benefit from pooling? | Three of five denoiser families improved under pooling. |
| [E07](studies/E07.md) | What does the extra computation buy on the T4? | Guided OptiX once beat the eight-call pipelines on both time and error. |
| [E07-CPU](studies/E07-CPU.md) | Do timing conclusions change on CPU? | RGB-only OIDN gave the best mean quality at the measured CPU budgets. |
| [E08](studies/E08.md) | How does the solver change visible errors? | Fewer persistent bright errors came with more newly introduced ones. |
| [E09](studies/E09.md) | Which gains come from training and which from the solver? | One of three seeds drove the mean raw-only spatial training gain. |
| [E10](studies/E10.md) | Locked evaluation on 20 held-out scenes | Frozen weighting improved q on 18 of 20 held-out scenes. |
| [E11](studies/E11.md) | How much does spatial weighting add after fine-tuning? | Scalar iteration explained 85.1% of the gain from a single call to pooled ADMM. |
| [E12](studies/E12.md) | Is the location of the weights important? | Aligned weights beat a fixed diagonal shift by 5.37%. |
| [E13](studies/E13.md) | Does independent tuning close the gap? | Scalar and pooled solvers both chose ρ = 0.35, preserving a 3.69% pooled gain. |
| [E14](studies/E14.md) | Why do fog and smoke reverse the average? | Fog and smoke explained 91.3% of the extra bright errors versus one pass. |

## Metrics

- **q** divides each prediction’s linear RGB RMSE by the noisy input’s RMSE for the same observation. Lower is better. The main comparison weights repeats, sample counts and scenes equally. **e** denotes absolute linear RGB RMSE.
- **K** counts denoiser calls. **ρ** is the mean penalty. **C** denotes network conditioning and **W** the solver penalty. A parent is one scene layout. The repeats and sample counts from that layout are paired measurements.
- **O** or **D** denotes one direct call, **S** scalar ADMM, **F** dominance weighting (also called firefly), **F1** dominance at ρ = 1, and **P** pooled relative uncertainty. In E10, W denotes the weighted frozen solver.
- **Gain** is the percentage reduction from the stated baseline. A positive gain favors the candidate. A negative candidate-minus-baseline error difference favors the candidate. W/T/L counts wins, ties and losses. Intervals and counts retain the unit of comparison used in each study.
- **spp** means samples per pixel. **1k** denotes 1,000 training updates. The pilot used the first independent high-sample reference for its main comparisons. The v2 analysis averages the two independent linear RGB references.

## Figures

[Paired crops](paper_figures/comparison.pdf) · [Sample contributions](paper_figures/samples.pdf) · [Scene effects](paper_figures/scenes.pdf) · [Penalty sweep](paper_figures/sweep.pdf) · [Placement controls](paper_figures/placement.pdf) · [Smoke failure](paper_figures/smoke.pdf)
