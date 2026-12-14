# §7.1 · Trained penalties

How much does spatial weighting add after fine-tuning?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Exploratory analysis of previously evaluated scenes**

On the same 20 scenes, the mixed spatial model averaged q = 0.53570 for one call, 0.42931 for scalar ADMM and 0.41062 for pooled ADMM at ρ = 0.5. Pooling improved q by 4.35% against scalar and 23.35% against one call. Scalar iteration accounted for 85.1% of the total reduction. Pooled ADMM beat both comparators on 17 scenes.

There was a cost. Relative to one call, pooled weighting left an additional 2,928.3 bright outlier pixels on average across fits over 120 observations. One call won in fog and smoke. The comparison reuses the held-out test scenes and should be read as exploratory.

## Reconstruction and regional quality

| Arm | q ↓ | e ↓ | Luminance bias | Dim RMSE | Highlight MAE | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| O | 0.53570 | 0.0105536 | -0.0007361 | 0.0032662 | 0.035611 | 40.28 | 0.97648 |
| S | 0.42931 | 0.0099996 | -0.0007735 | 0.0033751 | 0.031003 | 41.42 | 0.96702 |
| F | 0.41431 | 0.0097674 | -0.0007671 | 0.0032154 | 0.030078 | 41.43 | 0.96883 |
| P | 0.41062 | 0.0096822 | -0.0002494 | 0.0033096 | 0.029538 | 41.43 | 0.96835 |
| F1 | 0.52086 | 0.0103725 | -0.0007222 | 0.0034642 | 0.033325 | 39.98 | 0.97661 |
| Raw | 1.00000 | 0.0255054 | -0.0000127 | 0.0108736 | 0.063107 | 34.93 | 0.80478 |
| OIDN | 0.30392 | 0.0080501 | -0.0002534 | 0.0019035 | 0.026512 | 46.41 | 0.99056 |
| OptiX | 0.25603 | 0.0075896 | -0.0001550 | 0.0017884 | 0.025137 | 47.69 | 0.99257 |

## Effect by sample budget

| spp | Contrast | q gain [95% interval] | q wins | e gain [95% interval] |
|---|---|---:|---:|---:|
| both | P−S | 4.35% [2.44, 6.99] | 19/20 | 3.17% [1.54, 6.73] |
| both | P−O | 23.35% [14.98, 31.07] | 18/20 | 8.26% [0.56, 21.85] |
| 8 | P−S | 4.41% [2.47, 6.87] | 20/20 | 3.35% [1.45, 7.24] |
| 8 | P−O | 13.95% [5.22, 22.26] | 15/20 | 3.39% [-4.33, 14.82] |
| 32 | P−S | 4.31% [2.04, 7.39] | 18/20 | 2.91% [1.38, 6.65] |
| 32 | P−O | 29.04% [20.99, 36.21] | 18/20 | 14.75% [5.93, 31.33] |

## Detailed evidence

Open `results/detailed/E11/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
