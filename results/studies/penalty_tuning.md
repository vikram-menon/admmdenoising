# §7.4 · Separate penalty tuning

Does independent tuning close the gap?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Exploratory analysis of previously evaluated scenes**

Scalar and pooled solvers each received 13 development choices. Both selected ρ = 0.35. The pooled solver improved q by 4.16% on development and 3.69% on the reused test scenes, where it won 19 of 20 scene pairs. The matched and independently tuned comparisons use the same predictions and count as one result.

The best q setting need not minimize absolute RGB error. Moving from 0.5 to 0.35 reduced development q by about 2% for each solver while raising absolute RGB RMSE slightly. On the test scenes pooling added 343 new bright errors and lost to scalar in fog.

## Development penalty selection

| Solver | q at 0.5 | q at 0.35 | q gap to 0.4 | q gain from tuning | Change in RGB RMSE from tuning |
|---|---:|---:|---:|---:|---:|
| Scalar | 0.405517 | 0.396930 | 0.000470 | 2.12% | +0.95% |
| Firefly | 0.395472 | 0.384044 | 0.001415 | 2.89% | +0.30% |
| Pooled | 0.388951 | 0.380426 | 0.000374 | 2.19% | +0.98% |

## Transferred settings and scene wins

| Fixed comparison | q candidate / baseline | q gain and 95% interval | q wins | RGB RMSE candidate / baseline | RGB gain and 95% interval |
|---|---:|---:|---:|---:|---:|
| Pooled vs scalar, matched and independently tuned | 0.406627 / 0.422194 | 3.69% [2.07, 5.69] | 19/20 | 0.009968 / 0.010226 | 2.53% [0.94, 5.74] |
| Scalar vs one pass | 0.422194 / 0.535698 | 21.19% [10.97, 29.75] | 16/20 | 0.010226 / 0.010554 | 3.10% [−7.52, 16.59] |
| Pooled vs one pass | 0.406627 / 0.535698 | 24.09% [13.43, 33.37] | 17/20 | 0.009968 / 0.010554 | 5.55% [−5.62, 20.63] |

## Detailed evidence

Open `results/detailed/E13/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
