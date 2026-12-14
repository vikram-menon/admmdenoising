# §5.1 · Pilot FFDNet checkpoints

Does iteration help a fixed checkpoint?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Pilot development and test layouts**

Keep the learned weights and conditioning unchanged when comparing one call with the loop. The spatial model improved by 3.04% on development, then lost 1.91% on the two pilot test layouts. Its uniform counterpart improved on both. The spatial result also reversed against independent reference B and the mean reference. A better trained starting point therefore did not guarantee a larger benefit from iteration.

The table uses reference A. Wins count paired observations, so 12 pilot test observations still represent only two layouts.

## Matched direct and iterative estimates

| Checkpoint and input | Split | One-pass relative RMSE | Firefly relative RMSE | Relative gain | Absolute RMSE gain | Wins / ties / losses |
|---|---|---:|---:|---:|---:|---:|
| 1k uniform, uniform | Development | 0.31044 | 0.29766 | +4.12% | +4.19% | 14 / 0 / 4 |
| 1k spatial, spatial | Development | 0.25257 | 0.24490 | +3.04% | +3.11% | 11 / 0 / 7 |
| 1k uniform, uniform | Pilot test | 0.25774 | 0.24539 | +4.79% | +3.46% | 12 / 0 / 0 |
| 1k spatial, spatial | Pilot test | 0.22719 | 0.23154 | −1.91% | −3.34% | 3 / 0 / 9 |

## Detailed evidence

Open `results/detailed/E01/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
