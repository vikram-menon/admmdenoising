# §5.2 · Pooled variance transfer

Does pooled weighting transfer to new scenes?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Development and audit**

The main dataset separated 40 training, 10 development, 20 audit and 20 test scenes. Development choices were evaluated on the audit set before the final test. The audit contains 120 observations but only 20 independent scene layouts.

At eight calls the tuned spatial FFDNet gained 2.16% in q and 1.65% in absolute RGB RMSE, with 19 of 20 scenes favoring pooling. At the fixed two-call setting the 2.03% q gain came with a 3.46% dim-region loss. The same statistic can improve the whole frame and harm a particular region.

## Audit • effect of substituting pooled weights

| Pooled vs scalar | Pooled / scalar q | Δq [95% interval] | Gain in q | Pooled / scalar e | RGB gain | Dim gain | Highlight gain | W/T/L | Parents won |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| Fixed K=2 | 0.70082 / 0.71536 | −0.01454 [−0.01957, −0.00935] | 2.03% | 0.01507 / 0.01535 | 1.86% | −3.46% | 1.92% | 99/0/21 | 17/20 |
| Fixed K=8 | 0.69451 / 0.72310 | −0.02860 [−0.04063, −0.01622] | 3.95% | 0.01456 / 0.01536 | 5.20% | −10.08% | 6.73% | 92/0/28 | 16/20 |
| Tuned K=2 | 0.65919 / 0.66155 | −0.00237 [−0.00324, −0.00160] | 0.36% | 0.01554 / 0.01560 | 0.37% | 0.24% | 0.24% | 111/0/9 | 19/20 |
| Tuned K=8 | 0.61432 / 0.62791 | −0.01359 [−0.02004, −0.00790] | 2.16% | 0.01525 / 0.01551 | 1.65% | 1.88% | 0.96% | 107/0/13 | 19/20 |

## Separating placement from map distribution

| Setting | Native vs firefly | Native vs shuffle | Firefly histogram ranked by pooled vs firefly | Native vs histogram match | Native vs unfiltered | Shuffle q range |
|---|---:|---:|---:|---:|---:|---|
| Fixed K=2 | 1.05% | 1.94% | 1.12% | −0.07% | −0.25% | 0.71363–0.71544 |
| Fixed K=8 | 1.94% | 3.31% | 1.95% | −0.02% | −0.40% | 0.71597–0.72004 |
| Tuned K=2 | 0.15% | 0.36% | 0.18% | −0.03% | −0.03% | 0.66145–0.66164 |
| Tuned K=8 | 0.94% | 2.40% | 1.05% | −0.12% | 0.03% | 0.62876–0.63023 |

## Detailed evidence

Open `results/detailed/E05/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
