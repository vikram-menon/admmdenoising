# §5.1 · Iteration count

How much does weighting add at a fixed iteration count?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Pilot development and test layouts**

At eight calls, fixing the scalar-selected mean penalty isolates the contribution of the weight map. Frozen FFDNet gained 7.35% on the pilot test split, while guided OIDN lost 0.55%. Uniform and spatial training again gave different directions.

Comparing each method with a single call answers a different question. A short loop can help even if a longer loop loses detail. For the spatial model the two-call scalar control already accounted for much of the improvement. The matched comparison is consequently the appropriate test of weight placement.

## Eight calls at matched mean penalty

| Denoiser | Scalar-selected ρ | Base σ × 255 | Dev gain in q | Pilot test scalar q → firefly q | Pilot test q gain | Pilot test RGB RMSE gain | Pilot test wins / 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen FFDNet | 1 | 20 | +6.46% | 0.37855 → 0.35073 | +7.35% | +9.31% | 6 |
| 1k uniform FFDNet | 0.75 | 15 | +4.04% | 0.23145 → 0.22354 | +3.42% | +2.35% | 11 |
| 1k spatial FFDNet | 0.75 | 15 | +3.34% | 0.21074 → 0.21512 | −2.08% | −3.10% | 1 |
| Guided OIDN | 0.50 |  | −0.71% | 0.19787 → 0.19895 | −0.55% | −0.41% | 4 |

## Budget and scene sensitivity

| Denoiser | One-pass q dev / pilot test | Minimum K | Short K, ρ | Dev short q gain | Pilot test short q gain | Pilot test short RGB RMSE gain | Pilot test short wins / 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen FFDNet | 0.33255 / 0.37855 | 16 | 3, 0.75 | 6.11% | 10.74% | 10.11% | 12 |
| 1k uniform FFDNet | 0.31044 / 0.25774 | 3 | 3, 0.50 | 9.59% | 18.31% | 15.88% | 12 |
| 1k spatial FFDNet | 0.25257 / 0.22720 | 6 | 2, 0.50 | 4.51% | 8.80% | 7.47% | 12 |
| Guided OIDN | 0.27930 / 0.20354 | 3 | 3, 0.25 | 9.31% | 2.45% | 1.47% | 8 |

## Detailed evidence

Open `results/detailed/E02/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
