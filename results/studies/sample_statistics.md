# §5.1 · Sample statistics

Which sample statistics predict useful corrections?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Pilot development and test layouts**

A diagnostic oracle used one independent reference to estimate where denoising helped, then evaluated against the other reference. The advantage signal beat the dominance control in all nine settings in both directions. Large noisy-input error alone was a weaker predictor. Oracle comparisons describe what information would help and require a reference unavailable during inference.

The deployable alternative pools sample variance over compatible neighbors and normalizes by brightness. With spatial FFDNet it beat both scalar and dominance weights on all 12 pilot test observations at each of two budgets. The uniform model could still favor dominance. At eight calls, average gains also concealed a dim-region regression in the rooms scene.

## Frozen FFDNet • effect of changing the penalty center

| ρ | Scalar overall | Firefly overall | Glossy scalar → firefly | Rooms scalar → firefly | Matched gain |
|---:|---:|---:|---:|---:|---:|
| 1.00 | 0.37855 | 0.35073 | 0.50204 → 0.44065 | 0.25506 → 0.26080 | +7.35% |
| 0.75 | 0.35731 | 0.32908 | 0.48727 → 0.42201 | 0.22734 → 0.23616 | +7.90% |

## Development-selected estimators on pilot test scenes

| Model and K | Selected penalty | q | RGB × 1,000 | vs scalar | vs firefly | vs direct | Wins S / F |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen 3 | Firefly | 0.35703 | 2.954 | +5.69% | = | +5.69% | 6 / = |
| Frozen 8 | Firefly | 0.35073 | 2.884 | +7.35% | = | +7.35% | 6 / = |
| Frozen 8, ρ=0.75 | Firefly × disagreement | 0.33761 | 2.844 | +5.51% | −2.59% | +10.82% | 4 / 1 |
| Uniform 1k 3 | Pooled-relative | 0.21176 | 1.754 | +1.63% | −0.58% | +17.84% | 6 / 6 |
| Uniform 1k 8 | Pooled-relative | 0.22717 | 1.881 | +1.85% | −1.62% | +11.86% | 6 / 6 |
| Spatial 1k 2 | Pooled-relative | 0.20149 | 1.652 | +2.37% | +2.76% | +11.31% | 12 / 12 |
| Spatial 1k 8 | Pooled-relative | 0.20269 | 1.661 | +3.82% | +5.78% | +10.79% | 12 / 12 |
| Guided OIDN 3 | Firefly × disagreement | 0.19850 | 1.678 | +0.43% | +0.03% | +2.48% | 9 / 7 |
| Guided OIDN 8 | Scalar | 0.19787 | 1.672 | = | +0.54% | +2.79% | = / 8 |

## Detailed evidence

Open `results/detailed/E03/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
