# §9 · Rendering cost and additional samples

What does the extra computation buy on the T4?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Development and audit**

All four matched eight-call comparisons favored the weighted loop. For frozen FFDNet the gain reached 5.21% in q on these ten timing scenes. Comparing full pipelines changed the decision. One guided OptiX call delivered lower mean RGB error in less time than each eight-call pipeline at both sample budgets.

The end-to-end measurements include rendering. When extra samples compete for the same time budget as extra denoiser calls, a solver-only timing can misrepresent the practical choice.

## Same inputs and call count

| Eight-call comparison | Mean ρ | Scalar q | Weighted q | Δq [95% paired interval] | Relative gain | RGB gain | Parent wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen FFDNet firefly | 0.75 | 0.60822 | 0.57653 | −0.03169 [−0.05729, −0.00899] | 5.21% | 3.87% | 9/10 |
| Spatial 1k FFDNet pooled | 0.125 | 0.71602 | 0.70408 | −0.01193 [−0.02072, −0.00467] | 1.67% | 1.29% | 9/10 |
| DRUNet firefly | 0.75 | 0.57139 | 0.54581 | −0.02558 [−0.04641, −0.00565] | 4.48% | 3.23% | 8/10 |
| BM3D firefly | 1 | 0.54123 | 0.52045 | −0.02078 [−0.03703, −0.00569] | 3.84% | 2.64% | 8/10 |

## T4 end-to-end time and linear error

| Pipeline | 8 spp seconds | 8 spp RGB RMSE | 32 spp seconds | 32 spp RGB RMSE |
|---|---:|---:|---:|---:|
| Raw | 0.0943 | 0.039600 | 0.2883 | 0.018134 |
| Frozen FFDNet once | 0.1033 | 0.023308 | 0.2941 | 0.012353 |
| Frozen K8 firefly | 0.3882 | 0.022312 | 1.3198 | 0.011691 |
| Spatial 1k K8 pooled | 0.6248 | 0.021731 | 1.9585 | 0.015615 |
| DRUNet K8 firefly | 0.8009 | 0.021861 | 1.3802 | 0.011773 |
| BM3D K8 firefly | 8.1662 | 0.022030 | 8.9080 | 0.011212 |
| Guided OIDN once | 0.3898 | 0.011294 | 0.7919 | 0.007859 |
| Guided OptiX once | 0.2319 | 0.010692 | 0.6279 | 0.007017 |
| Guided OptiX K2 scalar | 0.2138 | 0.010438 | 0.5977 | 0.006832 |

## Detailed evidence

Open `results/detailed/E07/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
