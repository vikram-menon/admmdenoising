# §9 · CPU rendering cost

Do timing conclusions change on CPU?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Development and audit**

The CPU supplement interleaved independently rendered controls and solver runs. Spatial weighting lowered both q and absolute error in all five comparisons against scalar ADMM. At 8 spp the two-call FFDNet result gained 2.28% against scalar, yet lost 0.22% against the first call. Its interval against one call included zero.

Single-pass RGB-only OIDN achieved the lowest mean error at every measured CPU budget. The CPU and T4 trials used different hardware and candidate methods. Compare configurations within each timing study.

## Penalty effects and iteration effects on CPU

| Loop | Spp | W vs scalar q gain [95%] | W vs scalar RGB gain | q W/T/L | Loop vs first q gain [95%] | Loop vs first RGB gain [95%] |
|---|---:|---:|---:|---:|---:|---:|
| FFDNet K2 | 8 | 2.28% [0.81, 3.61] | 1.36% | 8/0/2 | −0.22% [−3.67, 2.44] | −0.73% [−3.06, 0.89] |
| FFDNet K8 | 8 | 3.69% [1.14, 6.18] | 2.18% | 7/0/3 | −0.68% [−6.51, 3.83] | −1.39% [−5.40, 1.19] |
| FFDNet K2 | 32 | 3.74% [1.02, 7.60] | 3.76% | 8/0/2 | 5.22% [1.31, 8.15] | 1.98% [−1.04, 8.29] |
| FFDNet K8 | 32 | 6.55% [1.82, 13.02] | 6.55% | 8/0/2 | 9.24% [2.68, 14.24] | 3.77% [−1.24, 14.98] |
| Guided OIDN K2 | 8 | 0.75% [0.13, 1.62] | 2.34% | 8/0/2 | −2.75% [−8.04, 2.48] | −9.51% [−13.11, 2.56] |

## Where CPU time went

| Pipeline | Spp | Total s | Acquisition ms | Statistics ms | Map + W ms | Denoiser ms | Acquisition share |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB-only OIDN | 32 | 0.6248 | 591.9 | 0.01 | 0.01 | 29.79 | 94.7% |
| Guided OIDN | 32 | 1.2694 | 1,235.2 | 1.62 | 0.02 | 29.09 | 97.3% |
| FFDNet K2 firefly | 8 | 0.7114 | 538.0 | 4.42 | 2.12 | 164.22 | 75.6% |
| FFDNet K8 firefly | 8 | 1.2022 | 539.3 | 4.32 | 1.94 | 640.27 | 44.9% |
| FFDNet K2 firefly | 32 | 2.3600 | 2,175.1 | 14.56 | 1.87 | 165.79 | 92.2% |
| FFDNet K8 firefly | 32 | 2.8666 | 2,191.6 | 14.27 | 2.00 | 642.28 | 76.5% |
| FFDNet K8 native scalar | 32 | 1.2475 | 592.6 | 0.01 | 0.07 | 638.49 | 47.5% |

## Detailed evidence

Open `results/detailed/E07-CPU/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
