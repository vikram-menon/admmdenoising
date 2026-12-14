# §7.2–7.3 · Spatial placement and the RGB rule

Is the location of the weights important?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Exploratory analysis of previously evaluated scenes**

A 64-pixel diagonal shift and a seeded shuffle preserve the penalty histogram. Both controls deteriorated relative to the correctly aligned map. Alignment improved q by 5.37% against the fixed shift and 4.84% against the shuffle. A redistribution of penalty magnitudes alone cannot explain the improvement.

With uniform conditioning, flat sample statistics beat the RGB residual baseline by 6.51%. Guided pooling and flat pooling were nearly tied in that comparison. The evidence for placing uncertainty at the correct pixel is stronger here than the evidence for rejecting neighbors by geometry.

## Development placement controls

| Spatial control | q for P / control | Δq | q gain and 95% interval | e gain | q wins |
|---|---:|---:|---:|---:|---:|
| Three translations, mean | 0.38895 / 0.40764 | −0.01869 | **4.59%** [3.05, 6.78] | 4.29% | 10/10 |
| Three shuffles, mean | 0.38895 / 0.40607 | −0.01711 | 4.21% [2.94, 5.94] | 4.07% | 10/10 |
| Left-right reflection | 0.38895 / 0.40335 | −0.01440 | 3.57% [2.14, 5.10] | 3.26% | 10/10 |
| Three smooth random maps, mean | 0.38895 / 0.40912 | −0.02017 | 4.93% [2.99, 7.57] | 4.45% | 10/10 |

## Reused test scenes • placement and RGB alternatives

| Conditioning and comparison | q first / second | Δq | q gain and 95% interval | q wins / ties / losses | e gain and 95% interval |
|---|---:|---:|---:|---:|---:|
| Spatial P vs diagonal shift | 0.41062 / 0.43394 | −0.02332 | **5.37%** [2.99, 8.17] | 17 / 0 / 3 | 3.84% [1.41, 8.86] |
| Spatial P vs shuffle 12026 | 0.41062 / 0.43149 | −0.02087 | **4.84%** [3.05, 7.08] | 19 / 0 / 1 | 4.03% [2.13, 7.96] |
| Uniform flat vs R | 0.42377 / 0.45329 | −0.02952 | **6.51%** [1.38, 13.02] | 17 / 0 / 3 | 2.30% [−1.16, 8.61] |
| Uniform P vs R | 0.42399 / 0.45329 | −0.02929 | 6.46% [1.33, 12.92] | 15 / 0 / 5 | 2.23% [−1.20, 8.53] |
| Uniform P vs flat | 0.42399 / 0.42377 | +0.00022 | −0.05% [−0.36, 0.21] | 10 / 2 / 8 | −0.07% [−0.32, 0.12] |
| Spatial P vs R | 0.41062 / 0.44062 | −0.03000 | 6.81% [1.88, 12.49] | 18 / 0 / 2 | 1.45% [−2.24, 7.35] |

## Detailed evidence

Open `results/detailed/E12/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
