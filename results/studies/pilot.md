# Pilot · Pilot • Does a spatial penalty help on simple layouts?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Pilot and legacy layouts**

The pilot used 12 training layouts, three development layouts and two legacy evaluation layouts. Each evaluation layout provided three repeats at 8 and 32 samples per pixel (spp). On these two scenes, the firefly penalty reduced relative RGB error by 9.5% for frozen FFDNet and 2.0% for OIDN against their tuned scalar settings. The layout and the evaluation budget both mattered.

Full-frame training changed the starting point substantially. With spatial conditioning, 1,000 updates reduced q from 0.3429 to 0.2315. Continuing to 2,000 updates raised it to 0.2508. The crop-trained model performed worse than the frozen network in both conditioning modes. These results motivated the fixed-checkpoint comparisons below.

## Training duration and input context • lower q is better

| Conditioning | Frozen | Crop-based, 1,000 updates | Full-frame, 1,000 updates | Full-frame, 2,000 updates |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 0.3317 | 0.4231 | **0.2454** | 0.2581 |
| Spatial | 0.3429 | 0.4423 | **0.2315** | 0.2508 |

## Detailed evidence

Open `results/detailed/pilot/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
