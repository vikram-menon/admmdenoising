# §5.3 · Training on intermediate inputs

Which gains come from training and which from the solver?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Development and audit**

The paired runs trained uniform and spatial conditioning with the same observation draws for three seeds. Raw-only one-pass q improved 11.90% on average with spatial conditioning, yet only one seed favored it. Averaging over scenes cannot remove sensitivity to the fitted model.

The supplement compared training on raw observations with a mixture that also included intermediate solver inputs. At the best scalar center for each group, iteration improved q by 20.66–46.76% over one pass. Pooling contributed another 3.16–4.09% at the same center and eight calls. These are development estimates. Their role was to select a comparison for transfer.

## Raw-only training • variation across paired seeds

| Paired training seed | Uniform q | Spatial q | Δq | ΔRGB RMSE | Parent wins, ties, losses in q |
|---|---:|---:|---:|---:|---:|
| 62026 | 0.62302 | 0.66250 | +0.03947 | +0.0006943 | 0 / 0 / 10 |
| 62027 | 1.04619 | 0.65128 | −0.39491 | −0.0050693 | 10 / 0 / 0 |
| 62028 | 0.60690 | 0.69156 | +0.08466 | +0.0017564 | 5 / 0 / 5 |
| Mean | 0.75871 | 0.66845 | −0.09026 | −0.0008729 | 10 / 0 / 0 |

## Mixed inputs and eight-call performance

| Training / C | One pass q | Firefly K8 q | q gain | Δq [95%] | One pass → firefly RGB RMSE | Seeds with lower q |
|---|---:|---:|---:|---:|---:|---:|
| Raw-only / uniform | 0.75871 | 0.70355 | 7.27% | −0.05516 [−0.09709, −0.01270] | 0.0111272 → 0.0106454 | 3/3 |
| Raw-only / spatial | 0.66845 | 0.62037 | 7.19% | −0.04807 [−0.08998, −0.00630] | 0.0102543 → 0.0097517 | 3/3 |
| Mixed / uniform | 0.62630 | 0.58394 | 6.76% | −0.04235 [−0.08732, −0.00487] | 0.0101264 → 0.0097032 | 3/3 |
| Mixed / spatial | 0.51111 | 0.50983 | 0.25% | −0.00128 [−0.02167, +0.02733] | 0.0077957 → 0.0079179 | 2/3 |

## Development supplement • separate iteration from weighting

| Training and C | ρ for S / F / P | O q | S q | F q | P q | S vs O gain % [95%] | F vs S gain % [95%] | P vs S gain % [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw-only uniform | 0.125 | 0.75871 | 0.40390 | 0.38989 | **0.38950** | 46.76 [31.34, 57.94] | 3.47 [1.79, 5.91] | 3.57 [1.80, 5.77] |
| Raw-only spatial | 0.125 | 0.66845 | 0.41091 | **0.39668** | 0.39793 | 38.53 [21.74, 51.64] | 3.46 [1.56, 6.03] | 3.16 [1.23, 5.68] |
| Mixed uniform | 0.125 | 0.62630 | 0.42161 | **0.40707** | 0.40823 | 32.68 [15.50, 48.50] | 3.45 [1.48, 5.93] | 3.17 [1.08, 5.63] |
| Mixed spatial | 0.5 | 0.51111 | 0.40552 | 0.39547 | **0.38895** | 20.66 [13.60, 27.11] | 2.48 [0.25, 4.69] | 4.09 [2.76, 5.70] |

## Detailed evidence

Open `results/detailed/E09/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
