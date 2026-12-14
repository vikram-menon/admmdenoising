# §6 · Held-out test

How well did the preselected comparisons transfer to 20 held-out scenes?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Locked test**

The primary comparison held the frozen FFDNet, mean penalty, conditioning and eight-call budget fixed. Dominance weighting reduced mean q from 0.55735 to 0.53577, a 3.87% gain across 18 of 20 scenes. Absolute linear RGB RMSE fell 2.73%. Both sample budgets favored weighting against scalar.

Against one call the result depended on sampling. At 8 spp the weighted loop raised q by 0.01250. At 32 spp it lowered q by 0.04352. The combined advantage over one call remains uncertain. Guided OptiX achieved q = 0.25603 in one call, the strongest standalone result. Neither frozen loop met both raw 32-spp time and error limits on any replay scene.

Here D denotes direct denoising and W denotes dominance weighting. Negative differences favor the first method.

## Paired effects by sample count

| spp | Pair | q, first / second | Δq [95%] | e, first / second | Δe [95%] |
|---:|---|---:|---:|---:|---:|
| 8 | W vs S | 0.52023 / 0.54175 | −0.02152 [−0.03640, −0.00908] | 0.0206648 / 0.0211554 | −0.0004906 [−0.0009129, −0.0001913] |
| 8 | S vs D | 0.54175 / 0.50773 | +0.03402 [+0.01506, +0.05468] | 0.0211554 / 0.0201540 | +0.0010014 [+0.0004564, +0.0016894] |
| 8 | W vs D | 0.52023 / 0.50773 | +0.01250 [−0.00812, +0.03401] | 0.0206648 / 0.0201540 | +0.0005108 [+0.0000953, +0.0010259] |
| 32 | W vs S | 0.55131 / 0.57294 | −0.02163 [−0.03330, −0.00900] | 0.0109117 / 0.0113075 | −0.0003959 [−0.0006823, −0.0001577] |
| 32 | S vs D | 0.57294 / 0.59483 | −0.02189 [−0.05032, +0.00655] | 0.0113075 / 0.0110670 | +0.0002406 [−0.0002046, +0.0007428] |
| 32 | W vs D | 0.55131 / 0.59483 | −0.04352 [−0.07409, −0.01470] | 0.0109117 / 0.0110670 | −0.0001553 [−0.0005310, +0.0002915] |

## Secondary comparisons specified before evaluation

| Slot and comparison | Δq [95%] | Δe [95%] | q W/T/L | Exact p | Holm p |
|---|---:|---:|---:|---:|---:|
| (a) Guided OIDN K8 firefly vs scalar | +0.00098 [−0.00310, +0.00448] | −0.0001881 [−0.0005869, +0.0000623] | 7/0/13 | 0.6381 | 1.000 |
| (b) Mixed spatial vs uniform under K8 firefly | −0.06402 [−0.15589, −0.00208] | −0.0014472 [−0.0034632, −0.0000968] | 12/0/8 | 0.08223 | 0.4111 |
| (c) Mixed spatial K8 firefly vs its direct call | −0.01483 [−0.04875, +0.01454] | −0.0001811 [−0.0006092, +0.0001529] | 13/0/7 | 0.4777 | 1.000 |
| (d) Selected guided OIDN K3 vs guided OIDN once | +0.00402 [−0.00177, +0.01147] | +0.0006400 [+0.0000135, +0.0017376] | 7/0/13 | 0.3003 | 1.000 |
| (e) Development budget search deferred | — | — | — | — | — |
| (f) Raw-only spatial vs uniform once | −0.06733 [−0.10334, −0.01703] | −0.0006780 [−0.0011652, −0.0000297] | 19/0/1 | 0.008364 | 0.05018 |

## Detailed evidence

Open `results/detailed/E10/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
