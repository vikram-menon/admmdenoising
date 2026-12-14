# §8 · Bright and dark errors

How does the solver change visible errors?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Development and audit**

Classify each pixel against the same reference and track whether a bright or dark error persisted from the input or appeared after filtering. A positive flag means the output is too bright and a negative flag means it is too dark. Excess measures error beyond the tolerance.

In frozen FFDNet, weighting brought q from 0.58354 to 0.55454 against scalar on audit. It removed more original bright outliers but introduced additional ones. The total still exceeded one pass. Reporting the transition counts makes that tradeoff visible even when the mean error improves.

## Matched changes in linear and display metrics

| Comparison | Mean q, baseline → candidate | Δq [95%] | Parent W/T/L | RGB RMSE, baseline → candidate | ΔPSNR dB | ΔSSIM |
|---|---|---|---|---|---:|---:|
| Frozen firefly vs scalar | 0.58354 → 0.55454 | −0.02900 [−0.04388, −0.01561] | 18/0/2 | 0.015720 → 0.015128 | +0.166 | +0.00453 |
| Frozen firefly vs single | 0.58038 → 0.55454 | −0.02584 [−0.04388, −0.00682] | 15/0/5 | 0.015136 → 0.015128 | +0.369 | −0.00411 |
| Spatial 1k pooled vs scalar | 0.62791 → 0.61432 | −0.01359 [−0.02004, −0.00790] | 19/0/1 | 0.015506 → 0.015250 | +0.190 | +0.00044 |
| Spatial 1k pooled vs single | 0.76886 → 0.61432 | −0.15453 [−0.23464, −0.07709] | 15/0/5 | 0.015561 → 0.015250 | +0.855 | +0.00989 |
| Guided OIDN firefly vs scalar | 0.32376 → 0.32638 | +0.00262 [−0.00040, +0.00610] | 6/0/14 | 0.008799 → 0.008877 | −0.137 | +0.00004 |
| Guided OIDN pooled vs scalar | 0.32376 → 0.32693 | +0.00317 [−0.00850, +0.01392] | 7/0/13 | 0.008799 → 0.009053 | −0.439 | −0.00015 |
| Guided OptiX pooled vs scalar | 0.26744 → 0.28154 | +0.01410 [−0.00095, +0.03083] | 4/0/16 | 0.007301 → 0.008104 | −0.888 | −0.00045 |

## Persistent and new outliers on audit

| Method | Persistent + | New + | Total + | Excess + | Persistent − | New − | Total − | Excess − | Lost highlights |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen once | 34,743 | 1,841 | 36,584 | 18.73 | 21,758 | 962 | 22,720 | 6.20 | 21 |
| Frozen scalar | 43,496 | 731 | 44,227 | 21.05 | 28,745 | 705 | 29,450 | 6.64 | 21 |
| Frozen firefly | 40,263 | 1,321 | 41,584 | 19.54 | 26,043 | 814 | 26,857 | 6.46 | 22 |
| Spatial 1k scalar | 1,076 | 30,242 | 31,318 | 1.80 | 1,730 | 1,234 | 2,964 | 9.25 | 536 |
| Spatial 1k pooled | 1,019 | 30,862 | 31,881 | 1.89 | 1,780 | 1,257 | 3,037 | 9.18 | 534 |
| Guided OIDN scalar | 632 | 1,913 | 2,545 | 3.58 | 1,049 | 147 | 1,196 | 1.67 | 40 |
| Guided OIDN firefly | 595 | 1,675 | 2,270 | 2.84 | 1,226 | 210 | 1,436 | 1.98 | 56 |

## Detailed evidence

Open `results/detailed/E08/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
