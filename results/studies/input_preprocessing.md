# §5.1 · Input preprocessing

Can preprocessing replace additional calls?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Pilot development and test layouts**

Clamping, attenuation, local caps and robust estimators suppress large sample contributions before denoising. Each can also suppress real highlights. On the pilot test layouts the two-call spatial pooled solver reduced q by 11.23% against its best preprocessed single call and won all 12 pairs. Guided OIDN’s three-call loop beat its best shortcut on average but lost four pairs.

The RGB column covers all 12 images. Dim and high measure luminance error on the darkest quarter and brightest percentile of the six rooms images. All three RMSE columns are scaled by 1,000. Gains compare each row with the named baseline.

## Pilot test reference A • preprocessing and regional errors

| Method | q | RGB | Dim | High | vs OIDN once | vs spatial once | vs own short firefly | vs pooled 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OIDN once | 0.20354 | 1.7039 | 1.2955 | 2.2787 | — | — | — | — |
| Spatial once | 0.22720 | 1.8446 | 1.4193 | 1.7100 | — | — | — | — |
| OIDN + clamp 16 | 0.20504 | 1.7122 | 1.2930 | 2.2787 | −0.74% | +9.75% | −3.26% | −1.76% |
| OIDN + attenuation 0.25 | 0.21268 | 1.8104 | 1.5728 | 2.4682 | −4.49% | +6.39% | −7.11% | −5.55% |
| **3 × 3 cap 8 → OIDN** | **0.20362** | 1.7047 | 1.2955 | 2.2787 | −0.04% | +10.37% | −2.55% | −1.06% |
| OIDN + fixed 4 | 0.24675 | 2.1697 | 2.2968 | 3.0462 | −21.23% | −8.61% | −24.27% | −22.46% |
| OIDN + G-MoN | 0.21429 | 1.8283 | 1.9293 | 2.2830 | −5.28% | +5.68% | −7.93% | −6.35% |
| Spatial + clamp 16 | 0.22808 | 1.8484 | 1.4222 | 1.7100 | −12.06% | −0.39% | −10.08% | −13.20% |
| Spatial + attenuation 0.25 | 0.25068 | 2.1097 | 1.8217 | 1.8507 | −23.16% | −10.34% | −20.98% | −24.41% |
| **5 × 5 cap 8 → spatial** | **0.22698** | 1.8421 | 1.4193 | 1.7100 | −11.51% | +0.10% | −9.54% | −12.65% |
| Spatial + fixed 4 | 0.28925 | 2.5255 | 2.5436 | 2.3333 | −42.11% | −27.32% | −39.60% | −43.56% |
| Spatial + G-MoN | 0.23836 | 1.9783 | 2.1274 | 1.7084 | −17.11% | −4.91% | −15.04% | −18.30% |

## Detailed evidence

Open `results/detailed/E04/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
