# §8.1 · Fog and smoke

Why do fog and smoke reverse the average?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Exploratory analysis of previously evaluated scenes**

Compare the weighted frozen loop with a single frozen call. Fog and smoke contributed 4,203 of the 4,606 additional bright pixels and 2,558 of the 2,452 additional dark pixels. The dark share exceeds 100% because the other 18 scenes offset 106 errors. Haze and mist showed a similar pattern on audit.

The loop retained more original errors in these volumes. Weighting still reduced both bright and dark totals relative to scalar ADMM across the sample counts in each of the four volume scenes. The choice between one pass and iteration therefore matters separately from the choice of penalty inside the loop.

## Sensitivity to leaving scenes out

| Split | Omitted | Parents | Δ bright | Δ dark | Δ excess | Δq | Δe |
|---|---|---:|---:|---:|---:|---:|---:|
| Test | None | 20 | +4,606 | +2,452 | +115.81 | −0.01551 | +0.000178 |
| Test | Fog | 19 | +2,447 | +1,177 | +61.34 | −0.01950 | +0.000094 |
| Test | Smoke | 19 | +2,562 | +1,169 | +39.64 | −0.01916 | +0.000089 |
| Test | Both | 18 | +403 | −106 | −14.83 | −0.02357 | −0.000004 |
| Audit | None | 20 | +5,000 | +4,137 | +127.50 | −0.02584 | −0.000008 |
| Audit | Haze | 19 | +2,033 | +1,770 | +49.30 | −0.03016 | −0.000081 |
| Audit | Mist | 19 | +2,666 | +2,120 | +55.76 | −0.03017 | −0.000088 |
| Audit | Both | 18 | −301 | −247 | −22.43 | −0.03498 | −0.000169 |

## Volume contribution to the signed change

| Volume pair | Sign | Net change | Net per MP | Signed share | Sum of absolute changes, all parents | Absolute share |
|---|---|---:|---:|---:|---:|---:|
| Test · fog and smoke | Bright | +4,203 | +5,344 | 91.3% | 4,782 | 87.9% |
| Test · fog and smoke | Dark | +2,558 | +3,253 | 104.3% | 2,806 | 91.2% |
| Audit · haze and mist | Bright | +5,301 | +6,741 | 106.0% | 5,912 | 89.7% |
| Audit · haze and mist | Dark | +4,384 | +5,575 | 106.0% | 4,709 | 93.1% |

## Detailed evidence

Open `results/detailed/E14/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
