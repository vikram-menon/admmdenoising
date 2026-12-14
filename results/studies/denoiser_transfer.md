# §5.2 · Denoiser transfer

Which denoisers benefit from pooling?

[Study index](../README.md) · [Metric definitions](../README.md#metrics) · [Paper tables](../tables.md)

**Development and audit**

The comparison fixes each denoiser’s selected scalar center and the eight-call budget. Pooled weights helped spatial FFDNet, DRUNet and BM3D. The direction reversed for the two guided filters. BM3D and DRUNet therefore extend the evidence beyond the model used to develop the map, while the guided-filter results limit any claim of general transfer.

One guided OptiX call produced the lowest mean error on development and audit. The comparison below isolates the incremental value of pooling within a solver. It does not rank complete pipelines by speed or quality.

## Eight-call audit • paired scene and observation counts

| Family representative | ρ | Scalar q | Pooled q | Δq [95% interval] | q gain | Observations W/T/L | Parents W/T/L |
|---|---:|---:|---:|---|---:|---:|---:|
| Spatial 1k FFDNet | 0.125 | 0.62791 | 0.61432 | −0.01359 [−0.02004, −0.00790] | +2.16% | 107/0/13 | 19/0/1 |
| Guided OIDN | 0.5 | 0.32376 | 0.32693 | +0.00317 [−0.00850, +0.01392] | −0.98% | 54/0/66 | 7/0/13 |
| DRUNet | 0.75 | 0.54404 | 0.52856 | −0.01549 [−0.03047, −0.00053] | +2.85% | 81/0/39 | 15/0/5 |
| Color BM3D | 1 | 0.52515 | 0.51177 | −0.01338 [−0.02598, −0.00107] | +2.55% | 76/0/44 | 13/0/7 |
| Guided OptiX | 0.75 | 0.26744 | 0.28154 | +0.01410 [−0.00095, +0.03083] | −5.27% | 26/0/94 | 4/0/16 |

## Detailed evidence

Open `results/detailed/E06/README.md` inside [the results ZIP](../../README.md#archives) for the complete measurements, figures and run write-ups.
