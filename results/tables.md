# Numerical results from the paper

[Study summaries and notation](README.md) · [Final paper](../report/paper.pdf)

These compact Markdown tables use rounded values. The full precision exports are in `results/paper_tables/` inside the results ZIP. The report command regenerates those exports and all six figures.

## Table 1 · Scene layouts

Each layout contributes six noisy observations across two sample budgets. Only the main dataset separates audit and test scenes.

| Split | Pilot | Main |
| --- | --- | --- |
| train | 12 | 40 |
| dev | 3 | 10 |
| audit | 0 | 20 |
| test | 2 | 20 |

## Table 2 · Denoiser transfer

The audit compares eight calls at each model’s selected mean penalty. Positive gains favor pooling.

| Model | ρ | Scalar q | Pooled q | Gain (%) |
| --- | --- | --- | --- | --- |
| 1k-spatial | 0.125 | 0.62791 | 0.61432 | 2.16 |
| oidn | 0.500 | 0.32376 | 0.32693 | -0.98 |
| drunet | 0.750 | 0.54404 | 0.52856 | 2.85 |
| bm3d | 1.000 | 0.52515 | 0.51177 | 2.55 |
| optix | 0.750 | 0.26744 | 0.28154 | -5.27 |

## Table 3 · Held-out test

Relative error and absolute error can rank methods differently. The last column scales linear RGB RMSE by 1,000.

| Method | q at 8 spp | q at 32 spp | Mean q | RMSE × 1,000 |
| --- | --- | --- | --- | --- |
| raw | 1.00000 | 1.00000 | 1.00000 | 25.505 |
| frozen/single | 0.50773 | 0.59483 | 0.55128 | 15.610 |
| matched/frozen/k8/scalar | 0.54175 | 0.57294 | 0.55735 | 16.231 |
| matched/frozen/k8/firefly | 0.52023 | 0.55131 | 0.53577 | 15.788 |
| drunet/single | 0.45201 | 0.55687 | 0.50444 | 14.865 |
| bm3d/single | 0.48949 | 0.49570 | 0.49259 | 15.640 |
| oidn/single | 0.25990 | 0.34795 | 0.30392 | 8.050 |
| optix/single | 0.22624 | 0.28583 | 0.25603 | 7.590 |

## Table 4 · Rendering error decomposition

Weighted frozen ADMM minus the listed comparator, scaled by 10⁶. Negative values mean lower error. The same reference noise cancels. Brackets give paired 95% intervals.

| spp | Baseline | ΔMSE | Δvariance | Δsquared bias |
| --- | --- | --- | --- | --- |
| 8 | S | -27.03 [-45.79, -10.65] | -26.32 [-44.62, -10.43] | -0.72 [-1.79, 0.19] |
| 8 | O | 26.17 [6.12, 51.16] | 30.96 [11.23, 55.54] | -4.80 [-8.68, -2.03] |
| 32 | S | -29.63 [-69.51, -2.55] | -29.66 [-69.31, -2.45] | 0.03 [-1.31, 1.39] |
| 32 | O | -3.96 [-20.63, 12.82] | 0.42 [-16.03, 16.62] | -4.38 [-8.80, -1.24] |

## Table 5 · Mixed spatial FFDNet

The pooled mean at ρ = 0.5 combines three fits. Per-seed gains use each fit’s own baseline. F1 is the dominance control at ρ = 1.

| Split | Arm | ρ | Fit | q | Gain vs O (%) | Gain vs S (%) |
| --- | --- | --- | --- | --- | --- | --- |
| dev | S | 0.50 | mean | 0.40552 | 20.66 | — |
| dev | P | 0.50 | mean | 0.38895 | 23.90 | 4.09 |
| test | F1 | 1.00 | all | 0.52086 | 2.77 | — |
| test | S | 0.50 | all | 0.42931 | 19.86 | — |
| test | F | 0.50 | all | 0.41431 | 22.66 | 3.49 |
| test | P | 0.50 | all | 0.41062 | 23.35 | 4.35 |
| test | P | 0.50 | 62026 | 0.39959 | 22.33 | 4.39 |
| test | P | 0.50 | 62027 | 0.40720 | 27.60 | 3.45 |
| test | P | 0.50 | 62028 | 0.42508 | 19.82 | 5.17 |
| test | S | 0.35 | mean | 0.42219 | 21.19 | — |
| test | P | 0.35 | mean | 0.40663 | 24.09 | 3.69 |

## Table 6 · Placement and conditioning controls

The first comparison holds the map distribution fixed across the three pooled variants. Δq uses scalar ADMM as the baseline. In the second comparison positive gains favor the first named method. R is the RGB residual rule.

| Method | Mean λ | q | Δq | Lower 95% | Upper 95% |
| --- | --- | --- | --- | --- | --- |
| S | 0.66667 | 0.42931 | 0.00000 | 0.00000 | 0.00000 |
| shuffle-12026 | 0.67100 | 0.43149 | 0.00218 | -0.00045 | 0.00450 |
| shift-64-64 | 0.67100 | 0.43394 | 0.00463 | 0.00130 | 0.00838 |
| P | 0.67100 | 0.41062 | -0.01869 | -0.03176 | -0.01038 |

### Gains against placement and RGB controls

| Comparison | Gain (%) | Lower 95% | Upper 95% |
| --- | --- | --- | --- |
| spatial/P/shift-64-64 | 5.37 | 2.99 | 8.17 |
| spatial/P/shuffle-12026 | 4.84 | 3.05 | 7.08 |
| uniform/flat/R | 6.51 | 1.38 | 13.02 |
| uniform/P/R | 6.46 | 1.33 | 12.92 |
| uniform/P/flat | -0.05 | -0.36 | 0.21 |
| spatial/P/R | 6.81 | 1.88 | 12.49 |

## Table 7 · Bright and dark pixel flags

Counts cover 120 frames. Trained counts are averaged over fits. New flags identify pixels that entered the error category after filtering.

| Model | Method | Bright | New bright | Dark | New dark |
| --- | --- | --- | --- | --- | --- |
| frozen | raw | 87,394.0 | 0.0 | 55,158.0 | 0.0 |
| frozen | frozen/single | 32,906.0 | 1,401.0 | 20,175.0 | 318.0 |
| frozen | matched/frozen/k8/scalar | 39,296.0 | 605.0 | 25,915.0 | 247.0 |
| frozen | matched/frozen/k8/firefly | 37,512.0 | 1,165.0 | 22,627.0 | 330.0 |
| trained | O | 3,320.0 | 1,995.3 | 1,326.0 | 263.3 |
| trained | S | 4,862.3 | 1,679.0 | 1,358.0 | 181.0 |
| trained | P | 6,248.3 | 2,086.3 | 1,259.3 | 208.7 |

## Table 8 · Rendering cost and end-to-end timing

Time and error are reduced separately. Hits count scenes meeting both raw 32-spp budgets out of ten. Both iterative frozen methods missed the joint budget in all ten scenes.

| Pipeline | Time (ms) | RMSE × 1,000 | Hits |
| --- | --- | --- | --- |
| frozen/single@8 | 99.91 | 19.052 | 4 |
| matched/frozen/k8/firefly@8 | 312.49 | 19.376 | 0 |
| matched/frozen/k8/scalar@8 | 319.39 | 20.062 | 0 |
| oidn/single@8 | 403.43 | 9.219 | 1 |
| optix/single@8 | 211.53 | 8.599 | 1 |
| raw@32 | 293.41 | 16.188 | — |
