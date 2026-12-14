"""Reproduce the paper's studies using their original data and comparison rules.

A parent is a scene layout. A case identifies one render of that layout at a particular sample
count (spp, samples per pixel) and repeat. A fit is a network trained with one seed.
Comparisons pair methods on the same cases and usually resample parents to keep all
measurements of one scene together.

In the analysis code, q is the prediction's linear RGB RMSE divided by the noisy input's RMSE
against the same target. Lower q is better. A negative candidate-minus-baseline error and a
positive percentage gain both favor the candidate.

A lock records choices made before a later evaluation stage. A receipt ties a completed job to
its inputs and outputs by digest so a resumed run can check its cached files.
"""
