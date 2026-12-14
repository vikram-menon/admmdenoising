"""Diagnose differences between normalized and absolute error, and the two terms of an interaction."""

import sys
from pathlib import Path

import numpy as np

from .data import check, immutable, read_json, read_rows, sha256, verify
from .stats import draw_matrix
from .sweep_analysis import Tables
from .sweep_design import OUT, REFS, WORK
from .sweep_grid import FIELDS, SPPS, Grid


def split_gain(v):
    """Symmetric two-path allocation of a ratio difference. The axes are operands then draws."""
    old_base, old_loop, new_base, new_loop = v
    # Change one operand of the ratio at a time and average both orders. Each path gets half of the
    # factor of 100 used for percentages.
    base_term = 50 * (old_loop + new_loop) * (1 / old_base - 1 / new_base)
    loop_term = 50 * (old_loop - new_loop) * (1 / old_base + 1 / new_base)
    return base_term, loop_term


def decompose(grid, dest, placement):
    """Attribute gain differences and interaction terms using matched development draws."""
    picks = draw_matrix()
    chosen = grid.fit()[0]
    ps = list(range(10))
    effects = {}
    for name in ["analysis", "placement"] if placement else ["analysis"]:
        base = dest / name if dest == OUT else dest
        verify(base / "summary.json", read_json(base / "replay.json")["inputs"])
        verify(
            base / "effects-by-spp-reference.csv.gz",
            read_json(base / "summary.json")["files"]["effects-by-spp-reference.csv.gz"],
        )
        for r in read_rows(base / "effects-by-spp-reference.csv.gz"):
            effects[r["contrast"], r["reference"], r["spp"]] = r
    covariance, components, parents = [], [], []
    for c in grid.roster:
        x = grid.resolve(grid.schedule(c, chosen, ps), ps)
        for j, ref in enumerate(REFS):
            means = x[:, j].mean(1)
            for spp, sel in zip(SPPS, [slice(None), slice(1), slice(1, 2)], strict=True):
                r = effects[c.name, ref, spp]
                info = dict(contrast=c.name, reference=ref, spp=spp)
                data = means[:, :, sel]
                if c.interaction:
                    for field, metric in enumerate(("q", "rgb")):
                        values = data[..., field].mean(axis=(2, 3))
                        ys = values.mean(1)
                        b, w = split_gain(ys)
                        bv, wv = split_gain((picks @ values.T).T)
                        absolute = ys[2] - ys[0], ys[1] - ys[3]
                        check(
                            abs(b + w - float(r[metric + "_gain"])) < 1e-10
                            and abs(sum(absolute) - float(r[metric + "_delta"])) < 1e-12,
                            c.name,
                        )
                        components.append(
                            dict(
                                **info,
                                metric=metric,
                                old_base=ys[0],
                                new_base=ys[2],
                                old_loop=ys[1],
                                new_loop=ys[3],
                                base_term=absolute[0],
                                loop_term=absolute[1],
                                extra_benefit=sum(absolute),
                                base_pp=b,
                                loop_pp=w,
                                interaction_pp=b + w,
                                base_pp_lo=np.percentile(bv, 2.5),
                                base_pp_hi=np.percentile(bv, 97.5),
                                loop_pp_lo=np.percentile(wv, 2.5),
                                loop_pp_hi=np.percentile(wv, 97.5),
                            )
                        )
                    continue
                delta = data[1] - data[0]
                raw = data[0, ..., FIELDS.index("raw_rgb_rmse")]
                q, rgb = delta[..., 0], delta[..., 1]
                check(np.max(abs(raw * q - rgb)) < 1e-12, c.name)
                term = raw.mean() * q.mean()
                cov = np.mean((raw - raw.mean()) * (q - q.mean()))
                check(
                    abs(term + cov - float(r["rgb_delta"])) < 1e-12
                    and abs(q.mean() - float(r["q_delta"])) < 1e-12,
                    "Reweighting identity",
                )
                covariance.append(
                    dict(
                        **info,
                        delta_q=q.mean(),
                        raw_mean=raw.mean(),
                        product=term,
                        covariance=cov,
                        delta_rgb=rgb.mean(),
                        opposite_direction=q.mean() * rgb.mean() < 0,
                        largest_abs_rgb_parent=grid.parents[np.argmax(abs(rgb.mean(axis=(1, 2))))],
                    )
                )
                if ref == "mean" and spp == "both":
                    for i, p in enumerate(grid.parents):
                        parents.append(
                            dict(
                                contrast=c.name,
                                parent=p,
                                raw_mean=raw[i].mean(),
                                q_delta=q[i].mean(),
                                rgb_delta=rgb[i].mean(),
                                contribution_q=q[i].mean() / 10,
                                contribution_rgb=rgb[i].mean() / 10,
                            )
                        )
    check(len(covariance) + len(components) // 2 == len(effects), "Explanation coverage")
    d = dest / "diagnostics"
    with Tables(d) as t:
        t.add("interaction-components.csv.gz", components)
        t.add("error-normalization.csv.gz", covariance)
        t.add("parent-contributions.csv.gz", parents)
    immutable(
        d / "checks.json",
        dict(
            source=sha256(Path(__file__)),
            command=sys.orig_argv,
            rows=dict(t.rows),
            tables=t.files,
            methods="Arithmetic identities on the averaged scores. No mediation or causal attribution.",
        ),
    )
    print(t.rows)


if __name__ == "__main__":
    preview = sys.argv[1] == "preview"
    root = OUT if not preview else max(WORK.glob("preview-*"), key=lambda p: p.stat().st_mtime)
    if preview:
        grid = Grid(read_json(root / "summary.json")["centers"])
        decompose(grid, root, False)
    else:
        placed = (OUT / "placement" / "replay.json").exists()
        grid = Grid(read_json(OUT / "analysis" / "summary.json")["centers"], placed)
        decompose(grid, OUT, placed)
