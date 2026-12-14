"""Independent continuation, half isolation, oracle separation and historical control audit."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from admmdenoising.core.experiment_data import read_json, sha256, write_json
from admmdenoising.core.solver import solve
from admmdenoising.models.ffdnet import HDRTransform
from admmdenoising.models.oidn import OIDN
from admmdenoising.studies.iteration_count.directml import activate
from admmdenoising.studies.pilot_checkpoints.run import load_assets, require_hash

from .engine import adapters, continuation, digest, forward
from .maps import halves, predict_half
from .run import paths, read_case
from .score import Cache, references


def audit_case(plan, e, art, models, oidn):
    """Recreate a case and verify solver continuation and sample and oracle separation."""
    folder = art / "estimators" / e["case"]
    rec = read_case(folder)
    require_hash(Path(e["input_path"]), e["input_sha256"])
    with np.load(e["input_path"]) as z:
        bundle = dict(z)
    refs = references(e)
    y, samples = bundle["beauty"], bundle["samples"]
    transform = HDRTransform(0.12, 4.0)
    i, j = halves(len(samples))
    stats = dict(
        case=e["case"],
        exact_direct=0,
        exact_halves=0,
        reuse_predictions=0,
        half_calls=0,
        direct_calls=0,
        continuation_calls=0,
        independent_scores=0,
        score_target_swaps=0,
        checked_sections=[],
        families=[],
        max_rms_vs_solver=0.0,
        solver_calls=0,
        exact_oracle=0,
        exact_unchanged_U=0,
    )
    selected = {
        "dark-deficit",
        "ess",
        "disagreement",
        "firefly-times-disagreement",
        "split-advantage",
        "scalar",
        "firefly",
        "sparse-centered-5",
        "sparse-one-sided-5",
        "scalar-plus2",
        "firefly-plus2",
    }
    with ExitStack() as stack:
        cache = stack.enter_context(Cache(folder / "arrays.npz"))
        records = [(rec, cache)]
        # Reference-derived maps are archived separately and exist only for the legacy replay.
        if e["split"] == "legacy":
            oracle = art / "oracle" / e["case"]
            records.append((read_case(oracle), stack.enter_context(Cache(oracle / "arrays.npz"))))
        for sid, (model, k, rho, sigma) in plan["estimators"]["settings"].items():
            if k == 8:
                continue
            group = model + "/" + {"1k-spatial": "positive", "oidn": "guides"}.get(model, "uniform")
            cond = (
                None
                if model == "oidn"
                else (cache[rec["aliases"]["C/" + group]] if model == "1k-spatial" else sigma / 255)
            )
            denoise, encoded = adapters(stack, model, models, oidn, bundle, cond, transform)
            d, first = forward(denoise, y, encoded)
            stats["direct_calls"] += 1
            np.testing.assert_array_equal(d, cache[rec["conditioning"][group]["direct"]])
            stats["exact_direct"] += 1
            half_args = model, models.get(model), transform, sigma, oidn
            for label, indices in (("U", i), ("V", j)):
                obs, pred = predict_half(samples[indices], *half_args)
                for prefix, value in (("y", obs), ("d", pred)):
                    np.testing.assert_array_equal(
                        value, cache[rec["aliases"][f"aux/{model}/{prefix}{label}"]]
                    )
                stats["half_calls"] += 1
                stats["exact_halves"] += 1
            altered = samples.copy()
            altered[j] += 0.123
            _, du = predict_half(altered[i], *half_args)
            stats["half_calls"] += 1
            np.testing.assert_array_equal(du, cache[rec["aliases"][f"aux/{model}/dU"]])
            stats["exact_unchanged_U"] += 1
            del altered
            for record, store in records:
                for r in record["rows"]:
                    if r["setting"] != sid or r["group"] != group:
                        continue
                    if not (
                        (r["section"] == "estimators" and r["control"] in selected)
                        or (r["section"] == "oracle" and r["control"] in ("raw-error", "advantage"))
                    ):
                        continue
                    w = store[r["wid"]]
                    step = r["step"]
                    [(last, prediction, trace)] = continuation(
                        y, d, first, w, {step}, denoise, encoded
                    )
                    assert last == step == len(trace)
                    stats["continuation_calls"] += step - 1
                    np.testing.assert_array_equal(prediction, store[r["pid"]])
                    if r["uses_reference"]:
                        stats["exact_oracle"] += 1
                    else:
                        stats["reuse_predictions"] += 1
                        if r["control"] not in stats["families"]:
                            stats["families"].append(r["control"])
                    if r["section"] not in stats["checked_sections"]:
                        stats["checked_sections"].append(r["section"])
                    if r["control"] == "split-advantage":
                        original = solve(y, w, denoise, step).image
                        stats["solver_calls"] += step
                        err = float(np.sqrt(np.mean(np.square(original - prediction, dtype=float))))
                        assert err < 1e-6
                        stats["max_rms_vs_solver"] = max(err, stats["max_rms_vs_solver"])
                    # Rescore with disjoint targets independently, retaining the identical saved prediction.
                    before = digest(prediction)
                    for ref, t in refs.items():
                        if r["uses_reference"] and ref != {"A": "B", "B": "A"}[r["map_reference"]]:
                            continue
                        v = np.sqrt(np.sum((prediction.astype(float) - t) ** 2) / prediction.size)
                        path = (
                            art
                            / "scores-v2"
                            / e["case"]
                            / ("oracle" if r["uses_reference"] else "estimators")
                            / "per-case.csv"
                        )
                        import csv

                        with path.open(newline="") as stream:
                            row = next(
                                x
                                for x in csv.DictReader(stream)
                                if x["setting"] == sid
                                and x["section"] == r["section"]
                                and x["control"] == r["control"]
                                and x["reference"] == ref
                            )
                        assert abs(float(row["rgb_rmse"]) - v) < 1e-14
                        stats["independent_scores"] += 1
                    if not r["uses_reference"]:
                        assert before == digest(prediction)
                        stats["score_target_swaps"] += 1
        assert stats["reuse_predictions"] == 44
    return stats


def main():
    """Restore the registered backend and independently replay the selected cases."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--development-only", action="store_true")
    args = p.parse_args()
    art, rep = paths(args.run_id)
    plan = read_json(rep / "run.json")
    torch.set_num_threads(plan["config"]["threads"])
    torch.set_num_interop_threads(1)
    _, models, assets = load_assets(plan["config"])
    assert assets == plan["assets"]
    for data in plan["directml"]["exports"].values():
        graph = Path(data["path"])
        require_hash(graph, data["sha256"])
        assert graph.with_suffix(".json").exists()
    backend, _ = activate(models, assets, graph.parent.parent, plan["config"]["adapter"])
    assert backend == plan["directml"]
    cases = plan["config"]["smoke_cases"].copy()
    if not args.development_only:
        cases.append("rooms-held/08spp-r1")
    results = []
    with OIDN(Path(plan["config"]["oidn"]), plan["config"]["threads"]) as oidn:
        for e in plan["cases"]:
            if e["case"] in cases:
                result = audit_case(plan, e, art, models, oidn)
                results.append(result)
                print(result)
    assert len(cases) == len(results)
    write_json(
        rep / ("replay-dev.json" if args.development_only else "replay.json"),
        dict(
            run_sha256=sha256(rep / "run.json"), source_sha256=sha256(Path(__file__)), cases=results
        ),
    )


if __name__ == "__main__":
    main()
