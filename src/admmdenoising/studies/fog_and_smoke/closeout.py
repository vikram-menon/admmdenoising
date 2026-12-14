"""Bind only E14's completed evidence and its two status lines, allowing other IDs to progress."""

import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

from admmdenoising.paths import source_file
from admmdenoising.studies.held_out_test import data as d

from .run import LOCAL, usage
from .source import ROADMAP, SPLITS, indexed


def links(path, text):
    """Resolve relative documentation links and count the checked targets."""
    targets = re.findall(r"\]\(([^)]+)\)", text)
    assert targets
    for value in targets:
        loc, _, anchor = value.partition("#")
        dest = path.parent / loc if loc else path
        assert dest.is_file(), (path, value)
        if anchor:
            body = dest.read_text(encoding="utf8")
            headings = [
                re.sub(r"[^\w -]", "", v).replace(" ", "-")
                for v in re.findall(r"^#+ (.+)$", body.lower(), flags=re.M)
            ]
            assert f'id="{anchor}"' in body or anchor in headings, (path, value)
    return len(targets)


def report_checks(folder):
    """Recalculate every numeric table row at its displayed precision from the CSVs."""
    # Normalize the typeset minus sign before matching values against Python's numeric formatting.
    text = (folder / "RESULTS.md").read_text(encoding="utf8").replace("−", "-")
    rows = [
        [s.strip() for s in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith(("| Test ", "| Audit "))
    ]
    checked = 0

    def require(cells):
        """Require the reconstructed table row to appear in the report."""
        nonlocal checked
        assert cells in rows, cells
        checked += 1

    def number(r, field, fmt="+,.0f"):
        """Format a CSV field at the precision printed in the report."""
        return format(float(r[field]), fmt)

    def mean(name, **filters):
        """Select mean-reference rows matching the requested grouping fields."""
        return [
            r
            for r in d.rows(folder / name)
            if r["reference"] == "mean" and all(r[k] == v for k, v in filters.items())
        ]

    label = dict(zip(SPLITS, ["Test", "Audit"]))
    parts = indexed(
        mean("leave-volumes-out.csv", spp="both", contrast="F-O"), ("split", "excluded", "sign")
    )
    for (s, omit, sign), r in parts.items():
        if sign != "pos":
            continue
        desc = "Both" if "," in omit else omit.removeprefix("media-").title()
        require(
            [
                label[s],
                desc,
                r["parents"],
                number(r, "net"),
                number(parts[s, omit, "neg"], "net"),
                number(r, "delta_excess_total", "+.2f"),
                number(r, "delta_q", "+.5f"),
                number(r, "delta_rgb_rmse", "+.6f"),
            ]
        )
    change = indexed(
        mean("contributions.csv", spp="both", contrast="F-O"), ("split", "group", "sign")
    )
    for s in SPLITS:
        for sign in ("pos", "neg"):
            r = change[s, "volumes", sign]
            pair = label[s] + (" · fog and smoke" if s == d.TEST else " · haze and mist")
            name = "Bright" if sign == "pos" else "Dark"
            require(
                [
                    pair,
                    name,
                    number(r, "net"),
                    number(r, "net_per_mp"),
                    number(r, "signed_share", ".1%"),
                    number(change[s, "all", sign], "sum_abs_parent", ",.0f"),
                    number(r, "abs_share", ".1%"),
                ]
            )

            def arrow(key):
                """Render a transition key as a change between error states."""
                return " → ".join(
                    number(r, m + "_" + key, ",.0f") for m in ("baseline", "candidate")
                )

            require(
                [
                    label[s],
                    name,
                    number(r, "raw", ",.0f"),
                    arrow("persistent"),
                    arrow("new"),
                    *(
                        number(r, k, ",.0f")
                        for k in ("enter", "exit", "stay", "reintroduced_corrected")
                    ),
                ]
            )
        vs = [change[s, "volumes", sig] for sig in ("pos", "neg")]
        for k in ("reintroduced_corrected", "enter", "delta_persistent", "net"):
            assert format(sum(int(v[k]) for v in vs), ",") in text
        for k in ("enter_excess", "exit_excess", "stay_excess_delta", "delta_excess"):
            assert format(sum(float(v[k]) for v in vs), ".3f") in text
    repetitions = indexed(
        mean("repeat-ranges.csv", contrast="F-O"), ("split", "parent", "spp", "metric")
    )
    for (s, p, spp, metric), v in repetitions.items():
        if metric == "q":

            def interval(k):
                """Show the count estimate alongside its range over repeats."""
                r = repetitions[s, p, spp, k]
                return f"{int(r['estimate']):,} [{r['repeat_min']}, {r['repeat_max']}]"

            require(
                [
                    label[s],
                    p[6:].title(),
                    spp,
                    interval("output_pos"),
                    interval("output_neg"),
                    number(v, "estimate", "+.4f"),
                    number(repetitions[s, p, spp, "excess_total"], "estimate", "+.2f"),
                ]
            )
    effects = indexed(mean("effects.csv", spp="both"), ("split", "contrast", "metric"))

    def ci(v, gain=False):
        """Format a paired estimate and its uncertainty bounds."""
        keys = ("gain_pct", "gain_lower", "gain_upper") if gain else ("delta", "lower", "upper")
        a, b, c = (number(v, k, "+.2f" if gain else "+.6f") for k in keys)
        return f"{a} [{b}, {c}]"

    for (s, pair, key), v in effects.items():
        if key == "q":
            require(
                [
                    label[s],
                    pair,
                    ci(v),
                    ci(v, True),
                    "/".join(v[k] for k in ("wins", "ties", "losses")),
                    ci(effects[s, pair, "rgb_rmse"]),
                    number(effects[s, pair, "output_pos"], "delta"),
                    number(effects[s, pair, "output_neg"], "delta"),
                ]
            )
    regions = indexed(
        mean("region-summary.csv.gz", spp="both", group="volumes"), ("split", "partition", "region")
    )
    for (s, part, region), v in regions.items():
        if s == d.TEST and region != "other":
            vals = []
            for split in SPLITS:
                rec = regions[split, part, region]
                n = int(rec["pixels"])
                net = int(rec["F-O_net_pos"]) + int(rec["F-O_net_neg"])
                vals.extend([f"{n:,}", f"{net:+,}" if net else "0", f"{1e6 * net / n:,.0f}"])
            assert "| " + " | ".join(vals) + " |" in text, vals
            checked += 1
    crops = indexed(d.rows(folder / "crops.csv"), ("case", "window"))
    for (case, window), v in crops.items():
        if window == "increase":
            value = float(crops[case, "decrease"]["delta"])
            b = f"{value:+.3f}" if value else "0.000"
            assert f"[r{v['repeat']} · {float(v['delta']):+.3f} / {b}]({v['figure']})" in text
            checked += 1
    assert checked == 52, checked
    return dict(
        table_rows_and_crop_links=checked,
        results_links=links(folder / "RESULTS.md", text),
        reproduce_links=links(
            folder / "REPRODUCE.md", (folder / "REPRODUCE.md").read_text(encoding="utf8")
        ),
    )


def documentation(folder):
    """Check report numbers and collect the hashes of supporting records."""
    result = report_checks(folder)
    handoff = folder.parent / "HANDOFF.md"
    body = handoff.read_text(encoding="utf8")
    result["handoff_links"] = links(handoff, body)
    for name in ("run.json", "verification.json", "analysis.json", "blocks.json"):
        assert d.sha256(folder / name) in body
    roadmap = Path(ROADMAP)
    lines = roadmap.read_text(encoding="utf8").splitlines()
    (top,) = [x for x in lines if x.startswith("| [E14](#e14) |")]
    bottom = lines[lines.index("<!-- E14-CLOSEOUT -->") + 1]
    assert "Complete" in top and folder.name in bottom and folder.name in body
    result["roadmap_links"] = links(roadmap, top + "\n" + bottom)
    result["status_sha256"] = hashlib.sha256((top + "\n" + bottom).encode()).hexdigest()
    return result


def close(stage, folder, job):
    """Verify completed blocks before recording the final evidence for this run."""
    verified = d.read(folder / "verification.json")
    assert verified["passed"] and not verified["missing"] and verified["new_predictions"] == 0
    d.checked(verified["artifacts"])
    coverage = d.read(folder / "coverage.json")
    assert coverage["expected"] == coverage["verified"] and coverage["paired_percent"] == 100
    assert len(d.checked({r["path"]: r["sha256"] for r in job["inputs"]["archives"]})) == 240
    for name, h in d.read(folder / "blocks.json")["receipts"].items():
        receipt = Path(name)
        d.check(receipt, h)
        d.check(
            receipt.with_name(receipt.name.replace(".receipt.json", ".json.gz")),
            d.read(receipt)["sha256"],
        )
    refs = documentation(folder)
    manifest = folder / "closeout.json"
    sources = [folder.parent / "HANDOFF.md", source_file("e14_closeout.py")]
    files = d.hashes(sources + [p for p in folder.iterdir() if p.is_file() and p != manifest])
    if stage == "seal":
        assert not manifest.exists()
        now = d.now()
        elapsed = (
            datetime.fromisoformat(now) - datetime.fromisoformat(job["started"])
        ).total_seconds()
        d.write(
            manifest,
            dict(
                run=job["run"],
                utc=now,
                started=job["started"],
                elapsed_s=elapsed,
                command=sys.orig_argv,
                status="Complete",
                files=files,
                documentation=refs,
                local_block_bytes=usage(LOCAL / job["run"]),
                report_bytes_before_seal=usage(folder),
                reused_predictions=720,
                new_predictions=0,
                archived_cases=240,
                verified_scores=2160,
                missing=[],
                test_count=verified["tests"],
                inspected_panels=8,
            ),
        )
    record = d.read(manifest)
    assert record["documentation"] == refs and record["files"] == files
    print(
        stage, record["status"], refs, "elapsed", record["elapsed_s"], "sha256", d.sha256(manifest)
    )
