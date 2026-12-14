"""Development-only input and reference review after Colab release."""

import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from admmdenoising.core.weights import LUMA

from .data import (
    INPUTS,
    REPORT,
    ROOT,
    canonical,
    flagged,
    index,
    read_inputs,
    read_json,
    sha256,
    write_json,
)
from .metrics import measure, observation, save_csv

RETAINED = {
    "e05-pilot-e869e4ee0-0-l4": "gpu-l4-s-ass1a1-13z8i4yzz696r",
    "e05-pilot-e869e4ee2-1-t4": "gpu-t4-s-ass1a0-sygp1howo7dj",
}


def release_check():
    """Check that render sessions have released their allocated endpoints."""
    logs = [read_json(f) for f in (REPORT / "sessions").glob("*.json")]
    held = {x["name"]: x.get("endpoint") for x in logs if not x["released"]}
    if held:
        record = read_json(REPORT / "retained.json")
        assert not record["rendering"] and record["endpoints"] == held
        if held != RETAINED:
            batch = read_json(REPORT / "batches" / (record["batch"] + ".json"))
            assert batch["endpoints"] == held and not batch["stop_issued"] and len(held) == 1
        assert all(x.get("retained") and x.get("active_checked") for x in logs if not x["released"])
    assert logs and all(
        x["name"] in held or (x["released"] and (not x.get("endpoint") or x.get("server_absent")))
        for x in logs
    )
    return logs


def display(x):
    """Tone-map linear RGB and quantize only the displayed preview."""
    v = np.maximum(x, 0)
    v = v / (1 + v)
    rgb = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.rint(rgb * 255).clip(0, 255).astype(np.uint8)


def page(rows, width=224):
    """Lay out labeled scene and reference previews on a single sheet."""
    result = Image.new("RGB", (len(rows[0][1]) * width, (width + 42) * len(rows)), "#f1f3f6")
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    for j, (name, items) in enumerate(rows):
        y = j * (width + 42)
        draw.text((5, y + 1), name, font=font, fill="#173948")
        for i, (tag, rgb) in enumerate(items):
            draw.text((width * i + 5, y + 20), tag, font=font, fill="#385767")
            im = Image.fromarray(rgb)
            result.paste(im.resize((width, width), Image.Resampling.NEAREST), (width * i, y + 40))
    return result


def cost(logs, rows):
    """Estimate resource usage from recorded sessions and batch durations."""
    samples = defaultdict(list)
    for log in logs:
        for e in log["exports"]:
            if e["id"] in rows:
                # Separate rendering and receipt recovery for the interrupted thin-harp job.
                seconds = e["elapsed"]
                if log["name"] in RETAINED and e["id"] == "thin-harp":
                    seconds += e["remote"]["seconds"]
                samples[log["requested"]].append(seconds)
    rates = []
    for p in (REPORT / "batches").glob("*.json"):
        item = read_json(p)
        if item["complete"] and not item.get("retained"):

            def rate(key):
                """Parse the hourly usage rate in a recorded session message."""
                return float(re.search(r"Usage rate: ([0-9.]+)", item[key])[1])

            rates.append(round(rate("active_usage") - rate("usage_before"), 2))
    assert samples and rates
    cost_rate = max(rates)
    remaining = 90 - len(rows)
    secs = remaining / (
        sum(1 / np.mean(v) for v in samples.values())
        if len(samples) == 2
        else 2 / np.mean(next(iter(samples.values())))
    )
    disk = sum(row["bytes"] for row in rows.values())
    return dict(
        layouts=len(rows),
        bytes=disk,
        projected_total_render_bytes=int(90 * disk / len(rows)),
        free_bytes=shutil.disk_usage(".").free,
        elapsed_s_by_device=samples,
        remaining_layouts=remaining,
        remaining_pair_hours=float(secs / 3600),
        measured_pair_rate=cost_rate,
        remaining_units_projected=float(cost_rate * secs / 3600),
        stress_hours=float(secs * 4 / 3600),
        limitations="Elapsed including transfer. No setup, mesh upload or retries. 4x scenario for additional reference batches, not an upper bound.",
    )


def inspect(smoke, partial=False):
    """Review the permitted development renders and summarize readiness to scale."""
    logs = release_check()
    plan = read_json(REPORT / "split-seeds.json")
    done = index(plan)
    dev = [r for r in plan["parents"] if r["split"] == "dev-v2" and r["id"] in done]
    assert (partial and 2 <= len(dev) < 10) or len(dev) == (2 if smoke else 10)
    # Use separate output folders so an incomplete pilot
    # cannot be mistaken for the ten-layout review.
    out = REPORT / ("smoke" if smoke else f"pilot-{len(dev)}" if partial else "pilot")
    out.mkdir(exist_ok=True)
    figures, metrics, sat, examples, qa = [], [], [], [], []
    for rec in dev:
        pid = rec["id"]
        entry = done[pid]
        print(pid, entry["reference_spp"], "unresolved", entry["unresolved"], flush=True)
        man = read_json(ROOT / entry["manifest"])
        for step in man["qa"]:
            for region, stats in step["regions"].items():
                qa.append(dict(parent=pid, spp=step["spp"], region=region, **stats))
        views = {}
        for n, r in INPUTS:
            data, targets = read_inputs(rec, n, r, entry)
            views[n, r] = data
            for ref, ev in observation(data, targets):
                key = dict(parent=pid, family=rec["family"], spp=n, repeat=r, reference=ref)
                score, h = measure(ev, data["beauty"])
                metrics.append({**key, **score})
                sat.append({**key, **h})
                if ref != "mean":
                    continue
                t = ev["t"] @ LUMA
                dy = data["beauty"].astype(float) @ LUMA - t
                for kind, mask, order in (
                    ("positive", dy > ev["tau"], dy),
                    ("genuine highlight", ev["regions"]["highlight"] & ev["ok"], t),
                    ("zero miss", ev["regions"]["zero_miss"], t),
                    ("true dark", ev["regions"]["zero_dark"], -t),
                ):
                    if not mask.any():
                        continue
                    y, x = np.unravel_index(np.argmax(np.where(mask, order, -np.inf)), t.shape)
                    examples.append(
                        dict(
                            **key,
                            event=kind,
                            x=x,
                            y=y,
                            raw_Y=dy[y, x] + t[y, x],
                            target_Y=t[y, x],
                            sample_Y=json.dumps(
                                (data["samples"][:, y, x] @ LUMA.astype(float)).tolist()
                            ),
                        )
                    )
        a, b = views[8, 1], views[32, 1]
        depth = np.repeat(b["depth"][..., None], 3, axis=2)
        images = [
            ("8 spp", display(a["beauty"])),
            ("32 spp", display(b["beauty"])),
            ("A", display(targets["A"])),
            ("B", display(targets["B"])),
            ("Albedo", display(b["albedo"])),
            ("Depth / 10", (np.clip(depth / 10, 0, 1) * 255).astype("u1")),
        ]
        figures.append((pid, images))
        page([(pid, images)], 256).save(out / (pid + ".png"))
    page(figures, 170).save(out / "overview.png")
    for name, rows in [
        ("raw-coverage", metrics),
        ("hdr-saturation", sat),
        ("sample-examples", examples),
        ("reference-qa", qa),
    ]:
        save_csv(out / (name + ".csv"), rows)
    budget = cost(logs, {r["id"]: done[r["id"]] for r in dev})
    write_json(out / "cost.json", budget)
    print(budget)


if __name__ == "__main__":
    inspect("--smoke" in sys.argv, "--partial" in sys.argv)
