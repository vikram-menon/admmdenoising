import unittest
from unittest.mock import patch

import numpy as np

from admmdenoising.core.weights import shuffle_map
from admmdenoising.studies.denoiser_transfer.adapters import RGBFilter
from admmdenoising.studies.denoiser_transfer.design import design
from admmdenoising.studies.denoiser_transfer.engine import (
    Maps,
    conditions,
    digest,
    preprocessing,
    weight,
)
from admmdenoising.studies.denoiser_transfer.plan import (
    AUDIT,
    CFG,
    DEV,
    LOCAL,
    grid,
    load,
    methods,
    pilot,
    single,
)
from admmdenoising.studies.denoiser_transfer.registry import extend, rank, select


def registry():
    """Assemble the method registry for test e06."""
    selection = {}
    for m in LOCAL + ("optix",):
        s = CFG["sigma_255"][m][0]
        jobs = grid(m, s, [0.5, 1]) + [single(m, s)]
        selection[m] = select(
            [
                dict(
                    r,
                    q=0.1 if r["rho"] == (1 if m == "oidn-rgb" else 0.5) else 0.2,
                    total_s=1,
                    eligible=True,
                )
                for r in jobs
            ]
        )
    return design(selection)


def bundle(n):
    """Return beauty, samples, depth, valid, albedo and related fields for test e06."""
    rng = np.random.default_rng(12)
    a = rng.uniform(0.1, 0.9, (n, 31, 33, 3)).astype("f")
    y = a.mean(0, dtype=float).astype("f")
    normal = np.zeros_like(y)
    normal[..., 2] = 1
    return dict(
        beauty=y,
        samples=a,
        depth=np.ones(y.shape[:2], "f"),
        valid=np.ones(y.shape[:2], bool),
        albedo=np.ones_like(y),
        normal=normal,
    )


class E06Tests(unittest.TestCase):
    def test_sealed_and_train_rejected_before_io(self):
        """Check that sealed and train rejected before io."""
        for s in ("train-v2", "test-v2", "legacy"):
            with self.assertRaises(ValueError):
                load(dict(split=s))
        with patch(
            "admmdenoising.studies.denoiser_transfer.plan.verify_lock", side_effect=PermissionError
        ):
            with self.assertRaises(PermissionError):
                load(dict(split=AUDIT))

    def test_surface_pool_and_frozen_condition(self):
        """Check that surface pool and frozen condition."""
        b = bundle(8)
        maps = Maps(b)
        np.testing.assert_allclose(maps.pooled, maps.flat, atol=1e-12)
        c = set()
        for m in methods("1k-spatial", 15, [8], [0.125, 0.75]):
            w = weight(maps, m)
            self.assertGreater(w.min(), 0)
            self.assertAlmostEqual(w.mean(dtype=float), m["rho"], places=6)
            c.add(digest(conditions(maps, m)[0]))
            if m["permutation"]:
                donor = maps.weight(
                    "pooled" if m["solver"] == "pool-shuffled" else "firefly", m["rho"], 0.9
                )
                np.testing.assert_array_equal(np.sort(w.ravel()), np.sort(donor.ravel()))
                np.testing.assert_array_equal(w, shuffle_map(donor, m["permutation"]))
        self.assertEqual(len(c), 1)

    def test_cap_and_adaptive_support(self):
        """Check that cap and adaptive support."""
        for n, sizes in [(8, "2/2/2/1/1"), (32, "7/7/6/6/6")]:
            b = bundle(n)
            x, _, d, mask = preprocessing(b, "gmon")
            self.assertEqual(d["group_sizes"], sizes)
            self.assertTrue(0 <= d["fraction_trimmed"] <= 1)
            np.testing.assert_array_equal(mask, (x != b["beauty"]).any(-1))
            b["beauty"][5, 5] = 90
            for name in ("cap5x2", "cap5x8", "cap3x8"):
                self.assertTrue(preprocessing(b, name)[3][5, 5])

    def test_rgb_binding_excludes_guides(self):
        """Check that rgb binding excludes guides."""

        class Device:
            device = 1

            def __init__(self):
                """Initialize Device."""
                self.names = []
                self.released = False

            def NewFilter(self, d, k):
                """Return NewFilter for test e06."""
                assert k == b"RT"
                return 8

            def SetSharedFilterImage(self, f, slot, *a):
                """Process SetSharedFilterImage for test e06."""
                self.names.append(slot)

            def SetFilterBool(self, *a):
                """Process SetFilterBool for test e06."""
                pass

            def CommitFilter(self, *a):
                """Process CommitFilter for test e06."""
                pass

            def ExecuteFilter(self, *a):
                """Process ExecuteFilter for test e06."""
                pass

            def ReleaseFilter(self, k):
                """Process ReleaseFilter for test e06."""
                self.released = True

            def check(self):
                """Enforce the required invariant for test e06."""
                pass

        device = Device()
        with RGBFilter(device, (9, 11, 3)) as d:
            x = -np.ones(d.color.shape, "f")
            d(x)
            self.assertEqual(device.names, [b"color", b"output"])
            self.assertEqual(d.color.max(), 0)
            self.assertEqual(x.min(), -1)
            with self.assertRaises(ValueError):
                d(x[:-1])
        self.assertTrue(device.released)

    def test_both_boundaries_apply_to_all_three(self):
        """Check that both boundaries apply to all three."""
        items = grid("oidn", None, CFG["rho"])
        self.assertEqual(len(items), 90)
        rows = [
            dict(
                r,
                q=abs(r["rho"] - (8 if r["solver"] == "pooled" else 0.0625)),
                total_s=2,
                eligible=True,
            )
            for r in items
        ]
        extension = extend(rows)
        self.assertEqual({float(k) for k in extension}, {0.03125, 16})
        self.assertEqual(len(grid("oidn", None, [float(k) for k in extension])), 18)
        picks = [dict(r, eligible=False) for r in rows[:1]]
        with self.assertRaises(ValueError):
            rank(picks)
        tie = [dict(rows[0], q=0.1, step=8), dict(rows[1], q=0.10000009, step=4)]
        self.assertEqual(rank(tie)["step"], 4)

    def test_full_design_and_primary_family_count(self):
        """Check that full design and primary family count."""
        reg = registry()
        aliases = reg["aliases"]
        jobs = {j["method"]: j for j in reg["methods"]}
        self.assertEqual(len(jobs), len(reg["methods"]))
        self.assertEqual(set(jobs), set(aliases.values()))
        for m in LOCAL + ("optix",):
            rows = {k for a, k in aliases.items() if a.startswith(f"matched/{m}/")} | {
                aliases[m + "/single"]
            }
            self.assertEqual(len(rows), 31)
            self.assertEqual(len(pilot(m)), 43 if m.startswith("oidn") else 23)
            for k in [2, 4, 8]:
                pair = reg["pairs"][f"matched/{m}/k{k}/pooled-shuffle"]
                self.assertEqual(
                    [jobs[key]["permutation"] for key in pair["baseline"]], CFG["shuffles"]
                )
        self.assertEqual(
            {p["model"] for p in reg["pairs"].values() if p["primary"]},
            set(CFG["representatives"].values()),
        )
        for k in [2, 3, 4, 8, 12]:
            inter = reg["pairs"][f"guides/k{k}/interaction"]
            self.assertEqual(
                {
                    jobs[v]["rho"]
                    for v in inter["candidate"] + inter["baseline"] + inter["interaction"]
                },
                {0.5},
            )
            self.assertEqual([jobs[v]["solver"] for v in inter["interaction"]], ["flat", "flat"])
        for m in ("oidn", "oidn-rgb"):
            self.assertEqual(len([k for k in aliases if k.startswith(f"fixed/{m}/")]), 20)
            self.assertNotEqual(
                aliases[f"guides/k2/oidn-rgb/flat"], aliases["matched/oidn-rgb/k2/flat"]
            )


if __name__ == "__main__":
    unittest.main()
