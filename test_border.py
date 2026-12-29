"""Exercise irregular masks, prefix reduction, boundaries and preserved decisions."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import border
import compact
import scroll_extend as sw
from patch_cover import lattice, union
from padded_grid import neutral
from audit_tools import by_blocks, random_rows, shifted_labels, displaced


class Tests(unittest.TestCase):
    def test_no_change_on_full_or_tiny(self):
        for n in (7, 8, 24):
            e = np.ones((n, n), dtype=bool)
            old, extra = border.plan(e, e, side=8, stride=5)
            self.assertEqual(extra.shape, (0, 2))
            self.assertEqual(len(old) == 0, n < 8)
            self.assertEqual(compact.reduce_plan(e, old, extra, 8, 2).shape, (0, 2))

    def test_zero_support(self):
        s = np.zeros((10, 17), dtype=bool)
        d, cutoff, old, new = border.run(s, s, None, side=6, stride=3)
        self.assertTrue(np.isnan(d["scores"]).all())
        self.assertIsNone(cutoff)
        self.assertFalse(len(old) + len(new))

    def test_ragged_masks(self):
        rng = np.random.default_rng(2900)
        for i in range(15):
            s = rng.random((25+i, 41)) > .02
            e = s & (rng.random(s.shape) > .1)
            old, extra = border.plan(s, e, side=6, stride=4)
            base = union(s.shape, old, 6) & e
            holes = e & ~base
            np.testing.assert_array_equal(union(s.shape, extra, 6) & holes, holes)
            self.assertTrue(all(not s[y:y+6, x:x+6].all() for y, x in extra))
            if len(extra):
                self.assertTrue((holes & ~union(s.shape, extra[:-1], 6)).any())
            _, prefix = border.plan(s, e, side=6, stride=4, percent=95)
            np.testing.assert_array_equal(prefix, extra[:len(prefix)])
            self.assertGreaterEqual(100*int((union(s.shape, prefix, 6) & holes).sum()),
                                    95*int(holes.sum()))
            _, three = border.plan(s, e, side=6, stride=4, count=3)
            self.assertLessEqual(len(three), 3)
            self.assertTrue(np.array_equal(three[:len(extra)], extra[:3]))
            q = rng.random(s.shape, dtype="f4")
            original = np.where(base, q, np.float32(np.nan))
            keep = base & (q > .72)
            seen = []

            def predict(y, x, valid):
                self.assertTrue(np.array_equal(valid, s[y:y+6, x:x+6]))
                self.assertFalse(valid.all())
                seen.append((y, x))
                return q[y:y+6, x:x+6]

            d, _, _, more = border.run(s, e, predict, original=original, prior=keep,
                                        side=6, stride=4)
            self.assertEqual(seen, list(map(tuple, more)))
            np.testing.assert_array_equal(keep, d["prior"])
            self.assertEqual(original[base].tobytes(), d["scores"][base].tobytes())
            np.testing.assert_allclose(d["scores"][e], q[e], atol=2e-6)
            self.assertTrue(np.isnan(d["scores"][~e]).all())
            f = d["context_fraction"]
            self.assertTrue((f[base] == 1).all())
            self.assertTrue(np.isnan(f[~e]).all())
            self.assertTrue(((f[holes] > 0) & (f[holes] < 1)).all())

    def test_real_context_fraction(self):
        s = np.ones((4, 4), dtype=bool)
        s[0, 0] = False
        a = border.context_fraction(s, s, [], [[0, 0]], side=4)
        self.assertTrue(np.isnan(a[0, 0]))
        self.assertTrue((a[s] == 15/16).all())

    def test_complete_reduction(self):
        yy, xx = np.mgrid[:47, :72]
        s = (xx+yy > 11) & (xx < 68-yy//5) & ((xx < 40) | (yy > 10))
        e = s & (yy < 43)
        q = ((xx+yy) % 13).astype("f4")/13
        old, full = sw.plan(s, 12, 8, 3)
        goal = union(e.shape, full, 12) & e & ~union(e.shape, old, 12)
        for frac in (1, 95, 100):
            prefix = compact.reduce_plan(e, old, full, 12, 3, "all", frac)
            target = union(e.shape, prefix, 12) & goal
            self.assertGreaterEqual(int(target.sum())*100, int(goal.sum())*frac)
            for mode in ("overlap", "cover", "interior"):
                d, _, _, extra = compact.run(s, e, lambda y,x: q[y:y+12, x:x+12],
                                              side=12, stride=8, margin=3, mode=mode, percent=frac)
                np.testing.assert_array_equal(d["new"], target)
                if mode == "interior":
                    def inner(m):
                        return union(e.shape, np.vstack([old, m]), 12, 3) & e
                    np.testing.assert_array_equal(inner(extra), inner(prefix))

    def test_zero_context(self):
        a = np.arange(16*4*64, dtype=np.uint16).reshape(16, 16, 16)
        ref = a.copy()
        s = np.array([[True, False], [False, True]])
        b = neutral(a, s)
        self.assertTrue((b[:, 8:, :8] == 24500).all())
        self.assertTrue((b[:, :8, 8:] == 24500).all())
        np.testing.assert_array_equal(b[:, 8:, 8:], ref[:, 8:, 8:])
        np.testing.assert_array_equal(a, ref)

    def test_rejections(self):
        e = np.ones((20, 20), dtype=bool)
        s = e.copy()
        s[1, 1] = False
        for kw in ({"count": -1}, {"percent": 101}, {"count": 2, "percent": 5}):
            with self.assertRaises(ValueError):
                border.plan(e, e, **kw)
        with self.assertRaises(ValueError):
            border.plan(s, e)
        with self.assertRaises(ValueError):
            border.run(s, s, None, original=np.ones(s.shape, "f4"), side=8, stride=4)

    def test_statistics(self):
        s = np.ones((5, 9), bool)
        y = np.zeros_like(s)
        y[:, 0] = True
        self.assertEqual(random_rows(s, s, y)["mean_hits"], 5.)
        b = by_blocks(y, y, y, s, side=2)
        self.assertEqual((b["hit_delta"], b["low_pp"], b["high_pp"]), (0, 0., 0.))
        self.assertFalse((displaced(s, y) & y).any())
        native = y.repeat(8, 0).repeat(8, 1)
        np.testing.assert_array_equal(y, shifted_labels(native, s, 0, 0))


if __name__ == "__main__":
    unittest.main()
