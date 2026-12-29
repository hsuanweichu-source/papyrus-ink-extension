"""Offline tests with synthetic arrays. Run from a fresh extraction with python -B."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scroll_extend as sw
from patch_cover import union, legal_starts
from matched_grid import paired
from grid_compare import compare


class Tests(unittest.TestCase):
    def test_no_tile(self):
        valid = np.ones((12, 11), bool)
        a, cut, old, more = sw.run(valid, valid, lambda *args: self.fail())
        self.assertFalse(len(old) or len(more))
        self.assertIsNone(cut)
        self.assertTrue(np.isnan(a["scores"]).all())
        self.assertTrue((a["p05"] == 208).all())

    def test_empty_base(self):
        b = np.full((2, 3), np.nan, "f4")
        d, cut = sw.extend(b, np.zeros_like(b), np.ones_like(b, bool))
        self.assertIsNone(cut)
        self.assertFalse(d["screened"].any())
        self.assertEqual(d["added"].sum(), 2)

    def test_ties_keep_and_reject(self):
        b = np.array([[.5, .5, .5, .5, .5, np.nan, np.nan, np.nan]], "f4")
        z = np.full_like(b, .5)
        use = np.ones(b.shape, bool)
        use[0, -1] = False
        d, cut = sw.extend(b, z, use)
        self.assertEqual(cut, .5)
        np.testing.assert_array_equal(d["p05"], [[0, 255, 255, 255, 255, 0, 255, 208]])
        prior = np.zeros_like(use)
        prior[0, 3] = True
        z[0, 5:] = .49
        z[0, :5] = 1
        d, _ = sw.extend(b, z, use, prior)
        self.assertEqual(d["baseline"][0, 3], 0)
        self.assertFalse(d["screened"].any())
        self.assertEqual(d["added"].sum(), 1)
        self.assertEqual(d["scores"][0, :5].tobytes(), b[0, :5].tobytes())
        prior[0, 7] = True
        with self.assertRaises(ValueError):
            sw.extend(b, z, use, prior)

    def test_ceil_and_old_threshold(self):
        q = np.zeros((1, 42), "f4")
        q[0, :21] = np.arange(21) / 20
        q[0, 21:] = np.nan
        prop = np.ones_like(q)
        prop[0, 21:] = .91
        prop[0, 30:32] = .96
        p, c = sw.extend(q, prop, np.ones_like(q, bool))
        self.assertEqual(c, float(q[0, 19]))
        self.assertEqual(p["prior"].sum(), 5)
        self.assertEqual(p["added"].sum(), 5)
        self.assertEqual(p["screened"].sum(), 2)

    def test_coverage_and_freeze(self):
        y, x = np.mgrid[:53, :61]
        valid = (x > 4 + y//8) & (y < 48)
        valid[23:25, 31] = False
        e = valid.copy()
        e[7:11] = False
        field = (x/65).astype("f4")
        seen = []
        def pred(r, c):
            seen.append((r, c))
            a = field[r:r+12, c:c+12]
            return np.stack([a, a/2, a/2, a]).reshape(2, 2, 12, 12)
        d, _, old, more = sw.run(valid, e, pred, 12, 9, 2)
        self.assertGreater(len(more), 0)
        self.assertEqual(len(seen), len(old) + len(more))
        possible = legal_starts(valid, 12)
        both = np.concatenate([old, more])
        for m in (0, 2):
            self.assertTrue(np.array_equal(union(valid.shape, possible, 12, m), union(valid.shape, both, 12, m)))
        finite = np.isfinite(d["scores"])
        np.testing.assert_array_equal(finite, union(valid.shape, both, 12) & e)
        np.testing.assert_allclose(d["scores"][finite], .75*field[finite], atol=3e-7)
        b = np.where(d["old"], d["scores"], np.nan)
        seen.clear()
        fresh, _, _, _ = sw.run(valid, e, pred, 12, 9, 2, starts=old, original=b)
        self.assertEqual(seen, list(map(tuple, more)))
        for k in d:
            self.assertEqual(d[k].tobytes(), fresh[k].tobytes())
        nothing = sw.run(valid, e, pred, 12, 9, 2, limit=0, original=b)[0]
        self.assertTrue(np.array_equal(nothing["p05"], d["baseline"]))

    def test_reject(self):
        b = np.ones((7, 10), "f4")
        ok = np.ones_like(b, bool)
        for wrong in (b.T, b+2, b-3, b.astype("i8"), b.astype("f8"), b*np.inf):
            with self.assertRaises(ValueError):
                sw.extend(b, wrong, ok)
        for wrong in (np.zeros_like(ok), ok.T, b):
            with self.assertRaises(ValueError):
                sw.extend(b, b, wrong)
        for coords in ([[0, 0], [0, 0]], [[0, 5]], [[-1, 0]]):
            with self.assertRaises(ValueError):
                sw.plan(ok, 6, 4, 1, starts=coords)
        with self.assertRaises(ValueError):
            sw.infer([[0, 0]], lambda *args: b, ok, side=6)

    def test_search(self):
        y, x = np.mgrid[:208, :310]
        s = (x > 6) & (x < 302 - y//6)
        old, a, g = paired(s)
        self.assertEqual(len(a), len(g))
        results = list(compare(s, s))
        for d in results:
            self.assertLessEqual(d["windows"], d["cap"])
            if d["method"] != "grid":
                self.assertEqual(d["lost"], 0)

    def test_demo(self):
        a, c, old, more = sw.demo()
        self.assertGreater(len(old), 0)
        self.assertGreater(len(more), 0)
        self.assertLess(a["scores"][a["new"]].max(), c)
        self.assertEqual(a["screened"].sum(), 0)
        self.assertTrue(np.all(a["added"] >= a["screened"]))


if __name__ == "__main__":
    unittest.main()
