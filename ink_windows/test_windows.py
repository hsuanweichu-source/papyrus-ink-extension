"""Run with python -m unittest ink_windows.test_windows from the repository root."""
import base64
import csv
from pathlib import Path
import re
import tempfile
import unittest

import cv2
import numpy as np

from field_io import read_array
from . import cut, inspect_pair, propose, sample, targets
from .__main__ import demo, export


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores, cls.paper = demo()
        cls.field, cls.centers = propose(cls.scores, cls.paper)

    def test_geometry(self):
        g, m, centers = self.field, self.paper, self.centers
        self.assertEqual(g.dtype, np.float32)
        self.assertFalse(g[~m].any())
        self.assertGreaterEqual(len(centers), 6)
        self.assertLessEqual(len(centers), int(np.ceil(m.sum()/15000)))
        self.assertGreater(np.unique(g[m]).size, 256)
        for i, c in enumerate(centers):
            x, y = c["x"], c["y"]
            self.assertTrue(m[round(y), round(x)])
            self.assertTrue(86 <= c["view"] <= 246)
            for other in centers[:i]:
                self.assertGreaterEqual(np.hypot(x-other["x"], y-other["y"]), 48-1e-6)
        self.assertEqual(propose(self.scores, m, 2)[1], centers[:2])
        self.assertEqual(propose(self.scores, m, 0)[1], [])

    def test_mask_and_monotone_transform(self):
        other = np.where(self.paper, self.scores.astype("f8") * 2., np.inf)
        field, centers = propose(other, self.paper)
        np.testing.assert_array_equal(field, self.field)
        self.assertEqual(centers, self.centers)

    def test_empty_and_bounds(self):
        a, m = np.zeros((68, 84)), np.ones((68, 84), bool)
        for paper in (m, ~m):
            self.assertEqual(propose(a, paper)[1], [])
        for scores, mask in [(a,m[1:]), (a,m.astype(int)), (a+np.nan,m),
                             (a+1j,m), (a[:2],m[:2])]:
            with self.assertRaises(ValueError):
                propose(scores, mask)
        for b in (-1, .5, True):
            with self.assertRaises(ValueError):
                propose(a, m, b)
        q = dict(x=0., y=0., angle=18., view=100.)
        self.assertEqual(cut(a.astype("u1"), q)[0, 0], 200)

    def test_pairs(self):
        g, m = self.field, self.paper
        for c in self.centers[:3]:
            p = inspect_pair(g, m, c)
            a, b = p["pair"]
            q = inspect_pair(g, m, c, b, a)
            self.assertEqual(q["pair"], b+a)
            self.assertEqual(len(set(p["choices"])), 8)
            self.assertFalse((p["plus"] & p["minus"]).any())
            self.assertFalse((p["plus"] & (~p["first"] | p["second"])).any())
            self.assertFalse((p["minus"] & (~p["second"] | p["first"])).any())
            data = sample(p, lambda y, x: g[y, x])
            for (y,x), v, r in zip(targets(p), data, reversed(list(targets(q)))):
                self.assertTrue(m[y,x].all())
                np.testing.assert_array_equal(v, g[y,x])
                np.testing.assert_array_equal((y,x), r)
        for a,b in [("Ξ","Ξ"), ("C",None), (None,"Σ")]:
            with self.assertRaises(ValueError):
                inspect_pair(g, m, self.centers[0], a, b)

    def test_request_errors(self):
        p = dict(x0=2, y0=1, plus=np.zeros((3,3),bool), minus=np.eye(3,dtype=bool))
        calls = []
        def rescore(y,x):
            calls.append(len(y))
            return np.full(len(y), np.nan)
        a,b = sample(p, rescore)
        self.assertEqual((len(a),len(b),calls), (0,3,[3]))
        self.assertTrue(np.isnan(b).all())
        for bad in (lambda y,x: 3., lambda y,x: y+np.inf):
            with self.assertRaises(ValueError):
                sample(p, bad)

    def test_offline_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            for fmt in ("npy", "zarr"):
                path = Path(tmp)/fmt
                self.assertEqual(export(self.scores,self.paper,path,3,fmt,True),3)
                def load(name):
                    return read_array(path/(name+"."+fmt))
                np.testing.assert_array_equal(load("rank_field"), self.field)
                np.testing.assert_array_equal(load("paper"), self.paper)
                np.testing.assert_array_equal(load("scores"), self.scores)
                flags = np.zeros_like(self.paper, dtype="u1")
                with (path/"requests.csv").open(encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        flags[int(r["y"]),int(r["x"])] |= int(r["side"])
                np.testing.assert_array_equal(flags, load("target_flags"))
                self.assertFalse(flags[~self.paper].any())
                html = (path/"review.html").read_text(encoding="utf-8")
                images = re.findall('src="data:image/png;base64,([^"]+)"', html)
                self.assertEqual(len(images), 10)
                for image in images:
                    a = np.frombuffer(base64.b64decode(image, validate=True), np.uint8)
                    self.assertIsNotNone(cv2.imdecode(a, cv2.IMREAD_UNCHANGED))
                self.assertNotIn("<script", html)
                with self.assertRaises(FileExistsError):
                    export(self.scores, self.paper, path, 0)


if __name__ == "__main__":
    unittest.main()
