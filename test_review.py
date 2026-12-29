"""Offline checks for the two file formats and the optional whole-map overlay."""
import base64
import re
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import border
import inspect_map
from field_io import read_array, write_array
from scroll_extend import save


class Review(unittest.TestCase):
    def check_format(self, fmt):
        d, cut, old, more = border.demo()
        with TemporaryDirectory(dir=".") as root:
            folder = Path(root)/"result"
            save(folder, d, cut, fmt, old, more)
            for key, expected in d.items():
                a = read_array(folder/(key+"."+fmt))
                np.testing.assert_equal(a, expected)
            alt = Path(root)/("alternate."+fmt)
            write_array(alt, d["old"] & ~d["prior"])
            page = Path(root)/"review.html"
            z = inspect_map.render(folder, page, alt)
            self.assertEqual(z["removed"], int(d["prior"].sum()))
            self.assertEqual(z["promoted"], int((d["old"] & ~d["prior"]).sum()))
            html = page.read_text(encoding="utf-8")
            imgs = re.findall('src="data:image/png;base64,([^"]+)"', html)
            self.assertEqual(len(imgs), 5)
            for encoded in imgs:
                raw = base64.b64decode(encoded, validate=True)
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack(">II", raw[16:24]), d["old"].shape[::-1])
            self.assertNotIn("<script", html)
            self.assertNotIn("https:", html)
            with self.assertRaises(FileExistsError):
                inspect_map.render(folder, page)

    def test_npy(self):
        self.check_format("npy")

    def test_zarr(self):
        self.check_format("zarr")


if __name__ == "__main__":
    unittest.main()
