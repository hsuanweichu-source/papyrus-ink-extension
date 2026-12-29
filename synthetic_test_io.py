"""Run offline. All files are synthetic and stay in a new directory beside this script."""

import json
from pathlib import Path
import sys
import struct
import tempfile
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_io import read_array, write_array


def same(left, right):
    if left.shape != right.shape or left.dtype != right.dtype or left.tobytes() != right.tobytes():
        raise AssertionError("Array mismatch")


def main():
    root = Path(tempfile.mkdtemp(prefix="io_test_", dir=Path(__file__).resolve().parent))
    cases = 0
    failures_checked = 0

    def reject(error, fn, *args):
        nonlocal failures_checked
        try:
            fn(*args)
        except error:
            failures_checked += 1
        else:
            raise AssertionError(f"Expected {error} from {fn.__name__}")

    # Include fixed-width integers, both byte orders, complex values and Boolean masks.
    arrays = [
        np.arange(77).reshape(7, 11) % 3 == 0,
        np.arange(154, dtype=">u2").reshape(2, 7, 11)[:, ::-1, ::2],
        np.asfortranarray(np.arange(2 * 5 * 7 * 11, dtype="<f4").reshape(2, 5, 7, 11)),
        np.array([[np.nan, np.inf], [-np.inf, -0.0]], dtype=">f8"),
        np.array([[1 - 2j], [3 + 4j]], dtype=">c8"),
        np.arange(21, dtype="<f2").reshape(3, 7),
        np.zeros((1, 3, 4), dtype="i1"),
        np.arange(9, dtype="<i8").reshape(3, 3),
        np.arange(12, dtype="u1").reshape(3, 4),
    ]
    for idx, a in enumerate(arrays):
        for suffix in ("npy", "zarr"):
            p = root / f"case_{idx}.{suffix}"
            chunks = (3, 4, 5, 7)[-a.ndim:] if idx % 2 == 0 and suffix == "zarr" else None
            write_array(p, a, chunks=chunks)
            same(read_array(p), a)
            if suffix == "npy":
                same(np.load(p, allow_pickle=False), a)
            reject(FileExistsError, write_array, p, np.zeros_like(a))
            same(read_array(p), a)
            cases += 1

    # Independent, byte-level check of a dot-keyed output, including zero padding.
    dot = root / "padded.zarr"
    write_array(dot, np.arange(15, dtype="<u2").reshape(3, 5), (2, 3))
    m = json.loads((dot / ".zarray").read_text(encoding="utf-8"))
    if m != dict(zarr_format=2, shape=[3, 5], chunks=[2, 3], dtype="<u2",
                 compressor=None, fill_value=0, order="C", filters=None, dimension_separator="."):
        raise AssertionError("Unexpected writer metadata")
    expected = {"0.0": (0, 1, 2, 5, 6, 7), "0.1": (3, 4, 0, 8, 9, 0),
                "1.0": (10, 11, 12, 0, 0, 0), "1.1": (13, 14, 0, 0, 0, 0)}
    for key, values in expected.items():
        if (dot / key).read_bytes() != struct.pack("<6H", *values):
            raise AssertionError(f"Incorrect bytes in {key}")

    # Independently assembled slash-keyed input. Padding contains a nonzero sentinel.
    slash = root / "nested.zarr"
    slash.mkdir()
    meta = dict(zarr_format=2, shape=[1, 2, 3], chunks=[2, 2, 2], dtype=">i2",
                compressor=None, fill_value=0, filters=None, order="C", dimension_separator="/")
    (slash / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    sub = slash / "0" / "0"
    sub.mkdir(parents=True)
    (sub / "0").write_bytes(struct.pack(">8h", 1, 2, 4, 5, -1, -1, -1, -1))
    (sub / "1").write_bytes(struct.pack(">8h", 3, -1, 6, -1, -1, -1, -1, -1))
    same(read_array(slash), np.arange(1, 7, dtype=">i2").reshape(1, 2, 3))

    def fixture(name, **changes):
        d = root / (name + ".zarr")
        d.mkdir()
        x = dict(m, **changes)
        if name == "default":
            x.pop("dimension_separator", None)
        (d / ".zarray").write_text(json.dumps(x), encoding="utf-8")
        return d

    default = fixture("default", shape=[2, 3])
    (default / "0.0").write_bytes(struct.pack("<6H", *range(6)))
    same(read_array(default), np.arange(6, dtype="<u2").reshape(2, 3))
    reject(FileNotFoundError, read_array, fixture("missing"))
    for j, data in enumerate((b"", b"short", bytes(13))):
        p = fixture(f"size_{j}")
        (p / "0.0").write_bytes(data)
        reject(ValueError, read_array, p)

    for j, changes in enumerate([
            dict(zarr_format=3), dict(order="F"), dict(compressor={"id": "zlib"}),
            dict(filters=[{"id": "shuffle"}]), dict(dimension_separator="../"),
            dict(dtype="|O"), dict(dtype="|S3"), dict(dtype="bad"),
            dict(dtype=[["a", "<f4"]]), dict(shape=[1]), dict(shape=[1, 1, 1, 1, 1]),
            dict(shape=[0, 4]), dict(shape=[1, True]), dict(shape=[1, 1.5]),
            dict(shape=[2**31, 2**31]), dict(chunks=[1, 1, 1]), dict(chunks=[2, -1]),
            dict(chunks=[2**25, 2]), dict(shape=[300, 300], chunks=[1, 1])]):
        reject(ValueError, read_array, fixture(f"invalid_{j}", **changes))

    for ver in ((1, 0), (2, 0), (3, 0)):
        p = root / f"version{ver[0]}.npy"
        with p.open("xb") as f:
            np.lib.format.write_array(f, arrays[2], version=ver, allow_pickle=False)
        same(read_array(p), arrays[2])

    for i, (shape, code, payload) in enumerate([
            ((2, 2), "|O", b""), ((2, 2), "<i2", bytes(7)),
            ((2, 2), "<i2", bytes(9)), ((2**30, 2**30), "<f8", b"")]):
        p = root / f"broken_{i}.npy"
        with p.open("xb") as f:
            np.lib.format.write_array_header_1_0(f, dict(shape=shape, descr=code, fortran_order=False))
            f.write(payload)
        reject(ValueError, read_array, p)

    for x in (np.ones(3), np.ones((2, 0)), np.zeros((2, 2), dtype=object),
              np.ones((2, 2), dtype="S8"), np.ma.array(arrays[0])):
        reject(ValueError, write_array, root / "invalid.npy", x)
    reject(ValueError, write_array, root / "invalid.npy", arrays[0], (2, 2))
    reject(ValueError, write_array, root / "invalid.zarr", arrays[0], (2, 0))
    reject(ValueError, write_array, root / "invalid.zip", arrays[0])
    if any((root / f"invalid.{ext}").exists() for ext in ("npy", "zarr", "zip")):
        raise AssertionError("Invalid outputs should not be created")

    # A path parser failure must precede attempts to inspect a nonlocal filesystem.
    with patch.object(Path, "lstat", side_effect=AssertionError("unexpected filesystem access")):
        for text in ("https://example.invalid/a.npy", "s3://bucket/a.zarr", "//server/share/a.npy",
                     r"\\server\share\a.zarr", "file:///a.npy", "a.npy:other.npy"):
            reject(ValueError, read_array, text)
            reject(ValueError, write_array, text, arrays[0])
    print(f"PASS {cases} round trips, {failures_checked} rejected operations, "
          "3 NPY versions, 3 independent Zarr fixtures")
    print(f"Synthetic fixtures retained in {root.name}")


if __name__ == "__main__":
    main()
