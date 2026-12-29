"""Small local array reader and writer for score maps and prediction stacks."""

import itertools
import json
import math
import os
from pathlib import Path
import re
import stat

import numpy as np

__all__ = ["read_array", "write_array"]
_MAX_ARRAY = 2**31
_MAX_CHUNK = 64 * 2**20
_MAX_FILES = 65536
_MAX_STORED = 3 * 2**30
_MAX_HEADER = 65536
_CODES = {"|b1", "|u1", "|i1"} | {
    byte_order + code for byte_order in "<>"
    for code in ("u2", "u4", "u8", "i2", "i4", "i8", "f2", "f4", "f8", "c8", "c16")
}


def _check_path(path, *, regular=False):
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Links and reparse points are unsupported at {path}")
    if regular and not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected a regular file at {path}")


def _local(path):
    raw = os.fspath(path)
    if not isinstance(raw, str) or "\0" in raw:
        raise ValueError("Expected a text path")
    s = raw.replace("\\", "/")
    drive = 3 if os.name == "nt" and re.match(r"^[A-Za-z]:/(?!/)", s) else 0
    if s.startswith("//") or ":" in s[drive:]:
        raise ValueError("Only local paths are accepted")
    p = Path(raw).absolute()
    if p.suffix.lower() not in (".npy", ".zarr"):
        raise ValueError("Choose a .npy file or a .zarr array directory")
    if os.name == "nt":
        import ctypes
        if p.drive.startswith("\\\\") or ctypes.windll.kernel32.GetDriveTypeW(p.anchor) == 4:
            raise ValueError("Network drives are unsupported")
    for entry in (*reversed(p.parents), p):
        try:
            _check_path(entry)
        except FileNotFoundError:
            break
    return p


def _dimensions(seq, name):
    if (not isinstance(seq, (tuple, list)) or not 2 <= len(seq) <= 4
            or any(isinstance(x, bool) or not isinstance(x, (int, np.integer))
                   or x <= 0 for x in seq)):
        raise ValueError(f"{name} must contain two to four positive integers")
    return tuple(map(int, seq))


def _validate(shape, dtype):
    shape = _dimensions(shape, "shape")
    if dtype.str not in _CODES or dtype.fields or dtype.subdtype or dtype.metadata:
        raise ValueError(f"Unsupported numeric dtype {dtype}")
    if math.prod(shape) * dtype.itemsize > _MAX_ARRAY:
        raise ValueError("Array exceeds 2 GiB")
    return shape


def _grid(shape, chunks, dtype):
    chunks = _dimensions(chunks, "chunks")
    if len(chunks) != len(shape):
        raise ValueError("Chunk rank must equal array rank")
    counts = tuple((n + c - 1) // c for n, c in zip(shape, chunks))
    size = math.prod(chunks) * dtype.itemsize
    if size > _MAX_CHUNK or math.prod(counts) > _MAX_FILES or size * math.prod(counts) > _MAX_STORED:
        raise ValueError("Chunk size, file count or padded storage exceeds the documented limits")
    return chunks, counts


def _blocks(shape, chunks, counts):
    for coord in itertools.product(*(range(n) for n in counts)):
        region = tuple(slice(i*c, min(n, (i+1)*c)) for i, c, n in zip(coord, chunks, shape))
        live = tuple(slice(0, s.stop - s.start) for s in region)
        yield tuple(map(str, coord)), region, live


def _npy(path):
    _check_path(path, regular=True)
    with path.open("rb") as f:
        fmt = np.lib.format
        version = fmt.read_magic(f)
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise ValueError(f"Unsupported NPY version {version}")
        start = f.tell()
        width = 2 if version == (1, 0) else 4
        if int.from_bytes(f.read(width), "little") > _MAX_HEADER:
            raise ValueError("NPY header exceeds 64 KiB")
        f.seek(start)
        # Numeric NPY headers are ASCII. Versions 2 and 3 share a 4-byte length field.
        reader = fmt.read_array_header_1_0 if width == 2 else fmt.read_array_header_2_0
        shape, fortran, dtype = reader(f, max_header_size=_MAX_HEADER)
        shape = _validate(shape, dtype)
        count = math.prod(shape)
        if os.fstat(f.fileno()).st_size - f.tell() != count * dtype.itemsize:
            raise ValueError("NPY payload length does not match its header")
        return np.fromfile(f, dtype=dtype, count=count).reshape(shape, order="F" if fortran else "C")


def _zarr(path):
    header = path / ".zarray"
    _check_path(header, regular=True)
    with header.open("rb") as f:
        blob = f.read(_MAX_HEADER + 1)
    if len(blob) > _MAX_HEADER:
        raise ValueError("Zarr metadata exceeds 64 KiB")
    meta = json.loads(blob.decode("utf-8"))
    required = {"zarr_format", "shape", "chunks", "dtype", "order", "compressor", "filters", "fill_value"}
    if not isinstance(meta, dict) or required.difference(meta):
        raise ValueError("Incomplete Zarr v2 array metadata")
    if meta["zarr_format"] != 2 or meta["order"] != "C":
        raise ValueError("Expected a C-order Zarr v2 array")
    if meta["compressor"] is not None or meta["filters"] not in (None, []):
        raise ValueError("Compressed or filtered Zarr chunks are unsupported")
    sep = meta.get("dimension_separator", ".")
    if sep not in (".", "/"):
        raise ValueError("Invalid chunk key separator")
    if not isinstance(meta["dtype"], str) or meta["dtype"] not in _CODES:
        raise ValueError("Unsupported Zarr dtype")
    dtype = np.dtype(meta["dtype"])
    shape = _validate(meta["shape"], dtype)
    chunks, counts = _grid(shape, meta["chunks"], dtype)
    size = math.prod(chunks) * dtype.itemsize
    result = np.empty(shape, dtype=dtype)
    for key, region, live in _blocks(shape, chunks, counts):
        target = path / sep.join(key)
        if sep == "/":
            part = path
            for component in key[:-1]:
                part = part / component
                _check_path(part)
        _check_path(target, regular=True)
        with target.open("rb") as f:
            if os.fstat(f.fileno()).st_size != size:
                raise ValueError(f"Expected a full {size}-byte chunk at {target}")
            result[region] = np.frombuffer(f.read(size), dtype=dtype).reshape(chunks)[live]
    return result


def read_array(path):
    """Read a complete local numeric or Boolean array, requiring all chunks."""
    p = _local(path)
    return _npy(p) if p.suffix.lower() == ".npy" else _zarr(p)


def write_array(path, array, chunks=None):
    """Create a new local NPY file or uncompressed, dot-keyed Zarr v2 array."""
    p = _local(path)
    if np.ma.isMaskedArray(array):
        raise ValueError("Store values and validity masks separately")
    a = np.asarray(array)
    shape = _validate(a.shape, a.dtype)
    if p.suffix.lower() == ".npy":
        if chunks is not None:
            raise ValueError("NPY files cannot be chunked")
        with p.open("xb") as f:
            np.save(f, a, allow_pickle=False)
        return
    if chunks is None:
        chunks = (1,) * (a.ndim - 2) + tuple(min(n, 256) for n in shape[-2:])
    chunks, counts = _grid(shape, chunks, a.dtype)
    meta = dict(zarr_format=2, shape=shape, chunks=chunks, dtype=a.dtype.str,
                compressor=None, fill_value=False if a.dtype.kind == "b" else 0,
                order="C", filters=None, dimension_separator=".")
    if a.dtype.kind == "c":
        meta["fill_value"] = [0, 0]
    p.mkdir()
    block = np.empty(chunks, dtype=a.dtype)
    for key, region, live in _blocks(shape, chunks, counts):
        block.fill(0)
        block[live] = a[region]
        with (p / ".".join(key)).open("xb") as f:
            f.write(memoryview(block).cast("B"))
    # Publish metadata last so an interrupted write is not mistaken for a complete array.
    with (p / ".zarray").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
