# Local score arrays

`field_io.py` requires Python 3.10 or later and NumPy. It reads and writes one numeric or Boolean array per path. Preserve axis order when crossing tools. Typical shapes are `(y, x)`, `(depth, y, x)`, and `(seed, depth, y, x)`. Store validity masks separately. No scaling, averaging, or thresholding takes place.

```python
from pathlib import Path
import numpy as np
from field_io import read_array, write_array

p = Path("example.zarr")
scores = np.arange(2 * 5 * 17 * 19, dtype=np.float32).reshape(2, 5, 17, 19)
write_array(p, scores, chunks=(1, 1, 8, 8))
recovered = read_array(p)
np.testing.assert_array_equal(scores, recovered)
write_array("example.npy", recovered)
```

Choose fresh paths under an existing, writable local directory. Both formats refuse to replace an existing file or directory. If a write is interrupted, use a fresh path. Zarr metadata is written last.

| Format | Accepted input | Output |
| --- | --- | --- |
| `.npy` | Numeric NPY v1, v2 or v3 in C or Fortran order | NumPy's native single-array NPY, pickle disabled |
| `.zarr` | An individual, uncompressed Zarr v2 array in C order, without filters. Chunk keys use dots or slashes. | A v2 array with dot keys and no compression. Set `chunks` explicitly or use 1 on leading axes and up to 256 on each spatial axis. |

For Zarr, point to the array directory containing `.zarray`. An OME-Zarr group, compressed array or multiscale hierarchy needs a separate reader. Every expected chunk must exist at its full declared byte length, even at the boundary. Writes use zero padding and reads crop to the declared shape. Missing chunks raise errors even if a fill value is present.

## Limits

- Two to four positive dimensions. Supported types are Boolean, signed and unsigned integers of 8–64 bits, floats of 16, 32 or 64 bits, and complex values of 64 or 128 bits. Both byte orders are accepted. Object arrays, structured fields, and masked arrays are excluded.
- The whole array is loaded into memory. Allow up to 2 GiB per array and 64 KiB per header. The v2 limits are 64 MiB per chunk, 65,536 chunk files and 3 GiB including padding.
- Use ordinary local paths. URLs, UNC names, Windows network drives, symlinks and reparse points are rejected. Use a trusted local filesystem. The adapter cannot identify a remote filesystem mounted transparently as a local directory.

## Offline verification

Run `python -B synthetic_test_io.py` from this directory. Each run retains a fresh `io_test_*` directory beside the script. Tests compare independent byte-level Zarr fixtures, three NPY versions, round trips and explicit error cases. The fixtures contain only synthetic arrays.
