"""Repack a folder of per-frame TIFFs into one flat binary file.

The single biggest cost in this pipeline is not the disk and not the arithmetic
-- it is opening 75 000 small files. Measured on the same drive:

    400 separate .tif    42 MB/s   (12.9 ms/frame)
    one repacked file  1062 MB/s   ( 0.5 ms/frame)   27x

The drive itself sustains ~1 GB/s either way, so essentially all of that 12.9 ms
is filesystem overhead per open. Repacking pays for itself after one analysis
pass, and it matters far more on a cluster: parallel filesystems such as Lustre
and GPFS handle many small files much worse than a local SSD does, so uploading
the raw folders can be slower there than running locally.

Format: a plain .npy of shape (n_frames, height, width), uint16 -- readable by
np.load with mmap_mode='r', so a chunk can be sliced without loading the movie.

    python repack.py "E:\\SAFI\\data\\high_Conc.Pd\\100nmRZ" out.npy

The source folder is only ever read.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_io as sio


def repack(folder: str, out_path: str, batch: int = 500) -> str:
    paths = sio.list_frames(folder)
    spec = sio.probe(paths[0])
    n = len(paths)
    shape = (n, spec.height, spec.width)
    gb = n * spec.height * spec.width * 2 / 2**30
    print(f"{folder}\n  {n} frames -> {shape}, {gb:.1f} GB")

    if os.path.abspath(out_path).lower().startswith(os.path.abspath(folder).lower()):
        raise SystemExit("refusing to write inside the source folder")

    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint16, shape=shape)
    t0 = time.perf_counter()
    for lo in range(0, n, batch):
        hi = min(lo + batch, n)
        for i in range(lo, hi):
            out[i] = sio.read_frame(paths[i], spec)
        done = hi / n
        el = time.perf_counter() - t0
        print(f"\r  {hi}/{n}  {100*done:5.1f}%  {el:5.0f}s elapsed, "
              f"{el/done - el:5.0f}s left", end="", flush=True)
    out.flush()
    del out
    dt = time.perf_counter() - t0
    print(f"\n  wrote {out_path}  {gb:.1f} GB in {dt:.0f}s ({gb*1024/dt:.0f} MB/s)")
    return out_path


def open_movie(path: str):
    """Memory-map a repacked movie: shape (n, h, w), uint16, no copy."""
    return np.load(path, mmap_mode="r")


def verify(folder: str, packed: str, n_check: int = 12):
    """Confirm the repacked frames are byte-identical to the originals."""
    paths = sio.list_frames(folder)
    spec = sio.probe(paths[0])
    mm = open_movie(packed)
    if len(mm) != len(paths):
        raise SystemExit(f"frame count differs: {len(mm)} vs {len(paths)}")
    idx = np.linspace(0, len(paths) - 1, n_check).astype(int)
    for i in idx:
        if not np.array_equal(np.asarray(mm[i]), sio.read_frame(paths[i], spec)):
            raise SystemExit(f"frame {i} differs from {paths[i]}")
    print(f"  verified {n_check} frames spread across the movie: identical")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    repack(src, dst)
    verify(src, dst)
