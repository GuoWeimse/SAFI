"""Reading and background-correcting single-molecule TIFF movies.

The movies live as one uncompressed 512x512 uint16 TIFF per frame. Every file in
the datasets seen so far stores its pixels contiguously from byte 8, so frames are
read with a raw numpy call and PIL is only used to verify that assumption once per
folder.

Nothing here writes to the source directory.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

import numpy as np

_NUM = re.compile(r"(\d+)")


_NON_FRAME_TIFS = ("mask.tif", "mask.tiff")


def list_frames(folder: str) -> list[str]:
    """Full paths to the .tif frames, ordered by the number in the filename.

    The last frame of each acquisition is written without zero padding
    (``t11596.tif`` next to ``t011595.tif``), so sorting has to be numeric.

    ``mask.tif`` is not a frame and is skipped; MATLAB s1 skips it too.
    """
    names = [n for n in os.listdir(folder) if n.lower().endswith((".tif", ".tiff"))
             and n.lower() not in _NON_FRAME_TIFS]

    def key(name):
        m = _NUM.search(name)
        return int(m.group(1)) if m else -1

    dup = {}
    for n in names:
        dup.setdefault(key(n), []).append(n)
    clashes = {k: v for k, v in dup.items() if len(v) > 1}
    if clashes:
        raise ValueError(f"{folder}: frame numbers appear twice: {clashes}")

    return [os.path.join(folder, n) for n in sorted(names, key=key)]


@dataclass
class MovieSpec:
    height: int
    width: int
    offset: int
    dtype: np.dtype

    @property
    def shape(self):
        return (self.height, self.width)


def probe(path: str) -> MovieSpec:
    """Work out the pixel layout of a frame and check it is contiguous from byte 8."""
    from PIL import Image

    with Image.open(path) as im:
        h, w = im.size[1], im.size[0]
        tags = im.tag_v2
        bits = tags[258][0] if isinstance(tags[258], tuple) else tags[258]
        offsets = tags[273]
        rows_per_strip = tags[278]
        counts = tags[279]
        reference = np.array(im)

    if bits != 16:
        raise ValueError(f"{path}: expected 16-bit pixels, got {bits}")

    offsets = tuple(offsets) if isinstance(offsets, tuple) else (offsets,)
    counts = tuple(counts) if isinstance(counts, tuple) else (counts,)
    stride = w * rows_per_strip * 2
    if any(c != stride for c in counts[:-1]):
        raise ValueError(f"{path}: strips are not a uniform {stride} bytes")
    expected = [offsets[0] + i * stride for i in range(len(offsets))]
    if list(offsets) != expected:
        raise ValueError(f"{path}: strip data is not contiguous, cannot fast-read")

    endian = "<u2" if open(path, "rb").read(2) == b"II" else ">u2"
    spec = MovieSpec(h, w, offsets[0], np.dtype(endian))

    fast = read_frame(path, spec)
    if not np.array_equal(fast, reference):
        raise ValueError(f"{path}: fast read disagrees with PIL")
    return spec


READ_RETRIES = 5   # extra attempts after a failed read, 1 s apart


def read_frame(path: str, spec: MovieSpec) -> np.ndarray:
    # The movies sit on a USB SSD; a momentary drop there fails one read with
    # OSError (Errno 22) on a file that reads fine a second later -- or returns
    # fewer bytes than the frame holds (a short read), which is the same
    # glitch. Retry both instead of losing an hour-long run; a frame that keeps
    # failing still raises what it raised before: the OSError, or ValueError
    # for a frame that stays short (a truly truncated file).
    want = spec.height * spec.width
    for attempt in range(READ_RETRIES + 1):
        try:
            a = np.fromfile(path, dtype=spec.dtype, count=want, offset=spec.offset)
        except OSError as exc:
            if attempt == READ_RETRIES:
                raise
            problem = exc
        else:
            if a.size == want:
                break
            if attempt == READ_RETRIES:
                raise ValueError(f"{path}: short read ({a.size} pixels)")
            problem = f"只读到 {a.size} / {want} 个像素"
        print(f"  读帧失败，1 秒后重试（{attempt + 1}/{READ_RETRIES}）：{path}：{problem}",
              flush=True)
        time.sleep(1.0)
    return a.reshape(spec.shape)


def read_stack(paths, spec, out=None) -> np.ndarray:
    """Read a list of frames into one (n, h, w) array."""
    n = len(paths)
    if out is None:
        out = np.empty((n, spec.height, spec.width), dtype=np.float32)
    for i, p in enumerate(paths):
        out[i] = read_frame(p, spec)
    return out[:n]


class FolderSource:
    """A movie stored as one TIFF per frame."""

    def __init__(self, folder):
        self.paths = list_frames(folder)
        self.spec = probe(self.paths[0])
        self.shape = (len(self.paths), self.spec.height, self.spec.width)

    def __len__(self):
        return len(self.paths)

    def read_range(self, lo, hi) -> np.ndarray:
        return read_stack(self.paths[lo:hi], self.spec)

    def read_indices(self, idx) -> np.ndarray:
        """Only the listed frames. One file open per frame, and no more.

        Sampling through read_range means opening every file in the span and
        throwing most away -- at stride 800 that is the whole movie to collect
        200 frames.
        """
        return read_stack([self.paths[int(i)] for i in idx], self.spec)


class PackedSource:
    """A movie repacked into a single .npy (see repack.py).

    Opening 75 000 small files costs about 12.7 ms each, of which ~81% is
    filesystem overhead rather than data transfer. One flat file removes that
    entirely and is memory-mapped, so a range is sliced without loading the
    movie.
    """

    def __init__(self, path):
        self.mm = np.load(path, mmap_mode="r")
        if self.mm.ndim != 3:
            raise ValueError(f"{path}: expected (n, h, w), got {self.mm.shape}")
        self.shape = self.mm.shape
        # the same attribute FolderSource exposes, so callers never have to ask
        # which kind of source they were handed. offset is meaningless for a
        # memory-mapped array and is only carried to keep the shape uniform.
        self.spec = MovieSpec(height=int(self.mm.shape[1]),
                              width=int(self.mm.shape[2]),
                              offset=0, dtype=self.mm.dtype)

    def __len__(self):
        return self.shape[0]

    def read_range(self, lo, hi) -> np.ndarray:
        return np.asarray(self.mm[lo:hi], dtype=np.float32)

    def read_indices(self, idx) -> np.ndarray:
        """Only the listed frames -- fancy indexing touches only their pages."""
        return np.asarray(self.mm[np.asarray(idx, int)], dtype=np.float32)


def open_source(path):
    """Open a movie, whether it is a folder of TIFFs or a repacked .npy."""
    if os.path.isdir(path):
        return FolderSource(path)
    if path.lower().endswith(".npy"):
        return PackedSource(path)
    raise ValueError(f"{path}: not a frame folder or a .npy movie")


def project(paths, spec, stride=1, limit=None):
    """Mean / std / max / min projections, computed in one streaming pass.

    ``paths`` may be a source (folder or .npy) as well as a list of TIFF paths;
    a repacked movie has no per-frame paths, and step 1 was the reason the panel
    could offer a .npy that the pipeline then could not survey.
    """
    if not isinstance(paths, (list, tuple)):
        return _project_source(paths, stride, limit)
    sel = paths[::stride]
    if limit:
        sel = sel[:limit]
    n = len(sel)
    total = np.zeros(spec.shape, np.float64)
    total_sq = np.zeros(spec.shape, np.float64)
    peak = np.full(spec.shape, -np.inf, np.float32)
    trough = np.full(spec.shape, np.inf, np.float32)
    trace = np.empty(n, np.float64)

    for i, p in enumerate(sel):
        f = read_frame(p, spec).astype(np.float32)
        total += f
        total_sq += np.multiply(f, f, dtype=np.float64)
        np.maximum(peak, f, out=peak)
        np.minimum(trough, f, out=trough)
        trace[i] = f.mean()

    mean = total / n
    var = np.maximum(total_sq / n - mean * mean, 0.0)
    return {
        "n": n,
        "mean": mean.astype(np.float32),
        "std": np.sqrt(var).astype(np.float32),
        "max": peak,
        "min": trough,
        "frame_mean": trace,
        "paths": sel,
    }


def _project_source(src, stride=1, limit=None, chunk=200):
    """``project`` over any source. Reads in blocks so a .npy stays memory-mapped."""
    idx = np.arange(0, len(src), stride)
    if limit:
        idx = idx[:limit]
    n = len(idx)
    if n == 0:
        raise ValueError("影片里没有可用的帧")
    shape = src.spec.shape
    total = np.zeros(shape, np.float64)
    total_sq = np.zeros(shape, np.float64)
    peak = np.full(shape, -np.inf, np.float32)
    trough = np.full(shape, np.inf, np.float32)
    trace = np.empty(n, np.float64)

    for a in range(0, n, chunk):
        want = idx[a:a + chunk]
        # read exactly the sampled frames. Reading the span and subsampling
        # would cost the whole movie at large strides -- stride 800 with a
        # 200-frame chunk spans 160 000 frames to keep 200 of them
        sel = src.read_indices(want).astype(np.float32)
        total += sel.sum(axis=0, dtype=np.float64)
        total_sq += np.einsum("ijk,ijk->jk", sel, sel, dtype=np.float64)
        np.maximum(peak, sel.max(axis=0), out=peak)
        np.minimum(trough, sel.min(axis=0), out=trough)
        trace[a:a + len(want)] = sel.mean(axis=(1, 2))

    mean = total / n
    var = np.maximum(total_sq / n - mean * mean, 0.0)
    return {
        "n": n,
        "mean": mean.astype(np.float32),
        "std": np.sqrt(var).astype(np.float32),
        "max": peak,
        "min": trough,
        "frame_mean": trace,
        "paths": [getattr(src, "paths", [])[i] for i in idx]
                 if getattr(src, "paths", None) else [],
    }


def frame_range(n_frames: int, start, stop):
    """Resolve a (start, stop) pair against a movie of ``n_frames``.

    ``stop <= 0`` means "to the last frame". The substrate and control movies
    rarely have exactly the same length, so a hardcoded stop either truncates
    the longer one or runs off the end of the shorter one; -1 lets both use
    everything they have. ``stop`` beyond the end is clamped rather than
    raising, and ``start`` is clamped to 0.
    """
    start, stop = int(start), int(stop)
    start = max(0, min(start, max(0, n_frames - 1)))
    stop = n_frames if stop <= 0 else min(stop, n_frames)
    if stop <= start:
        raise ValueError(f"帧范围为空: start {start} >= stop {stop} "
                         f"（影片共 {n_frames} 帧）")
    return start, stop


def static_background(src, lo: int, hi: int, chunk: int = 200):
    """Mean image over frames ``[lo, hi)`` -- the reference bkgsub_1000.m builds.

    Read in chunks and accumulate, so a 1000-frame reference costs one frame of
    memory rather than a thousand.
    """
    lo, hi = max(0, lo), min(len(src), hi)
    if hi <= lo:
        raise ValueError(f"empty background reference range [{lo}, {hi})")
    acc, n = None, 0
    for a in range(lo, hi, chunk):
        block = src.read_range(a, min(a + chunk, hi))
        s = block.sum(axis=0, dtype=np.float64)
        acc = s if acc is None else acc + s
        n += len(block)
    return (acc / n).astype(np.float32)


def reference_range(n_frames: int, mode: str, n_ref: int = 1000):
    """Which frames form the static background reference, as ``bkg_subtraction``.

    ``first`` takes frames [0, n_ref) the way bkgsub_1000.m does; ``last`` takes
    the final n_ref, which is what mv_splitting.m hands it when the third flag
    is set. Returns None when the mode needs no reference.
    """
    if mode == "first":
        return 0, min(n_ref, n_frames)
    if mode == "last":
        return max(0, n_frames - n_ref), n_frames
    return None


def insitu_background(stack: np.ndarray, before: int = 100, after: int = 100):
    """Reproduce ``insitu_bkgsub.m``: subtract the local temporal average.

    For frame *i* the background is the mean of frames ``[i-before, i-1]`` and
    ``[i+1, i+after]`` -- the frame itself is excluded, so a real burst does not
    subtract itself away. Returns the corrected frames together with the index of
    the first frame that had a full window on both sides.
    """
    if stack.ndim != 3:
        raise ValueError("expected a (n, h, w) stack")
    n = len(stack)
    if n <= before + after:
        raise ValueError(f"need more than {before + after} frames, got {n}")

    x = stack.astype(np.float32, copy=False)
    lo, hi = before, n - after

    # Rolling window sum, advanced one frame at a time. A cumulative-sum version
    # is shorter but allocates several float64 copies of the whole stack, which
    # is gigabytes per worker at realistic chunk sizes.
    out = np.empty((hi - lo,) + x.shape[1:], np.float32)
    acc = x[0:before + after + 1].sum(axis=0, dtype=np.float64)
    scale = 1.0 / (before + after)
    for j, i in enumerate(range(lo, hi)):
        if j > 0:
            acc += x[i + after]
            acc -= x[i - before - 1]
        np.subtract(x[i], (acc - x[i]) * scale, out=out[j], casting="unsafe")
    return out, lo


def insitu_background_frame(stack: np.ndarray, before: int = 100,
                            after: int = 100):
    """Background-subtract only the middle frame of ``stack``.

    Same definition as :func:`insitu_background` -- the mean of the ``before``
    frames before and the ``after`` frames after, with the frame itself left
    out -- for the single frame at index ``before``. ``stack`` must therefore be
    exactly ``before + after + 1`` frames long.

    This exists for the preview, which needs one frame at a time. Calling
    insitu_background for that would convert the whole window to float32 first;
    at the shipped 1000/1000 window that is a 2 GB temporary per frame the
    operator steps through. Here the accumulation reads the stack in place.

    The window sum is accumulated straight from ``stack`` rather than from a
    float32 copy of it. For integer frames -- every real movie -- that is
    exactly the same number, because uint16 converts to float32 losslessly and
    the accumulator is float64 either way; test_detection_preview checks the
    two agree bit for bit. Only a float64 source could differ, and then by at
    most one float32 ulp.
    """
    if stack.ndim != 3:
        raise ValueError("expected a (n, h, w) stack")
    want = before + after + 1
    if len(stack) != want:
        raise ValueError(f"expected exactly {want} frames, got {len(stack)}")

    # dtype=float64 on the raw stack: exact for integer frames and, unlike
    # astype, it allocates one (h, w) accumulator instead of a second copy
    acc = stack.sum(axis=0, dtype=np.float64)
    centre = stack[before].astype(np.float32, copy=False)
    out = np.empty(stack.shape[1:], np.float32)
    np.subtract(centre, (acc - centre) * (1.0 / (before + after)),
                out=out, casting="unsafe")
    return out


def insitu_window(n_frames: int, before: int, after: int):
    """The half-open range of frames an in-situ background can be built for.

    ``mv_splitting.m`` ends its analysis block at ``num_frame_read - after``
    and starts it at ``before + 1``; this is the same arithmetic, zero-based.
    Returns ``(lo, hi)`` with ``hi <= lo`` when the movie is too short.
    """
    return int(before), int(n_frames) - int(after)


def local_threshold(frame: np.ndarray, row_sz: int = 10, col_sz: int = 50,
                    keep_frac: float = 0.90):
    """Per-block background level, following ``subview_mean_std.m``.

    Each block's lowest ``keep_frac`` of pixels is taken as background, so a bright
    molecule inside the block does not inflate the level it is judged against.
    Returns full-size (mean, std) images so a threshold can be applied pixelwise.
    """
    h, w = frame.shape
    n_r, n_c = h // row_sz, w // col_sz
    mean_img = np.empty(frame.shape, np.float32)
    std_img = np.empty(frame.shape, np.float32)

    r_edges = [(i * row_sz, (i + 1) * row_sz) for i in range(n_r)]
    c_edges = [(j * col_sz, (j + 1) * col_sz) for j in range(n_c)]
    r_edges[-1] = (r_edges[-1][0], h)   # last block absorbs the remainder
    c_edges[-1] = (c_edges[-1][0], w)

    for r0, r1 in r_edges:
        for c0, c1 in c_edges:
            block = frame[r0:r1, c0:c1].ravel()
            k = int(round(block.size * keep_frac)) + 1
            k = min(k, block.size)
            low = np.partition(block, k - 1)[:k]
            mean_img[r0:r1, c0:c1] = low.mean()
            std_img[r0:r1, c0:c1] = low.std(ddof=1)
    return mean_img, std_img
