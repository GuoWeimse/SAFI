"""Write AVI videos without OpenCV -- DIB (uncompressed) or MJPG.

The detection preview's video export used ``cv2.VideoWriter``. OpenCV is
112 MB and this was its only use anywhere in the project, and it is not in
the PyInstaller spec -- so in the packaged app the AVI button raised
ImportError while GIF worked. Rather than add 112 MB to the bundle for one
feature, this writes the container directly.

Two codecs with the same PowerPoint verdict, different sizes:

* ``mjpg`` (default) writes Motion JPEG frames. Compact, and -- verified by
  driving the real ``Shapes.AddMediaObject2`` COM call -- **inserts into
  PowerPoint fine at even frame sizes**.
* ``dib`` writes BGR frames uncompressed (what ImageJ's AVI export produces).
  ~20× larger; keep for byte-exact frame fidelity.

The one thing PowerPoint's AVI source rejects is an **odd frame width or
height** -- an MJPG and a DIB file at 963×404 both fail AddMediaObject2,
the same files at 964×404 both pass (and the preview's tight-cropped figures
used to produce exactly such odd widths). The writer therefore pads frames
up to even dimensions by duplicating the last row/column.

The layout is plain RIFF::

    RIFF <size> AVI
      LIST <size> hdrl
        avih <56>            main header
        LIST <size> strl
          strh <56>          stream header
          strf <40>          BITMAPINFOHEADER, biCompression = 0 (DIB) or MJPG
      LIST <size> movi
        00dc <size> <frame>  one chunk per frame, padded to an even length
        ...
      idx1 <16 * n>          one entry per frame, offsets relative to movi

Every field below is a real header field, not padding: players reject or
mis-time a file whose dwRate/dwScale, dwTotalFrames or index disagree with
the data.
"""
from __future__ import annotations

import io
import os
import struct

import numpy as np

import safi_console  # noqa: F401  GBK console bootstrap

AVIF_HASINDEX = 0x10
AVIIF_KEYFRAME = 0x10


def _jpeg(frame: np.ndarray, quality: int) -> bytes:
    """One RGB frame as JPEG bytes."""
    from PIL import Image
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def _dib(frame: np.ndarray) -> bytes:
    """One frame as bottom-up BGR rows, the AVI 'DIB ' uncompressed layout."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[::-1, :, ::-1]).tobytes()


def _to_even(frame: np.ndarray) -> np.ndarray:
    """Duplicate the last row/column when the shape is odd (PPT requirement)."""
    arr = np.asarray(frame)
    if arr.shape[0] % 2:
        arr = np.concatenate([arr, arr[-1:]], axis=0)
    if arr.shape[1] % 2:
        arr = np.concatenate([arr, arr[:, -1:]], axis=1)
    return arr


class AviWriter:
    """Streaming AVI writer (codec ``dib`` or ``mjpg``).

    Frames are written as they arrive; the headers that depend on the frame
    count are patched on close, which is why ``close`` has to run (the context
    manager form does it for you).
    """

    def __init__(self, path, width, height, fps=5.0, quality=88,
                 codec="dib"):
        if width <= 0 or height <= 0:
            raise ValueError(f"画面尺寸不合法: {width}x{height}")
        if not fps > 0:
            raise ValueError(f"帧率必须大于 0，当前 {fps}")
        if str(codec).lower() not in ("dib", "mjpg"):
            raise ValueError(f"未知 AVI 编码: {codec}（可选 dib / mjpg）")
        self.path = str(path)
        # PowerPoint's AVI source rejects odd widths/heights outright; pad to
        # even by remembering the offsets of the duplicated last row/column
        self.width = int(width) + (int(width) & 1)
        self.height = int(height) + (int(height) & 1)
        self.fps = float(fps)
        self.quality = int(quality)
        self.codec = str(codec).lower()
        self.count = 0
        self._index = []          # (offset_in_movi, length)
        self._largest = 0
        self._fh = open(self.path, "wb")
        self._write_headers()

    # ------------------------------------------------------------- context
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------- writing
    def _write_headers(self):
        fh = self._fh
        fh.write(b"RIFF")
        self._riff_size_at = fh.tell()
        fh.write(struct.pack("<I", 0))        # patched on close
        fh.write(b"AVI ")

        fh.write(b"LIST")
        hdrl_size_at = fh.tell()
        fh.write(struct.pack("<I", 0))
        hdrl_start = fh.tell()
        fh.write(b"hdrl")

        fh.write(b"avih" + struct.pack("<I", 56))
        self._avih_at = fh.tell()
        fh.write(self._avih(0, 0))

        fh.write(b"LIST")
        strl_size_at = fh.tell()
        fh.write(struct.pack("<I", 0))
        strl_start = fh.tell()
        fh.write(b"strl")

        handler = b"DIB " if self.codec == "dib" else b"MJPG"
        self._handler = handler
        fh.write(b"strh" + struct.pack("<I", 56))
        self._strh_at = fh.tell()
        fh.write(self._strh(0, 0))

        comp = b"\x00\x00\x00\x00" if self.codec == "dib" else b"MJPG"
        fh.write(b"strf" + struct.pack("<I", 40))
        fh.write(struct.pack(
            "<IiiHH4sIiiII",
            40, self.width, self.height, 1, 24, comp,
            self.width * self.height * 3, 0, 0, 0, 0))

        end = fh.tell()
        fh.seek(strl_size_at)
        fh.write(struct.pack("<I", end - strl_start))
        fh.seek(hdrl_size_at)
        fh.write(struct.pack("<I", end - hdrl_start))
        fh.seek(end)

        fh.write(b"LIST")
        self._movi_size_at = fh.tell()
        fh.write(struct.pack("<I", 0))
        self._movi_start = fh.tell()
        fh.write(b"movi")

    def _avih(self, total_frames, suggested):
        return struct.pack(
            "<IIIIIIIIIIIIII",
            int(round(1_000_000.0 / self.fps)),   # dwMicroSecPerFrame
            int(suggested * self.fps),            # dwMaxBytesPerSec
            0,                                    # dwPaddingGranularity
            AVIF_HASINDEX,                        # dwFlags
            total_frames,                         # dwTotalFrames
            0,                                    # dwInitialFrames
            1,                                    # dwStreams
            suggested,                            # dwSuggestedBufferSize
            self.width, self.height,
            0, 0, 0, 0)                           # dwReserved[4]

    def _strh(self, length, suggested):
        # dwScale/dwRate as a ratio keeps a fractional fps exact
        scale, rate = 1000, int(round(self.fps * 1000))
        # AVIStreamHeader is 56 bytes / 14 fields; dwQuality is the one signed
        # DWORD (-1 means "default"), and rcFrame is four SHORTs
        return struct.pack(
            "<4s4sIHHIIIIIIiIhhhh",
            b"vids", self._handler,
            0, 0, 0,          # dwFlags, wPriority, wLanguage
            0,                # dwInitialFrames
            scale, rate,
            0,                # dwStart
            length,           # dwLength (frames)
            suggested,        # dwSuggestedBufferSize
            -1,               # dwQuality = default
            0,                # dwSampleSize
            0, 0, self.width, self.height)        # rcFrame

    def write(self, frame):
        """Append one frame (H x W, H x W x 3 or H x W x 4)."""
        frame = _to_even(frame)
        data = (_dib(frame) if self.codec == "dib"
                else _jpeg(frame, self.quality))
        fh = self._fh
        offset = fh.tell() - self._movi_start
        fh.write(b"00dc" + struct.pack("<I", len(data)) + data)
        if len(data) % 2:
            fh.write(b"\x00")            # chunks are word-aligned
        self._index.append((offset, len(data)))
        self._largest = max(self._largest, len(data))
        self.count += 1

    def close(self):
        if self._fh is None:
            return
        fh = self._fh
        movi_end = fh.tell()
        fh.write(b"idx1" + struct.pack("<I", 16 * len(self._index)))
        for offset, length in self._index:
            fh.write(b"00dc" + struct.pack("<III",
                                           AVIIF_KEYFRAME, offset, length))
        end = fh.tell()

        fh.seek(self._movi_size_at)
        fh.write(struct.pack("<I", movi_end - self._movi_start))
        fh.seek(self._avih_at)
        fh.write(self._avih(self.count, self._largest))
        fh.seek(self._strh_at)
        fh.write(self._strh(self.count, self._largest))
        fh.seek(self._riff_size_at)
        fh.write(struct.pack("<I", end - 8))
        fh.close()
        self._fh = None

    # --------------------------------------------------------------- misc
    def __len__(self):
        return self.count


def write_avi(path, frames, fps=5.0, quality=88, codec="mjpg"):
    """Write an AVI from an iterable of frames. Returns the frame count.

    ``codec="mjpg"`` (default) is compact and PowerPoint-insertable at even
    sizes; ``codec="dib"`` is the uncompressed ImageJ-style form. Odd frame
    dimensions are padded to even automatically (PowerPoint rejects odd).
    """
    frames = iter(frames)
    try:
        first = next(frames)
    except StopIteration:
        raise ValueError("没有可写入的帧") from None
    h, w = np.asarray(first).shape[:2]
    with AviWriter(path, w, h, fps=fps, quality=quality,
                   codec=codec) as out:
        out.write(first)
        for frame in frames:
            arr = np.asarray(frame)
            if arr.shape[:2] != (h, w):
                raise ValueError(
                    f"帧尺寸不一致: 第 {out.count} 帧是 {arr.shape[:2]}，"
                    f"应为 {(h, w)}")
            out.write(arr)
        return out.count


def probe_avi(path):
    """Read back the header fields, for tests and for sanity-checking output.

    Returns a dict with width/height/fps/frames/index_entries, or raises if the
    file is not an AVI this writer would have produced.
    """
    with open(path, "rb") as fh:
        blob = fh.read()
    if blob[:4] != b"RIFF" or blob[8:12] != b"AVI ":
        raise ValueError(f"{os.path.basename(path)}: 不是 RIFF/AVI")
    riff_size = struct.unpack("<I", blob[4:8])[0]
    avih = blob.find(b"avih")
    if avih < 0:
        raise ValueError("缺少 avih 主头")
    fields = struct.unpack("<IIIIIIIIIIIIII", blob[avih + 8:avih + 8 + 56])
    micro, _maxrate, _pad, flags, total, _init, streams, _buf, w, h = fields[:10]
    strh = blob.find(b"strh")
    handler = blob[strh + 12:strh + 16].decode("ascii", "replace").strip() \
        if strh >= 0 else "?"
    idx = blob.find(b"idx1")
    entries = (struct.unpack("<I", blob[idx + 4:idx + 8])[0] // 16
               if idx >= 0 else 0)
    return {
        "width": w, "height": h,
        "fps": 1_000_000.0 / micro if micro else 0.0,
        "frames": total, "streams": streams,
        "codec": handler,
        "has_index": bool(flags & AVIF_HASINDEX),
        "index_entries": entries,
        "riff_size_matches": riff_size == len(blob) - 8,
        "jpeg_chunks": blob.count(b"00dc") - entries,
    }
