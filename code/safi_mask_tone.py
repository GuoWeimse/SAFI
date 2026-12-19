"""How Fig.2 shows its optical reference image (mask): brightness and contrast.

1c's dot Fig.2 draws the mask in grey under the events; the density Fig.2
draws it as grey lines under the density map (safi_fig2_density). MATLAB's
imshow scales a grey image by its class range, so a 16-bit bright-field mask
a third of the way up that range showed dark grey (11-04: 31 %). Here:

* the white point is the mask's own 99.9th percentile (D-045), so 11-04's
  field shows at 84 % grey;
* ``brightness`` multiplies the greys: the typical field (the median) shows at
  ``brightness`` times its level at 1;
* ``contrast`` stretches them about that median: the rods' departure from
  the field around them is ``contrast`` times as large (D-046).

Both are 1 by default and both only change the picture: the mask file is
read, never changed or written. What the panel shows can be exported as an
8-bit picture beside it (D-048); 1c never reads that back.
"""
import io
import os

import numpy as np

WHITE_PCT = 99.9
EXPORT_TYPES = (".png", ".tif", ".tiff")


def read(path):
    """The mask's pixels, one plane or three, as imshow takes them.

    Read through memory: Pillow memory-maps an uncompressed TIFF and the map
    kept the file locked on Windows (see step3_events.load_reference_image).
    """
    from PIL import Image
    with open(path, "rb") as stream:
        data = stream.read()
    with Image.open(io.BytesIO(data)) as image:
        pixels = np.asarray(image).copy()
    if pixels.ndim == 3 and pixels.shape[2] == 2:
        pixels = pixels[:, :, 0]
    elif pixels.ndim == 3 and pixels.shape[2] > 3:
        pixels = pixels[:, :, :3]
    return pixels


def display_range(reference, brightness=1.0, contrast=1.0):
    """``(black, white)``: the mask values Fig.2 shows as black and white.

    None for a flat image -- the blank plate of a run without a mask (D-039)
    -- or a brightness or contrast not above 0: those are shown as MATLAB
    shows them, by class range.
    """
    values = np.asarray(reference, float)
    if not (values.size and brightness > 0 and contrast > 0) or np.ptp(values) <= 0:
        return None
    top = float(np.percentile(values, WHITE_PCT))
    if not top > 0:
        return None
    level = float(np.median(values)) / top
    black = top * level * (contrast - 1.0) / contrast
    return black, black + top / (brightness * contrast)


def grey(reference, brightness=1.0, contrast=1.0):
    """The mask as the dot Fig.2 shows it, 0..1 (each plane of a colour one)."""
    values = np.asarray(reference, float)
    window = display_range(reference, brightness, contrast)
    if window is None:
        kind = np.asarray(reference).dtype
        top = float(np.iinfo(kind).max) if np.issubdtype(kind, np.integer) else 1.0
        return np.clip(values / top, 0.0, 1.0)
    black, white = window
    return np.clip((values - black) / (white - black), 0.0, 1.0)


def export_problem(path, source="", movie_dirs=()):
    """Why the adjusted mask cannot be written to ``path``, or ""."""
    import safi_store
    name = os.path.basename(path).lower()
    if not name.endswith(EXPORT_TYPES):
        return "只能存成 .png、.tif 或 .tiff"
    if name in safi_store.MASK_NAMES:
        return (f"不能叫 {os.path.basename(path)}：SAFI 和 MATLAB s3 会把它当成 mask 读，"
                "图 2 就会在调过的图上再调一次。请换个名字")

    def same(a, b):
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))

    if source and same(path, source):
        return "不能覆盖原来的 mask"
    # any other tif in a movie folder is read as one more frame of that movie
    if name.endswith((".tif", ".tiff")) and any(
            same(os.path.dirname(path), folder) for folder in movie_dirs):
        return "影片文件夹里的 .tif 会被当成影片的一帧读入：请存成 .png，或存到别的文件夹"
    return ""


def export(reference, path, brightness=1.0, contrast=1.0, source=""):
    """Write the mask as the dot Fig.2 shows it, 8-bit, to ``path`` (PNG or
    TIFF), the source and the settings in its description. A picture for
    slides or papers: nothing in SAFI reads it."""
    from PIL import Image
    pixels = np.round(grey(reference, brightness, contrast) * 255.0).astype(np.uint8)
    note = (f"SAFI Fig.2 mask; source {source}; brightness {brightness:g}; "
            f"contrast {contrast:g}")
    image = Image.fromarray(pixels)
    if path.lower().endswith(".png"):
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text("Description", note)           # iTXt for a non-Latin path
        image.save(path, pnginfo=info)
    else:
        # a TIFF description is ASCII
        image.save(path, description=note.encode("ascii", "replace").decode("ascii"))
