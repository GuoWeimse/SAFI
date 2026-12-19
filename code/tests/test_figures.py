"""Figure contract: plain-named PNGs, overwritten on rerun, MATLAB style;
Step 6B's regional images are fingerprinted PNGs; no SVG (D-056)."""
from __future__ import annotations

import os
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_figures  # noqa: E402


ARTIFACT_FP = "a" * 64
OTHER_FP = "b" * 64


def complete_for(path, fingerprint):
    try:
        return safi_figures.image_is_complete(
            path, expected_fingerprint=fingerprint)
    except TypeError:
        return False


with tempfile.TemporaryDirectory() as tmp:
    with tempfile.TemporaryDirectory() as image_tmp:
        image_only_fig, image_only_ax = plt.subplots()
        image_only_ax.plot([0, 1], [1, 0])
        image_only_paths = safi_figures.save_images_only(
            image_only_fig, os.path.join(image_tmp, "only.png"),
            artifact_fingerprint=ARTIFACT_FP)
        empty_fig = plt.figure()
        empty_fig.patch.set_visible(False)
        empty_paths = safi_figures.save_images_only(
            empty_fig, os.path.join(image_tmp, "empty_safi.png"),
            artifact_fingerprint=ARTIFACT_FP)
        image_only_names = sorted(os.listdir(image_tmp))
        fake_png = os.path.join(image_tmp, "fake.png")
        with open(fake_png, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\nnot decodedIEND\xaeB`\x82")
        corrupt_png = os.path.join(image_tmp, "corrupt.png")
        with open(image_only_paths["png"], "rb") as handle:
            corrupt_data = bytearray(handle.read())
        corrupt_data[corrupt_data.index(b"IDAT") + 4] ^= 1
        with open(corrupt_png, "wb") as handle:
            handle.write(corrupt_data)
        stamp = os.stat(image_only_paths["png"]).st_mtime_ns
        time.sleep(0.02)
        again = safi_figures.save_images_only(
            image_only_fig, os.path.join(image_tmp, "only.png"),
            artifact_fingerprint=ARTIFACT_FP)
        image_only_checks = [
            # since D-056 no SVG: the PNG, and beside it its .pyzw (D-055)
            ("regional saver writes the fingerprinted PNG and its .pyzw, no SVG",
             set(image_only_paths) == {"png"}
             and image_only_names == ["empty_safi.png", "empty_safi.pyzw",
                                      "only.png", "only.pyzw"]),
            ("image-only saver writes no SVG, PDF, data or script sidecars",
             not any(name.endswith((".svg", ".pdf", ".vsz", ".xlsx", ".npz",
                                     ".pkl", ".py", ".h5", ".m", ".mat"))
                     for name in image_only_names)),
            ("image completeness rejects fake or middle-corrupt PNG",
             not safi_figures.image_is_complete(fake_png)
             and not safi_figures.image_is_complete(corrupt_png)),
            ("generated PNGs carry the expected artifact fingerprint",
             complete_for(image_only_paths["png"], ARTIFACT_FP)
             and complete_for(empty_paths["png"], ARTIFACT_FP)
             and not complete_for(image_only_paths["png"], OTHER_FP)),
            ("a PNG that already is the image is kept, not rewritten",
             again == image_only_paths
             and os.stat(image_only_paths["png"]).st_mtime_ns == stamp),
            ("nothing but a PNG counts as a complete image",
             not complete_for(os.path.join(image_tmp, "only.pyzw"), ARTIFACT_FP)),
        ]
        plt.close(image_only_fig)
        plt.close(empty_fig)

    fig = plt.figure(figsize=(8, 6))
    bottom = fig.add_axes([0.10, 0.10, 0.80, 0.30])
    top_right = fig.add_axes([0.55, 0.55, 0.35, 0.35])
    top_left = fig.add_axes([0.10, 0.55, 0.35, 0.35])
    for ax, title, offset in ((bottom, "Bottom", 2),
                              (top_right, "Top right", 1),
                              (top_left, "Top left", 0)):
        ax.plot([0, 1], [1 + offset, 3 + offset], "o-", label=title)
        ax.set_title(title)
        ax.set_xlabel("time")
        ax.legend()

    paths = safi_figures.save_figure(fig, os.path.join(tmp, "figure.png"))
    paths_again = safi_figures.save_figure(fig, os.path.join(tmp, "figure.png"))
    generated = [os.path.join(root, name)
                 for root, _, names in os.walk(tmp) for name in names]
    png_mtime = os.path.getmtime(paths["png"])

    checks = image_only_checks + [
        ("figure contract: exactly a PNG at the requested plain name",
         set(paths) == {"png"}
         and paths["png"] == os.path.join(tmp, "figure.png")),
        ("the PNG exists and no SVG is written beside it",
         os.path.isfile(paths["png"])
         and not os.path.exists(os.path.join(tmp, "figure.svg"))),
        ("all figure text is Arial",
         all(text.get_fontfamily()[0] == "Arial"
             for text in fig.findobj(match=Text))),
        ("no Veusz, workbook, launcher or data sidecars are generated",
         not any(path.lower().endswith((".vsz", ".xlsx", ".pkl", ".h5",
                                         ".csv", ".pdf", ".mat"))
                 or path.lower().endswith(("_plot.py", "_veusz.py",
                                           "_matlab.m"))
                 or "_subplots" in path
                 for path in generated)),
        ("rerun keeps the same names and overwrites in place",
         paths_again == paths
         and os.path.isfile(os.path.join(tmp, "figure.png"))
         and sorted(os.path.basename(p) for p in generated)
         == ["figure.png", "figure.pyzw"]),
    ]

    time.sleep(0.02)
    top_left.set_xlabel("changed label")
    changed = safi_figures.save_figure(fig, os.path.join(tmp, "figure.png"))
    names_now = sorted(name for _, _, ns in os.walk(tmp) for name in ns)
    import safi_live_figure  # noqa: E402
    checks.append(
        ("changed visual content overwrites the same file, no hash copies",
         changed == paths
         and names_now == ["figure.png", "figure.pyzw"]
         and os.path.getmtime(paths["png"]) > png_mtime))
    checks.append(
        ("the .pyzw is rewritten with its PNG and records that PNG (D-055)",
         safi_live_figure.read_info(os.path.join(tmp, "figure.pyzw"))["png_sha256"]
         == safi_live_figure.file_sha256(paths["png"])))

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
