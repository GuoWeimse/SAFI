"""The preview's export frame span survives switching samples and reopening.

Switching samples inside one dialog already clamped the span rather than
resetting it, but the usual way to move to the next concentration is to close
the preview and reopen it from the main window -- and every new dialog started
over at "current frame + 99". The span is now kept for the session.

The subtle case is a shorter movie: it has to *display* a clamped span without
*recording* it, or one look at a 600-frame movie would permanently shrink a
1000-1099 span to 1000-599 for every sample after it.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def main():
    try:
        from PySide6.QtWidgets import QApplication
        from PIL import Image
    except ImportError:
        print("  skip（没有 PySide6）")
        return 0
    import safi_config as fcfg
    import safi_io as sio
    from safi_qt.dialogs.detection_preview import DetectionPreviewDialog as D

    app = QApplication.instance() or QApplication([])  # noqa: F841
    tmp = tempfile.mkdtemp(prefix="safi_span_")
    rng = np.random.default_rng(1)
    for name, frames in (("long", 60), ("short", 30)):
        folder = os.path.join(tmp, name)
        os.makedirs(folder)
        for i in range(frames):
            Image.fromarray(rng.normal(600, 40, (48, 48)).clip(0, 65535)
                            .astype(np.uint16)).save(
                os.path.join(folder, f"t{i + 1:06d}.tif"))
    conf = dict(fcfg.DEFAULTS)
    conf.update(engine="matlab", bkg_back=4, bkg_fwd=4, src=tmp,
                datasets=["long", "short"],
                dataset_paths="long=long;short=short")

    def open_(name):
        return D(None, sio.open_source(os.path.join(tmp, name)), 10,
                 "matlab", conf, name, datasets=["long", "short"])

    D._export_span = None
    first = open_("long")
    first.spin_lo.setValue(20)
    first.spin_hi.setValue(40)
    first.spin_step.setValue(3)
    first.deleteLater()

    reopened = open_("long")
    check("关掉重开，帧范围与步长都保留",
          (reopened.spin_lo.value(), reopened.spin_hi.value(),
           reopened.spin_step.value()) == (20, 40, 3),
          f"{reopened.spin_lo.value()}-{reopened.spin_hi.value()}"
          f" / {reopened.spin_step.value()}")
    reopened.deleteLater()

    short = open_("short")
    last = short.hi_ok - 1
    check("较短的影片只在显示上夹紧上限",
          short.spin_hi.value() == min(40, last) and last < 40,
          f"hi={short.spin_hi.value()}, 可分析到 {last}")
    check("夹紧不写回会话记录", D._export_span == (20, 40, 3),
          str(D._export_span))
    short.dataset_combo.setCurrentText("long")
    check("在对话框里换回长影片，上限恢复为 40",
          short.spin_hi.value() == 40, str(short.spin_hi.value()))
    short.deleteLater()

    again = open_("long")
    check("看过短影片之后再重开，仍是原来的范围",
          (again.spin_lo.value(), again.spin_hi.value()) == (20, 40),
          f"{again.spin_lo.value()}-{again.spin_hi.value()}")
    again.deleteLater()

    D._export_span = None
    fresh = open_("long")
    check("会话里没设过时，仍按当前帧起 100 帧",
          fresh.spin_hi.value() - fresh.spin_lo.value() == min(
              99, fresh.hi_ok - 1 - fresh.spin_lo.value()),
          f"{fresh.spin_lo.value()}-{fresh.spin_hi.value()}")
    fresh.deleteLater()

    print(f"\n预览导出范围: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
