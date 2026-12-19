"""Detection preview: brightness, contrast, gamma and colour table (D-060).

The operator asked to adjust contrast as well as brightness in the detection
preview, and other display parameters if possible. They sit on top of the
display range (safi_frame_tone): the frame, the detection, the filter and the
config never see them; the GIF/AVI export writes what the preview shows; and
at the defaults the preview draws and exports exactly what it did before.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_frame_tone as ft  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    if not condition:
        raise AssertionError(f"{label}" + (f": {detail}" if detail else ""))
    count += 1
    print("  ok  " + label)


def pure():
    check("默认是中性设置", ft.clean() == ft.NEUTRAL and ft.is_neutral(None))
    got = ft.clean({"brightness": 3, "contrast": 0.01, "gamma": "x",
                    "lut": "nope", "invert": 1, "other": 5})
    check("越界的数夹到范围内，读不懂的回到默认",
          got == {"brightness": 1.0, "contrast": 0.2, "gamma": 1.0,
                  "lut": "gray", "invert": True}, str(got))
    got = ft.clean({"contrast": float("nan"), "gamma": float("inf")})
    check("NaN、inf 不被采用", got["contrast"] == 1.0 and got["gamma"] == 1.0)
    for key, value in (("brightness", 0.01), ("contrast", 1.01),
                       ("gamma", 0.99), ("lut", "green"), ("invert", True)):
        check(f"改了 {key} 就不再是中性", not ft.is_neutral({key: value}))

    # the window: untouched at the defaults (no float round trip), shifted
    # by brightness, narrowed or widened about its centre by contrast
    for lo, hi in ((0.1, 0.3), (512.25, 2257.0), (-3.0, 1e6)):
        check(f"中性设置下范围原样返回 {lo}–{hi}", ft.window(lo, hi) == (lo, hi))
    check("亮度 +25% 把范围整体下移四分之一",
          np.allclose(ft.window(1000, 2000, {"brightness": 0.25}), (750, 1750)))
    check("对比度 2 绕中点收窄一半",
          np.allclose(ft.window(1000, 2000, {"contrast": 2}), (1250, 1750)))
    check("对比度 0.5 绕中点放宽一倍",
          np.allclose(ft.window(1000, 2000, {"contrast": 0.5}), (500, 2500)))

    rng = np.random.default_rng(3)
    x = rng.uniform(800, 2200, (40, 40))
    level = (x - 1000.0) / 1000.0
    for b, c, g in ((0.2, 1.5, 1.0), (-0.3, 0.7, 0.5), (0.0, 3.0, 2.0)):
        want = np.clip(0.5 + c * (level - 0.5) + b, 0, 1) ** g
        got = ft.grey(x, 1000, 2000, {"brightness": b, "contrast": c, "gamma": g})
        check(f"灰度符合公式（亮度 {b}，对比度 {c}，伽马 {g}）",
              np.allclose(got, want, rtol=0, atol=1e-12),
              f"max |diff| {np.abs(got - want).max()}")
    old = np.clip((x - 1000.0) / max(2000.0 - 1000.0, 1e-9), 0, 1)
    check("中性设置的灰度与预览原来的公式逐位相同",
          np.array_equal(ft.grey(x, 1000.0, 2000.0), old))
    check("反色是 1 − 灰度",
          np.allclose(ft.grey(x, 1000, 2000, {"invert": True}), 1 - old))
    check("伽马 < 1 提亮暗部，> 1 压暗",
          ft.grey(x, 1000, 2000, {"gamma": 0.5}).mean() > old.mean()
          > ft.grey(x, 1000, 2000, {"gamma": 2.0}).mean())
    extreme = ft.grey(x, 1000, 2000, {"brightness": 1, "contrast": 5, "gamma": 0.2})
    check("灰度总在 0..1", extreme.min() >= 0 and extreme.max() <= 1)

    from PIL import Image
    want8 = np.asarray(Image.fromarray((old * 255).astype(np.uint8)).convert("RGB"))
    check("中性设置的 8 位 RGB 与原来的导出逐位相同",
          np.array_equal(ft.rgb8(x, 1000.0, 2000.0), want8))
    green = ft.rgb8(x, 1000.0, 2000.0, {"lut": "green"})
    check("绿色表只有绿通道，灰度级不变",
          (green[..., 0] == 0).all() and (green[..., 2] == 0).all()
          and np.array_equal(green[..., 1], want8[..., 0]))
    for key, _caption in ft.LUTS:
        table = ft.lut_table(key)
        lum = table.astype(float) @ np.array([0.299, 0.587, 0.114])
        check(f"色表 {key}：256 级，从暗到亮",
              table.shape == (256, 3) and table.dtype == np.uint8
              and lum[0] < 40 and lum[-1] > lum[0] + 60,
              f"{lum[0]:.0f} → {lum[-1]:.0f}")
    check("未知的色表按灰度", np.array_equal(ft.lut_table("nope"), ft.lut_table("gray")))


def _movie(folder, seed):
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    yy, xx = np.mgrid[0:64, 0:64]
    for i in range(16):
        img = np.random.default_rng(i + seed).normal(500, 8, (64, 64))
        for j, (r, c) in enumerate(((20, 20), (44, 44))):
            if (i + j * 7) % 3 == 0:
                continue
            img = img + 3000 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2)
                                      / (2 * 1.6 ** 2))
        Image.fromarray(np.clip(img, 0, 65535).astype(np.uint16)).save(
            os.path.join(folder, f"t{i + 1:06d}.tif"))


def dialog():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
        from PIL import Image
        from safi_qt.dialogs.detection_preview import (
            DetectionPreviewDialog as D, _pos_to_tone, _tone_to_pos)
    except ImportError:
        print("  skip 预览窗口（没有 PySide6）")
        return
    app = QApplication.instance() or QApplication([])  # noqa: F841
    import safi_config as cfg
    import safi_io as sio

    for key in ("brightness", "contrast", "gamma"):
        worst = max(abs(_tone_to_pos(key, _pos_to_tone(key, p)) - p)
                    for p in range(-100, 101))
        check(f"{key} 滑块与数值往返差不超过一格", worst <= (0 if key == "brightness" else 1),
              str(worst))
    check("滑块两端正好是允许范围的两端",
          (_pos_to_tone("brightness", -100), _pos_to_tone("brightness", 100),
           _pos_to_tone("contrast", -100), _pos_to_tone("contrast", 100),
           _pos_to_tone("gamma", 0)) == (-1.0, 1.0, 0.2, 5.0, 1.0))

    tmp = tempfile.mkdtemp(prefix="safi_tone_")
    _movie(os.path.join(tmp, "A"), 0)
    _movie(os.path.join(tmp, "B"), 100)
    conf = dict(cfg.DEFAULTS)
    conf.update(engine="matlab", bkg_back=3, bkg_fwd=3, pixel_nm=106.4, k=7.0,
                src=tmp, dataset_paths="A=A;B=B")
    conf_before = dict(conf)

    def open_(name="A", datasets=None):
        return D(None, sio.open_source(os.path.join(tmp, name)), 0, "matlab",
                 conf, name, datasets=datasets)

    def shown(dlg):
        return np.asarray(dlg.ax.images[0].get_array())

    D._tone = None
    D._shared_range = None
    dlg = open_("A", ["A", "B"])
    f = dlg.frame_idx + 1
    dlg._load_frame(f)
    frame = dlg.current_frame_data
    lo, hi = dlg._effective_range(frame)

    # ---- the defaults: nothing changes ---------------------------------
    check("打开时是中性设置", dlg.tone == ft.NEUTRAL)
    check("控件都在中性位置",
          (dlg.slider_brightness.value(), dlg.spin_brightness.value(),
           dlg.slider_contrast.value(), dlg.spin_contrast.value(),
           dlg.slider_gamma.value(), dlg.spin_gamma.value(),
           dlg.combo_lut.currentData(), dlg.chk_invert.isChecked())
          == (0, 0, 0, 1.0, 0, 1.0, "gray", False))
    check("中性时不显示「实际显示范围」", dlg.tone_label.isHidden())
    image = dlg.ax.images[0]
    check("默认预览画的是原帧本身、灰度、该帧的显示范围",
          np.array_equal(shown(dlg), frame) and image.get_cmap().name == "gray"
          and image.get_clim() == (lo, hi))
    old = np.clip((frame - lo) / max(hi - lo, 1e-9), 0, 1)
    want8 = np.asarray(Image.fromarray((old * 255).astype(np.uint8)).convert("RGB"))
    dlg.chk_markers.setChecked(False)
    check("默认的原始像素导出与原来的公式逐位相同",
          np.array_equal(np.asarray(dlg._native_frame(f)), want8))
    dlg.chk_markers.setChecked(True)

    # ---- brightness / contrast / gamma: display only, no re-detection ----
    cached, n_cache, calls = dlg.cache[f], len(dlg.cache), []
    real_detect = dlg._detect
    dlg._detect = lambda idx: (calls.append(idx), real_detect(idx))[1]
    dlg.spin_brightness.setValue(30)
    check("键入亮度 30 %，滑块跟到 30",
          dlg.slider_brightness.value() == 30 and dlg.tone["brightness"] == 0.3)
    check("调过后显示「实际显示范围」",
          not dlg.tone_label.isHidden() and "实际显示范围" in dlg.tone_label.text())
    black, white = ft.window(lo, hi, dlg.tone)
    check("亮度 +30 % 把显示范围整体下移 30 %",
          np.isclose(black, lo - 0.3 * (hi - lo))
          and np.isclose(white, hi - 0.3 * (hi - lo)))
    check("上面的范围读数不变，仍是该帧的范围",
          dlg.range_label.text() == f"{lo:.4g} – {hi:.4g}（逐帧）",
          dlg.range_label.text())
    dlg.slider_contrast.setValue(43)
    check("拖对比度滑块到 43，数框显示 2.00",
          dlg.spin_contrast.value() == 2.0 and dlg.tone["contrast"] == 2.0,
          str(dlg.spin_contrast.value()))
    dlg.spin_gamma.setValue(0.5)
    check("键入伽马 0.5，滑块到 −43",
          dlg.slider_gamma.value() == -43 and dlg.tone["gamma"] == 0.5)
    check("预览画的灰度就是 safi_frame_tone 算出的",
          np.array_equal(shown(dlg), ft.grey(frame, lo, hi, dlg.tone))
          and dlg.ax.images[0].get_clim() == (0.0, 1.0))
    dlg.chk_markers.setChecked(False)
    native = np.asarray(dlg._native_frame(f))
    check("原始像素导出与预览用同一套灰度",
          np.array_equal(native, ft.rgb8(frame, lo, hi, dlg.tone)))
    check("调过之后导出确实不同", not np.array_equal(native, want8))
    dlg.chk_markers.setChecked(True)
    check("调亮度、对比度、伽马都不重新检测",
          calls == [] and len(dlg.cache) == n_cache and dlg.cache[f] is cached)

    # ---- colour table and invert ----------------------------------------
    dlg.combo_lut.setCurrentIndex(dlg.combo_lut.findData("green"))
    check("预览换成绿色表", dlg.ax.images[0].get_cmap().name == "safi_green")
    dlg.chk_markers.setChecked(False)
    green = np.asarray(dlg._native_frame(f))
    check("绿色表的导出只有绿通道",
          (green[..., 0] == 0).all() and (green[..., 2] == 0).all()
          and green[..., 1].max() > 0)
    dlg.chk_invert.setChecked(True)
    flipped = np.asarray(dlg._native_frame(f))
    check("反色：亮暗对调",
          np.array_equal(flipped, ft.rgb8(frame, lo, hi, dlg.tone))
          and flipped[..., 1].mean() > green[..., 1].mean())
    dlg.chk_markers.setChecked(True)
    check("读数注明伽马与反色",
          "伽马 0.50" in dlg.tone_label.text() and "反色" in dlg.tone_label.text(),
          dlg.tone_label.text())
    check("换色表、反色也不重新检测", calls == [] and dlg.cache[f] is cached)
    dlg._detect = real_detect

    # ---- on top of 逐帧自动: each frame's own range, then the settings ----
    dlg._load_frame(f + 3)
    lo2, hi2 = dlg._effective_range(dlg.current_frame_data)
    check("逐帧自动照常：换帧后按新帧的范围再套这些设置",
          dlg.chk_frame_auto.isChecked()
          and np.array_equal(shown(dlg), ft.grey(dlg.current_frame_data, lo2, hi2, dlg.tone)))

    # ---- kept for the session, across samples and reopened previews -------
    kept = dict(dlg.tone)
    check("设置记在本次会话里", D._tone == kept)
    dlg.dataset_combo.setCurrentText("B")
    check("切换样品后设置不变",
          dlg.dataset == "B" and dlg.tone == kept and dlg.combo_lut.currentData() == "green")
    again = open_("A")
    check("重开预览沿用这些设置",
          again.tone == kept and again.slider_brightness.value() == 30
          and again.slider_contrast.value() == 43 and again.spin_gamma.value() == 0.5
          and again.combo_lut.currentData() == "green" and again.chk_invert.isChecked())
    fr = again.current_frame_data
    check("重开后直接按这些设置画",
          np.array_equal(shown(again), ft.grey(fr, *again._effective_range(fr), again.tone)))
    again.chk_lock.setChecked(True)
    check("跨样品锁定只锁范围，不动这些设置",
          again.tone == kept and D._shared_range == (again.vmin, again.vmax))
    D._shared_range = None
    again.chk_lock.setChecked(False)

    # ---- the figure export path draws with them as well ------------------
    fr = again._raw_window(again.frame_idx, again.frame_idx + 1)[0].astype(float)
    again._draw(fr, again.frame_idx, ([], []), ([], []), compact=True)
    check("整张图表导出也按这些设置画",
          np.array_equal(shown(again), ft.grey(fr, *again._effective_range(fr), again.tone)))
    gif = os.path.join(tmp, "tone.gif")
    again.chk_native.setChecked(True)
    again._render_and_write([again.frame_idx, again.frame_idx + 1], gif, "GIF")
    with Image.open(gif) as movie:
        first = np.asarray(movie.convert("RGB"), float)
    check("导出的 GIF 是绿色调",
          first[..., 1].mean() > 3 * max(first[..., 0].mean(), first[..., 2].mean()),
          f"{first.reshape(-1, 3).mean(0)}")
    again.chk_native.setChecked(False)
    again._render_and_write([again.frame_idx], os.path.join(tmp, "tone_fig.gif"), "GIF")
    check("整张图表的 GIF 也能导出", os.path.getsize(os.path.join(tmp, "tone_fig.gif")) > 0)

    # ---- reset ---------------------------------------------------------------
    again.btn_tone_reset.click()
    check("重置回到中性设置",
          again.tone == ft.NEUTRAL and D._tone is None
          and (again.slider_brightness.value(), again.spin_contrast.value(),
               again.slider_gamma.value(), again.combo_lut.currentData(),
               again.chk_invert.isChecked()) == (0, 1.0, 0, "gray", False)
          and again.tone_label.isHidden())
    fr = again.current_frame_data
    lo3, hi3 = again._effective_range(fr)
    image = again.ax.images[0]
    check("重置后预览回到原来的画法",
          np.array_equal(shown(again), fr) and image.get_cmap().name == "gray"
          and image.get_clim() == (lo3, hi3))
    check("重置后新开的预览也是中性", open_("A").tone == ft.NEUTRAL)
    check("这些设置不写进配置", conf == conf_before)
    D._tone = None
    D._shared_range = None


def main():
    pure()
    dialog()
    print(f"\n检测预览的亮度 / 对比度 / 伽马 / 色表: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
