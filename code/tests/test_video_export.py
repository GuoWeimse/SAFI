"""AVI writing (DIB default, MJPG opt-in), and the preview display range.

The preview's AVI export used cv2.VideoWriter. OpenCV is 112 MB, was this
project's only use of it, and is not in the PyInstaller spec -- so in the
packaged app the AVI button raised ImportError while GIF worked. safi_video
writes the container directly instead, which is what these checks pin down:
a file OpenCV's own demuxer accepts, with headers that agree with the data.

The display-range checks cover the other half of the same dialog: ImageJ's
Image > Adjust > Brightness/Contrast, and specifically that the range is
*held* across frames rather than recomputed, which is what stops the picture
rescaling under the operator while they step through a movie.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_video as sv  # noqa: E402


def check(label, condition, detail=""):
    if not condition:
        raise AssertionError(f"{label}" + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def moving_square(n=12, h=120, w=160):
    """Frames with a block that moves right, so frame order is checkable."""
    out = []
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[:, :, 2] = 40
        f[50:70, 10 + i * 10:30 + i * 10] = (255, 220, 0)
        out.append(f)
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="safi_video_")
    frames = moving_square()

    # ---- the container ---------------------------------------------------
    path = os.path.join(tmp, "moving.avi")
    written = sv.write_avi(path, frames, fps=5.0)
    check("write_avi 返回写入的帧数", written == len(frames), str(written))
    info = sv.probe_avi(path)
    check("宽高来自数据", (info["width"], info["height"]) == (160, 120),
          str((info["width"], info["height"])))
    check("帧率写进主头", abs(info["fps"] - 5.0) < 1e-6, str(info["fps"]))
    check("avih 的总帧数与实际一致", info["frames"] == len(frames),
          str(info["frames"]))
    check("只有一路视频流", info["streams"] == 1, str(info["streams"]))
    check("声明了索引", info["has_index"])
    check("索引条数等于帧数", info["index_entries"] == len(frames),
          str(info["index_entries"]))
    check("movi 里的 JPEG 块数等于帧数",
          info["jpeg_chunks"] == len(frames), str(info["jpeg_chunks"]))
    check("默认编码为 MJPG（偶数尺寸可插入 PowerPoint）",
          info["codec"] == "MJPG")
    import os as _os
    _p_mj = _os.path.join(tmp, "mjpg.avi")
    sv.write_avi(_p_mj, frames, fps=5.0, codec="mjpg")
    _pr_mj = sv.probe_avi(_p_mj)
    check("mjpg 选项仍可用（ImageJ/VLC 口径）",
          _pr_mj["codec"] == "MJPG" and _pr_mj["frames"] == len(frames))
    _odd = [np.zeros((61, 97, 3), np.uint8) for _ in range(3)]
    _p_odd = _os.path.join(tmp, "odd.avi")
    sv.write_avi(_p_odd, _odd, fps=2.0)
    _pr_odd = sv.probe_avi(_p_odd)
    check("奇数宽高自动补齐为偶数（PowerPoint 要求）",
          _pr_odd["width"] == 98 and _pr_odd["height"] == 62
          and _pr_odd["frames"] == 3)
    check("RIFF 尺寸字段与文件长度自洽", info["riff_size_matches"])

    # ---- a stricter reader, when one is available ------------------------
    try:
        import cv2
    except ImportError:
        print("  skip 用 OpenCV 反读（本机没有 cv2）")
    else:
        cap = cv2.VideoCapture(path)
        check("OpenCV 能打开", cap.isOpened())
        check("OpenCV 报告的帧数一致",
              int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames))
        centres = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            xs = np.nonzero(img[:, :, 1] > 150)[1]
            centres.append(float(xs.mean()) if len(xs) else -1.0)
        cap.release()
        check("逐帧解码出同样多的帧", len(centres) == len(frames),
              str(len(centres)))
        check("帧顺序正确（方块一路向右）",
              all(b > a for a, b in zip(centres, centres[1:])),
              str(centres))

    # ---- grayscale and RGBA input ---------------------------------------
    grey = [np.full((32, 48), v, np.uint8) for v in (0, 80, 160, 240)]
    p2 = os.path.join(tmp, "grey.avi")
    sv.write_avi(p2, grey, fps=2.0)
    check("灰度帧可写（扩成三通道）", sv.probe_avi(p2)["frames"] == 4)
    rgba = [np.dstack([f, np.full(f.shape[:2], 255, np.uint8)])
            for f in moving_square(3, 40, 40)]
    p3 = os.path.join(tmp, "rgba.avi")
    sv.write_avi(p3, rgba, fps=5.0)
    check("RGBA 帧丢掉 alpha 后可写", sv.probe_avi(p3)["frames"] == 3)

    # ---- refusals --------------------------------------------------------
    for bad, label in (([], "空帧序列"),):
        try:
            sv.write_avi(os.path.join(tmp, "bad.avi"), bad)
        except ValueError:
            print(f"  ok  {label}被拒绝")
        else:
            raise AssertionError(f"{label}应当报错")
    try:
        sv.write_avi(os.path.join(tmp, "bad2.avi"),
                     [np.zeros((10, 10, 3), np.uint8),
                      np.zeros((12, 10, 3), np.uint8)])
    except ValueError:
        print("  ok  中途换尺寸被拒绝（而不是写出坏文件）")
    else:
        raise AssertionError("尺寸不一致应当报错")
    try:
        sv.AviWriter(os.path.join(tmp, "bad3.avi"), 16, 16, fps=0)
    except ValueError:
        print("  ok  帧率 0 被拒绝")
    else:
        raise AssertionError("帧率 0 应当报错")

    # ---- the preview's display range ------------------------------------
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("  skip 预览显示范围（没有 PySide6）")
        print("\n视频导出: 全部通过")
        return
    # the reference has to be held: a garbage-collected QApplication takes the
    # widgets with it, so this is not a spare variable
    app = QApplication.instance() or QApplication([])
    check("Qt 应用已就绪", app is not None)
    from PIL import Image
    import safi_config as cfg
    import safi_io as sio
    from safi_qt.dialogs.detection_preview import DetectionPreviewDialog

    movie = os.path.join(tmp, "movie")
    os.makedirs(movie, exist_ok=True)
    yy, xx = np.mgrid[0:64, 0:64]
    for i in range(16):
        # each frame brighter than the last: an autoscaling display would
        # look identical frame to frame and hide the real change
        img = np.random.default_rng(i).normal(500 + i * 40, 8, (64, 64))
        for (r, c) in ((20, 20), (44, 44)):
            img = img + 2500 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2)
                                      / (2 * 1.6 ** 2))
        Image.fromarray(np.clip(img, 0, 65535).astype(np.uint16)).save(
            os.path.join(movie, f"t{i + 1:06d}.tif"))

    conf = dict(cfg.DEFAULTS)
    # ts_input=insitu means the TS preview needs a full background window
    # either side, so a 16-frame fixture has to shrink it -- the same
    # arithmetic the dialog applies to a real movie (raw is the shipped
    # default since D-020, so insitu is set explicitly here)
    conf.update(engine="thunderstorm", bkg_back=3, bkg_fwd=3,
                ts_input="insitu")
    src_obj = sio.open_source(movie)
    dlg = DetectionPreviewDialog(None, src_obj, 0, "thunderstorm", conf, "bc")
    check("insitu 输入下预览区间让出了背景窗口",
          (dlg.lo_ok, dlg.hi_ok) == (3, 13), f"{(dlg.lo_ok, dlg.hi_ok)}")

    # ts_input=raw analyses the frame as it is, so every frame is previewable
    raw_conf = dict(conf)
    raw_conf["ts_input"] = "raw"
    raw_dlg = DetectionPreviewDialog(None, src_obj, 0, "thunderstorm",
                                     raw_conf, "bc-raw")
    check("raw 输入下整部影片都可预览",
          (raw_dlg.lo_ok, raw_dlg.hi_ok) == (0, 16),
          f"{(raw_dlg.lo_ok, raw_dlg.hi_ok)}")
    check("raw 预览看到的是未扣背景的帧",
          raw_dlg._corrected_frame(0).mean()
          > dlg._corrected_frame(dlg.frame_idx).mean() + 100.0)
    check("首帧就定下显示范围", dlg.vmin is not None and dlg.vmax is not None)
    check("下限小于上限", dlg.vmin < dlg.vmax, f"{dlg.vmin} {dlg.vmax}")
    first = (dlg.vmin, dlg.vmax)
    dlg._load_frame(12)
    check("翻帧不重算显示范围（ImageJ 的行为）",
          (dlg.vmin, dlg.vmax) == first, f"{(dlg.vmin, dlg.vmax)} vs {first}")
    dlg.auto_range()
    check("自动按当前帧重新取分位数", (dlg.vmin, dlg.vmax) != first)
    auto = (dlg.vmin, dlg.vmax)
    dlg.full_range()
    check("全范围比自动更宽",
          dlg.vmin <= auto[0] and dlg.vmax >= auto[1],
          f"{(dlg.vmin, dlg.vmax)} vs {auto}")
    check("全范围就是当前帧的最小/最大值",
          abs(dlg.vmin - dlg.current_frame_data.min()) < 1e-9
          and abs(dlg.vmax - dlg.current_frame_data.max()) < 1e-9)
    dlg.slider_min.setValue(300)
    dlg.slider_max.setValue(700)
    check("拖动滑块改变范围", dlg.vmin < dlg.vmax)
    lo_before = dlg.vmin
    dlg.slider_max.setValue(100)          # drag max below min
    check("上限拖到下限以下时不允许交叉", dlg.vmax > dlg.vmin,
          f"{dlg.vmin} {dlg.vmax}")
    check("下限不被上限的拖动改掉", abs(dlg.vmin - lo_before) < 1e-9)

    # markers hidden: the exported frame carries no marker overlay at all
    for _i in range(dlg.lo_ok, min(dlg.hi_ok, dlg.lo_ok + 8)):
        if _i not in dlg.cache:
            dlg._load_frame(_i)
    _ev = next((i for i, (c, f, p) in dlg.cache.items() if len(f[0]) > 0),
               None)
    check("缓存中找到带事件的帧用于标记检验", _ev is not None)
    _on = np.asarray(dlg._native_frame(_ev))
    check("标记开启时原生导出帧带红色检测标记",
          ((_on[:, :, 0] == 255) & (_on[:, :, 1] == 70)
           & (_on[:, :, 2] == 70)).any())
    dlg.chk_markers.setChecked(False)
    _off = np.asarray(dlg._native_frame(_ev))
    _red = ((_off[:, :, 0] == 255) & (_off[:, :, 1] == 70)
            & (_off[:, :, 2] == 70))
    _cyan = ((_off[:, :, 0] == 0) & (_off[:, :, 1] == 225)
             & (_off[:, :, 2] == 225))
    check("标记隐藏时原生导出帧没有任何标记色",
          not _red.any() and not _cyan.any())
    dlg.chk_markers.setChecked(True)

    # the export buttons exist and are one per format, not a hidden dropdown
    check("GIF 与 AVI 各有一个按钮",
          "GIF" in dlg.btn_gif.text() and "AVI" in dlg.btn_avi.text(),
          f"{dlg.btn_gif.text()} / {dlg.btn_avi.text()}")
    check("旧的格式下拉已移除", not hasattr(dlg, "combo_fmt"))

    # frames inside the analysable range
    out_avi = os.path.join(tmp, "preview.avi")
    dlg._render_and_write(list(range(dlg.lo_ok, dlg.lo_ok + 5)),
                          out_avi, "AVI")
    check("预览导出的 AVI 有效", os.path.isfile(out_avi)
          and sv.probe_avi(out_avi)["frames"] == 5,
          f"exists={os.path.isfile(out_avi)} "
          f"probe={sv.probe_avi(out_avi) if os.path.isfile(out_avi) else None}")
    pr_native = sv.probe_avi(out_avi)
    check("原始像素模式导出影片原生分辨率（无图表边框）",
          (pr_native["width"], pr_native["height"]) == (64, 64),
          f"{pr_native['width']}x{pr_native['height']}")
    check("默认导出帧率为 5 fps", abs(pr_native["fps"] - 5.0) < 1e-6,
          f"{pr_native['fps']}")
    dlg.spin_fps.setValue(50.0)
    out_fast = os.path.join(tmp, "preview_50fps.avi")
    dlg._render_and_write(list(range(dlg.lo_ok, dlg.lo_ok + 3)),
                          out_fast, "AVI")
    pr_fast = sv.probe_avi(out_fast)
    check("播放速度可设定（50 fps 写进 AVI 头）",
          abs(pr_fast["fps"] - 50.0) < 1e-6 and pr_fast["frames"] == 3,
          f"fps={pr_fast['fps']} frames={pr_fast['frames']}")
    dlg.spin_fps.setValue(1000.0 / 200)      # restore the default for the rest
    check("导出对话框默认路径落在数据文件夹",
          os.path.dirname(dlg._default_export_path(3, 7, 1, "avi"))
          == os.path.dirname(dlg.src.paths[0]),
          dlg._default_export_path(3, 7, 1, "avi"))
    dlg.chk_native.setChecked(False)
    out_fig = os.path.join(tmp, "fig_mode.avi")
    dlg._render_and_write(list(range(0, 5)), out_fig, "AVI")
    check("图表模式导出含标题图例（更宽）",
          sv.probe_avi(out_fig)["width"] > 64)
    dlg.chk_native.setChecked(True)

    # frames outside it must be refused, not silently mis-indexed. Before this
    # guard, frame 0 with a 3-frame window asked _raw_window for [-3, 4), which
    # sliced the cached stack from the end and returned an empty array; the
    # export then raised inside its own try block and popped a modal dialog.
    try:
        dlg._render_and_write([0, 1, 2], os.path.join(tmp, "bad.avi"), "AVI")
    except ValueError:
        print("  ok  可分析区间外的帧被拒绝（而不是负索引取空）")
    else:
        raise AssertionError("区间外的帧应当报错")
    try:
        dlg._raw_window(-3, 4)
    except ValueError:
        print("  ok  _raw_window 拒绝负起点")
    else:
        raise AssertionError("负起点应当报错")
    try:
        dlg._corrected_frame(0)
    except ValueError:
        print("  ok  _corrected_frame 拒绝区间外的帧")
    else:
        raise AssertionError("区间外的帧应当报错")
    # the file still *mentions* cv2 in the comment explaining why it is gone,
    # so look for the import statement itself
    preview_src = open(os.path.join(CODE, "safi_qt", "dialogs",
                                    "detection_preview.py"),
                       encoding="utf-8").read()
    check("预览不再 import cv2", "import cv2" not in preview_src)
    check("预览用 safi_video 写 AVI", "import safi_video" in preview_src)

    print("\n视频导出与显示范围: 全部通过")


if __name__ == "__main__":
    main()
