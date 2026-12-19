"""The 2c preview shows what 2c saves, writes nothing, and drives from the panel.

2026-10-22: 2c is a batch step, slow to iterate on a filter with (rz50: 1.5 M
detections). The 事件筛选 page's preview window runs one 2c pass in a worker
process (step3_preview.py) that keeps the 2a product and its burst linking
in memory. Checked here on a synthetic movie that 2a and 2c really ran on:

* the worker's Fig.1 and Fig.2 are pixel for pixel the PNGs 2c saved, and
  its counts are those of 2c's products; so is the density Fig.2 (D-037),
  drawn only when asked for -- the window asks while its page is shown;
* an edit refilters without linking again, a bad request leaves the worker
  serving, and no file is created or changed while it runs;
* the window, offscreen: first picture, an edit, 「应用到面板」 writing back
  only what changed, and the worker gone once it closes.
"""
from __future__ import annotations

import base64
import glob
import io
import json
import os
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import safi_config as cfg  # noqa: E402
import test_analysis_roi_end_to_end as roi_test  # noqa: E402

count = 0
DATASET = "Cy5_1nM"


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def snapshot(root):
    """Every file below ``root`` with its size and mtime."""
    out = {}
    for path in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if os.path.isfile(path):
            stat = os.stat(path)
            out[path] = (stat.st_size, stat.st_mtime_ns)
    return out


def pixels(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))


def yellow_pixels(data):
    """How many pixels of a PNG are the ROI outline's yellow."""
    rgb = pixels(data)[:, :, :3].astype(int)
    return int(((rgb[:, :, 0] > 200) & (rgb[:, :, 1] > 200)
                & (rgb[:, :, 2] < 80)).sum())


def same_picture(png_bytes, path):
    with open(path, "rb") as stream:
        saved = pixels(stream.read())
    shown = pixels(png_bytes)
    return saved.shape == shown.shape and np.array_equal(saved, shown)


class Worker:
    """step3_preview.py driven the way the window drives it."""

    def __init__(self, settings):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("SAFI_CONFIG", None)
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "step3_preview.py"], cwd=CODE, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8")
        # the settings go first, over stdin -- no file, as the window does it
        self.proc.stdin.write(json.dumps({"event": "config",
                                          "values": settings}) + "\n")
        self.proc.stdin.flush()
        self.ready = json.loads(self.proc.stdout.readline())
        self.statuses = []

    def ask(self, request):
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        while True:
            reply = json.loads(self.proc.stdout.readline())
            if reply.get("event") != "status":
                return reply
            self.statuses.append(reply["text"])

    def quit(self):
        self.proc.stdin.write('{"event": "quit"}\n')
        self.proc.stdin.flush()
        code = self.proc.wait(timeout=60)
        self.proc.stdout.close()
        self.proc.stderr.close()
        return code


def main():
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, DATASET)
        os.makedirs(source)
        roi_test.movie(source)
        settings = dict(cfg.DEFAULTS)
        settings.update(
            src=tmp, out=os.path.join(tmp, "output"), datasets=[DATASET],
            dataset_paths=f"{DATASET}={DATASET}", signal=DATASET, control="",
            fluorophores=["Cy5"], active_fluorophore="Cy5", concentrations=[1.0],
            start=1, stop=15, bkg_back=1, bkg_fwd=1, use_drift=False, workers=1,
            chunk_auto=False, chunk=20, k=4.0, show_figs=False,
            log_frames=False, engine="matlab", auto_matlab_fig=False,
            use_recon=False,
            # the synthetic spots localise to a few nm; the shipped 25 nm
            # floor would leave flt_new empty and Fig.1 undrawn
            err_min=0.0)
        config = os.path.join(tmp, "config.json")
        with open(config, "w", encoding="utf-8") as stream:
            json.dump(settings, stream)
        for script in ("step3a_detect.py", "step3c_filter.py"):
            run = roi_test.run(script, config)
            check(f"{script} 正常结束", run.returncode == 0,
                  run.stdout[-1500:] + run.stderr[-1500:])

        import scipy.io as sio
        saved_fig1 = os.path.join(source, f"Fig.1_all_{DATASET}_th4.png")
        saved_fig2 = glob.glob(os.path.join(
            source, f"Fig.2_Par_events_overlay_{DATASET}_sgm100_th4_mask*.png"))
        saved_density = glob.glob(os.path.join(
            source, f"Fig.2_Par_events_density_{DATASET}_sgm100_th4_mask*.png"))
        table = sio.loadmat(os.path.join(
            source, f"events_{DATASET}_th4_MATLAB", "flt_new_sgm100_th4.mat"))["flt_new"]
        n_flt_new = int(np.asarray(table).reshape(-1, 22).shape[0])
        import safi_mat
        with safi_mat.load(os.path.join(source, f"events_{DATASET}_th4.mat")) as product:
            n_fitted = int(len(product["events_fitted"]))
            n_passed = int(np.asarray(product["filter_pass"]).sum())
        check("2c 产物齐全（规范名图 1、图 2、flt_new）",
              os.path.isfile(saved_fig1) and len(saved_fig2) == 1 and n_flt_new > 0,
              f"{saved_fig1} {saved_fig2} {n_flt_new}")
        check("2c 同时保存图 2 密度版，文件名带同一个 mask 指纹",
              len(saved_density) == 1 and saved_density[0].rsplit("_mask", 1)[1]
              == saved_fig2[0].rsplit("_mask", 1)[1], str(saved_density))

        # ---------------------------------------------------------- worker
        before = snapshot(tmp)
        worker = Worker(settings)
        check("就绪消息列出 2a 已有的阈值",
              worker.ready == {"event": "ready",
                               "datasets": {DATASET: {"thresholds": [4.0]}}},
              str(worker.ready))
        values = {key: settings[key] for key in (
            *cfg.FILTER_INPUTS, "fit_max", "fig2_marker_size", "fig2_mask_brightness",
            "fig2_mask_contrast", "delta_nm", "step_size1", "step_pixel_size")}
        request = {"id": 1, "dataset": DATASET, "k": 4.0, "row": -1, "dpi": 144,
                   "values": values}
        reply = worker.ask(request)
        check("首个请求成功", reply.get("ok") and reply.get("id") == 1,
              str(reply.get("error")))
        stats = reply["stats"]
        check("计数与 2c 产物一致（拟合 / 过筛 / flt_new）",
              (stats["fitted"], stats["passed"], stats["flt_new"])
              == (n_fitted, n_passed, n_flt_new),
              f"{stats} vs {(n_fitted, n_passed, n_flt_new)}")
        check("首个请求连接了 burst", stats["linked"] is True)
        check("图 1 与 2c 保存的规范名图 1 逐像素相同",
              same_picture(base64.b64decode(reply["fig1"]), saved_fig1))
        check("图 2 与 2c 保存的图 2 逐像素相同",
              same_picture(base64.b64decode(reply["fig2"]), saved_fig2[0]))
        bigger = worker.ask(dict(request, id=30,
                                 values=dict(values, fig2_marker_size=6.0)))
        check("图 2 点大小只改图 2：图 1、密度版与计数不变",
              bigger.get("ok") and bigger["fig1"] == reply["fig1"]
              and bigger["fig2"] != reply["fig2"]
              and bigger["fig2_density"] == reply["fig2_density"]
              and bigger["stats"]["flt_new"] == stats["flt_new"],
              str(bigger.get("error")))
        # this movie's mask.tif is one flat grey: no rods to brighten (D-045)
        bright = worker.ask(dict(request, id=33, values=dict(
            values, fig2_mask_brightness=2.0, fig2_mask_contrast=3.0)))
        check("预览可改图 2 底图亮度、对比度；平的 mask 不受影响，图 1 与计数不变",
              bright.get("ok") and bright["fig1"] == reply["fig1"]
              and bright["fig2"] == reply["fig2"]
              and bright["stats"]["flt_new"] == stats["flt_new"],
              str(bright.get("error")))
        import safi_fig2_density
        sharp = worker.ask(dict(request, id=31, dpi=safi_fig2_density.DPI, density=True))
        check("密度版与 2c 保存的逐像素相同（同为 300 dpi）",
              sharp.get("ok") and same_picture(base64.b64decode(sharp["fig2_density"]),
                                               saved_density[0]),
              str(sharp.get("error")))
        lean = worker.ask(dict(request, id=32, density=False))
        check("请求不要密度版时不画它（null，不是空串）",
              lean.get("ok") and lean["fig2_density"] is None and lean["fig2"]
              and lean["stats"]["seconds"]["fig2_density"] < 0.05,
              str(lean.get("error") or lean["stats"]["seconds"]))
        # the window asks for the figures themselves (D-055): .pyzw archives
        # that redraw, at the dpi 1c saves with, to exactly 1c's PNGs
        import safi_live_figure as live
        from safi_qt.dialogs import filter_preview as FP_save
        sent = worker.ask(dict(request, id=34, live=True, density=True))
        figures = {key: base64.b64decode(sent.get(key) or "")
                   for key in ("fig1", "fig2", "fig2_density")}
        check("live 请求发来可缩放的图（.pyzw），不是 PNG",
              sent.get("ok") and all(live.is_archive(data) for data in figures.values()),
              str(sent.get("error")))
        for key, saved, label in (("fig1", saved_fig1, "图 1"),
                                  ("fig2", saved_fig2[0], "图 2"),
                                  ("fig2_density", saved_density[0], "密度版")):
            target = os.path.join(tmp, f"live_{key}.png")
            FP_save.save_figure_bytes(figures[key], target)
            with open(target, "rb") as stream:
                drawn = stream.read()
            os.remove(target)
            check(f"可缩放的{label}按 1c 的 dpi 重画，与 1c 存的 PNG 逐像素相同",
                  same_picture(drawn, saved))

        edited = dict(request, id=2,
                      values=dict(values, sigma_max=float(values["sigma_max"]) - 1))
        reply = worker.ask(edited)
        check("改筛选参数后复用 burst 连接", reply.get("ok")
              and reply["stats"]["linked"] is False
              and reply["stats"]["sigma_hi"] == float(values["sigma_max"]) - 1,
              str(reply.get("stats") or reply.get("error")))
        reply = worker.ask(dict(request, id=3,
                                values=dict(values, delta_nm=150.0)))
        check("改 Delta 后重新连接", reply.get("ok") and reply["stats"]["linked"],
              str(reply.get("stats") or reply.get("error")))
        reply = worker.ask(dict(request, id=4, row=7))
        check("坏请求返回错误而不是退出",
              reply.get("ok") is False and "sgm_flt" in reply.get("error", ""),
              str(reply))
        reply = worker.ask(dict(request, id=5, k=9.0))
        check("2a 没有的阈值说明现有哪些", reply.get("ok") is False
              and "th4" in reply.get("error", ""), str(reply))
        reply = worker.ask(dict(request, id=6, row=0))
        check("出错之后照常服务（sgm0 遍）", reply.get("ok")
              and reply["stats"]["sigma_lo"] == [0.0, 0.0],
              str(reply.get("error")))
        check("全图预览的图 2 没有 ROI 轮廓",
              yellow_pixels(base64.b64decode(reply["fig2"])) == 0)
        check("退出码 0", worker.quit() == 0)

        # analysis ROIs drawn after a whole-field 2a: the preview cuts each ROI
        # out of it, one ROI per pass, as 2c does (D-027)
        roi_settings = dict(settings, mask_whole_im=False,
                            analysis_rois_by_dataset={DATASET: roi_test.ROIS})
        before = snapshot(tmp)
        worker = Worker(roi_settings)
        check("ROI 开启时仍找到全图 2a 的阈值",
              worker.ready["datasets"][DATASET]["thresholds"] == [4.0],
              str(worker.ready))
        fitted, areas = {}, {}
        for index in (1, 2):
            reply = worker.ask(dict(request, id=10 + index, values=dict(
                values, analysis_roi_index=index)))
            ok = reply.get("ok")
            fitted[index] = reply["stats"]["fitted"] if ok else -1
            areas[index] = reply["stats"].get("area_um2") if ok else None
            check(f"第 {index} 个 ROI 从全图 2a 提取并画出轮廓",
                  ok and reply["stats"]["roi_source"] == "2c"
                  and 0 < fitted[index] < n_fitted
                  and yellow_pixels(base64.b64decode(reply["fig2"])) > 0,
                  str(reply.get("stats") or reply.get("error")))
        check("两个 ROI 各自的事件合起来少于全图（ROI 外的斑点不在内）",
              fitted[1] + fitted[2] < n_fitted, f"{fitted} vs {n_fitted}")
        # D-057: another ROI is cut from the whole-field 1a kept in memory
        loads = [text for text in worker.statuses if text.startswith("载入")]
        check("换 ROI 不重读 1a 产物（整幅只读一次）", len(loads) == 1, str(loads))
        import safi_detect
        um2 = (float(settings["pixel_nm"]) / 1000.0) ** 2
        check("ROI 面积按 1c 切 ROI 的像元算（旋转的 ROI B 也是）",
              all(abs(areas[i] - safi_detect.analysis_region(
                  (64, 64), [roi_test.ROIS[i - 1]]).sum() * um2) < 1e-9 for i in (1, 2)),
              str(areas))
        whole = worker.ask(dict(request, id=13, values=dict(values, mask_whole_im=True)))
        check("全图的面积是整幅，flt_new 密度 = 个数 / 面积",
              whole.get("ok") and abs(whole["stats"]["area_um2"] - 64 * 64 * um2) < 1e-9
              and abs(whole["stats"]["density"] * whole["stats"]["area_um2"]
                      - whole["stats"]["flt_new"]) < 1e-6
              and len([t for t in worker.statuses if t.startswith("载入")]) == 1,
              str(whole.get("stats") or whole.get("error")))
        check("ROI 预览的进程正常退出", worker.quit() == 0)
        check("预览期间没有新建或改动任何文件", snapshot(tmp) == before)

        # no mask: every figure, Fig.2 over a blank field as 2c draws it when
        # the operator goes without one (D-039) -- and nothing made up
        mask = os.path.join(source, "mask.tif")
        os.replace(mask, mask + ".away")
        try:
            worker = Worker(settings)
            reply = worker.ask(dict(request, id=20))
            check("没有 mask 时照出图 1、图 2 和密度版（空白底），并说明",
                  reply.get("ok") and reply["fig1"] and reply["fig2"]
                  and reply["fig2_density"]
                  and "没有光学参考图" in reply["stats"]["mask_note"]
                  and "空白底" in reply["stats"]["mask_note"],
                  str(reply.get("error") or reply.get("stats", {}).get("mask_note")))
            check("没有 mask 时预览也不生成任何文件",
                  not os.path.exists(mask) and worker.quit() == 0)
            # one that cannot be used: no Fig.2 and the reason, as 2c refuses it
            Image.fromarray(np.zeros((8, 8), np.uint8)).save(mask)
            worker = Worker(settings)
            reply = worker.ask(dict(request, id=21))
            check("mask 尺寸不对时照出图 1、不出图 2 和密度版，并说明原因",
                  reply.get("ok") and reply["fig1"] and not reply["fig2"]
                  and reply["fig2_density"] == ""
                  and "尺寸" in reply["stats"]["mask_note"],
                  str(reply.get("error") or reply.get("stats", {}).get("mask_note")))
            check("该预览进程正常退出", worker.quit() == 0)
        finally:
            os.replace(mask + ".away", mask)

        # ----------------------------------------------------------- window
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        from safi_qt import model as M
        from safi_qt.dialogs import filter_preview as FP
        values_ok, bad = FP.coerce({"sigma_max": "inf", "use_sigma": "1",
                                    "frame_n_max": "12", "sgm_flt": "0,0;x"})
        check("coerce 按默认值类型转换并指出坏字段",
              values_ok == {"sigma_max": float("inf"), "use_sigma": True,
                            "frame_n_max": 12, "sgm_flt": "0,0;x"}
              and bad == ["sgm_flt"], f"{values_ok} {bad}")

        model = M.Model()
        model.apply(settings)
        dialog = FP.FilterPreviewDialog(model)
        dialog.show()

        def wait(condition, label, timeout=120):
            started = time.monotonic()
            while not condition():
                app.processEvents()
                time.sleep(0.02)
                if time.monotonic() - started > timeout:
                    raise AssertionError(f"{label}: 超时；状态 {dialog.status.text()}")

        def idle():
            return (dialog.ready and dialog.inflight is None and not dialog.dirty
                    and not dialog.debounce.isActive())

        wait(lambda: dialog.request_id >= 1 and idle(), "首张图")
        check("窗口拿到首张图与统计（可缩放的图）",
              dialog.live["fig1"].figure is not None
              and dialog.live["fig2"].figure is not None
              and f"flt_new {n_flt_new:,}" in dialog.stats.text(),
              dialog.stats.text())
        # zoom Fig.2, edit a filter value: the redrawn figure keeps the zoom
        page = dialog.live["fig2"]
        axes = page.figure.axes[0]
        home = (axes.get_xlim(), axes.get_ylim())
        page.zoom_about(axes, axes.bbox.x0 + axes.bbox.width / 3,
                        axes.bbox.y0 + axes.bbox.height / 3, 4.0)
        zoomed = (axes.get_xlim(), axes.get_ylim())
        sent = dialog.request_id
        dialog.vars["sigma_max"].set("990")
        wait(lambda: dialog.request_id > sent and idle(), "缩放后编辑")
        kept = dialog.live["fig2"].figure.axes[0]
        check("改参数重画后，图 2 保持缩放（还原仍回到整幅）",
              kept is not axes
              and np.allclose(kept.get_xlim(), zoomed[0])
              and np.allclose(kept.get_ylim(), zoomed[1])
              and not np.allclose(zoomed[0], home[0]),
              f"{home} -> {zoomed} -> {(kept.get_xlim(), kept.get_ylim())}")
        dialog.live["fig2"].toolbar.home()
        app.processEvents()
        check("还原回到整幅图 2",
              np.allclose(kept.get_xlim(), home[0]) and np.allclose(kept.get_ylim(), home[1]))
        dialog.vars["sigma_max"].set(dialog.initial["sigma_max"])
        wait(lambda: idle(), "恢复 sigma_max")
        check("阈值与筛选遍取自 2a 产物与 sgm_flt（默认规范名那一遍）",
              dialog.k_box.currentData() == 4.0
              and dialog.row_box.currentData() == dialog.row_box.count() - 1)
        sent = dialog.request_id
        dialog.vars["sigma_max"].set("700")
        dialog.vars["sigma_max"].set("650")
        wait(lambda: dialog.request_id > sent and idle(), "编辑之后")
        check("连续编辑合并成一次刷新", dialog.request_id == sent + 1,
              f"{dialog.request_id - sent} 次")
        dialog.vars["err_max"].set("abc")
        wait(lambda: not dialog.debounce.isActive(), "去抖")
        app.processEvents()
        check("格式错误的字段标红且不发送",
              dialog.request_id == sent + 1
              and dialog.fields["err_max"].property("invalid") == "true")
        dialog.vars["err_max"].set(dialog.initial["err_max"])
        wait(lambda: idle(), "恢复字段")
        check("密度页没打开时不画密度版",
              dialog.density_stale and dialog.live["fig2d"].figure is None
              and dialog.live["fig2d"].picture.text() == FP.DENSITY_LATER)
        sent = dialog.request_id
        dialog.fig2d_radio.setChecked(True)
        wait(lambda: dialog.request_id > sent and idle(), "切到密度页")
        check("切到图 2 密度页时补画一次",
              dialog.request_id == sent + 1 and not dialog.density_stale
              and dialog.live["fig2d"].figure is not None, dialog.status.text())
        target = os.path.join(tmp, "preview_density.pyzw")
        FP.save_figure_bytes(dialog.figures["fig2d"], target)
        check("「另存当前图」可存成 .pyzw，读回是同一张密度版",
              live.read_info(target)["dpi"] == float(safi_fig2_density.DPI)
              and live.read_pyzw(target)[0] is not None)
        os.remove(target)
        dialog.fig1_radio.setChecked(True)
        dialog._apply()
        check("应用到面板只写回改过的字段",
              dialog.applied and dialog.changed == ["sigma_max"]
              and model.get("sigma_max") == "650", f"{dialog.changed}")
        check("关闭窗口后预览进程结束", dialog.proc is None)

        model = M.Model()
        model.apply(roi_settings)
        dialog = FP.FilterPreviewDialog(model)
        dialog.show()
        wait(lambda: dialog.request_id >= 1 and idle(), "ROI 首张图")
        check("ROI 开启时窗口给出「全图」和逐个 ROI，先看第 1 个，并注明从全图 1a 提取",
              dialog.roi_count == 2 and dialog.roi_box.count() == 3
              and dialog.roi_box.currentData() == 1
              and "ROI 由全图 1a 按峰值像素提取" in dialog.stats.text()
              and "ROI面积" in dialog.stats.text(),
              f"{dialog.roi_count} {dialog.stats.text()}")
        sent = dialog.request_id
        dialog.roi_box.setCurrentIndex(2)
        wait(lambda: dialog.request_id > sent and idle(), "第 2 个 ROI")
        check("切换 ROI 立即重算", dialog.request_id == sent + 1)
        dialog.reject()
        check("关闭（不应用）不写回", not dialog.applied and dialog.proc is None)

        # D-057: draw a rotatable ROI on the preview's Fig.2, preview it, apply it
        model = M.Model()
        model.apply(settings)
        dialog = FP.FilterPreviewDialog(model)
        dialog.show()
        wait(lambda: dialog.request_id >= 1 and idle(), "画 ROI 用的首张图")
        check("全图分析时 ROI 选择只有「全图」，不显示",
              dialog.roi_box.count() == 1 and dialog.roi_box.isHidden())
        dialog.roi_button.setChecked(True)
        wait(lambda: idle(), "打开画 ROI")
        page = dialog.live["fig2"]
        app.processEvents()
        page.canvas.draw()
        check("「画 ROI」切到图 2、全图，工具在编辑",
              dialog.fig2_radio.isChecked() and dialog.roi_box.currentData() == 0
              and dialog.roi_tools["fig2"].editing and dialog.roi_tools["fig2"].ax is not None)
        from matplotlib.backend_bases import MouseEvent
        canvas, axes = page.canvas, page.figure.axes[0]

        def at(row, col):
            x, y = axes.transData.transform((col + 1.0, row + 1.0))
            return int(round(x)), int(round(y))

        for name, (x, y) in (("button_press_event", at(12, 12)),
                             ("motion_notify_event", at(20, 20)),
                             ("motion_notify_event", at(28, 28)),
                             ("button_release_event", at(28, 28))):
            canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=1))
        drawn = dialog.roi_lists[DATASET]
        check("在预览的图 2 上拖出 ROI（相机像元，约 16×16）",
              len(drawn) == 1 and dialog.roi_box.count() == 2
              and abs(drawn[0]["width_px"] - 16) < 1.5 and abs(drawn[0]["height_px"] - 16) < 1.5,
              str(drawn))
        sent = dialog.request_id
        dialog.roi_button.setChecked(False)
        wait(lambda: dialog.request_id > sent and idle(), "按画的 ROI 预览")
        check("画完按选中的 ROI 预览：从全图 1a 提取，给出 ROI 面积与密度",
              dialog.roi_box.currentData() == 1
              and "ROI 由全图 1a 按峰值像素提取" in dialog.stats.text()
              and "ROI面积" in dialog.stats.text(), dialog.stats.text())
        dialog._ask_roi_scope = lambda names: "batch"
        dialog._apply()
        written = json.loads(model.get("analysis_rois_by_dataset") or "{}")
        check("应用到面板：ROI 写进本批默认，打开分析区域",
              dialog.applied and "analysis_rois_by_dataset" in dialog.changed
              and written.get(cfg.BATCH_ROI_KEY) == drawn
              and model.get("mask_whole_im") == "0" and dialog.proc is None,
              f"{dialog.changed} {written}")

    print(f"\n2c 筛选预览: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
