"""2c's Fig.2 mask: found in the movie folder or chosen by hand, never made up.

2026-10-25 (D-035, operator's request): 2c no longer averages the first 100
frames into a mask.tif when a movie folder has none. The mask is the image
chosen on the data page, else mask.tif / mask.tiff / mask.png in the movie
folder -- the names MATLAB s3 reads, in its order. With neither, 2c itself
stops before loading anything. Nothing is ever written into the movie folder.

2026-10-30 (D-039, operator's request): 2c may also run without one. The
panel no longer refuses: it names the datasets that have none and asks; going
on puts them in the run's ``no_mask_datasets``, and 2c draws their Fig.2 over
a blank field, named ``nomask``. A chosen image that cannot be used still
stops the run.

2026-11-05 (D-044, operator's request): the data page's 「一键选择 mask」
picks one image for every dataset. While set it comes first; a scan of
another experiment folder clears it.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import safi_config as cfg  # noqa: E402
import safi_store as store  # noqa: E402
import test_analysis_roi_end_to_end as roi_test  # noqa: E402

count = 0
DATASET = "Cy5_1nM"


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def image(path, shape=(64, 64), value=80):
    Image.fromarray(np.full(shape, value, np.uint8)).save(path)
    return path


def listing(folder):
    return {name: os.path.getsize(os.path.join(folder, name))
            for name in os.listdir(folder)}


def run(script, settings, folder):
    config = os.path.join(folder, "..", f"config_{len(os.listdir(os.path.join(folder, '..')))}.json")
    with open(config, "w", encoding="utf-8") as stream:
        json.dump(settings, stream)
    return roi_test.run(script, os.path.abspath(config))


def main():
    # ------------------------------------------------- where the mask comes from
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "movie")
        os.makedirs(folder)
        one = {"src": tmp, "dataset_paths": "movie=movie", "dataset_masks": {}}
        check("文件夹里没有 mask 时什么也找不到",
              store.reference_image("movie", one) == ("", ""))
        check("缺少时说明缺什么",
              "没有光学参考图" in store.reference_image_problem("movie", one))
        image(os.path.join(folder, "mask.png"))
        check("找到 mask.png", store.reference_image("movie", one)
              == (os.path.join(folder, "mask.png"), "auto"))
        image(os.path.join(folder, "mask.tiff"))
        check("mask.tiff 先于 mask.png（与 MATLAB s3 同序）",
              store.reference_image("movie", one)[0].endswith("mask.tiff"))
        image(os.path.join(folder, "mask.tif"))
        check("mask.tif 最先", store.reference_image("movie", one)[0].endswith("mask.tif"))

        outside = image(os.path.join(tmp, "optical.png"))
        chosen = dict(one, dataset_masks={"movie": outside})
        check("手动选择的优先于文件夹里的",
              store.reference_image("movie", chosen) == (outside, "manual"))
        check("手动选择的文件可用", store.reference_image_problem("movie", chosen) == "")
        gone = dict(one, dataset_masks={"movie": os.path.join(tmp, "nope.png")})
        check("手动选择的文件不存在时说明",
              "不存在" in store.reference_image_problem("movie", gone))
        frame_like = image(os.path.join(folder, "ref.tif"))
        as_frame = dict(one, dataset_masks={"movie": frame_like})
        check("影片文件夹里别名的 tif 会被当成一帧，拒绝",
              "一帧" in store.reference_image_problem("movie", as_frame))
        os.remove(frame_like)
        png_inside = dict(one, dataset_masks={"movie": image(os.path.join(folder, "ref.png"))})
        check("影片文件夹里的 png 不是帧，可以选",
              store.reference_image_problem("movie", png_inside) == "")
        check("尺寸与影片不同时说明",
              "尺寸不同" in store.reference_image_problem("movie", chosen, shape=[32, 40]))
        check("尺寸相同时可用",
              store.reference_image_problem("movie", chosen, shape=[64, 64]) == "")

        # one image for every dataset, the data page's 「一键选择 mask」 (D-044)
        common = image(os.path.join(tmp, "common.png"), value=120)
        everywhere = dict(chosen, global_mask=common)
        check("全局 mask 优先于手动选择和文件夹里的",
              store.reference_image("movie", everywhere) == (common, "global"))
        check("全局 mask 可用", store.reference_image_problem("movie", everywhere) == "")
        check("全局 mask 不存在时说明",
              "全局 mask 不存在" in store.reference_image_problem(
                  "movie", dict(one, global_mask=os.path.join(tmp, "nope.png"))))
        frame_like = image(os.path.join(folder, "ref.tif"))
        check("全局 mask 是影片文件夹里别名的 tif 时同样拒绝",
              "一帧" in store.reference_image_problem("movie", dict(one, global_mask=frame_like)))
        os.remove(frame_like)
        check("全局 mask 尺寸与影片不同时说明",
              "尺寸不同" in store.reference_image_problem("movie", everywhere, shape=[32, 40]))

        # ------------------------------- the panel asks before 2c, D-039
        from PySide6.QtWidgets import QApplication
        QApplication.instance() or QApplication(sys.argv)
        from safi_qt import model as M
        bare = os.path.join(tmp, "bare")
        os.makedirs(bare)
        model = M.Model()
        model.set("src", tmp)
        model.dataset_rows = [{"enabled": True, "name": "bare", "path": "bare",
                               "concentration_nm": 1.0, "role": "sample",
                               "fluorophore": "Cy5", "reference": True,
                               "threshold_k": None, "shape": [64, 64], "mask": ""}]
        model.set("signal", "bare")
        settings = model.collect()
        problems = model.validate(settings, ["step3c_filter.py"])
        check("没有 mask 不再拦下 2c（改为运行时询问）",
              not any("光学参考图" in p or "1c 不会运行" in p for p in problems),
              "\n".join(problems))
        check("运行 2c 时点名没有 mask 的数据集",
              model.datasets_without_mask(settings, ["step3c_filter.py"]) == ["bare"])
        check("不跑 2c 时不问", model.datasets_without_mask(settings, ["step3a_detect.py"]) == [])
        check("表里显示缺少", model.mask_status(model.dataset_rows[0])[:2] == ("⚠ 缺少", "err"))

        # what the prompt answers reaches the run's configs, nothing else
        from types import SimpleNamespace
        from safi_qt import app as A
        saved, written, started, asked, errors = [], [], [], [], []
        model.save = lambda path=None: saved.append(path)     # not the operator's file
        stub = SimpleNamespace(
            model=model, run_page=SimpleNamespace(set_status=lambda *_a: None,
                                                  set_last_run=lambda *_a, **_k: None),
            runner=SimpleNamespace(busy=False, start=lambda *a: started.append(a)),
            shell=SimpleNamespace(console=SimpleNamespace(
                clear=lambda: None, show_log=lambda: None,
                set_running=lambda _on: None, set_status=lambda *_a: None,
                append=lambda *_a: None)),
            _confirm_pixel=lambda: True,
            _confirm_masks=lambda _cfg, _scripts: True,
            _ensure_xcorr_rois=lambda _scripts: True)
        real = M.write_run_config, A.QMessageBox
        M.write_run_config = lambda config, path=None: written.append(config)
        A.QMessageBox = SimpleNamespace(critical=lambda *a: errors.append(a[1:]),
                                        information=lambda *a: errors.append(a[1:]))
        try:
            for answer in (False, True):
                stub._confirm_no_mask = (lambda names, go=answer:
                                         asked.append(list(names)) or go)
                A.MainWindow.run(stub, ["step3c_filter.py"])
        finally:
            M.write_run_config, A.QMessageBox = real
        check("面板运行 2c 前询问，点名数据集", not errors and asked == [["bare"], ["bare"]],
              str(errors or asked))
        check("选「取消」不启动、不写配置", len(started) == 1 and len(written) == 1,
              f"{len(started)} / {len(written)}")
        check("选「不用 mask 运行」：本次运行配置记下该数据集",
              written[0]["no_mask_datasets"] == ["bare"]
              and all(c["no_mask_datasets"] == ["bare"] for c in started[0][6]))
        check("这个选择不进保存的设置", "no_mask_datasets" not in model.document())

        model.dataset_rows[0]["mask"] = os.path.join(tmp, "gone.png")
        settings = model.collect()
        problems = model.validate(settings, ["step3c_filter.py"])
        check("选了但用不了的 mask 仍然拦下 2c",
              any("不存在" in p for p in problems)
              and any("1c 不会运行" in p for p in problems), "\n".join(problems))
        check("选了 mask 就不算没有",
              model.datasets_without_mask(settings, ["step3c_filter.py"]) == [])
        model.dataset_rows[0]["mask"] = outside
        settings = model.collect()
        check("手动选择写进运行配置", settings["dataset_masks"] == {"bare": outside})
        check("手动选择后不再拦", not any("光学参考图" in p for p in
                                     model.validate(settings, ["step3c_filter.py"])))
        check("表里显示手动选择", model.mask_status(model.dataset_rows[0])[:2]
              == ("手动 · optical.png", "ok"))

        # 「一键选择 mask」: one image for every dataset (D-044)
        check("全局 mask 默认没有", model.get("global_mask") == "")
        check("尺寸对的全局 mask 没有问题", model.global_mask_problems(common) == [])
        small = image(os.path.join(tmp, "small.png"), shape=(32, 32))
        check("尺寸不对的全局 mask 点名数据集",
              any(p.startswith("bare") and "尺寸不同" in p
                  for p in model.global_mask_problems(small)))
        model.set("global_mask", common)
        check("表里显示全局", model.mask_status(model.dataset_rows[0])[:2]
              == ("全局 · common.png", "ok"))
        settings = model.collect()
        check("全局 mask 写进运行配置，优先于手动选择",
              settings["global_mask"] == common
              and store.reference_image("bare", settings) == (common, "global"))
        check("全局 mask 进保存的设置", model.document()["global_mask"] == common)
        check("有全局 mask 就不算没有 mask",
              model.datasets_without_mask(settings, ["step3c_filter.py"]) == [])
        model.set("global_mask", os.path.join(tmp, "gone.png"))
        problems = model.validate(model.collect(), ["step3c_filter.py"])
        check("全局 mask 用不了时拦下 1c，并说在哪里改",
              any("全局 mask 不存在" in p for p in problems)
              and any("一键选择 mask" in p for p in problems), "\n".join(problems))
        model.set("global_mask", common)
        check("扫描同一实验目录时保留全局 mask",
              model.keep_global_mask(tmp) == "" and model.get("global_mask") == common)
        elsewhere = os.path.join(tmp, "next_experiment")
        os.makedirs(elsewhere)
        check("扫描别的实验目录时清除全局 mask，并说清除了哪张",
              model.keep_global_mask(elsewhere) == common and model.get("global_mask") == "")
        model.set("fig2_mask_brightness", "0")
        check("图 2 底图亮度不大于 0 时拦下 1c",
              "图 2 底图亮度必须大于 0" in model.validate(model.collect(), ["step3c_filter.py"]))
        check("不跑 1c 时不管图 2 底图亮度",
              "图 2 底图亮度必须大于 0" not in model.validate(model.collect(),
                                                       ["step3a_detect.py"]))
        model.set("fig2_mask_brightness", "1")

        # the buttons; the file dialog opens on the experiment's own mask.tif
        image(os.path.join(tmp, "mask.tif"))
        log, warned, offered = [], [], []
        win = SimpleNamespace(model=model, refresh_datasets=lambda: None,
                              shell=SimpleNamespace(console=SimpleNamespace(append=log.append)))
        real = A.QFileDialog, A.QMessageBox
        A.QMessageBox = SimpleNamespace(warning=lambda *a: warned.append(a[1:]))
        try:
            A.QFileDialog = SimpleNamespace(
                getOpenFileName=lambda *a: offered.append(a[2]) or (small, ""))
            A.MainWindow.choose_global_mask(win)
            check("一键选择时对话框先停在实验目录的 mask.tif",
                  offered == [os.path.join(tmp, "mask.tif")], str(offered))
            check("选了尺寸不对的图：说明原因，全局 mask 不变",
                  len(warned) == 1 and "尺寸不同" in warned[0][1]
                  and model.get("global_mask") == "", str(warned))
            A.QFileDialog = SimpleNamespace(getOpenFileName=lambda *a: (common, ""))
            A.MainWindow.choose_global_mask(win)
            check("一键选好后所有数据集用它，日志写明",
                  model.get("global_mask") == common and "全局 mask：" in log[-1], str(log))
        finally:
            A.QFileDialog, A.QMessageBox = real
        from PySide6.QtWidgets import QLabel, QPushButton
        from safi_qt.dialogs.dataset_editor import DatasetEditor
        from safi_qt.panels.data import DataPage
        page = DataPage(model)
        check("数据页有「一键选择 mask」按钮，写出所选的全局 mask 并可清除",
              any(b.text() == "一键选择 mask…" for b in page.findChildren(QPushButton))
              and not page.global_mask_clear.isHidden()
              and "common.png" in page.global_mask_note.text()
              and page.global_mask_note.toolTip() == common)
        form = DatasetEditor(dict(model.dataset_rows[0]), folder=bare, global_mask=common)
        check("设了全局 mask 时，编辑框提示这里的选择暂不生效",
              any("已设全局 mask" in w.text() for w in form.findChildren(QLabel)))
        A.MainWindow.clear_global_mask(win)
        check("清除全局 mask：回到各自的 mask，日志写明",
              model.get("global_mask") == "" and "已清除全局 mask" in log[-1])
        check("清除后数据页不再显示清除按钮",
              page.global_mask_clear.isHidden() and "未设全局 mask" in page.global_mask_note.text())

        from safi_qt.dialogs.dataset_editor import DatasetEditor
        form = DatasetEditor(dict(model.dataset_rows[0]), folder=bare)
        parsed, error = form.validate()
        check("编辑框保留手动选择", error is None and parsed["mask"] == outside, str(error))
        image(os.path.join(bare, "ref.tif"))
        form.mask.setText(os.path.join(bare, "ref.tif"))
        parsed, error = form.validate()
        check("编辑框拒绝会被当成帧的 tif", parsed is None and "一帧" in error[1], str(error))
        form.mask.setText("")
        parsed, error = form.validate()
        check("清除后为空（回到文件夹里的 mask）", error is None and parsed["mask"] == "")

    # ------------------------------------------------------------ end to end
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, DATASET)
        os.makedirs(source)
        roi_test.movie(source)
        os.remove(os.path.join(source, "mask.tif"))
        settings = dict(cfg.DEFAULTS)
        settings.update(
            src=tmp, out=os.path.join(tmp, "output"), datasets=[DATASET],
            dataset_paths=f"{DATASET}={DATASET}", signal=DATASET, control="",
            fluorophores=["Cy5"], active_fluorophore="Cy5", concentrations=[1.0],
            start=1, stop=15, bkg_back=1, bkg_fwd=1, use_drift=False, workers=1,
            chunk_auto=False, chunk=20, k=4.0, show_figs=False,
            log_frames=False, engine="matlab", auto_matlab_fig=False,
            use_recon=False, dataset_masks={})
        detect = run("step3a_detect.py", settings, source)
        check("2a 不需要 mask", detect.returncode == 0,
              detect.stdout[-1500:] + detect.stderr[-1500:])
        drift_off = run("step3b_drift.py", settings, source)     # use_drift is off here
        check("未启用漂移校正时 1b 跳过、正常退出，不再拦下后面的 1c（D-049）",
              drift_off.returncode == 0 and "1b 跳过" in drift_off.stdout,
              drift_off.stdout[-800:] + drift_off.stderr[-800:])
        before = listing(source)
        refused = run("step3c_filter.py", settings, source)
        text = refused.stdout + refused.stderr
        check("没有 mask 时 2c 不运行", refused.returncode != 0, text[-800:])
        check("并说明缺少光学参考图", "没有光学参考图" in text, text[-800:])
        check("没有生成任何文件（不再自动生成 mask）", listing(source) == before,
              str(set(listing(source)) ^ set(before)))
        check("并提示可以选择不用 mask", "选择不用 mask" in text, text[-800:])

        blank = run("step3c_filter.py", dict(settings, no_mask_datasets=[DATASET]), source)
        check("运行时选择不用 mask 后 2c 正常", blank.returncode == 0,
              blank.stdout[-1500:] + blank.stderr[-1500:])
        check("日志写明没有 mask、图 2 画在空白底上", "运行时选择不用 mask" in blank.stdout)
        overlay = glob.glob(os.path.join(source, "Fig.2_Par_events_overlay_*_nomask.png"))
        check("图 2 点图与密度版都出了，文件名标 nomask", bool(overlay) and bool(
            glob.glob(os.path.join(source, "Fig.2_Par_events_density_*_nomask.png"))))
        with Image.open(overlay[0]) as picture:
            corner = np.asarray(picture.convert("L"))
        middle = corner[corner.shape[0] // 2 - 5:corner.shape[0] // 2 + 5,
                        corner.shape[1] // 2 - 5:corner.shape[1] // 2 + 5]
        check("点图的底是白的（没有底图）", float(np.median(middle)) > 250, str(np.median(middle)))
        check("仍不往影片文件夹写 mask",
              not any(n.lower().startswith("mask.") for n in os.listdir(source)))

        outside = image(os.path.join(tmp, "optical.png"))
        digest = hashlib.sha256(open(outside, "rb").read()).hexdigest()[:12]
        manual = run("step3c_filter.py", dict(settings, dataset_masks={DATASET: outside}),
                     source)
        check("手动选择 mask 后 2c 正常", manual.returncode == 0,
              manual.stdout[-1500:] + manual.stderr[-1500:])
        check("日志写明用的是手动选择的图", "手动选择" in manual.stdout)
        check("图 2 画在手动选择的图上（文件名带它的指纹）",
              bool(glob.glob(os.path.join(source, f"Fig.2_*_mask{digest}.png"))))
        check("图 2 密度版也画在这张图上（D-037）",
              bool(glob.glob(os.path.join(
                  source, f"Fig.2_Par_events_density_*_mask{digest}.png"))))
        check("影片文件夹里仍没有 mask 文件",
              not any(n.lower().startswith("mask.") for n in os.listdir(source)))

        common = image(os.path.join(tmp, "common.png"), value=120)
        shared_digest = hashlib.sha256(open(common, "rb").read()).hexdigest()[:12]
        shared = run("step3c_filter.py", dict(settings, dataset_masks={DATASET: outside},
                                              global_mask=common), source)
        check("全局 mask 时 2c 正常，日志写明用的是全局 mask", shared.returncode == 0
              and "光学参考图（全局 mask）" in shared.stdout,
              shared.stdout[-800:] + shared.stderr[-800:])
        check("两张图 2 都画在全局 mask 上（优先于手动选择）",
              bool(glob.glob(os.path.join(
                  source, f"Fig.2_Par_events_overlay_*_mask{shared_digest}.png")))
              and bool(glob.glob(os.path.join(
                  source, f"Fig.2_Par_events_density_*_mask{shared_digest}.png"))))

        image(os.path.join(source, "mask.png"))
        auto = run("step3c_filter.py", settings, source)
        check("文件夹里有 mask.png 时 2c 直接用", auto.returncode == 0
              and "影片文件夹里" in auto.stdout, auto.stdout[-800:] + auto.stderr[-800:])

        # this movie's 16 spots all fail the error window; without it they pass
        # and 1c renders the super-resolution image of each pass
        recon = run("step3c_filter.py", dict(settings, use_recon=True, use_err=False), source)
        check("超分辨图名带阈值，几个 k 不再互相覆盖（D-049）",
              recon.returncode == 0
              and bool(glob.glob(os.path.join(source, f"recon_{DATASET}_sgm*_th4.png")))
              and os.path.isfile(os.path.join(source, f"recon_{DATASET}_th4.png")),
              recon.stdout[-800:] + str(sorted(n for n in os.listdir(source)
                                               if n.startswith("recon_"))))

    print(f"\n光学参考图 mask: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
