"""Each dataset's own pixel size, several datasets at once, preview videos of
several movies, and the frame reader's retries (D-068).

* Pixel size: each dataset runs at its movie's record, the value set for it,
  or the panel's (a panel value within 1 % of the record is the same zoom
  measured more closely and is kept); only the datasets that differ from the
  panel are listed, so a single-size experiment's signature and runs are as
  before. A run gives each size its own pass of the per-movie steps; the
  steps that put the movies on one grid refuse two sizes. The preview
  worker sends each dataset to a process at its size.
* On real runs: 1a + 1c through the panel's runner on two synthetic movies at
  160 and 106.7 nm give each movie exactly what a run of it alone at its own
  size gives.
* Several datasets enabled / disabled at once: the data page's table (Ctrl /
  Shift) and the home page's cards.
* Preview videos of several movies: each the same file the detection
  preview's own export writes; nothing overwritten; a stopped one removed.
* A short frame read is retried like an OSError; one that stays short still
  raises.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QAbstractItemView, QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

import safi_config as scfg  # noqa: E402
import safi_io  # noqa: E402
import safi_mat  # noqa: E402
import safi_store  # noqa: E402
from safi_qt import model as M  # noqa: E402
from safi_qt import theme  # noqa: E402
import workbench_fixture as fx  # noqa: E402

app.setStyleSheet(theme.stylesheet("light"))
passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def settle(seconds=0.1):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def rows(*entries):
    """(name, recorded, manual) per row."""
    return [{"enabled": True, "name": name, "path": name, "role": "sample",
             "pixel_nm": recorded, **({"pixel_manual": manual} if manual else {})}
            for name, recorded, manual in entries]


# ---------------------------------------------------------------- config
def test_config():
    cfg = {"pixel_nm": 160.0, "pixel_auto": False, "dataset_pixel_nm": "B=106.7"}
    check("pixel_for：表里有的用自己的", scfg.pixel_for("B", cfg) == 106.7)
    check("pixel_for：没有的用 pixel_nm", scfg.pixel_for("A", cfg) == 160.0)
    check("pixel_for：pixel_auto 时按基准 / 倍数",
          scfg.pixel_for("A", dict(cfg, pixel_auto=True, pixel_base=160.0,
                                   magnification=1.5)) == 106.7)
    try:
        scfg.pixel_for("A", dict(cfg, pixel_nm=0.0))
        check("pixel_for：0 拒绝", False)
    except ValueError:
        check("pixel_for：0 拒绝", True)

    model = M.Model()
    model.set("pixel_nm", "160")
    model.dataset_rows = rows(("A", 160.0, None), ("B", 106.66666666666667, None),
                              ("C", None, None), ("D", 160.0, 120.0))
    pixels = model.dataset_pixels()
    check("影片记录与面板一致：影片元数据", pixels["A"] == (160.0, "影片元数据"))
    check("影片记录不同：用影片的", pixels["B"] == (106.66666666666667, "影片元数据"))
    check("没有记录：面板的", pixels["C"] == (160.0, "面板（影片没有记录）"))
    check("本数据集设定优先", pixels["D"] == (120.0, "本数据集设定"))
    check("只列与面板不同的", model.pixel_overrides() == "B=106.6666667;D=120",
          model.pixel_overrides())
    check("collect 带上它", model.collect()["dataset_pixel_nm"] == "B=106.6666667;D=120")
    check("pixel_of", model.pixel_of("B") == 106.66666666666667 and model.pixel_of("Z") == 160.0)

    calibrated = M.Model()
    calibrated.set("pixel_nm", "106.4")
    calibrated.dataset_rows = rows(("A", 106.66666666666667, None))
    check("面板 106.4 与记录 106.7 是同一档：用面板的（与以前一样）",
          calibrated.dataset_pixels()["A"][0] == 106.4 and calibrated.pixel_overrides() == "")

    same = M.Model()
    same.set("pixel_nm", "160")
    same.dataset_rows = rows(("A", 160.0, None), ("B", None, None))
    cfg = same.collect()
    without = {k: v for k, v in cfg.items() if k != "dataset_pixel_nm"}
    check("像元都一致：不列任何数据集，签名与加这个参数前相同",
          cfg["dataset_pixel_nm"] == "" and same.run_signature(cfg) == same.run_signature(without))

    decided = M.Model()
    decided.set("pixel_nm", "150")
    decided.dataset_rows = rows(("A", 160.0, None), ("B", 160.0, None))
    check("面板与影片不同：要问", decided.pixel_check()["status"] == "differs")
    for row in decided.dataset_rows:
        row["pixel_manual"] = 150.0
    check("「仍用」记为本数据集设定后：不再问，也不列", decided.pixel_check()["status"] == "none"
          and decided.pixel_overrides() == "")


def test_passes():
    base = {"datasets": ["A", "B", "C"], "concentrations": [50.0, 100.0, 0.0],
            "fluorophores": ["Rz", "Rz", ""], "pixel_nm": 160.0, "pixel_auto": True,
            "dataset_pixel_nm": ""}
    out = M.pixel_passes("step3a_detect.py", [base])
    check("一种像元：配置原样（同一个对象）", out == [base] and out[0] is base)
    every = dict(base, dataset_pixel_nm="A=106.7;B=106.7;C=106.7")
    (one,) = M.pixel_passes("step4_kinetics.py", [every])
    check("都是另一种像元：一遍，pixel_nm 用它、关掉 pixel_auto",
          one["pixel_nm"] == 106.7 and one["pixel_auto"] is False
          and one["datasets"] == ["A", "B", "C"])
    mixed = dict(base, dataset_pixel_nm="B=106.7")
    first, second = M.pixel_passes("step3c_filter.py", [mixed])
    check("两种像元：逐影片的步骤分两遍", first["datasets"] == ["A", "C"]
          and second["datasets"] == ["B"] and second["pixel_nm"] == 106.7
          and first["pixel_nm"] == 160.0 and first["pixel_auto"] is True)
    check("跟数据集走的列表一起取子集", first["concentrations"] == [50.0, 0.0]
          and first["fluorophores"] == ["Rz", ""] and second["concentrations"] == [100.0])
    check("其他参数不动", {k: v for k, v in second.items()
                         if k not in ("datasets", "concentrations", "fluorophores",
                                      "pixel_nm", "pixel_auto")}
          == {k: v for k, v in mixed.items()
              if k not in ("datasets", "concentrations", "fluorophores",
                           "pixel_nm", "pixel_auto")})
    for script in ("step5_paired.py", "step4_kinetics.py", "step8_concentration.py",
                   "step6_regional_recon.py"):
        try:
            M.pixel_passes(script, [mixed])
            check(f"{script}：两种像元拒绝", False)
        except ValueError as exc:
            check(f"{script}：两种像元拒绝并说明", "像元不同的数据集" in str(exc)
                  and "106.7 nm：B" in str(exc), str(exc))
    sweep = M.pixel_passes("step3a_detect.py", [mixed, dict(mixed, k=6.0)])
    check("多值扫描 × 像元", len(sweep) == 4 and [c.get("k") for c in sweep].count(6.0) == 2)


def test_retry():
    spec = safi_io.MovieSpec(2, 3, 0, np.dtype("<u2"))
    full = np.arange(6, dtype="<u2")
    calls = []

    def flaky(results):
        def fake(*_a, **_k):
            calls.append(1)
            item = results.pop(0) if len(results) > 1 else results[0]
            if isinstance(item, Exception):
                raise item
            return item
        return fake
    out = io.StringIO()
    with patch.object(safi_io.np, "fromfile", flaky([full[:4], full[:2], full])), \
            patch.object(safi_io.time, "sleep", lambda _s: None), redirect_stdout(out):
        frame = safi_io.read_frame("x.tif", spec)
    check("短读两次后读全：正常返回", frame.shape == (2, 3) and np.array_equal(frame.ravel(), full)
          and len(calls) == 3)
    check("短读写明重试", out.getvalue().count("1 秒后重试") == 2
          and "只读到 4 / 6 个像素" in out.getvalue(), out.getvalue())
    calls.clear()
    with patch.object(safi_io.np, "fromfile", flaky([full[:4]])), \
            patch.object(safi_io.time, "sleep", lambda _s: None), redirect_stdout(io.StringIO()):
        try:
            safi_io.read_frame("x.tif", spec)
            check("一直短读：仍报错", False)
        except ValueError as exc:
            check("一直短读：重试 5 次后报原来的错", "short read (4 pixels)" in str(exc)
                  and len(calls) == safi_io.READ_RETRIES + 1, f"{exc} {len(calls)}")
    calls.clear()
    with patch.object(safi_io.np, "fromfile", flaky([OSError(22, "Invalid argument"), full])), \
            patch.object(safi_io.time, "sleep", lambda _s: None), redirect_stdout(io.StringIO()):
        frame = safi_io.read_frame("x.tif", spec)
    check("OSError 照旧重试", len(calls) == 2 and frame.shape == (2, 3))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "f.raw")
        full.tofile(path)
        check("真文件：一次读全", np.array_equal(safi_io.read_frame(path, spec).ravel(), full))


def test_worker_routing():
    from safi_qt import preview_worker as PW

    class Proc:
        def __init__(self):
            self.lines = []

        def write(self, data):
            self.lines.append(json.loads(data.decode("ascii")))

        def state(self):
            return PW.QProcess.NotRunning

    class Worker(PW.PreviewWorker):
        def _open(self, nm):
            entry = PW._Process(nm)
            entry.proc = Proc()
            entry.config = self.config_for(nm)
            self.procs[nm] = entry
            return entry
    worker = Worker({"pixel_nm": 160.0, "pixel_auto": False, "dataset_pixel_nm": "B=106.7"})
    got, said = [], []
    worker.result.connect(got.append)
    worker.status.connect(said.append)
    worker.start()
    base = worker.procs[None]
    worker.handle({"event": "ready", "datasets": {}}, base)
    check("A：送到 160 的进程", worker.ask({"event": "view", "dataset": "A"})
          and base.proc.lines[-1]["dataset"] == "A" and len(worker.procs) == 1)
    worker.handle({"event": "result", "id": worker.inflight, "ok": True}, base)
    check("A 的结果", len(got) == 1 and worker.inflight is None)
    check("B：另起 106.7 的进程，等它就绪", worker.ask({"event": "view", "dataset": "B"})
          and 106.7 in worker.procs and not worker.procs[106.7].proc.lines
          and any("106.7" in s for s in said))
    other = worker.procs[106.7]
    check("它的配置：pixel_nm 106.7、不按倍数", other.config["pixel_nm"] == 106.7
          and other.config["pixel_auto"] is False)
    worker.handle({"event": "ready", "datasets": {}}, other)
    check("就绪后补发 B 的请求", other.proc.lines and other.proc.lines[-1]["dataset"] == "B")
    worker.handle({"event": "result", "id": worker.inflight, "ok": True}, other)
    check("B 的结果", len(got) == 2)
    worker.ask({"event": "view", "dataset": "B"})
    check("再问 B：同一个进程，不再起", len(worker.procs) == 2
          and other.proc.lines[-1]["id"] == worker.inflight)
    worker.stop()


# ------------------------------------------------------------ real runs
def _movie(root, name, seed):
    os.makedirs(os.path.join(root, name))
    fx.write_movie(os.path.join(root, name), seed=seed)


def _solo(root, name, seed, pixel):
    """Only ``name``'s movie, 1a + 1c at ``pixel``."""
    _movie(root, name, seed)
    cfg = dict(fx.settings_for(root), datasets=[name], dataset_paths=f"{name}={name}",
               signal=name, control="", concentrations=[100.0], fluorophores=["Rz"],
               pixel_nm=pixel, use_recon=False)
    path = os.path.join(root, "config.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    env = dict(os.environ, SAFI_CONFIG=path, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    for script in ("step3a_detect.py", "step3c_filter.py"):
        run = subprocess.run([sys.executable, script], cwd=HERE, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        if run.returncode:
            return run.stdout[-800:] + run.stderr[-800:]
    return ""


def _arrays(path):
    """The data in a product; not its record of which files it read (their
    name:size stamps hold the experiment's path length) or the metadata."""
    with safi_mat.load(path) as z:
        return {k: np.asarray(z[k]) for k in z.files
                if k not in ("_meta_json", "SAFI_layout_json", "source_step3a")}


def _equal(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype.kind in "fc":
        return bool(np.array_equal(x, y, equal_nan=True))
    if x.dtype.kind == "O":
        return repr(x.tolist()) == repr(y.tolist())
    return x.tobytes() == y.tobytes()


def _same(a, b):
    return set(a) == set(b) and all(_equal(a[k], b[k]) for k in a)


def test_runner(tmp):
    from safi_qt.runner import Runner
    root = os.path.join(tmp, "mixed")
    _movie(root, "Rz_A", 7)
    _movie(root, "Rz_B", 11)
    cfg = dict(fx.settings_for(root), datasets=["Rz_A", "Rz_B"],
               dataset_paths="Rz_A=Rz_A;Rz_B=Rz_B", signal="Rz_A", control="",
               concentrations=[100.0, 100.0], fluorophores=["Rz", "Rz"], pixel_nm=160.0,
               dataset_pixel_nm="Rz_B=106.7", use_recon=False)
    logged = []
    runner = Runner()
    runner.logged.connect(logged.append)
    finished = []
    runner.finished.connect(finished.append)
    scripts = ["step3a_detect.py", "step3c_filter.py"]
    with patch.object(M, "TIMING_HISTORY", os.path.join(tmp, "timing.json")):
        runner.start(scripts, cfg["out"], False, cfg, [], {
            s: {"seconds": 1.0, "source": "测试"} for s in scripts},
            [cfg], os.path.join(tmp, "run_config.json"), [root])
        end = time.time() + 600
        while not finished and time.time() < end:
            settle(0.2)
    text = "\n".join(logged)
    check("混合像元的运行正常结束", finished == [True], text[-1500:])
    rounds = [line for line in text.splitlines() if "轮 · pixel_nm=" in line]
    check("每步按像元分两遍，日志写明", len(rounds) == 4
          and sum("pixel_nm=106.7, datasets=Rz_B" in line for line in rounds) == 2,
          "\n".join(rounds))

    a1 = os.path.join(root, "Rz_A", "fitted_Rz_A_th4.mat")
    b1 = os.path.join(root, "Rz_B", "fitted_Rz_B_th4.mat")
    check("两个数据集都有 1a 产物", os.path.isfile(a1) and os.path.isfile(b1))
    meta_a = safi_store._read_meta(a1) or {}
    meta_b = safi_store._read_meta(b1) or {}
    check("产物记下各自的像元", meta_a.get("config", {}).get("pixel_nm") == 160.0
          and meta_b.get("config", {}).get("pixel_nm") == 106.7,
          f"{meta_a.get('config', {}).get('pixel_nm')} / {meta_b.get('config', {}).get('pixel_nm')}")

    alone = os.path.join(tmp, "alone_106")
    problem = _solo(alone, "Rz_B", 11, 106.7)
    check("Rz_B 单独按 106.7 跑", not problem, problem)
    at160 = os.path.join(tmp, "alone_160")
    problem = _solo(at160, "Rz_B", 11, 160.0)
    check("Rz_B 单独按 160 跑", not problem, problem)
    mixed_b1 = _arrays(b1)
    check("混合运行里 Rz_B 的 1a = 它单独按 106.7 的 1a（逐位）",
          _same(mixed_b1, _arrays(os.path.join(alone, "Rz_B", "fitted_Rz_B_th4.mat"))))
    check("……而与按 160 的不同（像元确实起作用）",
          not _same(mixed_b1, _arrays(os.path.join(at160, "Rz_B", "fitted_Rz_B_th4.mat"))))
    mixed_events = os.path.join(root, "Rz_B", "events_Rz_B_th4.mat")
    alone_events = os.path.join(alone, "Rz_B", "events_Rz_B_th4.mat")
    check("1c 也一样", os.path.isfile(mixed_events) and os.path.isfile(alone_events)
          and _same(_arrays(mixed_events), _arrays(alone_events)),
          f"{mixed_events} {os.path.isfile(mixed_events)}")


# ------------------------------------------------------- several at once
def test_multi_select(tmp):
    from safi_qt.panels.data import DataPage
    from safi_qt.workbench.experiment import ExperimentPage
    model = M.Model()
    model.dataset_rows = rows(("A", 160.0, None), ("B", 106.7, None), ("C", None, None))
    page = DataPage(model)
    page.set_rows(model.dataset_rows, None, model.dataset_pixels(every=True))
    check("数据页表格可多选", page.table.selectionMode() == QAbstractItemView.ExtendedSelection)
    check("像元列：各自的", page.table.topLevelItem(1).text(13) == "106.7 nm"
          and "影片元数据" in page.table.topLevelItem(1).toolTip(13))
    for i in (0, 2):
        page.table.topLevelItem(i).setSelected(True)
    check("选中两行", page.selected_indexes() == [0, 2])
    page.set_rows(model.dataset_rows, None, model.dataset_pixels(every=True))
    check("重画后仍选中", page.selected_indexes() == [0, 2])
    page.deleteLater()

    model.set("src", tmp)
    ex = ExperimentPage(model, settings=QSettings(os.path.join(tmp, "ui_ms.ini"),
                                                  QSettings.IniFormat))
    ex.resize(1440, 860)
    ex.show()
    settle()
    asked = []
    ex.datasets_enabled.connect(lambda names, on: asked.append((names, on)))
    ex._card_pressed(0, 0)
    ex._card_pressed(2, int(Qt.ControlModifier.value))
    check("Ctrl+点击：加选", ex.picked == {0, 2} and ex.picked_off.isVisible()
          and "已选 2 个" in ex.picked_note.text())
    ex.picked_off.click()
    check("「停用所选」一次两个", asked == [([0, 2], False)])
    ex._card_pressed(0, 0)
    ex._card_pressed(2, int(Qt.ShiftModifier.value))
    check("Shift+点击：连续一段", ex.picked == {0, 1, 2})
    ex._card_pressed(1, int(Qt.ControlModifier.value))
    check("Ctrl+点击已选的：去掉", ex.picked == {0, 2})
    ex._toggle_selected()
    check("右栏按钮作用于所选的全部", asked[-1] == ([0, 2], False)
          and "所选 2 个" in ex.toggle_button.text())
    ex._card_pressed(1, 0)
    check("普通点击：只选一个", ex.picked == {1} and not ex.picked_off.isVisible())
    ex.pick_all()
    check("Ctrl+A：全选", ex.picked == {0, 1, 2})
    videos = []
    ex.videos_requested.connect(videos.append)
    ex.videos_button.click()
    check("导出预览视频：先勾所选的", videos == [["A", "B", "C"]])
    ex.shutdown()
    ex.close()


def test_window_multi(tmp):
    from safi_qt import app as A
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
            patch.object(A.MainWindow, "UI_SETTINGS",
                         QSettings(os.path.join(tmp, "ui_w.ini"), QSettings.IniFormat)):
        window = A.MainWindow()
        window.model.dataset_rows = rows(("A", 160.0, None), ("B", 160.0, None),
                                         ("C", 160.0, None))
        window.refresh_datasets()
        for i in (0, 2):
            window.data.table.topLevelItem(i).setSelected(True)
        window.data.toggle_requested.emit(False)
        check("数据页「停用所选」：两行一起", [r["enabled"] for r in window.model.dataset_rows]
              == [False, True, False])
        window.experiment.datasets_enabled.emit([0, 2], True)
        check("首页多选启用经主窗口", all(r["enabled"] for r in window.model.dataset_rows))
        made = []

        class Fake:
            def __init__(self, names, enabled, make, start=0, chosen=None, parent=None):
                made.append((names, enabled, chosen))

            def exec(self):
                return 0
        from safi_qt.dialogs import batch_video
        with patch.object(batch_video, "BatchVideoDialog", Fake):
            window.export_preview_videos(["B"])
        check("批量导出视频：所选的先勾上", made == [(["A", "B", "C"], ["A", "B", "C"], ["B"])],
              str(made))
        window.workbench.shutdown()
        window.experiment.shutdown()
        window.results.shutdown()
        window.close()


def test_videos(tmp):
    import safi_video
    from safi_qt.dialogs.batch_video import BatchVideoDialog
    from safi_qt.dialogs.detection_preview import DetectionPreviewDialog
    root = os.path.join(tmp, "videos")
    _movie(root, "Rz_A", 7)
    _movie(root, "Rz_B", 11)
    cfg = dict(fx.settings_for(root), datasets=["Rz_A", "Rz_B"],
               dataset_paths="Rz_A=Rz_A;Rz_B=Rz_B", dataset_pixel_nm="Rz_B=106.7")
    opened = []

    def make(name, frame):
        src = safi_io.open_source(safi_store.dataset_path(name, cfg))
        preview = DetectionPreviewDialog(None, src, frame, "matlab", cfg, name, datasets=[name])
        opened.append(preview)
        return preview
    dialog = BatchVideoDialog(["Rz_A", "Rz_B"], ["Rz_A", "Rz_B"], make, start=2)
    dialog.hi.setValue(11)
    dialog.step.setValue(3)
    results = dialog.export()
    paths = [path for _n, path, _note in results]
    check("两个影片都导出", all(paths) and len(paths) == 2, str(results))
    check("放在各自的影片文件夹、按名字", all(os.path.dirname(p) == os.path.join(root, n)
                                              and os.path.basename(p) == f"{n}_preview_2-11_step3.avi"
                                              for (n, p, _note) in results), str(paths))
    check("帧数 = 范围与步长", all(safi_video.probe_avi(p)["frames"] == 4 for p in paths))
    check("像元按各自的", opened[1]._pixel_nm() == 106.7 and opened[0]._pixel_nm() == 160.0)
    single = os.path.join(tmp, "single.avi")
    one = make("Rz_A", 2)
    one.chk_native.setChecked(True)
    one.chk_markers.setChecked(False)
    one.spin_fps.setValue(dialog.fps.value())
    one._render_and_write([2, 5, 8, 11], single, "AVI")
    with open(single, "rb") as a, open(paths[0], "rb") as b:
        check("与检测预览自己的导出逐字节相同", a.read() == b.read())
    again = dialog.export()
    check("再导一次：不覆盖，加 (2)", all(path and path.endswith(" (2).avi")
                                          for _n, path, _note in again), str(again))
    dialog.stopping = True
    name, path, note = dialog._one("Rz_A", 2, 11, 3, "AVI", "avi", tmp)
    check("停止：不留下半个文件", path is None and "已停止" in note
          and not os.path.exists(os.path.join(tmp, "Rz_A_preview_2-11_step3.avi")), note)
    dialog.stopping = False
    dialog.markers.setChecked(True)
    dialog.format.setCurrentIndex(1)
    for i in range(dialog.list.count()):
        dialog.list.item(i).setCheckState(Qt.Checked if i == 1 else Qt.Unchecked)
    gif = dialog.export()
    check("只勾一个、GIF、带标记", len(gif) == 1 and gif[0][1] and gif[0][1].endswith(".gif"),
          str(gif))
    dialog.close()
    for preview in opened + [one]:
        preview.deleteLater()


def main():
    test_config()
    test_passes()
    test_retry()
    test_worker_routing()
    with tempfile.TemporaryDirectory() as tmp:
        test_multi_select(tmp)
        test_window_multi(tmp)
        test_videos(tmp)
        test_runner(tmp)
    total = passed + failed
    print(f"dataset pixel sizes, several at once, batch videos, read retries (D-068): "
          f"{passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
