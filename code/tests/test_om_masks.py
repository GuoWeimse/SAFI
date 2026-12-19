"""Optical images beside the movie folders (D-070).

* A scan does not take a folder's own few images for a movie when there are
  movie folders under it: they are its optical images (om.tif, pbs1.5.tif).
* Those images are the movies' Fig.2 masks when a movie folder has none of its
  own: of the movie's size, and of its zoom when both record a pixel size;
  several -> ``mask`` / ``om`` before ``om1`` before other names, raw before
  exported; the nearest folder up to the experiment root. A mask chosen for
  the dataset, the global mask and the movie folder's own come first.
* The panel says where each mask comes from and which to check; before 1c it
  lists them for the operator to check (and remembers a set already checked
  until a file changes).
* 1c itself draws Fig.2 over the image so chosen.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, TiffImagePlugin  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

import safi_projects as projects  # noqa: E402
import safi_store as store  # noqa: E402
from safi_qt import model as M  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def tif(path, size=(8, 6), pixel=None, frames=1):
    """``frames`` TIFFs when ``path`` is a folder, else one image."""
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    if pixel:
        tags[65326] = pixel / 1000.0
    if frames > 1 or os.path.isdir(path):
        os.makedirs(path, exist_ok=True)
        for i in range(frames):
            Image.new("I;16", size).save(os.path.join(path, f"t{i + 1:06d}.tif"), tiffinfo=tags)
    else:
        Image.new("I;16", size).save(path, tiffinfo=tags)


def cfg_for(root, rows, **extra):
    return dict({"src": root, "dataset_paths": ";".join(f"{r['name']}={r['path']}" for r in rows),
                 "dataset_masks": {}, "global_mask": ""}, **extra)


def test_scan_and_choice(tmp):
    root = os.path.join(tmp, "exp")
    tif(os.path.join(root, "rz100"), pixel=160.0, frames=3)
    tif(os.path.join(root, "rz50"), pixel=106.6666667, frames=3)
    tif(os.path.join(root, "pbs.tif"), pixel=160.0)
    tif(os.path.join(root, "pbs1.5.tif"), pixel=106.6666667)
    tif(os.path.join(root, "other_size.tif"), size=(16, 16), pixel=160.0)
    rows = projects.scan_datasets(root)
    check("实验目录下的光学图不算数据集", sorted(r["name"] for r in rows) == ["rz100", "rz50"],
          str([r["name"] for r in rows]))
    cfg = cfg_for(root, rows)
    check("按像元配：1.0× 的影片配 pbs.tif",
          store.reference_image("rz100", cfg) == (os.path.join(root, "pbs.tif"), "parent"))
    check("1.5× 的配 pbs1.5.tif",
          store.reference_image("rz50", cfg) == (os.path.join(root, "pbs1.5.tif"), "parent"))
    check("尺寸不同的不算", all("other_size" not in p for p in store.parent_masks("rz100", cfg)))
    check("配上的能用（尺寸核对通过）", store.reference_image_problem("rz100", cfg, (6, 8)) == "")

    # a folder with many frames is a movie, even with a movie folder under it
    big = os.path.join(tmp, "big")
    tif(big, frames=25)
    tif(os.path.join(big, "inner"), frames=3)
    check("帧多的文件夹仍是影片", sorted(r["path"] for r in projects.scan_datasets(big))
          == [".", "inner"])

    # several of the same size and zoom: by name, raw before exported
    many = os.path.join(tmp, "many")
    tif(os.path.join(many, "pbs"), pixel=106.6666667, frames=3)
    for name in ("pt1.tif", "om2.tif", "om1.tif", "om.tif"):
        tif(os.path.join(many, name), pixel=106.6666667)
    Image.new("L", (8, 6)).save(os.path.join(many, "om_b0.94_c4.64.png"))
    rows = projects.scan_datasets(many)
    cfg = cfg_for(many, rows)
    ranked = [os.path.basename(p) for p in store.parent_masks("pbs", cfg)]
    check("几张都合适：om > om1 > om2 > 其他名字 > 导出的", ranked ==
          ["om.tif", "om1.tif", "om2.tif", "pt1.tif", "om_b0.94_c4.64.png"], str(ranked))
    check("用排第一的", store.reference_image("pbs", cfg)[0].endswith("om.tif"))

    # what comes first
    tif(os.path.join(many, "pbs", "mask.tif"), pixel=106.6666667)
    check("影片文件夹里的 mask 优先", store.reference_image("pbs", cfg)[1] == "auto")
    os.remove(os.path.join(many, "pbs", "mask.tif"))
    chosen = os.path.join(many, "pt1.tif")
    check("手动选的优先", store.reference_image("pbs", dict(cfg, dataset_masks={"pbs": chosen}))
          == (chosen, "manual"))
    check("全局 mask 最先", store.reference_image("pbs", dict(cfg, global_mask=chosen))[1] == "global")

    # nested: the nearest folder up to the root, never above it
    nest = os.path.join(tmp, "nest")
    tif(os.path.join(nest, "group", "movie"), frames=3)
    tif(os.path.join(nest, "om.tif"))
    cfg = cfg_for(nest, [{"name": "movie", "path": os.path.join("group", "movie")}])
    check("隔一层也找得到（到实验目录为止）",
          store.reference_image("movie", cfg) == (os.path.join(nest, "om.tif"), "parent"))
    cfg = cfg_for(os.path.join(nest, "group"), [{"name": "movie", "path": "movie"}])
    check("不越过实验目录往上找", store.reference_image("movie", cfg) == ("", ""))
    single = os.path.join(tmp, "single")
    tif(single, frames=3)
    tif(os.path.join(tmp, "om.tif"))
    check("实验目录就是影片时不往上找",
          store.reference_image("x", {"src": single, "dataset_paths": f"x={single}"}) == ("", ""))


def test_model(tmp):
    root = os.path.join(tmp, "model_exp")
    tif(os.path.join(root, "rz100"), pixel=160.0, frames=3)
    tif(os.path.join(root, "pbs"), pixel=160.0, frames=3)
    tif(os.path.join(root, "om.tif"), pixel=160.0)
    model = M.Model()
    model.set("src", root)
    model.dataset_rows = projects.scan_datasets(root)
    for row in model.dataset_rows:
        row["shape"] = [6, 8]
    status = model.mask_status(model.dataset_rows[0])
    check("只有一张：实验目录 · om.tif，可用", status[:2] == ("实验目录 · om.tif", "ok"), str(status))
    tif(os.path.join(root, "om1.tif"), pixel=160.0)
    status = model.mask_status(model.dataset_rows[0])
    check("有两张：标需核对、提示另有哪张", status[0] == "实验目录 · om.tif · 需核对"
          and status[1] == "warn" and "om1.tif" in status[2], str(status))
    cfg = model.collect()
    report = model.mask_report(cfg)
    check("运行前清单：每个数据集、来源、另有哪些",
          [(e["name"], os.path.basename(e["path"]), e["how"], e["others"]) for e in report]
          == [("pbs", "om.tif", "parent", ["om1.tif"]), ("rz100", "om.tif", "parent", ["om1.tif"])],
          str(report))
    key = model.mask_key(report)
    check("同样的文件同一个键", model.mask_key(model.mask_report(cfg)) == key)
    time.sleep(0.05)
    tif(os.path.join(root, "om.tif"), pixel=160.0, size=(8, 6))
    os.utime(os.path.join(root, "om.tif"), None)
    check("文件改了键就变", model.mask_key(model.mask_report(cfg)) != key)
    model.mask_checked = "abc"
    check("记在参数文件里", model.document()["_mask_checked"] == "abc")
    fresh = M.Model()
    fresh.apply(dict(model.document()))
    check("载入时恢复", fresh.mask_checked == "abc")
    return model, cfg


class FakeBox:
    """QMessageBox as _confirm_masks uses it; ``choice`` picks the button."""
    AcceptRole, RejectRole, Warning, Question = 0, 1, 2, 3
    choice = "go"
    shown = []

    def __init__(self, _parent=None):
        self.buttons, self.check = {}, None

    def setIcon(self, _icon): pass
    def setWindowTitle(self, _t): pass
    def setInformativeText(self, _t): pass
    def setDefaultButton(self, _b): pass

    def setText(self, text):
        FakeBox.shown.append(text)

    def setCheckBox(self, box):
        self.check = box

    def addButton(self, text, _role):
        key = {"核对过了，运行": "go", "去改 mask": "fix", "取消": "cancel"}[text]
        self.buttons[key] = object()
        return self.buttons[key]

    def exec(self):
        if FakeBox.remember and self.check is not None:
            self.check.setChecked(True)

    def clickedButton(self):
        return self.buttons[FakeBox.choice]


def test_reminder(model, cfg):
    from safi_qt import app as A
    went, logged = [], []
    stub = SimpleNamespace(model=model, log=logged.append, page_index={"data": 1},
                           shell=SimpleNamespace(go=went.append))
    run = A.MainWindow._confirm_masks
    model.mask_checked = ""
    with patch.object(A, "QMessageBox", FakeBox):
        FakeBox.shown, FakeBox.choice, FakeBox.remember = [], "go", False
        check("不跑 1c 不问", run(stub, cfg, ["step3a_detect.py"]) and not FakeBox.shown)
        check("跑 1c 前列出来请核对，核对过了就运行", run(stub, cfg, ["step3c_filter.py"])
              and len(FakeBox.shown) == 1)
        text = FakeBox.shown[-1]
        check("清单写明数据集、文件、来源和另有哪些", "rz100 ← om.tif（实验目录的光学图" in text
              and "同样合适的还有 om1.tif" in text and "2 个要特别看一下" in text, text)
        check("没勾「不再提醒」：下次还问", run(stub, cfg, ["step3c_filter.py"])
              and len(FakeBox.shown) == 2)
        FakeBox.remember = True
        run(stub, cfg, ["step3c_filter.py"])
        check("勾了：记下这组 mask", model.mask_checked == model.mask_key(model.mask_report(cfg)))
        FakeBox.remember = False
        check("同一组不再问", run(stub, cfg, ["step3c_filter.py"]) and len(FakeBox.shown) == 3
              and any("不再提醒" in line for line in logged))
        model.dataset_rows[0]["mask"] = os.path.join(model.get("src"), "om1.tif")
        cfg2 = model.collect()
        check("换了 mask 再问", run(stub, cfg2, ["step3c_filter.py"]) and len(FakeBox.shown) == 4)
        model.mask_checked = ""
        FakeBox.choice = "fix"
        check("「去改 mask」：不运行，到数据页", not run(stub, cfg, ["step3c_filter.py"])
              and went == [1])
        FakeBox.choice = "cancel"
        check("「取消」：不运行", not run(stub, cfg, ["step3c_filter.py"]))
        model.dataset_rows[0]["mask"] = ""


def test_real_1c(tmp):
    """1c on a synthetic movie without a mask of its own, an om.tif beside it."""
    import workbench_fixture as fx
    root = os.path.join(tmp, "real")
    folder = os.path.join(root, fx.DATASET)
    os.makedirs(folder)
    fx.write_movie(folder)
    shutil.move(os.path.join(folder, "mask.tif"), os.path.join(root, "om.tif"))
    rows = projects.scan_datasets(root)
    check("扫描：只有影片一个数据集", [r["name"] for r in rows] == [fx.DATASET])
    settings = fx.settings_for(root)
    config = os.path.join(root, "config.json")
    with open(config, "w", encoding="utf-8") as fh:
        json.dump(settings, fh)
    env = dict(os.environ, SAFI_CONFIG=config, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    out = ""
    for script in ("step3a_detect.py", "step3c_filter.py"):
        run = subprocess.run([sys.executable, script], cwd=HERE, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        out += run.stdout + run.stderr
        if run.returncode:
            break
    check("1c 正常结束（不再说没有 mask）", run.returncode == 0, out[-800:])
    check("日志写明用了实验目录的光学图", "实验目录的光学图" in out, out[-600:])
    with open(os.path.join(root, "om.tif"), "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:12]
    figures = [f for f in os.listdir(folder) if f.startswith("Fig.2_") and f.endswith(".png")]
    check("图 2 叠在 om.tif 上（文件名记着它的哈希）",
          figures and all(f"mask{digest}" in f for f in figures), str(figures[:3]))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_scan_and_choice(tmp)
        model, cfg = test_model(tmp)
        test_reminder(model, cfg)
        test_real_1c(tmp)
    total = passed + failed
    print(f"optical images beside the movie folders (D-070): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
