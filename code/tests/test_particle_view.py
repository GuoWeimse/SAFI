"""The particle explorer (D-063, review 6.2; D-064, second review Bug 04).

On synthetic step 4 results:
* the formal view shows step 4's saved counts and rates and gives bursts to
  particles with the parameters step 4 ran with (its product's record), so a
  panel edit changes nothing; exploration recomputes and says so;
* one id is followed across datasets only when the products name the same
  particle master; old products are "未核验", per-dataset picks never link;
* the table, the selection by click and the CSV export agree.
"""
from __future__ import annotations

import csv
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

import safi_config as scfg  # noqa: E402
import safi_particle_view as PV  # noqa: E402
from safi_qt import model as M  # noqa: E402

passed = failed = 0
PIXEL = 160.0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def dataset(name, shift, counts, master="m1"):
    """Particles 7 and 9 at (20, 30) and (40, 10) px in the reference field,
    moved by ``shift`` here; ``counts`` bursts for each, plus one stray."""
    centres = np.array([[20.0, 30.0], [40.0, 10.0]]) - np.array(shift)
    bursts = []
    frame = 0
    for (row, col), count in zip(centres, counts):
        for i in range(count):
            frame += 15
            bursts.append([frame, 2, col * PIXEL + 50, row * PIXEL - 40, 1000 + i])
    bursts.append([5, 1, 5 * PIXEL, 5 * PIXEL, 500])            # far from both
    data = {"bursts": np.array(bursts, float), "centres": centres,
            "particle_ids": np.array([7, 9]), "burst_count_all": np.array(counts),
            "burst_rate_all": np.array(counts) / 100.0, "master": master}
    density = np.zeros((64, 64))
    return PV.prepare(name, data, 100.0, density, PIXEL, 300.0, 0.05, 4.0)


class Product(dict):
    """What safi_store.load hands back: a mapping that is a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_formal_ignores_panel():
    """Review Bug 04: one saved step 4 product, only the panel's radius
    changed -- the browser's numbers must not move."""
    centres = np.array([[10.0, 10.0]])
    # one burst 100 nm from the particle: inside 150 nm, outside 50 nm
    bursts = np.array([[3, 1, 10 * PIXEL + 100, 10 * PIXEL, 900]], float)
    product = Product(bursts=bursts, centres=centres, particle_ids=np.array([0]),
                      burst_count_all=np.array([1]), burst_rate_all=np.array([0.1]),
                      duration=np.array(10.0), particle_master_hash=np.array("h1"),
                      particle_source=np.array("master.json"))
    recorded = dict(scfg.DEFAULTS, particle_nm=150.0, pixel_nm=PIXEL, exp_time=0.05)
    meta = {"config": recorded, "_path": "bursts_A_th4.mat"}
    model = M.Model()
    for panel_radius in (150.0, 50.0):
        cfg = dict(model.collect(), datasets=["A"], particle_nm=panel_radius, pixel_nm=PIXEL)
        with patch.object(PV.safi_store, "load", lambda step, *a, **k: (
                (product, meta) if step == "step4" else (_ for _ in ()).throw(FileNotFoundError())), create=False), \
                patch.object(PV.safi_store, "movie_id", lambda *a, **k: {}):
            data = PV.load_dataset("A", cfg, "")
        one = PV.particle(data, 0)
        check(f"面板半径 {panel_radius:g} nm：正式结果仍是 1 个 burst、0.1 /s",
              one["n"] == 1 and abs(one["rate"] - 0.1) < 1e-12 and one["shown"] == 1,
              str(one))
        check(f"面板半径 {panel_radius:g} nm：归属用步骤 4 记录的 150 nm",
              data["radius_nm"] == 150.0 and data["params"]["particle_nm"][1] == "步骤 4 记录")
        check("与保存的计数一致", data["mismatch"] == 0)
    preview = PV.explore(data, 50.0)
    one = PV.particle(preview, 0)
    check("参数探索按 50 nm 重算：0 个 burst，标为重新计算", one["n"] == 0 and one["formal"] is False
          and preview["mode"] == PV.EXPLORE)
    check("探索不改正式结果", PV.particle(data, 0)["n"] == 1)
    broken = PV.prepare("A", {"bursts": bursts, "centres": centres, "particle_ids": [0],
                              "burst_count_all": [3], "burst_rate_all": [0.3]},
                        10.0, None, PIXEL, 150.0, 0.05)
    check("保存的计数与重新归属不符时报出来", broken["mismatch"] == 1)


def test_links():
    a, b = dataset("rz50", (0, 0), [4, 2]), dataset("rz100", (2.0, -3.0), [6, 0])
    check("同一主表：可以跨数据集对应", PV.link_status([a, b])[0] == "verified")
    check("没记主表的旧产物：未核验",
          PV.link_status([dict(a, master=None), b])[0] == "unverified")
    check("主表不同：不对应", PV.link_status([a, dict(b, master="m2")])[0] == "different")
    check("各自挑的颗粒：不对应", PV.link_status([dict(a, master=""), b])[0] == "per-dataset")


def main():
    test_formal_ignores_panel()
    test_links()
    a = dataset("rz50", (0, 0), [4, 2])
    b = dataset("rz100", (2.0, -3.0), [6, 0])
    check("burst 按 particle_nm 归到颗粒，远处的不归", sorted(a["owner"].tolist()) == [-1, 0, 0, 0, 0, 1, 1])
    one = PV.particle(a, 7)
    check("颗粒 7：4 个 burst、速率 = 4/100 s", one["n"] == 4 and abs(one["rate"] - 0.04) < 1e-12)
    check("等待时间 = 下一次开始 − 本次结束", np.allclose(one["tau_off"], (15 - 2) * 0.05),
          str(one["tau_off"]))
    check("同一 id 在另一数据集里是配准后的位置", PV.particle(b, 7)["centre"] == [18.0, 33.0])
    check("没有 burst 的颗粒 n=0", PV.particle(b, 9)["n"] == 0)
    check("没有的 id 返回 None", PV.particle(a, 99) is None)
    rows = PV.table([a, b])
    check("表：每个 id 一行，各数据集的数与速率", rows == [[7, 4, 6, 0.04, 0.06], [9, 2, 0, 0.02, 0.0]],
          str(rows))
    check("点图选最近的颗粒", PV.nearest(a, 39.0, 11.0) == 9)
    check("离得太远不选", PV.nearest(a, 0.0, 63.0, limit_px=5) is None)

    from safi_qt.dialogs.particles import ParticleDialog, write_particle_csv
    model = M.Model()
    model.dataset_rows = [{"name": "rz50", "enabled": True, "concentration_nm": 50.0, "role": "sample"},
                          {"name": "rz100", "enabled": True, "concentration_nm": 100.0, "role": "sample"}]
    cfg = {"datasets": ["rz50", "rz100"]}
    dialog = ParticleDialog(model, cfg, datasets=[a, b])
    check("打开时选中第一行", dialog.selected == 7)
    check("同一主表：摘要逐个数据集、写明是步骤 4 保存的",
          "rz50：4 个 burst（步骤 4 保存的）" in dialog.summary.text()
          and "rz100：6 个 burst" in dialog.summary.text(), dialog.summary.text())
    check("默认是正式结果", dialog.mode_box.currentData() == PV.FORMAL
          and "正式结果" in dialog.mode_note.text())

    class Click:
        inaxes = True
        xdata, ydata = 10.5, 40.2
    dialog._clicked(Click())
    check("在图上点颗粒 9 即选中它", dialog.selected == 9)
    check("少于 3 个 burst 有说明", "少于 3 个 burst" in dialog.summary.text())
    dialog.radius.setText("50")
    dialog.mode_box.setCurrentIndex(1)
    check("切到参数探索：整页标明是预览", "不是步骤 4 的结果" in dialog.mode_note.text()
          and "重新计算的" in dialog.summary.text(), dialog.mode_note.text())
    dialog.mode_box.setCurrentIndex(0)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "p.csv")
        write_particle_csv(path, 7, [a, b], "步骤 4 正式结果", "同一主表")
        with open(path, encoding="utf-8-sig") as fh:
            lines = list(csv.reader(fh))
        check("导出写明来源，并有该颗粒全部 burst", lines[0][0].startswith("# 步骤 4 正式结果")
              and len(lines) == 2 + 4 + 6 and lines[2][1] == "rz50", str(lines[:3]))
    dialog.done(0)

    old = ParticleDialog(model, cfg, datasets=[dict(a, master=None), dict(b, master=None)])
    check("旧产物：默认不跨数据集对应，表只列底图数据集", old.table.columnCount() == 3
          and not old.link_check.isHidden(), str(old.table.columnCount()))
    old.link_check.setChecked(True)
    check("自己确认后勾上：按编号对应", old.table.columnCount() == 5)
    old.done(0)
    mixed = ParticleDialog(model, cfg, datasets=[dict(a, master=""), b])
    check("各自挑的颗粒：不能勾跨数据集对应", mixed.link_check.isHidden()
          and mixed.table.columnCount() == 3)
    model.set("src", "C:/elsewhere")
    mixed._context_changed()
    check("实验切换后标明仍是打开时的结果", not mixed.banner.isHidden()
          and "实验已切换" in mixed.banner.text())
    mixed.done(0)
    total = passed + failed
    print(f"particle explorer (D-063/D-064): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
