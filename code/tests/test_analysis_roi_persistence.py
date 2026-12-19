"""Startup stays whole-field; ROI geometry is restored only on request."""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication
from safi_qt import model as M
from safi_qt.app import MainWindow
from safi_qt.panels.filter_page import FilterPage
import safi_store

ROI = {"id": 1, "name": "rod", "center": [32.5, 41],
       "width_px": 20, "height_px": 8.0, "angle_deg": 27.1}


def main():
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        # save() also records recent experiments; keep that inside this test.
        with patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")):
            model = M.Model()
            model.set("analysis_rois_by_dataset", json.dumps({"*": [ROI]}))
            model.set("mask_whole_im", "0")
            model.set("analysis_roi_index", "1")
            model.set("par_frame_select", "1,1")
            settings = os.path.join(tmp, "settings.json")
            model.save(settings)

            current = M.Model()
            with patch.object(M, "SETTINGS", settings):
                stub = SimpleNamespace(
                    model=current, refresh_datasets=lambda: None,
                    refresh_all=lambda: None, refresh_regional=lambda: None,
                    refresh_step_status=lambda: None)
                MainWindow._load_startup_settings(stub)
            assert current.flag("mask_whole_im"), "startup re-enabled old ROI"
            assert current.get("analysis_roi_index") == "0"
            assert json.loads(current.get("analysis_rois_by_dataset")) == {"*": [ROI]}

            # An explicit parameter load still reproduces the saved analysis.
            current.load(settings)
            assert not current.flag("mask_whole_im")
            original_folder = safi_store.roi_variant("sample", current.collect())
            roi_file = os.path.join(tmp, "analysis_rois.json")
            current.save_analysis_rois(roi_file)
            current.set("analysis_rois_by_dataset", "{}")
            current.set("mask_whole_im", "1")
            old_k = current.get("k")
            current.load_analysis_rois(roi_file)
            assert not current.flag("mask_whole_im")
            assert current.get("analysis_roi_index") == "0"
            assert json.loads(current.get("analysis_rois_by_dataset")) == {"*": [ROI]}
            assert current.get("par_frame_select") == "1, 1"
            assert current.get("k") == old_k
            assert safi_store.roi_variant("sample", current.collect()) == original_folder

            # Existing result folders have rois.json, not a whole parameter file.
            legacy = os.path.join(tmp, "rois.json")
            Path(legacy).write_text(json.dumps(
                {"dataset": "old", "source": "单独设置", "rois": [ROI]}),
                encoding="utf-8")
            current.load_analysis_rois(legacy, dataset="new")
            assert json.loads(current.get("analysis_rois_by_dataset")) == {"new": [ROI]}
            assert current.get("par_frame_select") == "0, 0"
            Path(legacy).write_text(json.dumps(
                {"dataset": "old", "source": "本批默认", "rois": [ROI]}),
                encoding="utf-8")
            current.load_analysis_rois(legacy, dataset="new")
            assert json.loads(current.get("analysis_rois_by_dataset")) == {"*": [ROI]}
            current.load_analysis_rois(settings)
            assert json.loads(current.get("analysis_rois_by_dataset")) == {"*": [ROI]}

            before = {key: current.get(key) for key in current.vars}
            for bad in ({}, {"rois": []}, {"rois": [dict(ROI, width_px=-1)]},
                        {"rois": [ROI, ROI]},
                        {"analysis_rois_by_dataset": {"*": [ROI]},
                         "par_frame_select": [9, 9]}):
                Path(legacy).write_text(json.dumps(bad), encoding="utf-8")
                try:
                    current.load_analysis_rois(legacy)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"invalid ROI file accepted: {bad}")
                assert before == {key: current.get(key) for key in current.vars}

            page = FilterPage(current)
            page.set_mask_datasets(["sample"])
            current.set("mask_whole_im", "1")
            app.processEvents()
            assert "全图" in page.mask_rois.text() and "未启用" in page.mask_rois.text()
            assert page.save_rois_button.text() == "保存 ROI…"
            assert page.load_rois_button.text() == "载入 ROI…"
            emitted = []
            page.save_rois.connect(lambda: emitted.append("save"))
            page.load_rois.connect(lambda: emitted.append("load"))
            page.save_rois_button.click()
            page.load_rois_button.click()
            assert emitted == ["save", "load"]
    print("analysis ROI startup / save / load / legacy / invalid input / UI: PASS")


if __name__ == "__main__":
    main()
