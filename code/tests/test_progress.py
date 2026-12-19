"""Progress protocol and conservative timing estimates."""
from __future__ import annotations

import io
import os
import sys
import tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_progress as progress  # noqa: E402

checks = []


def check(name, condition):
    checks.append((name, bool(condition)))


stream = io.StringIO()
progress.emit(3, 10, "分块", "100nM k=7", stream=stream)
event = progress.parse(stream.getvalue())
check("protocol roundtrip", event == {"done": 3.0, "total": 10.0,
                                      "unit": "分块", "label": "100nM k=7"})
check("ordinary log ignored", progress.parse("100/200 frames") is None)
check("invalid progress ignored", progress.parse(progress.PREFIX + '{"done":11,"total":10}') is None)
check("unknown total allowed", progress.parse(progress.PREFIX +
      '{"done":2,"total":null,"unit":"阶段","label":"拟合"}')["total"] is None)

rows = [{"enabled": True, "frames": 1000}, {"enabled": False, "frames": 9000}]
cfg = {"src": "X:/experiment", "out": "X:/experiment/output",
       "dataset_structure": "single", "control_state": "without_control",
       "start": 200, "stop": -1, "survey_stride": 5, "sweep_start": 100,
       "sweep_stop": 300, "thresholds": [6, 7, 8], "n_particles": 300}
work, unit = progress.workload("step3_events.py", cfg, rows)
check("step3 workload uses enabled frames", (work, unit) == (800.0, "分析帧"))
regional_cfg = dict(cfg, datasets=["A", "B", "C"], recon_px_nm=20.0,
                    pixel_nm=100.0,
                    regional_roi_state={"reference_rois": [{"id": 1}, {"id": 2}]})
regional_work, regional_unit = progress.workload(
    "step6_regional_recon.py", regional_cfg, rows)
check("step6b ETA uses regional dataset, ROI and render-grid work",
      regional_unit == "区域重建工作" and regional_work > 6.0)

with tempfile.TemporaryDirectory() as tmp:
    history = os.path.join(tmp, "history.json")
    first = progress.estimate(history, "step3_events.py", cfg, rows)
    check("first run is rough estimate", first["source"] == "首次粗略估计（暂无历史记录）"
          and first["seconds"] > 0 and first["samples"] == 0)
    for seconds in (80, 96, 88, 120, 72, 800):
        progress.record_success(history, "step3_events.py", cfg, rows, seconds)
    learned = progress.estimate(history, "step3_events.py", cfg, rows)
    # only the most recent five are retained: median of 96,88,120,72,800 is 96
    check("history keeps recent five median", abs(learned["seconds"] - 96.0) < 1e-9
          and learned["samples"] == 5)
    check("history source labelled", learned["source"] == "历史校正（5 次）")
    other = dict(cfg, src="Y:/other")
    check("experiments isolated", progress.estimate(
        history, "step3_events.py", other, rows)["samples"] == 0)
    before = open(history, "rb").read()
    progress.record_success(history, "step3_events.py", cfg, rows, 0)
    check("non-success duration excluded", open(history, "rb").read() == before)

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
