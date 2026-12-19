"""Tiny stdout progress protocol and non-scientific runtime history."""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile

PREFIX = "SAFI_PROGRESS "

# Conservative first-run seconds per unit, replaced by local history after one
# success. These are UI estimates only and deliberately stay out of fingerprints.
SECONDS_PER_UNIT = {
    "step1_survey.py": 0.002,
    "step2_threshold.py": 0.025,
    "step3_events.py": 0.018,
    "step3a_detect.py": 0.018,
    "step3b_drift.py": 4.0,
    "step3c_filter.py": 20.0,
    "step4_kinetics.py": 4.0,
    "step5_paired.py": 0.004,
    "step6_montage.py": 0.08,
    "step6_regional_recon.py": 0.6,
    "step7_autocorr.py": 3.0,
    "step8_concentration.py": 0.03,
}


def emit(done, total, unit, label="", stream=None):
    stream = stream or sys.stdout
    payload = {"done": float(done), "total": None if total is None else float(total),
               "unit": str(unit), "label": str(label)}
    print(PREFIX + json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
          file=stream, flush=True)


def parse(line):
    line = str(line).strip()
    if not line.startswith(PREFIX):
        return None
    try:
        value = json.loads(line[len(PREFIX):])
        done, total = float(value["done"]), value.get("total")
        total = None if total is None else float(total)
        if done < 0 or (total is not None and (total <= 0 or done > total)):
            return None
        return {"done": done, "total": total, "unit": str(value.get("unit", "")),
                "label": str(value.get("label", ""))}
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def workload(script, cfg, rows):
    enabled = [r for r in rows if r.get("enabled", True)]
    frames = [max(0, int(r.get("frames") or 0)) for r in enabled]
    start, stop = max(0, int(cfg.get("start", 0))), int(cfg.get("stop", -1))
    analysed = sum(max(0, (n if stop <= 0 else min(n, stop)) - start) for n in frames)
    if script == "step1_survey.py":
        return max(1.0, sum(frames) / max(1, int(cfg.get("survey_stride", 1)))), "抽样帧"
    if script == "step2_threshold.py":
        n = max(0, int(cfg.get("sweep_stop", 0)) - int(cfg.get("sweep_start", 0)))
        return max(1.0, n * len(enabled) * len(cfg.get("thresholds", []))), "阈值帧"
    if script in ("step3b_drift.py", "step3c_filter.py"):
        return max(1.0, len(enabled)), "数据集"
    if script in ("step3_events.py", "step3a_detect.py"):
        return max(1.0, analysed), "分析帧"
    if script == "step5_paired.py":
        return max(1.0, analysed), "轨迹帧"
    if script == "step6_montage.py":
        return max(1.0, float(cfg.get("n_particles", 1))), "颗粒"
    if script == "step6_regional_recon.py":
        datasets = [str(value) for value in cfg.get("datasets", [])] or ["dataset"]
        rois = cfg.get("regional_roi_state", {}).get("reference_rois", [])
        # Header/event and render-grid terms keep a first estimate useful even
        # before any local timing sample exists; missing artifacts fall back to
        # the full requested figure set.
        header_events = sum(max(0, int(row.get("events_count", row.get("frames", 0))
                                       or 0)) for row in enabled)
        grid = 0.25
        for roi in rois:
            try:
                grid += (float(roi.get("width_px", 100))
                         * float(roi.get("height_px", 100))
                         * float(cfg.get("pixel_nm", 100)) ** 2
                         / max(float(cfg.get("recon_px_nm", 20)) ** 2, 1.0)
                         / 1e6)
            except (AttributeError, TypeError, ValueError):
                grid += 0.25
        return max(1.0, len(datasets) * max(1, len(rois))
                   * (1.0 + header_events / 100000.0 + grid)), "区域重建工作"
    if script == "step8_concentration.py":
        return max(1.0, len(enabled) * float(cfg.get("n_particles", 1))), "浓度×颗粒"
    return max(1.0, len(enabled)), "数据集"


def _key(script, cfg, unit):
    root = os.path.normcase(os.path.abspath(str(cfg.get("src", "") or ".")))
    out = os.path.normcase(os.path.abspath(str(cfg.get("out", "") or ".")))
    return "|".join((root, out, script, str(cfg.get("dataset_structure", "")),
                     str(cfg.get("control_state", "")), unit))


def _load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save(path, value):
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".safi_timing_", suffix=".json", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def estimate(path, script, cfg, rows):
    work, unit = workload(script, cfg, rows)
    samples = list(_load(path).get(_key(script, cfg, unit), []))[-5:]
    if samples:
        seconds = statistics.median(float(v) for v in samples) * work
        source = f"历史校正（{len(samples)} 次）"
    else:
        seconds = SECONDS_PER_UNIT.get(script, 1.0) * work
        source = "首次粗略估计（暂无历史记录）"
    return {"seconds": max(1.0, float(seconds)), "source": source,
            "samples": len(samples), "work": work, "unit": unit}


def record_success(path, script, cfg, rows, seconds):
    if not seconds or seconds <= 0:
        return
    work, unit = workload(script, cfg, rows)
    history = _load(path)
    key = _key(script, cfg, unit)
    history[key] = (list(history.get(key, [])) + [float(seconds) / work])[-5:]
    _save(path, history)
