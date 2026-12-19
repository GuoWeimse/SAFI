"""Run every test in one go.

    python run_tests.py            # 全部（E 盘实测 241 秒）
    python run_tests.py --fast     # 跳过需要读真实影片的（实测 160 秒）

这两个数是 2026-08-07 在 E 盘实测的，比从前写的"15 分钟 -> 1 分钟"快得多。
没有查是什么让它变快的——可能是盘、可能是刚复制完页缓存是热的、也可能是
v1.4 那次 read_indices 修复之后就没人重新计时过。所以别把它当基准，
要比就重新量。`--fast` 真正稳定的价值是**不需要原始数据在场**，不是省时间。

Anything that touches E:\\SAFI\\data is marked slow: it reads thousands of TIFFs
and needs the raw data present. The rest is self-contained -- synthetic inputs
and a hidden Tk root -- so a fresh clone can verify the logic without the data.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "tests")

sys.path.insert(0, HERE)
import safi_console          # noqa: E402

# This runner is the one that used to fail from a plain Chinese terminal: it
# echoes each test's last line, and several of those carry ⚠ or µ, so the whole
# summary table died on a GBK console after every test had already passed.
safi_console.setup()

# (path, needs the raw movies?)
SUITE = [
    # first: it takes a second and catches the refactor leftovers that would
    # otherwise only surface eight minutes later, in the real-movie tests
    ("check_static.py", False),
    # 两套实现的采集常数必须一致。曾经不一致过：面板 177.8 / 脚本 266.7，
    # 差 1.5 倍且两边都不报错，谁走哪条路径就拿到哪个答案
    ("check_matlab_consistency.py", False),
    ("safi_console.py", False),        # 中文终端能不能跑，本身就是一条测试
    ("test_core.py", False),
    ("tests/test_matlab_compat.py", False),
    ("tests/test_matlab_export.py", False),
    ("tests/test_mat_storage.py", False),
    # 超过 2 GB 的变量：v7.3 读写与 2a 的大小预估（D-038）
    ("tests/test_mat73.py", False),
    ("tests/test_size_projection.py", False),
    # 本机 MATLAB 读写 v7.3，启动 MATLAB 要一两分钟（没有 MATLAB 时跳过）
    ("tests/test_mat73_matlab.py", True),
    ("tests/test_background_export.py", False),
    ("tests/test_step3_matlab_wiring.py", False),
    ("test_kinetics.py", False),
    ("safi_drift.py", False),          # 合成位移自检
    ("tests/test_multireg.py", False), # 多浓度亚像素配准与质量门
    ("tests/test_drift_registration_scope.py", False), # 分浓度漂移坐标与全数据集斑点核验
    ("safi_laser.py", False),          # 合成光斑自检
    ("safi_recon.py", False),          # 合成定位点的渲染自检
    ("tests/test_regional_core.py", False),
    ("tests/test_step6_regional.py", False),
    ("tests/test_step4_edge.py", False),   # 空事件目录 / 列名跟随列数
    ("tests/test_step5_guard.py", False),  # 漂移未支持 / 低质量配准必须停止
    ("tests/test_npy.py", False),          # .npy 与 TIFF 目录必须同结果
    ("tests/test_dataset_mapping.py", False), # 嵌套目录映射贯穿检测核心
    ("tests/test_artifact_routing.py", False), # 单数据集目录与旧根目录精确兼容
    ("tests/test_output_layout.py", False), # 单数据集与汇总产物分流
    ("tests/test_dataset_markers.py", False), # 每个浓度独立保存手动标记
    ("tests/test_drift_compare.py", False), # marker 与 xcorr 对照统计
    ("tests/test_multi_roi_xcorr.py", False),
    # 只跑框架自检（合成数据）：完整实验要读真实影片，见 ml/README.md
    ("tests/test_projects.py", False),
    ("tests/test_dataset_thresholds.py", False),
    ("tests/test_step3_sweep.py", False),
    # 多阈值单遍：与逐阈值分别跑必须逐字节一致
    ("tests/test_multi_threshold.py", False),
    # 漂移独立成步（2b）：测一次存表，2c 恰好施加一次
    ("tests/test_drift_step.py", False),
    # s1/s3 新参数：sgm_flt 行、FIL_N、threshold_dftcorr、分段、objects、分析 ROI
    ("tests/test_step3_params.py", False),
    # detect_compat / fit_kernel：逐字复现 iQ_pkfnd_th_seg 的候选选取
    ("tests/test_matlab_detect_compat.py", False),
    # 对拍脚本按配置选 MATLAB 寻峰函数（D-053）；合成导出，不需要 MATLAB
    ("tests/test_crosscheck_harness.py", False),
    # Run Analysis Preview：显示的帧必须是 2a 真正分析的那一帧
    ("tests/test_detection_preview.py", False),
    # MJPG AVI 容器（不依赖 OpenCV）与预览的亮度/对比度
    ("tests/test_video_export.py", False),
    # 检测预览的亮度、对比度、伽马、色表（D-060）：只改显示，默认逐位不变
    ("tests/test_frame_tone.py", False),
    # Python → MATLAB：s3 的 DFT_dr_ave_all、取颗粒链、自相关、互相关
    ("tests/test_matlab_reverse_bridge.py", False),
    # ThunderSTORM v1.3 移植：滤波/检测/阈值公式（数值对拍见各测试文件）
    # 每个 ts_* 键都要真正到达管线，且默认路径数值不变
    ("tests/test_thunderstorm_params.py", False),
    ("tests/test_thunderstorm_filters.py", False),
    ("tests/test_thunderstorm_detectors.py", False),
    ("tests/test_thunderstorm_fitting.py", False),
    ("tests/test_thunderstorm_p1d.py", False),
    ("tests/test_thunderstorm_imagej.py", False),
    ("tests/test_thunderstorm_bridge.py", False),
    ("tests/test_thunderstorm_camera.py", False),
    ("tests/test_representation.py", False),
    ("tests/test_preview_export_span.py", False),
    ("tests/test_ninepanel_bins.py", False),
    ("tests/test_fig2_density.py", False),
    ("tests/test_mask_tone.py", False),
    ("tests/test_matlab_fig_export.py", False),
    ("tests/test_link_bursts_fast.py", False),
    # 2c 预览：真跑一遍 2a/2c 再比对预览出的图 1/图 2，并驱动预览窗口
    ("tests/test_filter_preview.py", False),
    ("tests/test_analysis_roi_end_to_end.py", False),
    ("tests/test_memory_adaptive.py", False),
    ("tests/test_reference_image.py", False),
    ("tests/test_roi_folders.py", False),
    ("tests/test_analysis_roi_persistence.py", False),
    ("tests/test_run_state.py", False),
    ("tests/test_run_overview.py", False),
    ("tests/test_compare_sweep.py", False),
    ("tests/test_roi_map.py", False),
    ("tests/test_particle_view.py", False),
    ("tests/test_workbench.py", False),
    # the image analysis workbench (D-065): the worker's view / frame / pick
    # on a synthetic experiment, and the window itself
    ("tests/test_workbench_view.py", False),
    ("tests/test_workbench_ui.py", False),
    # the data import home page (D-066)
    ("tests/test_experiment_page.py", False),
    # the particle kinetics results page (D-067): 1a → 5a on a synthetic
    # four-movie experiment, the page and the window
    ("tests/test_results_page.py", False),
    # each dataset's own pixel size, several datasets at once, batch preview
    # videos, the frame reader's retries (D-068)
    ("tests/test_dataset_pixel.py", False),
    # optical images beside the movie folders: not datasets, their masks (D-070)
    ("tests/test_om_masks.py", False),
    # 快速上手: the steps, their buttons, 「启动时不再显示」, the shipped guide (D-073)
    ("tests/test_guide.py", False),
    # a colleague's first start: no experiment, nothing of this computer's (D-074)
    ("tests/test_first_start.py", False),
    ("tests/test_ui_modes.py", False),
    ("tests/test_shortcuts.py", False),
    ("tests/test_review2_fixes.py", False),
    ("tests/test_thunderstorm_pipeline.py", False),
    ("tests/test_thunderstorm_matlab_import.py", False),
    ("tests/test_thunderstorm_engine.py", False),
    ("tests/test_thunderstorm_full_pipeline.py", False),
    ("tests/test_progress.py", False),
    ("tests/test_checkpoint.py", False),
    ("tests/test_figures.py", False),
    # 可缩放的图：PNG 旁的 .pyzw、安全加载、像 MATLAB 一样缩放的看图窗（D-055）
    ("tests/test_live_figure.py", False),
    # 1c 预览里在图 2 上画可旋转的分析 ROI（D-057）
    ("tests/test_roi_tool.py", False),
    # 1c 按 mask 区分样品附近的事件：突出显示或只保留，默认不区分（D-058/D-059）
    ("tests/test_sample_mask.py", False),
    ("tests/test_step2_contrast.py", False),
    ("tests/test_step_dataset_k.py", False),
    ("tests/test_docs_consistency.py", False),
    ("tests/test_runner_summary.py", False),
    ("tests/test_output_default.py", False),
    ("tests/test_npz_viewer.py", False),
    ("tests/test_figure_discovery.py", False),
    ("tests/test_step8_concentration.py", False),
    ("tests/test_step9_crosscorr.py", False),
    ("tests/test_app_entry.py", False),
    ("ml/benchmark.py", False),
    ("tests/test_atomic_store.py", False),
    # Qt 面板：面板配置面、启动路径与数据集启停
    ("tests/test_qt_panel.py", False),
    ("tests/test_flags.py", True),
    # 不需要影片：被测的性质正是「读任何一帧之前就拒绝」
    ("tests/test_reference.py", False),
]
EXTRA_ARGS = {"langmuir_fit.py": ["--selftest"], "pixcal.py": ["--selftest"],
              "safi_console.py": ["--selftest"],
              "ml/benchmark.py": ["--selftest"]}
SUITE.insert(6, ("langmuir_fit.py", False))
SUITE.insert(7, ("pixcal.py", False))
#: why --fast leaves a slow test out, where it is not the raw movies
SKIP_REASONS = {"tests/test_mat73_matlab.py": "需要启动 MATLAB"}
#: checks that read files only the full repository has: skipped, with the
#: reason, where the file is absent -- the public export leaves out the
#: MATLAB reference programs and the internal records (D-076)
NEEDS = {"check_matlab_consistency.py": ("matlab/v9_20240724_th_seg", "需要 MATLAB 原程序（公开版不含）"),
         "tests/test_docs_consistency.py": ("STATUS.md", "核对内部文档（公开版不含）")}


def summary_counts(rows):
    """Return mutually exclusive outcome counts for runner rows."""
    return {"passed": sum(row[1] == "ok" for row in rows),
            "skipped": sum(row[1] == "skip" for row in rows),
            "failed": sum(row[1] == "FAIL" for row in rows),
            "total": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="跳过需要真实影片的")
    a = ap.parse_args()

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("SAFI_CONFIG", None)      # a stray config would skew every result
    rows, t0 = [], time.time()
    for rel, slow in SUITE:
        if slow and a.fast:
            rows.append((rel, "skip", SKIP_REASONS.get(rel, "需要真实影片"), 0.0))
            continue
        if rel in NEEDS and not os.path.exists(
                os.path.join(os.path.dirname(HERE), NEEDS[rel][0])):
            rows.append((rel, "skip", NEEDS[rel][1], 0.0))
            continue
        t = time.time()
        cmd = [sys.executable, os.path.join(HERE, rel)] + EXTRA_ARGS.get(rel, [])
        r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        last = [l for l in (r.stdout or "").strip().splitlines() if l.strip()]
        rows.append((rel, "ok" if r.returncode == 0 else "FAIL",
                     last[-1].strip() if last else "(无输出)", time.time() - t))
        if r.returncode != 0 and r.stderr:
            rows[-1] = rows[-1][:2] + (r.stderr.strip().splitlines()[-1][:70],
                                       rows[-1][3])

    print(f"{'测试':<28s}{'':6s}{'结果':<48s}{'秒':>7s}")
    print("-" * 92)
    for rel, st, note, dt in rows:
        print(f"{rel:<28s}{st:<6s}{note:<48s}{dt:7.1f}")
    print("-" * 92)
    counts = summary_counts(rows)
    print(f"{counts['passed']} 通过  {counts['skipped']} 跳过  "
          f"{counts['failed']} 失败  共 {counts['total']}    "
          f"总计 {time.time()-t0:.0f} 秒")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
