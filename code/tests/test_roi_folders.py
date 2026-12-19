"""One ROI for the whole batch by default, and ROI results kept apart at every step.

2026-10-10, from a run that stopped on 'rz50 - 561': mask_whole_im is global
but ROIs were per dataset, so drawing them on one sample left its batch-mate
with none. Now ROIs drawn "for the batch" (key ``*``) cover every sample that
has none of its own; a sample's own ROIs still win.

And because products are found by name, a ROI run used to overwrite the
whole-field results of the same name. ROI-dependent steps (2a, 2c and 4-9) now
write into a ``ROI<n>_<8 hex>`` sub-folder; cross-dataset products go to the
batch's common folder, or ``ROImix_<hex>`` when the samples' ROIs differ.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import loadmat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import safi_config as cfg  # noqa: E402
import safi_detect as sd  # noqa: E402
import safi_store as store  # noqa: E402
from safi_qt import model as M  # noqa: E402
import test_analysis_roi_end_to_end as roi_test  # noqa: E402

count = 0
BATCH = cfg.BATCH_ROI_KEY
ROI_A = roi_test.ROI
ROI_B = roi_test.ROI2


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def main():
    base = {"mask_whole_im": False, "par_frame_select": [0, 0]}

    # -- which ROIs a sample uses --------------------------------------
    batch_only = dict(base, analysis_rois_by_dataset={BATCH: [ROI_A]})
    check("没单独设置的样品用本批默认 ROI",
          cfg.analysis_rois_for_dataset("rz50 - 561", batch_only) == [ROI_A])
    mixed = dict(base, analysis_rois_by_dataset={BATCH: [ROI_A],
                                                 "rz50 - 405": [ROI_B]})
    check("单独设置的样品用自己的 ROI",
          cfg.analysis_rois_for_dataset("rz50 - 405", mixed) == [ROI_B])
    check("同一批其他样品仍用本批默认",
          cfg.analysis_rois_for_dataset("rz50 - 561", mixed) == [ROI_A])
    try:
        cfg.analysis_rois_for_dataset(
            "x", dict(base, analysis_rois_by_dataset={"y": [ROI_A]}))
    except ValueError as exc:
        check("既无单独 ROI 也无本批默认时说明怎么办", "本批默认" in str(exc))
    else:
        raise AssertionError("无 ROI 的样品没有报错")
    check("整幅图像分析时不用任何 ROI",
          cfg.analysis_rois_for_dataset(
              "x", dict(batch_only, mask_whole_im=True)) is None)

    # -- where results go -------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "output")
        whole = dict(cfg.DEFAULTS, out=out, src=tmp, datasets=["A", "B"],
                     dataset_paths="A=A;B=B", mask_whole_im=True)
        same = dict(whole, mask_whole_im=False,
                    analysis_rois_by_dataset={BATCH: [ROI_A]})
        own_same = dict(same, analysis_rois_by_dataset={"A": [ROI_A],
                                                        "B": [ROI_A]})
        differ = dict(same, analysis_rois_by_dataset={BATCH: [ROI_A],
                                                      "B": [ROI_B]})
        tag = store.roi_variant("A", same)
        check("单个 ROI 的文件夹以 ROI 名称命名并带指纹",
              tag.startswith(f"ROI-{ROI_A['name']}_") and len(tag) == 14, tag)
        check("全图不分文件夹", store.roi_variant("A", whole) == "")
        check("同样的矩形不论本批默认还是单独设置，文件夹相同",
              store.roi_variant("A", own_same) == tag)
        check("矩形一变就换文件夹", store.roi_variant("B", differ) != tag)

        for step in ("step4", "step5", "step7", "step8", "step9"):
            check(f"{step} 按样品的结果进 ROI 文件夹",
                  store.result_dir(step, out, "A", same)
                  == os.path.join(out, tag))
        check("全图时第 4 步结果仍在输出根目录",
              store.result_dir("step4", out, "A", whole) == out)
        check("跨样品结果在同一 ROI 时进同一文件夹",
              store.result_dir("step8", out, None, same)
              == os.path.join(out, tag))
        mix = store.batch_variant(differ)
        check("样品 ROI 不同时跨样品结果进 ROImix 文件夹",
              mix.startswith("ROImix_")
              and store.result_dir("step8", out, None, differ)
              == os.path.join(out, mix))
        check("不受 ROI 影响的步骤不分文件夹（概览、漂移）",
              store.result_dir("step1", out, "A", same) == out
              and store.result_dir("step3b", out, "A", same) == out)

        # a step-4 product written with a ROI is read back with it, and is
        # not visible to (or overwritten by) the whole-field run
        store.save("step4", "bursts_A_th4", {"x": np.arange(3)},
                   cfg_dict=same, out=out, dataset="A")
        store.save("step4", "bursts_A_th4", {"x": np.arange(5)},
                   cfg_dict=whole, out=out, dataset="A")
        roi_z, _ = store.load("step4", "bursts_A_th4", cfg_dict=same, out=out,
                              dataset="A")
        whole_z, _ = store.load("step4", "bursts_A_th4", cfg_dict=whole,
                                out=out, dataset="A")
        check("ROI 与全图的第 4 步结果同名但互不覆盖",
              len(roi_z["x"]) == 3 and len(whole_z["x"]) == 5)
        try:
            store.load("step4", "bursts_B_th4", cfg_dict=same, out=out,
                       dataset="B")
        except store.MissingProduct:
            check("ROI 运行不会退回去读全图结果", True)
        else:
            raise AssertionError("ROI 运行读到了别处的结果")
        store.save("step4", "bursts_B_th4", {"x": np.arange(2)},
                   cfg_dict=whole, out=out, dataset="B")
        try:
            store.load("step4", "bursts_B_th4", cfg_dict=same, out=out,
                       dataset="B")
        except store.MissingProduct:
            check("只有全图结果时 ROI 运行报缺失，而不是拿全图顶替", True)
        else:
            raise AssertionError("ROI 运行拿了全图结果")

    # -- each ROI is its own pass ------------------------------------------
    two = dict(cfg.DEFAULTS, datasets=["A", "B"], mask_whole_im=False,
               par_frame_select=[0, 0],
               analysis_rois_by_dataset={BATCH: [ROI_A, ROI_B]})
    check("两个 ROI 即两轮", cfg.analysis_roi_passes(two) == 2)
    passes = M.roi_passes("step3c_filter.py", [two])
    check("2c 每个 ROI 一轮", [p["analysis_roi_index"] for p in passes] == [1, 2])
    check("第 i 轮只用第 i 个 ROI",
          [cfg.analysis_rois_for_dataset("A", p) for p in passes]
          == [[ROI_A], [ROI_B]])
    check("两轮写进两个不同的文件夹",
          store.roi_variant("A", passes[0]) != store.roi_variant("A", passes[1])
          and store.roi_variant("A", passes[0]).startswith("ROI-A_")
          and store.roi_variant("A", passes[1]).startswith("ROI-B_"))
    for script in ("step4_kinetics.py", "step5_paired.py", "step7_autocorr.py",
                   "step8_concentration.py", "step9_crosscorr.py"):
        check(f"{script} 也每个 ROI 一轮",
              len(M.roi_passes(script, [two])) == 2)
    only = M.roi_passes("step3a_detect.py", [two])
    check("2a 只跑一次且按全图检测",
          len(only) == 1 and only[0]["mask_whole_im"] is True)
    check("不受 ROI 影响的步骤只跑一次",
          len(M.roi_passes("step1_survey.py", [two])) == 1
          and len(M.roi_passes("step3b_drift.py", [two])) == 1)
    check("全图时不展开", M.roi_passes(
        "step3c_filter.py", [dict(two, mask_whole_im=True)]) == [
            dict(two, mask_whole_im=True)])
    uneven = dict(two, analysis_rois_by_dataset={"A": [ROI_A, ROI_B],
                                                 "B": [ROI_A]})
    try:
        M.roi_passes("step3c_filter.py", [uneven])
    except ValueError as exc:
        check("同批样品 ROI 个数不同则拒绝并列出", "A 2 个" in str(exc)
              and "B 1 个" in str(exc), str(exc))
    else:
        raise AssertionError("ROI 个数不同没有被拒绝")

    # -- end to end: one ROI drawn for the batch covers both samples ------
    with tempfile.TemporaryDirectory() as tmp:
        names = ["rz50 - 405", "rz50 - 561"]
        for name in names:
            folder = os.path.join(tmp, name)
            os.makedirs(folder)
            roi_test.movie(folder)
        settings = dict(cfg.DEFAULTS)
        settings.update(
            src=tmp, out=os.path.join(tmp, "output"), datasets=names,
            dataset_paths=";".join(f"{n}={n}" for n in names),
            signal=names[0], control="", fluorophores=["Cy5"],
            active_fluorophore="Cy5", concentrations=[1.0, 2.0], start=1,
            stop=15, bkg_back=1, bkg_fwd=1, use_drift=False, workers=1,
            chunk_auto=False, chunk=20, k=4.0, show_figs=False,
            log_frames=False, engine="matlab", auto_matlab_fig=False,
            recon_px_nm=200.0, use_sigma=False, use_int=False, use_err=False,
            use_ellip=False, use_r2=False, use_sgmxy=False, use_sm=False,
            use_sgm_or_int=False, mask_whole_im=True, par_frame_select=[0, 0],
            analysis_rois_by_dataset={BATCH: roi_test.ROIS})
        config = os.path.join(tmp, "config.json")

        def run(script):
            with open(config, "w", encoding="utf-8") as stream:
                json.dump(settings, stream)
            return subprocess.run(
                [sys.executable, script], cwd=CODE,
                env=dict(os.environ, SAFI_CONFIG=config), capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=600)

        # -- 1c before any 1a: the refusal says plainly that there is no 1a,
        #    where it looked and what to do (2026-11-08). The old text read
        #    like a ROI problem to the operator.
        first, second = names
        result = run("step3c_filter.py")
        said = result.stdout + result.stderr
        check("没有 1a 时 1c 直说还没有 1a 结果、找过哪里、怎么办",
              result.returncode == 2
              and f"{first} 还没有 1a 结果，1c 没有可筛的定位" in said
              and f"{first} 里没有 fitted_{first}_th*.mat" in said
              and f"怎么办：先对 {first} 运行 1a。" in said
              and "没有可用的 1a 定位产物" not in said, said[-1500:])
        check("多个数据集时说明 1c 一个都没筛，并说怎样只跑一部分",
              "1c 还没开始筛任何数据集" in said
              and f"只启用 {first}（否则其它数据集的 1a 也会重跑）" in said
              and f"只想先跑 {second} 的 1c，就取消 {first} 的「启用」" in said,
              said[-1500:])
        settings["mask_whole_im"] = False       # the batch ROIs in effect
        result = run("step3c_filter.py")
        said = result.stdout + result.stderr
        check("画了 ROI 时说明全图和 ROI 文件夹都找过、1a 按全图跑即可",
              result.returncode == 2
              and "当前 ROI 的子文件夹 ROI" in said
              and "面板上 1a 总按全图检测，1c 再从中按 ROI 提取" in said,
              said[-1500:])
        settings["mask_whole_im"] = True

        for script in ("step3a_detect.py", "step3c_filter.py"):
            result = run(script)
            check(f"全图 {script} 正常结束", result.returncode == 0,
                  result.stdout[-1500:] + result.stderr[-1500:])
        settings["mask_whole_im"] = False          # the batch ROIs, drawn once
        passes = M.roi_passes("step3c_filter.py", [settings])
        check("两个 ROI 展开成两轮 2c", len(passes) == 2)
        base_settings = settings
        for number, pass_cfg in enumerate(passes, 1):
            settings = pass_cfg
            result = run("step3c_filter.py")
            check(f"第 {number} 个 ROI：两个样品的 2c 都跑完（不因第二个样品停下）",
                  result.returncode == 0
                  and result.stdout.count("按当前 1 个 ROI 提取") == 2,
                  result.stdout[-2000:] + result.stderr[-1500:])
        settings = base_settings
        for name in names:
            folders = {}
            for roi in roi_test.ROIS:
                found = [p for p in glob.glob(os.path.join(
                    tmp, name, f"ROI-{roi['name']}_*")) if os.path.isdir(p)]
                check(f"{name} 的 ROI {roi['name']} 有自己的文件夹",
                      len(found) == 1, str(found))
                folders[roi["name"]] = found[0]
            check(f"{name} 没有把两个 ROI 合成一组",
                  not glob.glob(os.path.join(tmp, name, "ROI2_*")))
            for roi in roi_test.ROIS:
                folder = folders[roi["name"]]
                record = json.load(open(os.path.join(folder, "rois.json"),
                                        encoding="utf-8"))
                check(f"{name}/ROI-{roi['name']} 的 rois.json 只记这一个 ROI",
                      record["source"] == "本批默认" and record["rois"] == [roi])
                ev = loadmat(os.path.join(folder, f"events_{name}_th4.mat"))[
                    "events_fitted"]
                rows = ev[:, sd.COL["row"]]
                cols = ev[:, sd.COL["col"]]
                inside = roi_test.ROIS.index(roi)
                spot = roi_test.INSIDE if inside == 0 else roi_test.INSIDE2
                other = roi_test.INSIDE2 if inside == 0 else roi_test.INSIDE
                # by the rule 2a and 2c share: the peak pixel is inside THIS
                # ROI (a fit may wander off its peak, so not the centre)
                import safi_regional
                peaks = np.column_stack([ev[:, sd.COL["peak_row"]],
                                         ev[:, sd.COL["peak_col"]]])
                own = safi_regional.select_roi_points(peaks, roi)[0]
                check(f"{name}/ROI-{roi['name']} 只含这个 ROI 内的事件",
                      len(ev) > 0 and own.all()
                      and roi_test.near(rows, cols, spot).any()
                      and not roi_test.near(rows, cols, other).any(),
                      f"{len(ev)} 条，ROI 内 {int(own.sum())}")
            check(f"{name} 的全图 2c 结果仍在", os.path.isfile(
                os.path.join(tmp, name, f"events_{name}_th4.mat")))

    print(f"\nROI 文件夹与本批默认 ROI: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
