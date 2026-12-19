"""MATLAB→Python pipeline continuation: recognise and import each step's output.

The importers read the files MATLAB's s1/s2/s3 write and convert them into
the Python pipeline's own products (safi_store format), so every downstream
Python step (2c filter, 4 kinetics, 5 registration, 8/9 statistics) works
unchanged on top of MATLAB-produced data.

Usage:
    from safi_thunderstorm.matlab_import import import_matlab_results
    imported = import_matlab_results(matlab_output_dir, out_dir,
                                     datasets=["A"], start=200, stop=-1)
    # then run step3c_filter, step4, step5... normally

Recognised files (per the reference implementation):
    s1: XYZ_all_combo.mat, XYZ_count_combo.mat, XYZ_repeat_combo.mat,
        BKinfo_combo.mat, bkg_sub_frame.mat
    s2: DFT_dr_ave_all.mat
    s3: flt_new_sgm{S}_th{T}.mat, XYZ_all_sgm{S}_th{T}.mat, ...
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import safi_config as cfg  # noqa: E402
from safi_lazy import lazy  # noqa: E402

sd = lazy("safi_detect")  # imported on first use (D-071)
import safi_store as store  # noqa: E402
# MATLAB s1 saves its combos with -v7.3 since D-038: read v5 or v7.3
from safi_mat import load_matlab  # noqa: E402
from .bridge import _matlab_22_to_events  # noqa: E402


# ----------------------------------------------------- acquisition metadata
class MissingAcquisitionInfo(ValueError):
    """The import needs acquisition facts the MATLAB files do not carry.

    Raised instead of guessing. The previous importers wrote
    ``stop = start + 99999`` and ``frames = 0``, and fell back to ``k = 7``
    when no threshold could be parsed -- numbers that look like data and are
    not. An observation duration invented that way feeds straight into every
    rate in steps 4/7/8/9.
    """

    def __init__(self, dataset, missing, found=None):
        self.dataset = dataset
        self.missing = list(missing)
        self.found = dict(found or {})
        names = "、".join(self.missing)
        detail = ("；已从文件读到：" +
                  "，".join(f"{k}={v}" for k, v in self.found.items())
                  if self.found else "")
        super().__init__(
            f"{dataset}: MATLAB 产物里没有记录 {names}，无法据此继续{detail}。"
            f"请提供实际采集值（{names}），或指向带这些信息的采集配置。"
            f"不会用末事件帧或默认值代替——那会让速率类结果失真")


def read_analysed_frames(matlab_dir):
    """Analysed frame count from ``BKinfo_combo``, or None when absent.

    s1 fills ``BKinfo{n,1}`` once per analysed frame, so the row count is the
    real number of frames the run covered -- recorded in the file, which is
    the first place to look.

    The tempting alternative, ``max(XYZ_all(:,12))``, is the last frame that
    happened to contain an event. A movie usually ends with event-free frames,
    so that undercounts the observation window and inflates every rate. On the
    verified pd-tio2 product BKinfo gives 100 frames while only 99 distinct
    frames carry an event.
    """
    path = os.path.join(matlab_dir, "BKinfo_combo.mat")
    if not os.path.isfile(path):
        return None
    try:
        raw = load_matlab(path)["BKinfo_combo"]
    except (KeyError, ValueError, OSError):
        return None
    cell = np.atleast_2d(raw)
    total = 0
    for seg_idx in range(cell.shape[0]):
        block = cell[seg_idx, 0]
        block = np.asarray(block, float)
        if block.size:
            total += block.reshape(-1, block.shape[-1]).shape[0]
    return int(total) or None


def resolve_acquisition(matlab_dir, dataset, *, start=0, frames=None,
                        exp_time=None, pixel_nm=None):
    """Acquisition facts for an import: file record, then caller, then refuse.

    The order is the agreed one:

    1. what the MATLAB files themselves record (BKinfo's row count),
    2. a value the caller supplies from a corresponding acquisition config,
    3. refuse, naming what to supply -- never a stand-in.

    ``exp_time`` and ``pixel_nm`` are not recorded anywhere in s1/s2/s3's
    output, so they always come from the caller; they default to the project
    configuration, which *is* a verifiable acquisition config for the current
    experiment, and that is level 2 rather than a guess.
    """
    found = {}
    recorded = read_analysed_frames(matlab_dir)
    if recorded:
        found["frames"] = recorded
    resolved_frames = frames if frames else recorded
    missing = []
    if not resolved_frames:
        missing.append("分析帧数")
    try:
        # the dataset's own movie record first (D-052)
        exp = exp_time if exp_time else cfg.exp_time_for(dataset)
    except ValueError:
        exp = 0.0
    if not exp or exp <= 0:
        missing.append("曝光时间")
    pix = pixel_nm if pixel_nm else float(cfg.get("pixel_nm"))
    if not pix or pix <= 0:
        missing.append("像元尺寸")
    if missing:
        raise MissingAcquisitionInfo(dataset, missing, found)
    return {"start": int(start), "frames": int(resolved_frames),
            "stop": int(start) + int(resolved_frames),
            "exp_time": float(exp), "pixel_nm": float(pix),
            "frames_source": "BKinfo_combo" if (recorded and not frames)
                             else "caller",
            "duration_s": int(resolved_frames) * float(exp)}


def import_capabilities(acquisition):
    """What an imported product may be used for, given what is known.

    Coordinates alone are enough to draw a localisation map; a rate or a
    dwell time needs the observation window, so kinetics stays blocked until
    the frame count and exposure are real.
    """
    frames = int(acquisition.get("frames", 0) or 0)
    exp = float(acquisition.get("exp_time", 0.0) or 0.0)
    kinetics = frames > 0 and exp > 0
    return {"localisation": True, "kinetics": kinetics,
             "reason": "" if kinetics else "缺少可信的分析帧数或曝光时间"}


def _write_import_record(out_dir, dataset, matlab_dir, acquisition, extra=None,
                         step="step3a"):
    """Persist where an imported product's metadata came from.

    Level 3 of the resolution order ends with "save an import record", and it
    applies to levels 1 and 2 as well: months later, "frames=100" is only
    trustworthy if it says whether it was read from BKinfo or typed in.

    ``step`` keeps one record per imported stage: an s1 import and an s3
    import of the same dataset describe different products, so the second
    must not overwrite the first's provenance.
    """
    import json
    record = {"dataset": dataset, "matlab_dir": os.path.abspath(matlab_dir),
              "acquisition": acquisition}
    record.update(extra or {})
    folder = store.result_dir(step, out_dir)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"matlab_import_{dataset}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    return path


def _read_cell(file_path, variable):
    """Read a MATLAB cell variable; returns the stacked matrix or None."""
    if not os.path.isfile(file_path):
        return None
    data = load_matlab(file_path)
    if variable not in data:
        return None
    combo = np.atleast_2d(data[variable])
    matrices = []
    for i in range(combo.shape[0]):
        for j in range(combo.shape[1]):
            cell = combo[i, j]
            if cell is not None and getattr(cell, "size", 0) > 0:
                matrices.append(np.asarray(cell, float))
    return np.vstack(matrices) if matrices else None


#: the product files each MATLAB step writes, in the order they are produced
STAGE_FILES = (
    ("s1", "XYZ_all_combo.mat", "拟合事件表"),
    ("s1", "BKinfo_combo.mat", "每分析帧的背景与阈值"),
    ("s2", "DFT_dr_ave_all.mat", "漂移表"),
)


def probe_matlab_dir(matlab_dir):
    """What an import could resolve from ``matlab_dir``, without importing.

    Level 3 of the resolution order is "ask the user and save an import
    record", and asking is only possible if something can say *what* is
    missing before the import runs. This reports exactly that, and raises
    nothing: the caller (the GUI) shows it and fills the gaps.
    """
    present = {}
    for stage, name, caption in STAGE_FILES:
        path = os.path.join(str(matlab_dir), name)
        present[name] = {"stage": stage, "caption": caption,
                         "exists": os.path.isfile(path)}
    frames = read_analysed_frames(matlab_dir)
    recorded = read_recorded_thresholds(matlab_dir)
    from_names = _detect_thresholds(matlab_dir)
    th_num = None
    combo_path = os.path.join(str(matlab_dir), "XYZ_all_combo.mat")
    if os.path.isfile(combo_path):
        try:
            th_num = int(np.atleast_2d(
                load_matlab(combo_path)["XYZ_all_combo"]).shape[1])
        except (KeyError, ValueError, OSError):
            th_num = None
    missing = []
    if not frames:
        missing.append("分析帧数")
    if th_num and len(recorded) < th_num and len(from_names) < th_num:
        missing.append("阈值 k")
    return {"dir": os.path.abspath(str(matlab_dir)), "files": present,
            "frames": frames,
            "frames_source": "BKinfo_combo" if frames else None,
            "thresholds": recorded or from_names,
            "thresholds_source": ("BKinfo_combo" if recorded
                                  else ("产物文件名" if from_names else None)),
            "threshold_columns": th_num,
            "has_s1": present["XYZ_all_combo.mat"]["exists"],
            "has_s2": present["DFT_dr_ave_all.mat"]["exists"],
            "missing": missing}


def resolve_thresholds(matlab_dir, dataset, th_num, thresholds=None):
    """The k values an import must label its products with.

    Same order as :func:`resolve_acquisition`: the run's own record
    (:func:`read_recorded_thresholds`, then the product filenames), a value
    the caller supplies, then refuse. k names the product every downstream
    step looks up, so a wrong k silently attributes one threshold's events to
    another -- which is what the old ``[7.0] * th_num`` fallback did.

    A caller value that contradicts the file is refused rather than applied:
    one of the two is wrong about which run this is.
    """
    recorded = read_recorded_thresholds(matlab_dir)
    source = "BKinfo_combo"
    if len(recorded) < th_num:
        from_names = _detect_thresholds(matlab_dir)
        if len(from_names) >= th_num:
            recorded, source = from_names, "产物文件名"
    given = [float(t) for t in thresholds] if thresholds else []
    if len(recorded) >= th_num:
        if given and len(given) >= th_num:
            clash = [(a, b) for a, b in zip(recorded[:th_num], given[:th_num])
                     if abs(a - b) > 1e-6]
            if clash:
                raise MissingAcquisitionInfo(
                    dataset, ["一致的阈值 k"],
                    {source: recorded[:th_num], "调用方给定": given[:th_num]})
        return recorded[:th_num]
    if len(given) >= th_num:
        return given[:th_num]
    raise MissingAcquisitionInfo(
        dataset, [f"{th_num} 个阈值 k"],
        {"文件中识别到": recorded or "无", "调用方给定": given or "无"})


def import_s1_events(matlab_dir, dataset, out_dir, start=0, pixel_nm=None,
                      movie=None, frames=None, exp_time=None,
                      thresholds=None):
    """Import MATLAB s1's XYZ_all_combo into a Python step3a fitted product.

    After this, Python 2c (filter) can run directly on the imported data.
    Returns the list of saved product paths, one per detected threshold.

    ``frames`` / ``exp_time`` / ``pixel_nm`` / ``thresholds`` are the
    acquisition facts s1's output does not fully carry. Left None they resolve
    through :func:`resolve_acquisition` and :func:`_detect_thresholds`; when
    they cannot be resolved the import is refused rather than filled in with
    a stand-in.
    """
    combo_path = os.path.join(matlab_dir, "XYZ_all_combo.mat")
    if not os.path.isfile(combo_path):
        raise FileNotFoundError(f"没有找到 {combo_path}；MATLAB s1 是否已运行？")
    acquisition = resolve_acquisition(matlab_dir, dataset, start=start,
                                      frames=frames, exp_time=exp_time,
                                      pixel_nm=pixel_nm)
    pixel_nm = acquisition["pixel_nm"]
    data = load_matlab(combo_path)
    combo = np.atleast_2d(data["XYZ_all_combo"])
    seg_num, th_num = combo.shape

    # Thresholds have to be known, not defaulted: k names the product every
    # downstream step looks up, so a wrong k silently attributes one
    # threshold's events to another.
    thresholds = resolve_thresholds(matlab_dir, dataset, th_num,
                                    thresholds=thresholds)

    saved = []
    for th_idx in range(th_num):
        # stack all segments for this threshold
        matrices = []
        for seg_idx in range(seg_num):
            cell = combo[seg_idx, th_idx]
            if cell is not None and getattr(cell, "size", 0) > 0:
                matrices.append(np.asarray(cell, float))
        if not matrices:
            continue
        all_rows = np.vstack(matrices)
        events = _matlab_22_to_events(all_rows, pixel_nm, start)
        k = thresholds[th_idx]
        # save as a step3a product the Python pipeline can read
        bkstats = np.zeros((0, 7))
        path = store.save(
            "step3a", f"fitted_{dataset}_th{k:g}",
            {"events_fitted": events,
             "columns": np.array(sd.COLUMNS),
             "bkstats": bkstats, "k": k,
             # the real analysed window, from BKinfo or the caller -- not
             # start+99999 with frames=0, which read as "duration unknown"
             # to nobody and as a 99999-frame movie to step 4
             "start": int(acquisition["start"]),
             "stop": int(acquisition["stop"]),
             "frames": int(acquisition["frames"]),
             "frames_source": np.array(str(acquisition["frames_source"])),
             "raw_candidates": len(events),
             "drift_applied": np.array(False)},
            movie=movie or {}, columns=sd.COLUMNS, schema=3, dataset=dataset,
            out=out_dir)
        saved.append(path)
        print(f"  导入 MATLAB s1 → {os.path.basename(path)}"
              f"（{len(events)} 事件，阈值 k={k:g}）")
    caps = import_capabilities(acquisition)
    record = _write_import_record(out_dir, dataset, matlab_dir, acquisition,
                                  {"thresholds": thresholds,
                                   "capabilities": caps})
    print(f"  分析帧数 {acquisition['frames']}"
          f"（来源：{acquisition['frames_source']}），"
          f"观察时长 {acquisition['duration_s']:.2f} s；"
          f"动力学可用：{'是' if caps['kinetics'] else '否 — ' + caps['reason']}")
    print(f"  导入记录 → {os.path.basename(record)}")
    return saved


def import_s2_drift(matlab_dir, dataset, out_dir, start=0, stop=-1,
                    pixel_nm=106.4, movie=None):
    """Import MATLAB s2's DFT_dr_ave_all into a Python step3b drift product.

    After this, Python 2c can apply the drift table to the s1 events.
    Returns the saved product path.
    """
    drift_path = os.path.join(matlab_dir, "DFT_dr_ave_all.mat")
    if not os.path.isfile(drift_path):
        raise FileNotFoundError(f"没有找到 {drift_path}；MATLAB s2 是否已运行？")
    data = load_matlab(drift_path)
    if "DFT_dr_ave_all" not in data:
        raise ValueError(f"{drift_path} 中没有 DFT_dr_ave_all 变量")
    drift_table = np.asarray(data["DFT_dr_ave_all"], float)
    # MATLAB's table is [px_x, px_y, nm_x, nm_y, z]; Python wants [dr, dc],
    # i.e. (row, col) = (y, x). The previous line stated exactly that and then
    # took the first two columns unswapped, so an imported table moved every
    # localisation along the wrong axis -- and a Python export round-tripped
    # back transposed ([[0,0],[2,7]] came back as [[0,0],[7,2]]). The old test
    # only checked that the file was stored unchanged, never what the columns
    # meant.
    if drift_table.shape[1] >= 2:
        drift = np.column_stack([drift_table[:, 1],    # y -> row
                                 drift_table[:, 0]])   # x -> col
    else:
        drift = drift_table
    path = store.save(
        "step3b", f"drift_{dataset}",
        {"drift": drift, "start": int(start),
         "stop": int(stop) if stop > 0 else len(drift) + int(start),
         "method": np.array("matlab_import"),
         "markers": np.empty((0, 2)),
         "drift_roi_centres_px": np.empty((0, 2)),
         "drift_roi_valid": np.empty((0,), bool),
         "drift_max_disagreement_px": np.array(np.nan)},
        movie=movie or {}, dataset=dataset, out=out_dir)
    print(f"  导入 MATLAB s2 → {os.path.basename(path)}"
          f"（{len(drift)} 帧漂移表）")
    return path


def read_recorded_thresholds(matlab_dir):
    """k per threshold column, recovered from ``BKinfo_combo`` itself.

    ``iQ_pkfnd_th_seg`` writes ``bk = [mean, std, mean + k*std]`` for every
    analysed frame and ``iQ_ProtnCount_v9`` appends the peak count, so
    ``cell2mat`` gives ``[mean, std, abs_threshold, n_peaks]`` and

        k = (abs_threshold - mean) / std

    is exact. This is level 1 of the resolution order -- the run's own record,
    column by column, so the order matches ``XYZ_all_combo``'s columns, which
    sorted filenames only approximate. On the verified pd-tio2 products every
    one of the 4000 rows returns k = 5.8 to 1e-12.

    Returns one value per threshold column, or ``[]`` when the file is absent
    or a column is not self-consistent.
    """
    path = os.path.join(matlab_dir, "BKinfo_combo.mat")
    if not os.path.isfile(path):
        return []
    try:
        raw = load_matlab(path)["BKinfo_combo"]
    except (KeyError, ValueError, OSError):
        return []
    cell = np.atleast_2d(raw)
    out = []
    for th_idx in range(cell.shape[1]):
        ks = []
        for seg_idx in range(cell.shape[0]):
            block = np.asarray(cell[seg_idx, th_idx], float)
            if block.size == 0 or block.ndim != 2 or block.shape[1] < 3:
                continue
            mean, std, absolute = block[:, 0], block[:, 1], block[:, 2]
            good = np.isfinite(std) & (std > 0)
            if not np.any(good):
                continue
            ks.append((absolute[good] - mean[good]) / std[good])
        if not ks:
            return []
        col = np.concatenate(ks)
        if col.max() - col.min() > 1e-6:
            # one column must correspond to one k; a spread means this file
            # cannot identify the thresholds and the caller has to say
            return []
        out.append(round(float(col.mean()), 6))
    return out


def _detect_thresholds(matlab_dir):
    """Threshold values recorded in the MATLAB product's own filenames.

    ``flt_new_SM_sgm100_th7.mat`` -> ``7.0``. Only the extension is stripped:
    splitting on the first dot turned ``...th5.8.mat`` into ``5``, which
    renames the product every downstream step looks up and silently
    attributes one threshold's events to another.

    Nothing is invented. An empty list means the caller has to say which
    thresholds the run used -- the old ``[7.0] * th_num`` fallback labelled
    every threshold column ``k=7``.
    """
    thresholds = []
    names = sorted(os.listdir(matlab_dir)) if os.path.isdir(matlab_dir) else []
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() != ".mat" or "_th" not in stem:
            continue
        if not (stem.startswith("flt_new_") or stem.startswith("XYZ_all_sgm")):
            continue
        try:
            thresholds.append(float(stem.rsplit("_th", 1)[1]))
        except (ValueError, IndexError):
            continue
    return sorted(set(thresholds))


def dataset_matlab_dirs(matlab_dir, datasets):
    """Map each dataset to the MATLAB product directory it is imported from.

    ``matlab_dir`` may be

    * a mapping ``{dataset: directory}``,
    * a directory holding one sub-directory per dataset, or
    * for a single dataset, the product directory itself.

    A batch import used to read the same directory for every dataset, so each
    dataset got the *first* one's events under its own name, with nothing in
    the output saying so. Several datasets sharing one directory is therefore
    refused rather than resolved.
    """
    datasets = list(datasets)
    if isinstance(matlab_dir, dict):
        missing = [d for d in datasets if d not in matlab_dir]
        if missing:
            raise MissingAcquisitionInfo(
                "、".join(str(d) for d in missing), ["MATLAB 产物目录"],
                {"已指定": ", ".join(str(k) for k in matlab_dir)})
        return {d: matlab_dir[d] for d in datasets}
    resolved = {}
    for dataset in datasets:
        sub = os.path.join(str(matlab_dir), str(dataset))
        resolved[dataset] = sub if os.path.isdir(sub) else str(matlab_dir)
    if len(datasets) > 1:
        shared = {d: os.path.abspath(p) for d, p in resolved.items()}
        if len(set(shared.values())) < len(datasets):
            raise ValueError(
                f"{len(datasets)} 个数据集解析到同一个 MATLAB 目录 "
                f"{os.path.abspath(str(matlab_dir))}；同一份产物不能算作多个"
                f"数据集的结果。请按数据集分目录存放，或传入 "
                f"{{数据集: 目录}} 映射")
    return resolved


def import_matlab_results(matlab_dir, out_dir, datasets, start=0, stop=-1,
                          pixel_nm=None, import_drift=True, movie=None,
                          frames=None, exp_time=None):
    """Import all recognised MATLAB outputs into Python pipeline products.

    ``matlab_dir`` is resolved per dataset by :func:`dataset_matlab_dirs`.
    Returns a dict with lists of saved paths per import type.
    """
    dirs = dataset_matlab_dirs(matlab_dir, datasets)
    results = {"s1_fitted": [], "s2_drift": []}
    for dataset in datasets:
        ds_dir = dirs[dataset]
        print(f"\n=== 导入数据集 {dataset}（{ds_dir}）===")
        try:
            fitted = import_s1_events(ds_dir, dataset, out_dir,
                                      start=start, pixel_nm=pixel_nm,
                                      movie=movie, frames=frames,
                                      exp_time=exp_time)
            results["s1_fitted"].extend(fitted)
        except FileNotFoundError as exc:
            print(f"  ⚠ {exc}")
        if import_drift:
            try:
                drift = import_s2_drift(ds_dir, dataset, out_dir,
                                         start=start, stop=stop,
                                         pixel_nm=pixel_nm, movie=movie)
                results["s2_drift"].append(drift)
            except FileNotFoundError as exc:
                print(f"  ⚠ {exc}（漂移表可选）")
    return results


def import_matlab_s3_filtered(matlab_dir, dataset, out_dir, start=0,
                              pixel_nm=None, sigma_min=100.0, k=None,
                              movie=None, frames=None, exp_time=None):
    """Import MATLAB s3's filtered results (flt_new) into a step3 product.

    This is for the case where MATLAB already did the filtering; Python
    downstream steps (4/5/8/9) can then read the imported step3 product.

    ``k`` names the file to read and the product to write, so it is not
    defaulted: ``k=7`` used to be assumed, which reads a threshold-7 file for
    a threshold-8 run or, worse, labels one run's events as another's. Left
    None it is taken from the s3 filenames, and refused when they show more
    than one.

    The analysed window comes from :func:`resolve_acquisition` for the same
    reason the s1 importer uses it: this product feeds steps 4/7/8/9, where
    ``stop = start + 99999`` and ``frames = 0`` become a 99999-frame
    observation window and a rate two to three orders of magnitude too low.
    """
    if k is None:
        found = sorted(set(read_recorded_thresholds(matlab_dir))
                       | set(_detect_thresholds(matlab_dir)))
        if len(found) != 1:
            # several thresholds in one directory: which one to import is the
            # caller's choice, not something to pick for them
            raise MissingAcquisitionInfo(
                dataset, ["要导入的阈值 k"], {"目录中的阈值": found or "无"})
        k = found[0]
    k = float(k)
    acquisition = resolve_acquisition(matlab_dir, dataset, start=start,
                                      frames=frames, exp_time=exp_time,
                                      pixel_nm=pixel_nm)
    pixel_nm = acquisition["pixel_nm"]
    # try multiple sigma values (the MATLAB loop runs all sgm_flt rows)
    flt_new_path = os.path.join(matlab_dir,
                                f"flt_new_sgm{sigma_min:g}_th{k:g}.mat")
    if not os.path.isfile(flt_new_path):
        raise FileNotFoundError(f"没有找到 {flt_new_path}；MATLAB s3 是否已运行？")
    data = load_matlab(flt_new_path)
    if "flt_new" not in data:
        raise ValueError(f"{flt_new_path} 中没有 flt_new 变量")
    flt_new = np.asarray(data["flt_new"], float)
    events = _matlab_22_to_events(flt_new, pixel_nm, start)
    # the filtered table IS the events the downstream steps consume
    path = store.save(
        "step3", f"events_{dataset}_th{k:g}",
        {"events_fitted": events,
         "filter_pass": np.ones(len(events), bool),
         "filter_reasons": np.zeros(len(events), np.uint16),
         "source_step3a": "matlab_s3_import",
         "sgm_flt_row": np.array([np.nan, np.nan]),
         "events": events,
         "columns": np.array(sd.COLUMNS),
         "k": k,
         "start": int(acquisition["start"]),
         "stop": int(acquisition["stop"]),
         "frames": int(acquisition["frames"]),
         "frames_source": np.array(str(acquisition["frames_source"])),
         "exp_time": float(acquisition["exp_time"]),
         "density": np.zeros((512, 512), np.int32),
         "drift": np.empty((0, 2)),
         "drift_applied": np.array(False),
         "drift_roi_centres_px": np.empty((0, 2)),
         "drift_roi_valid": np.empty((0,), bool),
         "drift_max_disagreement_px": np.array(np.nan)},
        movie=movie or {}, columns=sd.COLUMNS, schema=3, dataset=dataset,
            out=out_dir)
    caps = import_capabilities(acquisition)
    record = _write_import_record(out_dir, dataset, matlab_dir, acquisition,
                                  {"stage": "s3_filtered", "k": k,
                                   "sigma_min": float(sigma_min),
                                   "capabilities": caps}, step="step3")
    print(f"  导入 MATLAB s3 → {os.path.basename(path)}"
          f"（{len(events)} 筛选后事件，阈值 k={k:g}）")
    print(f"  分析帧数 {acquisition['frames']}"
          f"（来源：{acquisition['frames_source']}），"
          f"观察时长 {acquisition['duration_s']:.2f} s；"
          f"动力学可用：{'是' if caps['kinetics'] else '否 — ' + caps['reason']}")
    print(f"  导入记录 → {os.path.basename(record)}")
    return path
