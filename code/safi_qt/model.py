"""Configuration state and the pipeline logic, with no Qt widgets involved.

Everything in here was ported from the tkinter panel with its behaviour intact:
``collect`` still coerces each value against ``safi_config.DEFAULTS``, and
``validate`` still applies the same checks in the same order. The JSON handed to
the step scripts is therefore what the old panel produced, which is the point --
the analysis is not being redesigned, only the window around it.

The advisory readouts (how many frames will run, what a chunk size costs) are
pure functions returning ``(text, tone)`` so a panel can render them and a test
can assert them without a display.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import time
import uuid

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_config as scfg  # noqa: E402
import safi_projects  # noqa: E402
import safi_step3_sweep  # noqa: E402
import safi_store  # noqa: E402

from . import steps as ST  # noqa: E402
from .binding import Var  # noqa: E402
from .errors import FieldError  # noqa: E402



def _writable(folder) -> bool:
    try:
        handle, probe = tempfile.mkstemp(prefix=".safi_probe_", dir=folder)
    except OSError:
        return False
    os.close(handle)
    try:
        os.remove(probe)
    except OSError:
        pass
    return True


def _state_dir() -> str:
    """Where the panel keeps its settings, recent experiments and run records:
    beside SAFI.exe in the Windows package (each copy its own, as before), the
    code folder from source. When SAFI.exe sits where it may not write -- under
    Program Files, on a read-only share -- %LOCALAPPDATA%\\SAFI instead, so that
    saving and running still work for a colleague who put it there (D-074)."""
    if not getattr(sys, "frozen", False):
        return HERE
    beside = os.path.dirname(os.path.abspath(sys.executable))
    if _writable(beside):
        return beside
    own = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "SAFI")
    os.makedirs(own, exist_ok=True)
    return own


STATE_DIR = _state_dir()
SETTINGS = os.path.join(STATE_DIR, "safi_gui_settings.json")
RUN_CONFIG = os.path.join(STATE_DIR, "_safi_run_config.json")
#: one configuration file per run: two windows no longer share one (D-062)
RUNS_DIR = os.path.join(STATE_DIR, "_safi_runs")
RECENTS = os.path.join(STATE_DIR, "safi_recent_projects.json")
TIMING_HISTORY = os.path.join(STATE_DIR, "safi_timing_history.json")
STEP_STATUS = os.path.join(STATE_DIR, "safi_step_status.json")

# Label/value pairs for every picker that stores a bare key but shows prose.
TH_CHOICES = (("kstd", "kstd · mean + k×标准差"), ("abs", "abs · mean + 固定计数"))
BKG_CHOICES = (("insitu", "insitu · 滑动窗口"), ("first", "first · 首 N 帧平均"),
               ("last", "last · 末 N 帧平均"), ("none", "none · 不扣背景"))
ENGINE_CHOICES = (("matlab", "matlab · MATLAB 兼容（默认）"),
                  ("thunderstorm", "thunderstorm · ThunderSTORM v1.3"))
TS_INPUT_CHOICES = (("raw", "raw · 不扣背景，插件做法（默认）"),
                    ("insitu", "insitu · 先按检测页的背景扣除"))
TS_FILTER_CHOICES = (
    ("compound_wavelet", "Compound wavelet（推荐）"),
    ("gaussian", "Gaussian"),
    ("difference_of_gaussians", "Difference of Gaussians"),
    ("difference_of_box", "Difference of box filters"),
    ("lowered_gaussian", "Lowered Gaussian"),
    ("median", "Median"),
    ("box", "Box"),
    ("empty", "No filter"),
)
TS_DETECTOR_CHOICES = (
    ("local_maximum", "Local maximum（推荐）"),
    ("non_max_suppression", "Non-maximum suppression"),
    ("centroid_connected_components", "Centroid of connected components"),
)
TS_ESTIMATOR_CHOICES = (
    ("integrated_symmetric_gaussian", "Integrated Gaussian（推荐）"),
    ("symmetric_gaussian", "Gaussian"),
    ("elliptic_gaussian", "Elliptical Gaussian"),
    ("center_of_mass", "Center of mass"),
    ("radial_symmetry", "Radial symmetry"),
)
TS_METHOD_CHOICES = (
    ("Weighted Least squares", "WLSQ · 加权最小二乘（推荐）"),
    ("Least squares", "LSQ · 最小二乘"),
    ("Maximum likelihood", "MLE · 最大似然"),
)
DRIFT_CHOICES = (("xcorr", "xcorr · 相位相关（推荐）"),
                 ("marker", "marker · 位置标记（原版）"),
                 ("objects", "objects · 亮物质加权质心"))
RECON_CHOICES = (("matlab", "matlab · 与原版一致"),
                 ("precision", "precision · 按定位精度加权"),
                 ("fixed", "fixed · 固定高斯宽度"))
MODE_CHOICES = (("b-c", "b-c · MATLAB 主线"), ("a-c", "a-c · 低噪声扩展"))
#: 1c's events near the sample in the mask (D-058/D-059)
SAMPLE_CHOICES = (("off", "不区分"),
                  ("highlight", "突出显示（只改图 2）"),
                  ("keep", "只保留（筛掉样品外的事件）"))
FIT_CHOICES = (("matlab", "matlab · 匹配滤波初值"), ("fast", "fast · 快速初值"))
# 与 MATLAB s1 的候选选取有两处 off-by-one 之差（分段阈值归属、边界判据），
# matlab 逐字复现（实测 895/895、234/234），fixed 是自洽版（约 3% 不同）
DETECT_COMPAT_CHOICES = (("matlab", "matlab · 逐字复现 s1（推荐）"),
                         ("fixed", "fixed · 自洽订正版"))
FIT_KERNEL_CHOICES = (("symmetric", "symmetric · 对称核（推荐）"),
                      ("matlab", "matlab · 逐字复现 reflectconv"))
STRUCTURE_CHOICES = (("multi", "multi · 多浓度同视野"), ("single", "single · 单浓度"))
CONTROL_CHOICES = (("with_control", "有对照组"), ("without_control", "无对照组"))


def fmt(val):
    """Render a default for display, matching the tkinter panel exactly."""
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, float):
        return repr(round(val, 10))
    if isinstance(val, (list, tuple)):
        return ", ".join(str(x) for x in val)
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def _positive(value):
    """A finite positive float, or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def fmt_dur(sec):
    sec = int(round(sec))
    if sec < 60:
        return f"{sec}秒"
    if sec < 3600:
        return f"{sec // 60}分{sec % 60:02d}秒"
    return f"{sec // 3600}小时{(sec % 3600) // 60:02d}分"


#: Scripts that analyse each analysis ROI on its own: one pass per ROI, each
#: writing its own ROI-<name>_<hex> folder (2026-10-10: "two ROIs are two data
#: sets, not one").
ROI_EACH_SCRIPTS = {"step3_events.py", "step3c_filter.py", "step4_kinetics.py",
                    "step5_paired.py", "step6_montage.py",
                    "step6_regional_recon.py", "step7_autocorr.py",
                    "step8_concentration.py", "step9_crosscorr.py"}
#: 2a detects the whole field once; 2c then extracts each ROI from it, which
#: gives the localisations a per-ROI 2a would (D-027) without detecting N times
WHOLE_FIELD_SCRIPTS = {"step3a_detect.py"}


def roi_passes(script, configs):
    """The run configs for ``script`` once each analysis ROI is its own pass.

    With the whole field (or no ROI) the configs come back unchanged. Raises
    ValueError when the batch's samples have different ROI counts.
    """
    out = []
    for config in configs:
        count = scfg.analysis_roi_passes(config)
        if not count:
            out.append(config)
        elif script in WHOLE_FIELD_SCRIPTS:
            out.append(dict(config, mask_whole_im=True, analysis_roi_index=0))
        elif script in ROI_EACH_SCRIPTS:
            out.extend(dict(config, analysis_roi_index=i)
                       for i in range(1, count + 1))
        else:
            out.append(config)
    return out


def pixel_groups(config):
    """``[(nm, [names])]`` in dataset order: the datasets of one pixel size
    (D-068). ``nm`` None is the run's own ``pixel_nm``; a number is a
    ``dataset_pixel_nm`` entry."""
    groups = {}
    for name in config.get("datasets") or []:
        raw = scfg._dataset_mapping_value(config.get("dataset_pixel_nm"), name)
        groups.setdefault(None if raw is None else float(raw), []).append(name)
    return list(groups.items())


def _pixel_config(config, nm, names=None):
    """``config`` for the datasets ``names`` (all when None) at ``nm``."""
    out = dict(config)
    if names is not None:
        every = list(config.get("datasets") or [])
        index = [every.index(name) for name in names]
        out["datasets"] = list(names)
        # the lists that run alongside ``datasets``
        for key in ("concentrations", "fluorophores"):
            values = config.get(key)
            if isinstance(values, list) and len(values) == len(every):
                out[key] = [values[i] for i in index]
    if nm is not None:
        out.update(pixel_nm=float(nm), pixel_auto=False)
    return out


def pixel_text(groups, config=None):
    """「160 nm：A、B；106.7 nm：C」 for ``pixel_groups``' result."""
    panel = None
    if config is not None:
        try:
            panel = scfg.pixel_for("", dict(config, dataset_pixel_nm=""))
        except ValueError:
            panel = None
    parts = []
    for nm, names in groups:
        value = panel if nm is None else nm
        parts.append(f"{'?' if value is None else format(value, 'g')} nm："
                     + "、".join(names))
    return "；".join(parts)


def pixel_passes(script, configs):
    """The run configs for ``script`` once each pixel size is its own pass
    (D-068). One size: the config as it is (a ``dataset_pixel_nm`` size
    becomes its ``pixel_nm``). Several: one pass per size for a script that
    treats each movie on its own; ValueError for one that puts the movies on
    one grid."""
    out = []
    for config in configs:
        groups = pixel_groups(config)
        if len(groups) <= 1:
            nm = groups[0][0] if groups else None
            out.append(config if nm is None else _pixel_config(config, nm))
            continue
        if script not in ST.PER_MOVIE_SCRIPTS:
            step = ST.BY_SCRIPT.get(script)
            what = f"{step.order} {step.name}" if step else script
            raise ValueError(
                f"{what}要把各数据集放在同一个网格上（配准、共用颗粒、浓度序列），像元不同的数据集"
                f"不能一起算：{pixel_text(groups, config)}。请只启用同一像元的一组再运行这一步；"
                "检测定位（1a）、漂移校正（1b）、事件筛选（1c）、概览投影（2）、斑点核验可以一起跑，"
                "各自用自己的像元。")
        out.extend(_pixel_config(config, nm, names) for nm, names in groups)
    return out


def new_run_id():
    """Unique per run, sortable by start time, naming the window's process."""
    return (f"run_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}_"
            f"{uuid.uuid4().hex[:6]}")


def run_config_path(run_id):
    """The configuration file the steps of one run read (SAFI_CONFIG)."""
    return os.path.join(RUNS_DIR, f"{run_id}.json")


def write_run_config(config, path=None):
    """Write a run's configuration. Each run has its own file (D-062): with
    one shared ``_safi_run_config.json`` a second window's launch replaced
    the first one's settings under its next step."""
    path = path or RUN_CONFIG
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def remove_run_config(path):
    try:
        os.unlink(path)
    except (OSError, TypeError):
        pass


#: each run leaves a record of itself in the output folder (D-063)
RUN_LOG_DIR = "safi_run_log"


def _local_time(seconds):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(seconds))


def build_run_manifest(run, status, finished=None):
    """What one run did, for a person opening the output folder later: the
    parameters it was launched with, the SAFI version, and per step what it
    wrote. ``run`` is the window's record of the run (MainWindow.run)."""
    import safi_version
    out = run.get("out") or ""
    done = {step["script"]: step for step in run.get("steps_done", [])}
    steps = []
    for script in run.get("scripts", []):
        meta = ST.BY_SCRIPT.get(script)
        entry = {"step": meta.order if meta else script,
                 "name": meta.name if meta else "", "script": script}
        if script in done:
            files = {}
            for path, (size, mtime_ns) in sorted((done[script].get("products") or {}).items()):
                try:
                    rel = os.path.relpath(path, out) if out else path
                except ValueError:          # another drive
                    rel = path
                files[path if rel.startswith("..") else rel] = {
                    "bytes": size, "modified": _local_time(mtime_ns / 1e9)}
            entry.update(result="完成", seconds=round(done[script].get("seconds", 0.0), 1),
                         files=files)
        else:
            # one vocabulary with the run page (D-064, second review Bug 06)
            state = (run.get("lifecycle") or {}).get(script)
            if state is None:
                stopped = status.startswith("已中断")
                state = (("stopped" if stopped else "failed") if script == run.get("current")
                         else "cancelled" if status != "完成" else "never")
            entry["result"] = ST.LIFECYCLE[state][0]
        steps.append(entry)
    manifest = {
        "note": ("SAFI 一次运行的记录：启动时的参数、版本，以及每一步写下的文件。"
                 "下游步骤按文件名读产物；同名文件之后若被另一次运行改写，以那次的记录为准"),
        "run_id": run.get("id", ""),
        "safi_version": safi_version.DISPLAY_VERSION,
        "status": status,
        "started": run.get("started", ""),
        "finished": finished or time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment_root": run.get("src", ""),
        "output_dir": out,
        "scope": run.get("scope", ""),
        "datasets": run.get("datasets", []),
        "steps": steps,
        "signature": run.get("signature", ""),
        "parameters": run.get("parameters", {}),
    }
    if run.get("step3_passes"):
        manifest["step3_passes"] = run["step3_passes"]
    return manifest


def write_run_manifest(manifest):
    """Write the record into ``<output>/safi_run_log/<run id>.json``."""
    folder = os.path.join(manifest["output_dir"], RUN_LOG_DIR)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{manifest['run_id'] or 'run'}.json")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)
    return path


#: The experiment the panel starts with on a computer that has never opened
#: one, and the one 恢复默认参数 returns to: none (D-074). safi_config.DEFAULTS
#: names the developer's own data (E:\SAFI\data\high_Conc.Pd, 100nmRZ /
#: PBS_Buffer), which the step scripts run on their own and the tests still
#: use; a colleague's panel must not open on folders their computer lacks.
BLANK_EXPERIMENT = {"src": "", "datasets": [], "dataset_paths": "", "signal": "",
                    "control": "", "reference_dataset": ""}


class Model:
    """Every setting the panel edits, plus the logic that reads them."""

    def __init__(self):
        self.vars: dict[str, Var] = {}
        for key, default in scfg.DEFAULTS.items():
            if key in ("langmuir_alpha", "langmuir_weighting",
                       "langmuir_zero_sigma_floor"):
                continue        # not exposed by the panel, same as before
            if key == "no_mask_datasets":
                continue        # asked when 2c is launched, never saved (D-039)
            self.vars[key] = Var(fmt(default), name=key)
        for key, value in BLANK_EXPERIMENT.items():
            self.vars[key].set(fmt(value))
        self.dataset_rows = []
        self.reference_confirmed = True
        # the output folder was typed or picked by hand: a scan leaves it alone
        self.out_manual = False
        self.step_selection: dict[str, bool] = {}
        # the masks the operator last confirmed before a 1c run (D-070):
        # Model.mask_key of them; the same set is not asked about again
        self.mask_checked = ""

    # ------------------------------------------------------------- accessors
    def get(self, key) -> str:
        return self.vars[key].get()

    def set(self, key, value) -> None:
        self.vars[key].set(value)

    def flag(self, key) -> bool:
        return self.vars[key].get() == "1"

    def out_path(self) -> str:
        """The output folder; "" while no experiment is open and no output
        folder is set -- a first start, or after 恢复默认参数 (D-074)."""
        if not self.get("src").strip() and not self.get("out").strip():
            return ""
        return scfg.resolve_out_dir(self.get("src"), self.get("out"))

    # --------------------------------------------------------------- collect
    def collect(self, step3_variant=None) -> dict:
        """Current values, coerced to the types the defaults imply."""
        variant = step3_variant or self.step3_plan()[-1]
        self.sync_dataset_config()
        cfg = {}
        for key, var in self.vars.items():
            raw = str(variant["fields"].get(key, var.get())).strip()
            ref = scfg.DEFAULTS.get(key)
            try:
                if isinstance(ref, list):
                    cfg[key] = [x.strip() for x in raw.split(",") if x.strip()]
                elif isinstance(ref, dict):
                    value = json.loads(raw or "{}")
                    cfg[key] = value if isinstance(value, dict) else {}
                elif isinstance(ref, bool):
                    cfg[key] = raw.lower() in ("1", "true", "yes", "on")
                elif isinstance(ref, int) and not isinstance(ref, bool):
                    cfg[key] = int(float(raw))
                elif isinstance(ref, float):
                    cfg[key] = float(raw)
                else:
                    cfg[key] = raw
            except (ValueError, OverflowError):      # OverflowError: int(inf)
                raise self._unreadable(key, raw) from None
        if "thresholds" in cfg:
            try:
                cfg["thresholds"] = [float(x) for x in cfg["thresholds"]]
            except ValueError:
                raise self._unreadable("thresholds",
                                       self.get("thresholds")) from None
        rows = [dict(row, threshold_k=variant["dataset_thresholds"].get(
            row.get("name", ""))) for row in self.dataset_rows]
        cfg.update(safi_projects.rows_to_config(
            rows, cfg["dataset_structure"], cfg["control_state"]))
        for key in ("signal", "control", "reference_dataset"):
            cfg[key] = self.vars[key].get().strip()
        return cfg

    def field_name(self, key) -> str:
        """「页 · 字段」（key） as the panel shows the field; 「key」 when no page
        lays it out (or no page has been built, as in a script)."""
        var = self.vars.get(key)
        return (f"「{var.label}」（{key}）" if var is not None and var.label
                else f"「{key}」")

    def _unreadable(self, key, raw) -> FieldError:
        """Which field collect() cannot read and why, instead of Python's
        "could not convert string to float: ''" (D-042)."""
        name = self.field_name(key)
        if isinstance(scfg.DEFAULTS.get(key), dict):
            return FieldError(f"{name}的内容无法解析")
        if not str(raw).strip():
            return FieldError(f"{name}是空的，请填一个数字")
        return FieldError(f"{name}填的「{raw}」不是有效的数字")

    def _plan(self, raw_fields, thresholds):
        """The step-1 sweep plan, its complaints naming fields like collect()."""
        try:
            return safi_step3_sweep.build_plan(
                raw_fields, thresholds,
                names={key: self.field_name(key) for key in raw_fields})
        except ValueError as exc:
            raise FieldError(str(exc)) from None

    def sync_dataset_config(self, preserve_aliases=False):
        """Push the dataset table back into the legacy list-shaped keys.

        The per-dataset thresholds go through the sweep planner first: a cell
        holding "5, 6, 7" is a three-pass sweep, and what belongs in the
        displayed ``dataset_k`` is the last pass, not the raw text.
        """
        self.read_movie_exposures()
        threshold_plan = self._plan({}, {
            row.get("name", ""): row.get("threshold_k")
            for row in self.dataset_rows
        })[-1]
        rows = [dict(row, threshold_k=threshold_plan["dataset_thresholds"].get(
            row.get("name", ""))) for row in self.dataset_rows]
        cfg = safi_projects.rows_to_config(
            rows, self.get("dataset_structure"), self.get("control_state"))
        for key in ("datasets", "dataset_paths", "signal", "control",
                    "reference_dataset", "concentrations", "fluorophores",
                    "dataset_k", "dataset_ts_threshold",
                    "dataset_ts_wavelet_order", "dataset_ts_wavelet_scale",
                    "dataset_masks", "dataset_exp_time"):
            if preserve_aliases and key in ("signal", "control",
                                            "reference_dataset"):
                continue
            self.vars[key].set(fmt(cfg[key]))
        # the datasets analysed at a pixel size other than pixel_nm (D-068)
        self.vars["dataset_pixel_nm"].set(self.pixel_overrides())
        # 「当前荧光分子」 shows what 启用 adds up to, so a later hand edit of
        # one row is never undone by an earlier pick (D-051)
        self.set("active_fluorophore",
                 safi_projects.enabled_fluorophore(self.dataset_rows))

    # -------------------------------------------------------------- validate
    def validate(self, cfg, scripts=None) -> list[str]:
        """Blocking problems for this run.

        ``scripts`` is what is about to be launched. The dataset-composition
        rules are only applied when one of them reads the composition; a stage
        1 or 2 run processes one movie at a time and consults none of it.
        Passing None keeps the full set, so a caller that has not said what it
        is running is still held to everything.
        """
        msg = []
        if cfg.get("mode") not in ("a-c", "b-c"):
            msg.append("检测图像模式只能是 a-c 或 b-c")
        if cfg.get("fit_method") not in ("matlab", "fast"):
            msg.append("Gaussian 拟合方法只能是 matlab 或 fast")
        if cfg.get("detect_compat") not in ("matlab", "fixed"):
            msg.append("候选选取只能是 matlab 或 fixed")
        if cfg.get("fit_kernel") not in ("symmetric", "matlab"):
            msg.append("拟合初值核只能是 symmetric 或 matlab")
        if cfg.get("recon_mode") not in ("matlab", "precision", "fixed"):
            msg.append("超分辨重建模式只能是 matlab、precision 或 fixed")
        dataset_errors, _warnings = safi_projects.validate_rows(
            self.dataset_rows, cfg["dataset_structure"], cfg["control_state"],
            self.reference_confirmed,
            composition=scripts is None or ST.needs_composition(scripts),
            single_dye=scripts is None or ST.needs_single_dye(scripts))
        msg.extend(dataset_errors)
        if not cfg["datasets"]:
            msg.append("数据集列表是空的")
        for name in cfg["datasets"]:
            try:
                path = safi_store.dataset_path(name, cfg)
            except ValueError as exc:
                msg.append(str(exc))
                break
            if not (os.path.isdir(path) or os.path.isfile(path)):
                msg.append(f"找不到数据集: {path}")
        if cfg["magnification"] <= 0:
            msg.append("放大倍数必须大于 0")
        if cfg["pixel_nm"] <= 0:
            msg.append("像元尺寸必须大于 0")
        if cfg["mask_sz"] % 2 == 0:
            msg.append(f"mask_sz 必须是奇数，现在是 {cfg['mask_sz']}")
        if 0 < cfg["stop"] <= cfg["start"]:
            msg.append("分析帧范围 stop 必须大于 start（或填 -1 表示到最后一帧）")
        if cfg["start"] < 0:
            msg.append("分析帧范围 start 不能为负")
        if cfg["chunk"] < 1:
            msg.append("分块帧数至少为 1")
        if cfg["workers"] < 1:
            msg.append("并行进程数至少为 1")
        for key, name in (("corr_time_bin_s", "时间分箱"),
                          ("corr_max_dt_s", "最大时间差"),
                          ("corr_distance_bin_um", "距离分箱")):
            if not np.isfinite(cfg[key]) or cfg[key] <= 0:
                msg.append(f"交叉相关{name}必须是有限正数")
        for key, name in (("corr_min_events", "每颗粒最少等待时间"),
                          ("corr_shuffles", "打乱次数"),
                          ("corr_bootstrap", "bootstrap 次数")):
            raw = self.vars[key].get().strip()
            try:
                raw_value = float(raw)
            except ValueError:
                raw_value = float("nan")
            if (not np.isfinite(cfg[key]) or cfg[key] < 1
                    or int(cfg[key]) != cfg[key]
                    or not np.isfinite(raw_value) or raw_value < 1
                    or int(raw_value) != raw_value):
                msg.append(f"交叉相关{name}必须是正整数")
        raw_seed = self.vars["corr_random_seed"].get().strip()
        try:
            seed_value = float(raw_seed)
        except ValueError:
            seed_value = float("nan")
        if (not np.isfinite(cfg["corr_random_seed"])
                or cfg["corr_random_seed"] < 0
                or int(cfg["corr_random_seed"]) != cfg["corr_random_seed"]
                or not np.isfinite(seed_value) or seed_value < 0
                or int(seed_value) != seed_value):
            msg.append("交叉相关随机种子必须是非负整数")
        if cfg["signal"] not in cfg["datasets"]:
            msg.append(f"样品组 {cfg['signal']} 不在数据集列表里")
        if scripts is None or "step3c_filter.py" in scripts:
            # 2c draws Fig.2 over each dataset's optical reference image and no
            # longer makes one up (D-035). A dataset with none is asked about
            # at launch (datasets_without_mask, D-039); one whose image cannot
            # be used stops the run here
            for key, name in (("fig2_mask_brightness", "亮度"),
                              ("fig2_mask_contrast", "对比度")):
                if not (np.isfinite(cfg[key]) and cfg[key] > 0):
                    msg.append(f"图 2 底图{name}必须大于 0")
            shapes = {row.get("name"): row.get("shape")
                      for row in self.dataset_rows}
            broken = []
            for name in cfg["datasets"]:
                try:
                    if not safi_store.reference_image(name, cfg)[1]:
                        continue
                    problem = safi_store.reference_image_problem(
                        name, cfg, shapes.get(name))
                except ValueError:
                    continue                # a bad path mapping, reported above
                if problem:
                    broken.append(problem)
            if broken:
                msg.extend(broken)
                msg.append("1c 不会运行：请在数据页「一键选择 mask」换一张全局 mask，或清除它"
                           if str(cfg.get("global_mask") or "").strip() else
                           "1c 不会运行：请在数据页双击该数据集重新选择或清除光学参考图，"
                           "或换掉影片文件夹里那张 mask")
            mode = cfg.get("sample_mode")
            if mode not in (value for value, _label in SAMPLE_CHOICES):
                msg.append("「样品附近的事件」只能是不区分、突出显示或只保留")
            elif mode != "off":
                # D-059: the sample is found in the mask, so no going without
                for key, name in (("sample_near_nm", "距样品"),
                                  ("sample_k_mad", "找样品阈值")):
                    if not (np.isfinite(cfg[key]) and cfg[key] > 0):
                        msg.append(f"「样品附近的事件」的{name}必须大于 0")
                bare = self.datasets_without_mask(cfg, scripts)
                if bare:
                    msg.append("选了「样品附近的事件」，但这些数据集没有 mask，"
                               "找不到样品：" + "、".join(bare)
                               + "。请在数据页给它们选一张，或改回「不区分」")
        if (cfg["use_drift"] and cfg["drift_method"] == "marker"
                and cfg["drift_coords_by_dataset"]):
            missing = [d for d in cfg["datasets"]
                       if not str(cfg["drift_coords_by_dataset"].get(d, "")).strip()]
            if missing:
                msg.append("以下数据集尚未手动标点：" + "、".join(missing))
        return msg

    def datasets_without_mask(self, cfg, scripts=None) -> list[str]:
        """The datasets 2c would run without an optical reference image.

        No global mask, none chosen on the data page and none in the movie
        folder. The panel asks before launching 2c whether to go without one --
        Fig.2 then has no image underneath -- or stop and choose one (D-039).
        """
        if scripts is not None and "step3c_filter.py" not in scripts:
            return []
        names = []
        for name in cfg["datasets"]:
            try:
                if not safi_store.reference_image(name, cfg)[1]:
                    names.append(name)
            except ValueError:
                continue                    # a bad path mapping, reported by validate
        return names

    # ---------------------------------------------------------- output folder
    def note_output_edit(self) -> None:
        """The output folder was typed or picked: later scans keep it, unless
        it is blank or the experiment root itself -- where it goes anyway."""
        out = self.get("out").strip()
        root = self.get("src").strip()
        self.out_manual = bool(out) and not (
            root and os.path.normcase(os.path.abspath(out))
            == os.path.normcase(os.path.abspath(root)))

    def follow_root(self, root) -> bool:
        """After a scan of ``root``: write there, as a blank output folder
        means, and show it -- unless one was chosen by hand. True if moved."""
        if self.out_manual:
            return False
        self.set("out", root)
        return True

    def _mask_probe(self, row, global_mask=None) -> dict:
        """The settings safi_store needs to find one row's mask."""
        name = str(row.get("name", ""))
        chosen = str(row.get("mask") or "").strip()
        return {"src": self.get("src"),
                "dataset_paths": f"{name}={row.get('path', '')}",
                "dataset_masks": {name: chosen} if chosen else {},
                "global_mask": (self.get("global_mask") if global_mask is None
                                else global_mask)}

    def mask_status(self, row) -> tuple[str, str, str]:
        """A dataset's mask cell on the data page: ``(text, tone, tooltip)``."""
        name = str(row.get("name", ""))
        one = self._mask_probe(row)
        try:
            path, how, others = safi_store.reference_image_detail(name, one)
            problem = safi_store.reference_image_problem(name, one, row.get("shape"),
                                                         found=(path, how))
        except (ValueError, OSError) as exc:
            return "无法检查", "warn", str(exc)
        if problem:
            # the theme gives every table item one colour, so the mark is text
            return ("⚠ 缺少" if not how else "⚠ 有问题"), "err", problem
        label = os.path.basename(path)
        if how == "parent":
            # an optical image beside the movie folders (D-070): fine when it
            # is the only one of the movie's size and zoom, to be checked if not
            others = [os.path.basename(p) for p in others]
            tip = (f"{path}\n实验目录里的光学图（OM），尺寸与像元和影片相同，自动配给这个数据集"
                   + (f"；同样合适的还有 {'、'.join(others)}，按名字选了它，请核对"
                      "（双击这一行可另选）" if others else ""))
            return ("实验目录 · " + label + (" · 需核对" if others else ""),
                    "warn" if others else "ok", tip)
        return {"global": "全局 · ", "manual": "手动 · "}.get(how, "") + label, "ok", path

    def mask_report(self, cfg) -> list[dict]:
        """Each enabled dataset's Fig.2 mask as 1c will use it (D-070):
        ``{name, path, how, others, problem}``."""
        out = []
        for name in cfg.get("datasets") or []:
            row = next((r for r in self.dataset_rows if r.get("name") == name), {})
            try:
                path, how, others = safi_store.reference_image_detail(name, cfg)
                problem = safi_store.reference_image_problem(name, cfg, row.get("shape"),
                                                             found=(path, how))
                others = [os.path.basename(p) for p in others]
            except (ValueError, OSError) as exc:
                path, how, problem, others = "", "", str(exc), []
            out.append({"name": name, "path": path, "how": how, "others": others,
                        "problem": problem})
        return out

    @staticmethod
    def mask_key(report) -> str:
        """Which masks, as files: a confirmation holds while none changes."""
        items = []
        for entry in report:
            try:
                stat = os.stat(entry["path"]) if entry["path"] else None
            except OSError:
                stat = None
            items.append([entry["name"], os.path.normcase(os.path.abspath(entry["path"]))
                          if entry["path"] else "", entry["how"],
                          [stat.st_size, stat.st_mtime_ns] if stat else None])
        return hashlib.sha256(json.dumps(items, sort_keys=True).encode("utf-8")).hexdigest()

    def mask_choices(self) -> list[tuple[str, str]]:
        """``(label, path)`` of each mask the datasets' Fig.2 would be drawn
        over and can be, once each: what the mask editor offers (D-046)."""
        out, seen = [], set()
        for row in self.dataset_rows:
            text, tone, path = self.mask_status(row)
            key = os.path.normcase(os.path.abspath(path)) if tone == "ok" else ""
            if key and key not in seen:
                seen.add(key)
                out.append((text if text.startswith("全局") else
                            f"{row.get('name', '')} · {text}", path))
        return out

    def movie_folders(self, enabled_only=False) -> list[str]:
        """The datasets' movie folders that exist, absolute: a .tif saved in
        one would be read as a frame of that movie."""
        folders = []
        for row in self.dataset_rows:
            if enabled_only and not row.get("enabled", True):
                continue
            name = str(row.get("name", ""))
            try:
                path = safi_store.dataset_path(name, {
                    "src": self.get("src"),
                    "dataset_paths": f"{name}={row.get('path', '')}"})
            except ValueError:
                continue
            if os.path.isdir(path):
                folders.append(os.path.abspath(path))
        return folders

    def global_mask_problems(self, path) -> list[str]:
        """Why ``path`` cannot be every enabled dataset's mask (D-044)."""
        problems = []
        for row in self.dataset_rows:
            if not row.get("enabled", True):
                continue
            try:
                problem = safi_store.reference_image_problem(
                    str(row.get("name", "")), self._mask_probe(row, path),
                    row.get("shape"))
            except (ValueError, OSError) as exc:
                problem = f"{row.get('name', '')}：{exc}"
            if problem:
                problems.append(problem)
        return problems

    def keep_global_mask(self, root) -> str:
        """After a scan of ``root``: a global mask outside it was chosen for
        another experiment's field of view and is cleared. Returns it, or ""."""
        mask = self.get("global_mask").strip()
        if not mask:
            return ""
        top = os.path.normcase(os.path.abspath(root))
        try:
            inside = os.path.commonpath([os.path.normcase(os.path.abspath(mask)), top]) == top
        except ValueError:                  # on another drive
            inside = False
        if inside:
            return ""
        self.set("global_mask", "")
        return mask

    # ---------------------------------------------------------- step 3 sweep
    def step3_plan(self):
        raw_fields = {
            key: self.vars[key].get()
            for key in (*safi_step3_sweep.STEP3_FLOAT_KEYS,
                        *safi_step3_sweep.STEP3_INT_KEYS)
        }
        thresholds = {row.get("name", ""): row.get("threshold_k")
                      for row in self.dataset_rows}
        return self._plan(raw_fields, thresholds)

    def step3_configs(self, scripts=None):
        """One validated config per sweep pass.

        ``scripts`` is forwarded to validate for the same reason run() does it:
        this is the stage-2 path, and its steps read neither the dataset
        composition nor the reporter label. Without it every sweep pass was
        held to the full rule set again, so the run was refused here with a
        "Step3 第 n/m 轮" prefix even after run()'s own check had been scoped
        (D-026).
        """
        plan = self.step3_plan()
        configs, problems = [], []
        for index, variant in enumerate(plan, 1):
            config = self.collect(step3_variant=variant)
            configs.append(config)
            problems.extend(f"1a–1c 多值扫描第 {index}/{len(plan)} 轮：{message}"
                            for message in self.validate(config, scripts))
        if problems:
            raise ValueError("\n".join(problems))
        return configs

    # ----------------------------------------------------------- persistence
    @staticmethod
    def _analysis_roi_document(document, dataset=None):
        """Read only analysis geometry, including old ROI result records."""
        import safi_regional
        if not isinstance(document, dict):
            raise ValueError("ROI 文件必须是 JSON 对象")
        mapping = document.get("analysis_rois_by_dataset")
        if mapping is None and "rois" in document:
            key = (scfg.BATCH_ROI_KEY if document.get("source") == "本批默认"
                   else dataset or document.get("dataset"))
            if not key:
                raise ValueError("请选择要载入 ROI 的数据集")
            mapping = {key: document["rois"]}
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("文件中没有分析 ROI 坐标")
        checked = {}
        for key, rois in mapping.items():
            if not key or not isinstance(rois, list):
                raise ValueError("ROI 必须按数据集保存为矩形列表")
            validated = [safi_regional.validate_roi(roi) for roi in rois]
            if len({r["id"] for r in validated}) != len(rois):
                raise ValueError(f"{key} 的 ROI 编号重复")
            # Keep exact saved numbers: normalising them would change the ROI folder hash.
            checked[key] = rois
        counts = [len(rois) for rois in checked.values() if rois]
        if not counts:
            raise ValueError("文件中的 ROI 列表为空")
        raw = document.get("par_frame_select", [0, 0])
        try:
            selection = [int(v) for v in raw]
            valid = (len(selection) == 2
                     and all(float(v) == n for v, n in zip(raw, selection))
                     and (selection == [0, 0] or
                          1 <= selection[0] <= selection[1] <= min(counts)))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError("ROI 区间必须为 0,0（全部），或有效的起止序号")
        return {"analysis_rois_by_dataset": checked,
                "par_frame_select": selection}

    def save_analysis_rois(self, path):
        import tempfile
        document = self._analysis_roi_document({
            "analysis_rois_by_dataset": json.loads(
                self.get("analysis_rois_by_dataset") or "{}"),
            "par_frame_select": self.get("par_frame_select").split(",")})
        folder = os.path.dirname(os.path.abspath(path))
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=folder, delete=False) as fh:
                temporary = fh.name
                json.dump(document, fh, ensure_ascii=False, indent=2, allow_nan=False)
            os.replace(temporary, path)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def load_analysis_rois(self, path, dataset=None):
        with open(path, encoding="utf-8-sig") as fh:
            document = self._analysis_roi_document(json.load(fh), dataset)
        # Validate everything before replacing the currently usable selection.
        for key, value in document.items():
            self.set(key, fmt(value))
        self.set("analysis_roi_index", "0")
        self.set("mask_whole_im", "0")

    def document(self) -> dict:
        document = self.collect()
        document["_step3_multi_values"] = {
            key: self.vars[key].get().strip()
            for key in (*safi_step3_sweep.STEP3_FLOAT_KEYS,
                        *safi_step3_sweep.STEP3_INT_KEYS)
        }
        document["_dataset_rows"] = self.dataset_rows
        document["_reference_confirmed"] = self.reference_confirmed
        document["_out_manual"] = self.out_manual
        document["_step_selection"] = dict(self.step_selection)
        document["_mask_checked"] = self.mask_checked
        return document

    def save(self, path=None) -> str:
        path = path or SETTINGS
        document = self.document()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(document, fh, indent=2, ensure_ascii=False)
        safi_projects.save_recent(RECENTS, document)
        return path

    def load(self, path=None) -> dict:
        """Read a parameter file and apply it; returns the changed keys."""
        path = path or SETTINGS
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with open(path, encoding="utf-8-sig") as fh:      # tolerate a BOM
            cfg = json.load(fh)
        before = self.collect()
        self.apply(cfg)
        after = self.collect()
        return {key: after[key] for key in after if before.get(key) != after[key]}

    def apply(self, cfg) -> None:
        # hidden state, so a legacy document has to clear it explicitly rather
        # than silently keep the ROI set that happens to be open
        if "regional_roi_state" not in cfg:
            self.vars["regional_roi_state"].set(
                fmt(scfg.DEFAULTS["regional_roi_state"]))
        for key, var in self.vars.items():
            if key not in cfg:
                continue
            value = cfg[key]
            var.set("1" if value is True else
                    "0" if value is False else fmt(value))
        multi_values = cfg.get("_step3_multi_values", {})
        if isinstance(multi_values, dict):
            for key in (*safi_step3_sweep.STEP3_FLOAT_KEYS,
                        *safi_step3_sweep.STEP3_INT_KEYS):
                if key in multi_values and key in self.vars:
                    self.vars[key].set(str(multi_values[key]))
        saved_rows = cfg.get("_dataset_rows")
        self.dataset_rows = (saved_rows if isinstance(saved_rows, list)
                             else safi_projects.rows_from_config(cfg))
        self.reference_confirmed = bool(
            cfg.get("_reference_confirmed", "_dataset_rows" not in cfg))
        self.mask_checked = str(cfg.get("_mask_checked") or "")
        # absent before 2026-10-30: such an output folder follows the next scan,
        # which is what the operator asked for when it had stuck on 10-14
        self.out_manual = bool(cfg.get("_out_manual", False))
        selected = cfg.get("_step_selection", {})
        if isinstance(selected, dict):
            self.step_selection.update(
                {name: bool(value) for name, value in selected.items()})
        # documents from before D-043: follow the movies only where the saved
        # size already agrees with them, so a value typed by hand (166.7 for
        # 10-30's movies, which record 160) is kept and flagged, not replaced
        if "pixel_from_movie" not in cfg:
            self.set("pixel_from_movie", "1" if self.pixel_check()["status"]
                     in ("match", "none") else "0")

    def reset(self) -> None:
        for key, var in self.vars.items():
            var.set(fmt(BLANK_EXPERIMENT.get(key, scfg.DEFAULTS[key])))
        self.dataset_rows = []
        self.reference_confirmed = True
        self.out_manual = False
        self.mask_checked = ""

    # ---------------------------------------------------------- step status
    # Which steps have already run against *these* parameters. The signature
    # deliberately excludes the knobs that change only how a run executes --
    # worker count, chunking, logging -- because re-running with more workers
    # produces the same science and should not mark a step stale.
    SIGNATURE_EXCLUDES = ("workers", "chunk", "chunk_auto", "mem_budget_mb",
                          "log_frames", "show_figs", "pixel_from_movie",
                          "save_live_figures")
    #: parameters added after steps had been recorded as done: left out of
    #: the signature while they hold their defaults, so adding one does not
    #: make every finished step read 参数已变化. Changed, they count (D-058)
    SIGNATURE_LATE_KEYS = (*scfg.SAMPLE_INPUTS, "dataset_pixel_nm")

    #: records kept per experiment and step; older ones are dropped
    STATUS_KEEP = 20
    #: 1a always detects the whole field from the panel (D-027/D-049), so the
    #: analysis-ROI keys in DETECTION_INPUTS do not change what 1a wrote
    WHOLE_FIELD_KEYS = ("mask_whole_im", "nn_frames", "analysis_rois_by_dataset",
                        "par_frame_select")
    #: what a step's state reads as when its own run is in doubt (D-062)
    DOUBTFUL = ("产物已改写", "产物缺失", "可能已覆盖")

    def run_signature(self, cfg=None) -> str:
        """The panel's parameters as one hash; ``cfg`` when given, so a run
        is recorded under what it was launched with (D-062)."""
        cfg = self.collect() if cfg is None else cfg
        # no_mask_datasets: a launch's answer (D-039), never in collect()
        payload = {key: value for key, value in cfg.items()
                   if key not in self.SIGNATURE_EXCLUDES
                   and key != "no_mask_datasets"
                   and not (key in self.SIGNATURE_LATE_KEYS
                            and value == scfg.DEFAULTS[key])}
        return hashlib.sha256(
            scfg.canonical_json(payload).encode("utf-8")).hexdigest()

    def step_inputs(self, script, cfg) -> dict:
        """The parameters that change ``script``'s numbers (STEP_INPUTS), in
        canonical form, as a step's record and the launch check compare them."""
        key = ST.INPUT_KEYS.get(script)
        names = scfg.STEP_INPUTS.get(key, ()) if key else ()
        if script == "step3a_detect.py":
            names = [n for n in names if n not in self.WHOLE_FIELD_KEYS]
        return json.loads(scfg.canonical_json(
            {name: cfg.get(name) for name in names}))

    @staticmethod
    def _status_data() -> dict:
        try:
            with open(STEP_STATUS, encoding="utf-8") as fh:
                value = json.load(fh)
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _status_root(self) -> str:
        return os.path.normcase(os.path.abspath(self.get("src") or "."))

    def step_status(self, script) -> tuple[str, str]:
        """``(text, tone)`` of :meth:`step_states` for one step."""
        text, tone, _tip = self.step_states([script])[script]
        return text, tone

    def step_states(self, scripts=None, signature=None) -> dict:
        """``{script: (text, tone, tip)}`` against the current parameters.

        已完成 means a run with exactly these parameters finished *and* the
        files it wrote are still the ones it wrote -- products are found by
        name (D-013), so a later run with other parameters may have replaced
        them (review 2.1, D-062).
        """
        scripts = list(scripts or ST.SCRIPTS)
        if signature is None:
            try:
                signature = self.run_signature()
            except ValueError as exc:
                return {s: ("参数有误", "err", str(exc)) for s in scripts}
        root = self._status_root()
        records = [v for v in self._status_data().values()
                   if isinstance(v, dict) and v.get("root") == root]
        return {s: self._state_of(s, signature, records) for s in scripts}

    @staticmethod
    def _finished(record) -> float:
        try:
            return float(record.get("finished") or 0)
        except (TypeError, ValueError):
            return 0.0

    @classmethod
    def _when(cls, record) -> str:
        return time.strftime("%Y-%m-%d %H:%M",
                             time.localtime(cls._finished(record)))

    @staticmethod
    def product_changes(products) -> tuple[list, list]:
        """``(missing, rewritten)``: files a run wrote that are gone, and
        those whose size or modification time is no longer what it left."""
        missing, rewritten = [], []
        for path, stamp in (products or {}).items():
            try:
                stat = os.stat(path)
            except OSError:
                missing.append(path)
                continue
            if [stat.st_size, stat.st_mtime_ns] != list(stamp)[:2]:
                rewritten.append(path)
        return missing, rewritten

    @staticmethod
    def _names(paths, limit=3) -> str:
        names = [os.path.basename(p) for p in paths[:limit]]
        return "、".join(names) + (f" 等 {len(paths)} 个" if len(paths) > limit else "")

    def _state_of(self, script, signature, records):
        mine = [r for r in records if r.get("script") == script]
        if not mine:
            return "未运行", "", "这个实验目录下还没有从面板运行过这一步"
        matching = [r for r in mine if r.get("signature") == signature]
        if not matching:
            last = max(mine, key=self._finished)
            return ("参数已变化", "warn",
                    f"上次运行（{self._when(last)}）用的参数与当前不同。下游读到的仍是那次的"
                    "产物；要用当前参数的结果，请重跑这一步")
        record = max(matching, key=self._finished)
        when = self._when(record)
        products = record.get("products")
        if products is None:                   # recorded before D-062
            later = [r for r in mine if self._finished(r) > self._finished(record)]
            if later:
                return ("可能已覆盖", "warn",
                        f"按当前参数运行过（{when}），之后又用其他参数运行过"
                        f"（{self._when(max(later, key=self._finished))}）。那时还不记录写了"
                        "哪些文件，同名产物可能已被覆盖；重跑这一步即可确认")
        else:
            missing, rewritten = self.product_changes(products)
            total = len(products)
            if missing:
                return ("产物缺失", "err",
                        f"按当前参数运行于 {when}，写下的 {total} 个文件中有 {len(missing)} 个"
                        f"已不存在（{self._names(missing)}）；请重跑这一步")
            if rewritten:
                return ("产物已改写", "warn",
                        f"按当前参数运行于 {when}，写下的 {total} 个文件中有 {len(rewritten)} 个"
                        f"之后被改写（{self._names(rewritten)}），多半是其他参数的运行覆盖了"
                        "同名文件。下游若读这些文件，读到的不是当前参数的结果；请重跑这一步")
        newer = [up for up in ST.UPSTREAM_STEPS.get(script, ())
                 if any(r.get("script") == up and r.get("signature") == signature
                        and self._finished(r) > self._finished(record)
                        for r in records)]
        if newer:
            names = "、".join(ST.BY_SCRIPT[up].order for up in newer)
            return ("上游已更新", "warn",
                    f"本步骤按当前参数运行于 {when}；之后 {names} 又运行过，本步骤的结果"
                    "仍是读之前的产物算的。可重跑本步骤保持一致")
        detail = (f"，写下的 {len(products)} 个文件都没有变" if products else "")
        return "已完成", "ok", f"按当前参数运行于 {when}{detail}"

    def record_step_success(self, script, signature=None, root=None,
                            products=None, inputs=None) -> None:
        """Record a finished step under the parameters it ran with.

        ``signature``/``root`` are the launch's: reading them from the panel
        when the step ends recorded edits made during the run (review 2.2).
        ``products`` maps each file the step wrote to ``[size, mtime_ns]``;
        ``inputs`` lists its STEP_INPUTS values, one per pass.
        """
        state = self._status_data()
        signature = signature or self.run_signature()
        root = root or self._status_root()
        key = hashlib.sha256(
            f"{root}|{script}|{signature}".encode("utf-8")).hexdigest()
        entry = {"root": root, "script": script, "signature": signature,
                 "finished": time.time()}
        if products is not None:
            entry["products"] = {path: list(stamp)[:2]
                                 for path, stamp in products.items()}
            # a file belongs to the step that wrote it last: another step's
            # record stops vouching for it rather than reading as overwritten
            for other in state.values():
                if (isinstance(other, dict) and other.get("script") != script
                        and isinstance(other.get("products"), dict)):
                    for path in products:
                        other["products"].pop(path, None)
        if inputs is not None:
            entry["inputs"] = list(inputs)
        state[key] = entry
        same = sorted((k for k, v in state.items()
                       if isinstance(v, dict) and v.get("root") == root
                       and v.get("script") == script),
                      key=lambda k: self._finished(state[k]), reverse=True)
        for old in same[self.STATUS_KEEP:]:
            del state[old]
        folder = os.path.dirname(STEP_STATUS)
        tmp = os.path.join(folder, f".safi_step_status.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, STEP_STATUS)

    def upstream_issues(self, scripts, configs) -> list[str]:
        """What a launch would read that its own parameters did not make.

        ``configs`` maps each script to the configurations its passes run
        with. For every step the run reads but does not itself run, the
        products must come from a recorded run with the same STEP_INPUTS,
        and that run's files must be unchanged. Steps never recorded with
        their inputs (never run from the panel, or before D-062) are not
        judged. Returns one line per problem; empty when nothing is off.
        """
        root = self._status_root()
        records = [v for v in self._status_data().values()
                   if isinstance(v, dict) and v.get("root") == root]
        launched = set(scripts)
        issues = []
        for script in scripts:
            reader = ST.BY_SCRIPT[script].order
            for up in ST.UPSTREAM_STEPS.get(script, ()):
                if up in launched:
                    continue
                passes = configs.get(script) or []
                if up == "step3b_drift.py" and not any(
                        c.get("use_drift") for c in passes):
                    continue                # 1c applies no drift table
                known = [r for r in records if r.get("script") == up
                         and isinstance(r.get("inputs"), list)]
                if not known:
                    continue
                problem = self._upstream_problem(up, passes, known)
                if problem:
                    line = f"{reader} 要读 {ST.BY_SCRIPT[up].order} 的产物：{problem}"
                    if line not in issues:
                        issues.append(line)
        return issues

    def _upstream_problem(self, up, passes, known):
        wanted = [self.step_inputs(up, c) for c in passes]
        for inputs in wanted:
            match = [r for r in known if inputs in r["inputs"]]
            if not match:
                last = max(known, key=self._finished)
                changed = self._input_diff(last["inputs"][-1], inputs)
                return (f"它上次运行（{self._when(last)}）之后这些参数改过：{changed}。"
                        f"读到的仍是旧参数的结果，应先重跑 {ST.BY_SCRIPT[up].order}")
            record = max(match, key=self._finished)
            missing, rewritten = self.product_changes(record.get("products"))
            if missing:
                return (f"按当前参数的那次运行（{self._when(record)}）写下的文件有 "
                        f"{len(missing)} 个已不存在（{self._names(missing)}）")
            if rewritten:
                return (f"按当前参数的那次运行（{self._when(record)}）写下的文件有 "
                        f"{len(rewritten)} 个之后被改写（{self._names(rewritten)}）；"
                        "若要读的正是这些文件，读到的不是当前参数的结果")
        return ""

    def _input_diff(self, old, new, limit=4) -> str:
        keys = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))

        def short(value):
            text = value if isinstance(value, str) else json.dumps(
                value, ensure_ascii=False)
            return text if len(text) <= 24 else text[:21] + "…"

        parts = [f"{self.field_name(k)} {short(old.get(k))} → {short(new.get(k))}"
                 for k in keys[:limit]]
        more = f" 等 {len(keys)} 项" if len(keys) > limit else ""
        return "；".join(parts) + more if parts else "（参数组成不同）"

    def step_unavailable(self, script) -> str:
        """Why this experiment cannot run ``script``, or "" when it can."""
        if (script == "step8_concentration.py"
                and self.get("dataset_structure") == "single"):
            return ("单浓度不能拟合 Langmuir：数据页「实验结构」选「多浓度同视野」后可用"
                    "（单浓度仍可跑 4 动力学）")
        return ""

    # ------------------------------------------------------------ pixel size
    # Each movie records its pixel size (NIS-Elements writes the Ti2 zoom in:
    # 160 nm at 1.0x, 106.7 at 1.5x). The panel follows that record and says
    # so when its own value disagrees (D-043).

    #: within this the panel's pixel and the movie's are one calibration: the
    #: measured 106.4 against the recorded 106.7 is 0.3 %
    PIXEL_TOLERANCE = 0.01

    def effective_pixel_nm(self):
        """The pixel size a run would use; None when the fields do not parse."""
        try:
            if self.flag("pixel_auto"):
                return scfg.effective_pixel(self.get("pixel_base"),
                                            self.get("magnification"))
            return float(self.get("pixel_nm"))
        except (ValueError, ZeroDivisionError):
            return None

    def dataset_pixels(self, every=False) -> dict:
        """``{name: (nm, source)}`` for each enabled dataset (``every``: each
        row, enabled or not): the pixel size
        its movie is analysed at and where that comes from (D-068).

        A value set for the dataset wins; then its movie's record -- except
        that a panel value within PIXEL_TOLERANCE of it is the same zoom
        measured more closely (106.4 for the recorded 106.7) and is kept, as
        before; a movie with no record uses the panel's.
        """
        panel = self.effective_pixel_nm()
        out = {}
        for row in self.dataset_rows:
            if not (every or row.get("enabled", True)):
                continue
            name = row.get("name", "")
            manual = _positive(row.get("pixel_manual"))
            recorded = _positive(row.get("pixel_nm"))
            if manual is not None:
                out[name] = (manual, "本数据集设定")
            elif recorded is not None and (panel is None or abs(panel - recorded)
                                           > self.PIXEL_TOLERANCE * recorded):
                out[name] = (recorded, "影片元数据")
            elif recorded is not None:
                out[name] = (panel, "影片元数据" if abs(panel - recorded) < 1e-9
                             else f"影片记录 {recorded:g} nm，按面板标定的 {panel:g} nm")
            else:
                out[name] = (panel, "面板（影片没有记录）")
        return out

    def pixel_of(self, name):
        """The pixel size (nm) dataset ``name`` is analysed at (D-068); the
        panel's for a name not enabled."""
        entry = self.dataset_pixels().get(name)
        return entry[0] if entry and entry[0] else self.effective_pixel_nm()

    def pixel_overrides(self) -> str:
        """``dataset_pixel_nm``: the datasets whose pixel size is not the
        panel's, ``名称=nm;`` -- empty when all agree (D-068)."""
        panel = self.effective_pixel_nm()
        return ";".join(f"{name}={nm:.10g}" for name, (nm, _src) in self.dataset_pixels().items()
                        if nm is not None and (panel is None or abs(nm - panel) > 1e-9))

    def movie_pixels(self, read=False) -> dict:
        """What each dataset taking part records, in nm (None: nothing).

        A scan stores it in the row. ``read`` fills rows that predate that,
        such as ones from an old parameter file, from the movie itself.
        """
        out = {}
        src = self.get("src").strip()
        for row in self.dataset_rows:
            if not row.get("enabled", True):
                continue
            if read and "pixel_nm" not in row:
                path = str(row.get("path", ""))
                row["pixel_nm"] = safi_projects.movie_pixel_nm(
                    path if os.path.isabs(path) else os.path.join(src, path))
            out[row.get("name", "")] = row.get("pixel_nm")
        return out

    def pixel_check(self, read=False) -> dict:
        """The panel's pixel size against what the movies record.

        ``groups`` maps each recorded size (values within PIXEL_TOLERANCE are
        one) to its datasets. ``status`` is "none" (no movie records one),
        "match", "differs" (the movies agree, the panel does not) or "mixed"
        (the movies disagree among themselves: no one value suits the run).
        """
        groups = {}
        # a dataset given its own size has been decided on (D-068)
        decided = {row.get("name", "") for row in self.dataset_rows
                   if _positive(row.get("pixel_manual")) is not None}
        for name, nm in self.movie_pixels(read).items():
            if not nm or name in decided:
                continue
            key = next((k for k in groups
                        if abs(nm - k) <= self.PIXEL_TOLERANCE * k), round(nm, 1))
            groups.setdefault(key, []).append(name)
        current = self.effective_pixel_nm()
        if not groups:
            status = "none"
        elif len(groups) > 1:
            status = "mixed"
        else:
            (movie,) = groups
            status = ("match" if current is not None
                      and abs(current - movie) <= self.PIXEL_TOLERANCE * movie
                      else "differs")
        return {"status": status, "current": current, "groups": groups}

    def follow_movie_pixel(self) -> str:
        """Take the movies' pixel size while following them; what changed, or "".

        Only an unambiguous record is taken, and one within tolerance is left
        alone, so a measured 106.4 is not traded for the nominal 106.7 (which
        would also orphan every 1a result and checkpoint made with 106.4).
        """
        check = self.pixel_check()
        if not self.flag("pixel_from_movie") or check["status"] != "differs":
            return ""
        (movie,) = check["groups"]
        before = check["current"]
        self.use_movie_pixel(movie)
        return (f"跟随影片记录改为 {movie:g} nm"
                + (f"（原来 {before:g} nm）" if before is not None else ""))

    def use_movie_pixel(self, nm) -> None:
        """Set the recorded pixel size and follow the movies again."""
        self.set("pixel_auto", "0")
        self.set("pixel_nm", fmt(round(float(nm), 1)))
        self.set("pixel_from_movie", "1")

    def note_pixel_edit(self) -> None:
        """A pixel size typed or derived by hand stops following the movies."""
        self.set("pixel_from_movie", "0")

    def pixel_report(self, check=None) -> tuple[str, str]:
        """The panel's pixel size against the movies, in words, and a tone."""
        check = check or self.pixel_check()
        groups, current = check["groups"], check["current"]
        shown = f"{current:g} nm" if current is not None else "填写有误"
        if check["status"] == "none":
            return f"影片里没有像元记录，按填写的 {shown}", "dim"
        if check["status"] == "mixed":
            parts = "；".join(f"{nm:g} nm：{'、'.join(names)}"
                             for nm, names in sorted(groups.items()))
            # D-068: each dataset runs at its own size; only the steps that
            # put the movies on one grid need a single size
            return (f"影片像元不同（{parts}）：检测定位（1a）到事件筛选（1c）各按自己的像元分开跑；"
                    "颗粒配准（3）及之后的步骤一次只能用同一像元的一组"), "warn"
        (movie,) = groups
        if check["status"] == "match":
            return f"与影片记录一致（{movie:g} nm）", "ok"
        gap = (f"，相差 {abs(current - movie) / movie * 100:.1f}%"
               if current is not None else "")
        return (f"各数据集按影片记录的 {movie:g} nm 分析；这里填的 {shown}{gap}"
                "只给没有记录的影片用"), "warn"

    # -------------------------------------------------------------- exposure
    # Each movie records its exposure (NIS text info "Exposure: 50 ms"). Every
    # dataset counts its times at its own; the panel's exp_time is for movies
    # that record none. Differing exposures in one run are only remarked on,
    # by the operator's call (D-052).
    def read_movie_exposures(self) -> None:
        """Fill ``exp_time`` from the movie on rows that predate it: a scan
        stores it, rows from an old parameter file carry none."""
        src = self.get("src").strip()
        for row in self.dataset_rows:
            if "exp_time" not in row:
                path = str(row.get("path", ""))
                row["exp_time"] = safi_projects.movie_exposure_s(
                    path if os.path.isabs(path) else os.path.join(src, path))

    def movie_exposures(self) -> dict:
        """``{name: (seconds, recorded)}`` for each enabled dataset: the
        exposure its times count at, and whether its movie records it."""
        try:
            panel = float(self.get("exp_time"))
        except ValueError:
            panel = None
        out = {}
        for row in self.dataset_rows:
            if row.get("enabled", True):
                recorded = safi_projects.recorded_exposure(row)
                out[row.get("name", "")] = (
                    panel if recorded is None else recorded, recorded is not None)
        return out

    def exposure_note(self) -> tuple[str, str]:
        """Which exposure the enabled datasets count at; a reminder when
        they differ (D-052)."""
        exposures = self.movie_exposures()
        if not exposures:
            return "", "dim"
        if any(seconds is None or seconds <= 0 for seconds, _ in exposures.values()):
            return "曝光时间填写有误", "err"
        groups = {}
        for name, (seconds, _recorded) in exposures.items():
            groups.setdefault(seconds, []).append(name)
        missing = sum(1 for _, recorded in exposures.values() if not recorded)
        try:
            panel = float(self.get("exp_time"))
        except ValueError:          # mid-edit; every row here has its own record
            panel = None
        if len(groups) == 1:
            (seconds,) = groups
            if missing == len(exposures):
                return f"影片里没有曝光记录，按这里填的 {seconds * 1000:g} ms", "dim"
            note = f"按影片记录：{seconds * 1000:g} ms"
            if missing:
                note += f"（{missing} 个影片没有记录，按这里填的值）"
            elif panel is not None and seconds != panel:
                note += f"（这里填的 {panel * 1000:g} ms 只给没有记录的影片用）"
            return note, "ok"

        def names(group):
            return "、".join(group) if len(group) <= 3 else \
                f"{'、'.join(group[:2])} 等 {len(group)} 个"
        parts = "；".join(f"{seconds * 1000:g} ms：{names(group)}"
                         for seconds, group in sorted(groups.items()))
        return (f"⚠ 参与运行的数据集曝光不同（{parts}）。各自按自己的曝光换算速率和时间；"
                "但曝光不同时每帧信号和能检出的最短事件都不一样，样品对对照、浓度拟合、"
                "支线 B 这类放在一起比较的结果要谨慎看待"
                + (f"。{missing} 个影片没有记录，按这里填的值" if missing else "")), "warn"

    # ------------------------------------------------------- advisory notes
    # Pure: text plus a tone name the view maps to a colour. No widgets, so a
    # test can assert the wording without a display.
    def pixel_note(self) -> tuple[str, str]:
        """How the pixel size is set, then whether the movies agree (D-043)."""
        if self.flag("pixel_auto"):
            base, mag = self.get("pixel_base"), self.get("magnification")
            try:
                px = scfg.effective_pixel(base, mag)
                if px <= 0:
                    raise ValueError
            except (ValueError, ZeroDivisionError):
                return "基准或倍数填写有误", "err"
            self.set("pixel_nm", fmt(px))
            how, tone = f"= {base} / {mag}", "ok"
        else:
            how = "跟随影片记录" if self.flag("pixel_from_movie") else "手动输入"
            tone = "dim"
        check = self.pixel_check()
        if check["status"] == "none":
            return how, tone
        report, tone = self.pixel_report(check)
        return f"{how}；{report}", tone

    def frame_note(self) -> tuple[str, str]:
        """How many frames actually run, and what the background window eats."""
        try:
            start = int(float(self.get("start")))
            stop = int(float(self.get("stop")))
        except (ValueError, OverflowError):      # OverflowError: int(inf)
            return "", "dim"
        to_end = stop <= 0
        if not to_end and stop <= start:
            return "stop 必须大于 start（或填 -1 = 到最后）", "err"
        count = None if to_end else stop - start
        try:
            exposure = float(self.get("exp_time"))
            back = int(float(self.get("bkg_back")))
            fwd = int(float(self.get("bkg_fwd")))
            ref_n = int(float(self.get("bkg_ref_n")))
        except (ValueError, OverflowError):
            return "", "dim"
        mode = self.get("bkg_mode")
        if to_end:
            head = (f"从第 {start} 帧一直分析到每个数据集各自的最后一帧"
                    "（两组片长可以不同）；")
        else:
            # each dataset counts at its own exposure (D-052)
            spans = sorted({count * seconds for seconds, _ in self.movie_exposures().values()
                            if seconds}) or [count * exposure]
            head = (f"实际分析 {count} 帧（第 {start}–{stop - 1} 帧），"
                    + (f"约 {spans[0]:.1f} 秒；" if len(spans) == 1 else
                       f"约 {spans[0]:.1f}–{spans[-1]:.1f} 秒（各数据集曝光不同）；"))
        warn = ""
        if mode == "insitu":
            # the detector reads [back, n - fwd): the last is fwd + 1 from the end
            tail = f"背景窗口占掉首尾，实际可分析的是 第 {back} 帧 ~ 倒数第 {fwd + 1} 帧"
            if start < back:
                warn = f"　⚠ start 小于背景前窗 {back}，会被自动收到 {back}"
        elif mode in ("first", "last"):
            tail = (f"背景 = {'最前' if mode == 'first' else '最后'} {ref_n} 帧"
                    "的平均，作为固定参考图")
        else:
            tail = "不扣背景"
        return head + tail + warn, "err" if warn else "ok"

    def chunk_note(self) -> tuple[str, str]:
        """What the chunk size costs, in memory and in re-read frames."""
        auto = self.flag("chunk_auto")
        try:
            workers = int(float(self.get("workers")))
            back = int(float(self.get("bkg_back")))
            fwd = int(float(self.get("bkg_fwd")))
            budget = float(self.get("mem_budget_mb"))
            chunk = int(float(self.get("chunk")))
        except (ValueError, OverflowError):
            return "", "dim"
        frame_mb = 512 * 512 * 4 / 1e6          # a 512x512 preview assumption
        if auto:
            return (f"运行时按 {budget:.0f} MB 总上限自动决定"
                    "（科学数组最多 75%）；同时跑几个进程还看当时实际可用"
                    "内存，运行中自动增减，日志会写明"), "ok"
        memory = workers * (2 * chunk + back + fwd) * frame_mb / 1024
        amplification = 1 + (back + fwd) / max(chunk, 1)
        used_mb = memory * 1024
        payload_limit = 0.75 * budget
        tone = ("err" if used_mb > payload_limit else
                "warn" if used_mb > 0.8 * payload_limit else "ok")
        return (f"估算峰值内存 {memory:.1f} GB，读放大 {amplification:.2f}×"
                f"（科学数组上限 {payload_limit / 1024:.1f} GB）"), tone

    def flag_note(self, flags) -> tuple[str, str]:
        live = sum(1 for flag in flags if self.flag(flag))
        total = len(flags)
        if live == total:
            return f"{live}/{total} 条生效", "dim"
        if live == 0:
            # 帧号区间 is not one of the nine, and flt_new keeps its diffuse rule
            return ("全部关闭：过筛不再剔除（帧号区间若开仍生效）；flt_new 仍按 SM_flt "
                    "去掉弥散 burst"), "err"
        note = f"{live}/{total} 条生效"
        if "use_sm" in flags and not self.flag("use_sm"):
            # the box is off, the value is not (review p.5)
            note += "；SM_flt 未勾选，但 flt_new 仍按它去掉弥散 burst"
        return note, "warn"

    # ------------------------------------------------- overview (D-063)
    def _is_default(self, key, value) -> bool:
        try:
            return abs(float(value) - float(scfg.DEFAULTS[key])) < 1e-9
        except (KeyError, TypeError, ValueError):
            return False

    def calibration_summary(self) -> tuple[str, str, str]:
        """The line at the top of the data page (review p.4): pixel size,
        exposure, the datasets taking part and where results go, each with
        where its value comes from. ``(text, tone, tooltip)``; the tone is
        the worst item's, "dim" when nothing needs looking at."""
        items, tips, tones = [], [], []

        check = self.pixel_check()
        current, groups = check["current"], check["groups"]
        if current is None:
            items.append("⚠ 像元填写有误")
            tones.append("err")
        elif check["status"] == "mixed":
            # each dataset at its own (D-068)
            items.append("像元按数据集（" + " / ".join(f"{nm:g}" for nm in sorted(groups))
                         + " nm）")
            tones.append("warn")
        elif check["status"] == "differs":
            (movie,) = groups
            items.append(f"⚠ 像元按影片记录 {movie:g} nm（这里填的是 {current:g} nm）")
            tones.append("warn")
        else:
            if check["status"] == "match":
                source = "与影片记录一致"
            elif self.flag("pixel_auto"):
                source = "基准 / 倍数换算，影片没有记录"
            elif self._is_default("pixel_nm", current):
                source = "默认值，影片没有记录"
            else:
                source = "手动输入，影片没有记录"
            items.append(f"像元 {current:g} nm（{source}）")
            tones.append("dim")
        if groups:
            tips.append("像元，影片记录：" + "；".join(
                f"{nm:g} nm：{'、'.join(names)}" for nm, names in sorted(groups.items())))

        exposures = self.movie_exposures()
        if exposures:
            if any(s is None or s <= 0 for s, _ in exposures.values()):
                items.append("⚠ 曝光填写有误")
                tones.append("err")
            else:
                by = {}
                for name, (seconds, _rec) in exposures.items():
                    by.setdefault(seconds, []).append(name)
                recorded = sum(1 for _s, rec in exposures.values() if rec)
                if len(by) > 1:
                    items.append("⚠ 曝光不同：" + "、".join(
                        f"{s * 1000:g} ms × {len(names)}" for s, names in sorted(by.items())))
                    tones.append("warn")
                else:
                    (seconds,) = by
                    if recorded == len(exposures):
                        source = "影片记录"
                    elif recorded == 0:
                        source = ("默认值" if self._is_default("exp_time", seconds)
                                  else "手动输入") + "，影片没有记录"
                    else:
                        source = f"{recorded} 个影片记录，{len(exposures) - recorded} 个按面板"
                    items.append(f"曝光 {seconds * 1000:g} ms（{source}）")
                    tones.append("dim")
                tips.append("曝光：" + "；".join(
                    f"{name} {s * 1000:g} ms（{'影片记录' if rec else '按面板'}）"
                    for name, (s, rec) in exposures.items()))

        rows = self.dataset_rows
        live = [r for r in rows if r.get("enabled", True)]
        if not rows:
            items.append("⚠ 还没有数据集：先扫描实验目录")
            tones.append("warn")
        elif not live:
            items.append("⚠ 没有启用的数据集")
            tones.append("err")
        else:
            samples = sum(1 for r in live if r.get("role", "sample") == "sample")
            items.append(f"启用 {len(live)}/{len(rows)} 个数据集"
                         f"（样品 {samples}、对照 {len(live) - samples}）")
            tones.append("dim")

        if not self.get("src").strip():
            items.append("⚠ 未选实验根目录")
            tones.append("err")
        else:
            out = self.out_path()
            if self.get("out").strip():
                where = os.path.join(os.path.basename(os.path.dirname(out.rstrip("\\/"))),
                                     os.path.basename(out.rstrip("\\/")))
            else:
                where = "实验根目录本身"
            items.append(f"结果写到 {where}")
            tones.append("dim")
            tips.append(f"输出目录：{out}")

        tone = ("err" if "err" in tones else "warn" if "warn" in tones else "dim")
        return "本次运行 · " + " · ".join(items), tone, "\n".join(tips)

    def run_scope(self) -> tuple[str, str, str]:
        """What a run would analyse from 1c on, for the bar beside 运行
        (review p.5): the whole field or how many ROIs, and the sample-near
        mode. ``(text, tone, tooltip)``."""
        head = "1a 始终按全图检测；分析范围从 1c 起生效"
        mode = self.get("sample_mode")
        extra, extra_tip = "", ""
        if mode == "keep":
            try:
                near = f"{float(self.get('sample_near_nm')):g}"
            except ValueError:
                near = self.get("sample_near_nm")
            extra = f" · 只留样品附近 {near} nm"
            extra_tip = "\n样品附近：只保留，结果写进 near-sample 子文件夹"
        elif mode == "highlight":
            extra = " · 图 2 突出样品附近"
            extra_tip = "\n样品附近：只改图 2 的画法，结果不变"
        live = [r.get("name", "") for r in self.dataset_rows if r.get("enabled", True)]
        if self.flag("mask_whole_im"):
            return ("范围：全图" + extra, "dim",
                    f"{head}\n1c 起按整幅图像分析（{len(live)} 个数据集）{extra_tip}")
        try:
            mapping = json.loads(self.get("analysis_rois_by_dataset") or "{}")
            if not isinstance(mapping, dict):
                mapping = {}
            raw = self.get("par_frame_select").replace("，", ",")
            selection = [int(float(x)) for x in raw.split(",") if x.strip()]
            if len(selection) != 2:
                raise ValueError("ROI 区间要填两个数：起,止")
            source = {"mask_whole_im": False, "analysis_rois_by_dataset": mapping,
                      "par_frame_select": selection, "analysis_roi_index": 0}
            counts = {name: len(scfg.analysis_rois_for_dataset(name, source))
                      for name in live}
        except ValueError as exc:
            return "⚠ 范围：ROI 有问题", "err", f"{head}\n{exc}"
        if not counts:
            return "范围：ROI（没有启用的数据集）" + extra, "dim", head + extra_tip
        lines = [f"{name}：{n} 个 ROI（{'单独设置' if mapping.get(name) else '本批默认'}）"
                 for name, n in counts.items()]
        if len(set(counts.values())) > 1:
            return ("⚠ 范围：各数据集 ROI 个数不同", "err",
                    head + "\n每个 ROI 单独分析，同一批的个数要相同：\n" + "\n".join(lines))
        (n,) = set(counts.values())
        picked = (f"（第 {selection[0]}–{selection[1]} 个）"
                  if selection[0] > 0 or selection[1] > 0 else "")
        return (f"范围：ROI × {n}{picked}" + extra, "warn",
                f"{head}\n每个 ROI 单独分析，结果存进 ROI-<名称> 文件夹：\n"
                + "\n".join(lines) + extra_tip)
