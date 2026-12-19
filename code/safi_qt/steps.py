"""The pipeline steps, numbered in the order they actually run.

The tkinter panel listed them in dependency order but kept the inherited MATLAB
numbering, so the list read ``1, 3A, 3B, 5, 4, 8, 9, 7, 6A, 6B`` -- correct to
run, impossible to scan. Here each step carries a sequential ``order`` for
display and keeps its ``legacy`` tag for cross-referencing the MATLAB write-up
and the docs.

Script filenames and the ``step1``..``step9`` result keys are NOT renumbered.
``safi_store.result_dir`` and ``safi_config.STEP_INPUTS`` key off them, and so
does every output directory already on disk; renaming would orphan all of it.

2026-10-30 (D-040, operator's request): event extraction became 1a/1b/1c and
the survey 2, listed after it -- only step 4's illumination normalisation reads
the survey now (the regional branch stopped, safi_store.regional_needs_step1).
The
comments, tests and DECISIONS entries written before then say 2a/2b/2c for
1a/1b/1c and step 1 / stage 1 for the survey; so do the ``roi_source`` values
"2a" / "2c" stored in products, which stay as they are.
"""
from __future__ import annotations

import sys


class Step:
    __slots__ = ("script", "order", "name", "legacy", "blurb", "parallel")

    def __init__(self, script, order, name, legacy, blurb, parallel=False):
        self.script = script
        self.order = order          # what the panel shows, in run order
        self.name = name
        self.legacy = legacy        # the inherited MATLAB-era number
        self.blurb = blurb
        self.parallel = parallel    # a sibling, not a successor

    @property
    def label(self):
        return f"{self.order}  {self.name}"

    def __repr__(self):
        return f"<Step {self.order} {self.script}>"


# Mainline gets 1..5. The three statistics steps are siblings of each other, so
# they share stage 5 with letters rather than pretending 5b needs 5a. The
# verification pair is a branch off stage 1, numbered separately.
STEPS = [
    Step("step3a_detect.py", "1a", "检测与拟合", "step 3A",
         "读取影片并保存原始定位（未施加漂移），供 1c 反复使用"),
    Step("step3b_drift.py", "1b", "漂移校正", "MATLAB s2",
         "测一次漂移并存表（DFT_dr_ave_all 等价物）；未启用漂移校正时跳过"),
    Step("step3c_filter.py", "1c", "筛选与出图", "step 3B",
         "复用 1a 定位与 1b 漂移表，只调筛选参数并重新出图/MAT"),
    Step("step1_survey.py", "2", "概览投影", "step 1",
         "均值/标准差/最大/最小投影与激光光斑，看数据好不好；4 的光照归一化要用"),
    Step("step5_paired.py", "3", "配准与固定颗粒", "step 5",
         "同视野配准并固定颗粒（草稿，冻结主表在「颗粒与配准」页）；有对照时追加配对质控"),
    Step("step4_kinetics.py", "4", "动力学", "step 4",
         "帧间连接成 burst，驻留/等待时间"),
    Step("step8_concentration.py", "5a", "浓度拟合", "step 8",
         "多浓度 burst_rate 的泊松加权 Langmuir 拟合", parallel=True),
    Step("step9_crosscorr.py", "5b", "交叉相关", "step 9",
         "颗粒间等待时间相关；样本量不足时拒绝画曲线", parallel=True),
    Step("step7_autocorr.py", "5c", "自相关", "step 7",
         "逐颗粒等待时间自相关，问「这颗粒记不记得」", parallel=True),
    Step("step6_montage.py", "支线 A", "斑点核验", "step 6A",
         "检查单个检出是否像真实 PSF", parallel=True),
    Step("step6_regional_recon.py", "支线 B", "区域超分辨", "step 6B",
         "手动旋转区域选区，映射同视野各浓度并生成四列重建图", parallel=True),
]

BY_SCRIPT = {step.script: step for step in STEPS}
SCRIPTS = [step.script for step in STEPS]
# Scripts the panel launches that are not steps of their own: the engine
# 2a/2b/2c share, and the worker behind the 2c preview window.
HELPER_SCRIPTS = {"step3_events.py", "step3_preview.py"}

# Which product a consumer inherits from. Unchanged from the tkinter panel.
UPSTREAM_PRODUCTS = {
    "step3b_drift.py": None,          # measures from the movie alone, like s2
    "step3c_filter.py": "step3a",     # and applies step3b's drift table
    "step4_kinetics.py": "step3",
    "step5_paired.py": "step3",
    "step6_montage.py": "step3",
    "step7_autocorr.py": "step4",
    "step8_concentration.py": "step4",
    "step9_crosscorr.py": "step4",
}

# The scripts whose configuration the sweep planner may expand into several
# passes. Drift is deliberately absent: its inputs are not sweep keys, and one
# measurement serves every pass -- re-measuring per pass would only burn time.
STEP3_SCRIPTS = {"step3_events.py", "step3a_detect.py", "step3c_filter.py"}

# The scripts that treat each movie on its own and so can run datasets of
# different pixel sizes in one run: each size gets its own pass with its own
# pixel_nm (D-068). The others put several movies on one grid (registration,
# the shared particle table, the concentration series, branch B's four
# columns) and need one pixel size for all of them.
PER_MOVIE_SCRIPTS = {"step3a_detect.py", "step3b_drift.py", "step3c_filter.py",
                     "step3_events.py", "step1_survey.py", "step6_montage.py"}

# The scripts that read how the enabled datasets form one experiment, and so
# are the only ones a run has to satisfy the composition rules for: one
# fluorophore, the sample/control counts of the mode, the concentrations, the
# registration reference, equal image sizes.
#
#   step4_kinetics      control_state
#   step5_paired        control_state, reference_dataset
#   step8_concentration concentrations, dataset_structure, control_state,
#                       reference_dataset
#   step6_regional_recon concentrations, dataset_structure, reference_dataset
#
# Stage 1 and stage 2 (survey, detect, drift, filter) read none of them: each
# processes one movie at a time. Requiring a single fluorophore before a
# projection run made the operator satisfy a constraint that run never
# consults -- see DECISIONS.md D-026.
COMPOSITION_SCRIPTS = {
    "step4_kinetics.py", "step5_paired.py",
    "step8_concentration.py", "step6_regional_recon.py",
}

# A narrower set: the steps that pool several datasets into ONE scientific
# quantity, which is the only reason enabling two dyes at once is wrong rather
# than merely untidy.
#
#   step8_concentration  fits burst_rate against concentration across every
#                        enabled dataset -- one isotherm. Two dyes' rates on
#                        one Langmuir curve is not one measurement.
#   step6_regional_recon builds the four-column reconstruction across
#                        concentrations, so its columns would mix reporters.
#
# Everything else processes datasets one at a time even when it loops over
# them: step4 writes per-dataset kinetics, step5 pairs a sample with its own
# zero-concentration control, step7 autocorrelates within a dataset. And
# stages 1-3 (survey, detect/drift/filter, registration) are geometric or
# per-movie -- registration aligns fields of view, which does not care which
# reporter was in them. See DECISIONS.md D-026.
DYE_POOLING_SCRIPTS = {"step8_concentration.py", "step6_regional_recon.py"}


# Which steps' products a step reads, for the run page's 「上游已更新」 and the
# check before a launch (D-062). Same edges as safi_config.UPSTREAM, with 1c
# split into its 1a/1b inputs and step 4's frozen particle table counted as
# step 3's. The survey (2) is left out: only step 4's optional illumination
# normalisation reads it.
UPSTREAM_STEPS = {
    "step3c_filter.py": ("step3a_detect.py", "step3b_drift.py"),
    "step5_paired.py": ("step3c_filter.py",),
    "step4_kinetics.py": ("step3c_filter.py", "step5_paired.py"),
    "step8_concentration.py": ("step4_kinetics.py",),
    "step9_crosscorr.py": ("step4_kinetics.py",),
    "step7_autocorr.py": ("step4_kinetics.py",),
    "step6_montage.py": ("step3c_filter.py",),
    "step6_regional_recon.py": ("step3c_filter.py", "step5_paired.py"),
}

# The safi_config.STEP_INPUTS entry that lists what changes each step's numbers.
INPUT_KEYS = {
    "step3a_detect.py": "step3a", "step3b_drift.py": "step3b",
    "step3c_filter.py": "step3", "step1_survey.py": "step1",
    "step5_paired.py": "step5", "step4_kinetics.py": "step4",
    "step8_concentration.py": "step8", "step9_crosscorr.py": "step9",
    "step7_autocorr.py": "step7", "step6_montage.py": "step6",
    "step6_regional_recon.py": "step6b",
}

# Ready-made selections for the run page (review 2.3). Steps the experiment
# cannot run (5a with one concentration) are left out when one is picked.
#: a step's place in one run (D-064, second review Bug 06): one word each,
#: used on the run page, in the log and in the run record
LIFECYCLE = {
    "never": ("未运行", ""), "waiting": ("等待中", ""), "running": ("运行中", "warn"),
    "done": ("完成", "ok"), "stopped": ("已中断", "warn"), "cancelled": ("已取消", ""),
    "failed": ("失败", "err"),
}

PRESETS = (
    ("事件提取：1a → 1b → 1c",
     ("step3a_detect.py", "step3b_drift.py", "step3c_filter.py")),
    ("只重新筛选：1c", ("step3c_filter.py",)),
    ("到动力学：1a → 4",
     ("step3a_detect.py", "step3b_drift.py", "step3c_filter.py",
      "step5_paired.py", "step4_kinetics.py")),
    ("从 1c 重跑到动力学：1c → 4",
     ("step3c_filter.py", "step5_paired.py", "step4_kinetics.py")),
    ("颗粒动力学与统计：3 → 4 → 5a/5b/5c",
     ("step5_paired.py", "step4_kinetics.py", "step8_concentration.py",
      "step9_crosscorr.py", "step7_autocorr.py")),
)


def needs_composition(scripts):
    """Does this run include a step that reads the dataset composition?"""
    return bool(COMPOSITION_SCRIPTS.intersection(scripts or ()))


def needs_single_dye(scripts):
    """Does this run pool several datasets into one scientific quantity?"""
    return bool(DYE_POOLING_SCRIPTS.intersection(scripts or ()))


class Phase:
    __slots__ = ("title", "note", "scripts", "branch")

    def __init__(self, title, note, scripts, branch=False):
        self.title = title
        self.note = note
        self.scripts = scripts
        self.branch = branch

    @property
    def steps(self):
        return [BY_SCRIPT[s] for s in self.scripts]


PHASES = [
    Phase("1 · 事件提取", "先 1a 检测、1b 漂移、1c 筛选；只改漂移参数从 1b 起重跑（1c 才施加新漂移），"
          "只改筛选参数从 1c 起重跑",
          ("step3a_detect.py", "step3b_drift.py", "step3c_filter.py")),
    Phase("2 · 数据质控", "可选；光斑归一化时需要概览结果",
          ("step1_survey.py",)),
    Phase("3 · 颗粒基准", "同视野配准并固定颗粒——动力学依赖它，所以排在 4 之前",
          ("step5_paired.py",)),
    Phase("4 · 动力学主线", "连接 burst 并计算主速率",
          ("step4_kinetics.py",)),
    Phase("5 · 统计分析", "三项互不依赖，可按需单独运行",
          ("step8_concentration.py", "step9_crosscorr.py", "step7_autocorr.py")),
    Phase("支线 · 人工核验", "用 1c 结果的 PSF 核验与区域超分辨；多个数据集时区域超分辨还要步骤 3 的配准",
          ("step6_montage.py", "step6_regional_recon.py"), branch=True),
]


def step_command(script):
    """The command for one pipeline step, in source or frozen mode."""
    if script not in set(SCRIPTS) | HELPER_SCRIPTS:
        raise ValueError(f"Unknown SAFI step: {script}")
    if getattr(sys, "frozen", False):
        return [sys.executable, "--step", script]
    return [sys.executable, "-u", script]


def legacy_map():
    """New display number -> inherited number, for the docs and the manual."""
    return {step.order: step.legacy for step in STEPS}
