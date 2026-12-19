"""Which experiment, which settings, which run, which result (D-064).

The second review found the tool windows (comparison, QC, particle browser,
docked previews) mixing a result computed for one dataset with the dataset,
threshold or region the window showed *later* -- an export labelled
SampleB holding SampleA's numbers, an event of SampleA inspected in SampleB.
The cause was one: no object said what a result belonged to. These four do.

* ExperimentContext -- the experiment folder, the output folder and the
  datasets taking part (name, movie folder, what the movie records);
* AnalysisConfig   -- for one dataset: its threshold k (``k_for_dataset``),
  the region (whole field or ROI i, with its coordinates) and the 1c values;
* RunSnapshot      -- the run as launched (D-062's frozen record);
* ResultRecord     -- a computed result with the three above, the identity
  of the product it read, when and by which SAFI it was made.

A window keeps the ResultRecord of what it shows and compares it with the
current context; what differs is said, and an export always carries the
record, never what the window shows now.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field

import safi_config as scfg


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------- experiment
@dataclass(frozen=True)
class DatasetIdentity:
    name: str
    path: str
    frames: object = None
    pixel_nm: object = None
    exp_time_s: object = None


@dataclass(frozen=True)
class ExperimentContext:
    src: str
    out: str
    datasets: tuple = ()

    @classmethod
    def from_model(cls, model):
        src = model.get("src").strip()
        rows = []
        for row in model.dataset_rows:
            if not row.get("enabled", True):
                continue
            path = str(row.get("path", ""))
            full = path if os.path.isabs(path) or not src else os.path.join(src, path)
            rows.append(DatasetIdentity(
                name=str(row.get("name", "")), path=os.path.normpath(full) if full else "",
                frames=row.get("frames"), pixel_nm=row.get("pixel_nm"),
                exp_time_s=row.get("exp_time")))
        return cls(src=os.path.normpath(src) if src else "",
                   out=os.path.normpath(model.out_path()) if src else "",
                   datasets=tuple(rows))

    @property
    def key(self):
        return _digest(asdict(self))

    def dataset(self, name):
        return next((d for d in self.datasets if d.name == name), None)

    def differences(self, other):
        """Why ``other`` is not this experiment, in words; [] when it is."""
        out = []
        if self.src != other.src:
            out.append(f"实验目录不同（{self.src or '—'} → {other.src or '—'}）")
        elif self.out != other.out:
            out.append(f"输出目录不同（{self.out} → {other.out}）")
        return out


# ------------------------------------------------------------------ analysis
@dataclass(frozen=True)
class AnalysisConfig:
    dataset: str
    k: object
    region: str                    # "全图" or "ROI-01" ...
    rois: str = ""                 # canonical JSON of the region's ROIs
    values: str = ""               # canonical JSON of the 1c values
    row: int = -1

    @classmethod
    def make(cls, dataset, k, values, row=-1):
        """From a worker request's dataset, k and values (ROI fields in it)."""
        values = dict(values or {})
        index = int(values.get("analysis_roi_index") or 0)
        whole = bool(values.get("mask_whole_im", True)) or not index
        mapping = values.get("analysis_rois_by_dataset") or {}
        rois = [] if whole else list(mapping.get(dataset) or [])
        region = "全图" if whole else f"ROI-{index:02d}"
        plain = {key: value for key, value in values.items()
                 if key not in ("analysis_rois_by_dataset", "analysis_roi_index",
                                "mask_whole_im", "par_frame_select")}
        return cls(dataset=str(dataset), k=None if k is None else float(k),
                   region=region,
                   rois=_canonical(rois[index - 1] if rois and 0 < index <= len(rois) else []),
                   values=_canonical(plain), row=int(row))

    @property
    def label(self):
        k = "—" if self.k is None else f"th{self.k:g}"
        return f"{self.dataset} / {k} / {self.region}"

    @property
    def key(self):
        return _digest(asdict(self))

    def differences(self, other):
        out = []
        if self.dataset != other.dataset:
            out.append(f"数据集 {self.dataset} → {other.dataset}")
        if self.k != other.k:
            def shown(k):
                return "未选" if k is None else f"{k:g}"
            out.append(f"阈值 k {shown(self.k)} → {shown(other.k)}")
        if self.region != other.region or self.rois != other.rois:
            out.append(f"区域 {self.region} → {other.region}")
        if self.values != other.values:
            before, after = json.loads(self.values or "{}"), json.loads(other.values or "{}")
            changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            out.append("筛选参数 " + "、".join(changed[:4]) + (" 等" if len(changed) > 4 else ""))
        return out


def configured_k(dataset, cfg):
    """The threshold the run uses for ``dataset`` (its own, else the global k)."""
    try:
        return float(scfg.k_for_dataset(dataset, cfg))
    except (TypeError, ValueError):
        return None


def threshold_choice(dataset, cfg, available):
    """``(k, note)``: the configured k when 1a made it, else None and why.
    A missing threshold is never swapped for another one silently."""
    wanted = configured_k(dataset, cfg)
    have = [float(k) for k in available or []]
    if wanted is not None and any(abs(wanted - k) < 1e-9 for k in have):
        return wanted, ""
    if wanted is None:
        return None, "配置的 k 读不出来"
    return None, (f"配置的 k = {wanted:g} 没有 1a 结果（现有 "
                  + ("、".join(f"th{k:g}" for k in have) or "无") + "）")


# ---------------------------------------------------------------------- run
@dataclass
class RunSnapshot:
    """The run as launched (D-062's frozen record), for the run log."""
    run_id: str
    scripts: list
    started: str
    signature: str
    root: str
    src: str
    out: str
    parameters: dict = field(default_factory=dict)

    @classmethod
    def from_run(cls, run):
        return cls(run_id=run.get("id", ""), scripts=list(run.get("scripts", [])),
                   started=run.get("started", ""), signature=run.get("signature", ""),
                   root=run.get("root", ""), src=run.get("src", ""), out=run.get("out", ""),
                   parameters=dict(run.get("parameters") or {}))


# ------------------------------------------------------------------- result
@dataclass
class ResultRecord:
    kind: str                     # "ab" / "sweep" / "qc" / "events" / "particles"
    experiment: ExperimentContext
    analyses: tuple               # AnalysisConfig per run / per dataset
    upstream: list = field(default_factory=list)   # product identities read
    produced: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    version: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.version:
            import safi_version
            self.version = safi_version.DISPLAY_VERSION

    @property
    def label(self):
        names = []
        for analysis in self.analyses:
            if analysis.label not in names:
                names.append(analysis.label)
        return "；".join(names)

    def stale(self, experiment, analyses=None):
        """What makes this result no longer the current selection's."""
        reasons = self.experiment.differences(experiment)
        if analyses is not None:
            for mine, now in zip(self.analyses, analyses):
                reasons += mine.differences(now)
        return reasons

    def to_dict(self):
        return {"kind": self.kind, "produced": self.produced, "safi_version": self.version,
                "experiment": asdict(self.experiment),
                "analyses": [dict(asdict(a), values=json.loads(a.values or "{}"),
                                  rois=json.loads(a.rois or "[]")) for a in self.analyses],
                "upstream": list(self.upstream), **self.extra}


def stale_text(record, reasons):
    if not reasons:
        return ""
    return (f"⚠ 这些结果来自 {record.label}（{record.produced}），与现在的选择不同："
            + "；".join(reasons) + "。要当前选择的结果请重新计算；导出仍按原来源标注。")
