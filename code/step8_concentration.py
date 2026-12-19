"""Fit per-particle Langmuir kinetics from aligned step-4 burst rates."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import langmuir_fit
import safi_config as cfg
import safi_store as store
import safi_progress


def assemble_series(records):
    """Align acquisitions by frozen particle id; keep repeated concentrations."""
    if not records:
        raise ValueError("没有可用于浓度拟合的 step4 产物")
    expected = set(int(v) for v in np.asarray(records[0]["ids"]).ravel())
    if not expected:
        raise ValueError("step4 产物没有颗粒 ID")
    for record in records[1:]:
        if set(int(v) for v in np.asarray(record["ids"]).ravel()) != expected:
            raise ValueError("各浓度的颗粒 ID 不一致；请用同一张冻结颗粒主表重跑 step4")
    ids = np.array(sorted(expected), dtype=int)
    rate_columns, count_columns = [], []
    for record in records:
        index = {int(pid): i for i, pid in enumerate(record["ids"])}
        rate_columns.append([record["rates"][index[int(pid)]] for pid in ids])
        count_columns.append([record["counts"][index[int(pid)]] for pid in ids])
    return (ids, np.array([r["concentration"] for r in records], float),
            np.asarray(rate_columns, float).T,
            np.asarray(count_columns, int).T,
            np.array([r["duration"] for r in records], float))


def _jsonable(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def validate_sampling(concentrations):
    """Validate acquisition rows for the three-parameter concentration fit."""
    values = np.asarray(concentrations, float)
    finite = values[np.isfinite(values)]
    if len(finite) < 4:
        raise ValueError(
            "自由 v0、k、K 的三参数主拟合至少需要 4 组有限数值的采集数据。")
    if len(np.unique(finite)) < 3:
        raise ValueError(
            "自由 v0、k、K 的主拟合至少需要 3 个不同浓度；"
            "重复浓度可保留，但不增加参数秩。")


def main():
    if str(cfg.get("dataset_structure")) != "multi":
        print("步骤 5a（浓度拟合）只适用于多浓度模式；单浓度可以生成动力学，但不能拟合 Langmuir。")
        return 2
    datasets = list(cfg.get("datasets") or [])
    concentrations = list(cfg.get("concentrations") or [])
    if len(concentrations) != len(datasets) or any(v is None for v in concentrations):
        print("浓度表必须与启用的数据集一一对应，且不能留空。")
        return 2
    try:
        validate_sampling(concentrations)
    except (TypeError, ValueError) as exc:
        print(str(exc))
        return 2

    out = cfg.out_dir()
    os.makedirs(out, exist_ok=True)
    table = store.particle_table()
    if table["centres"] is None or not table["hash"]:
        print("没有固定颗粒表；请先运行步骤 3（配准与固定颗粒），"
              "再对所有浓度运行步骤 4（动力学）。")
        return 2
    extra = {"particle_master": table["hash"]}
    exposures = {dataset: cfg.exp_time_for(dataset) for dataset in datasets}
    if len(set(exposures.values())) > 1:
        # the operator's call: remind, each rate already in its own exposure (D-052)
        print("⚠ 各浓度的曝光不同（" + "；".join(
            f"{name} {seconds * 1000:g} ms" for name, seconds in exposures.items())
            + "）：速率已各自换算成 /s；但曝光不同时每帧信号和能检出的最短事件都不同，"
              "放在一条曲线上拟合的结果要谨慎看待")
    records, hashes = [], {}
    for i, (dataset, concentration) in enumerate(zip(datasets, concentrations), 1):
        k = cfg.k_for_dataset(dataset)
        movie = store.movie_id(dataset)
        z, meta = store.load("step4", f"bursts_{dataset}_th{k:g}",
                             extra_upstream=extra, movie=movie,
                             dataset=dataset)
        with z:
            records.append({"name": dataset, "concentration": float(concentration),
                            "ids": np.asarray(z["particle_ids"], int),
                            "rates": np.asarray(z["burst_rate_all"], float),
                            "counts": np.asarray(z["burst_count_all"], int),
                            "duration": float(z["duration"])})
        hashes[dataset] = store.artifact_stamp(meta["_path"])
        safi_progress.emit(i, len(datasets) + 1, "阶段", f"读取 {dataset}")

    ids, conc, rates, counts, duration = assemble_series(records)
    weighted = str(cfg.get("langmuir_weighting")) == "poisson"
    fits = langmuir_fit.fit_all(conc, rates,
                                duration=duration if weighted else None,
                                fit_v0=True, baseline="none", method="ls")
    summary = langmuir_fit.summarise(fits)
    if not summary:
        print("没有颗粒成功拟合；检查浓度跨度和每点事件数。")
        return 2

    label = ("absolute_no_zero_control" if str(cfg.get("control_state")) == "without_control"
             else "with_zero_control")
    manual = {"step4_products": hashes}
    reference = str(cfg.get("reference_dataset"))
    path = store.save(
        "step8", "concentration_fit",
        {"particle_ids": ids, "concentrations_nm": conc,
         "burst_rate": rates, "burst_count": counts, "duration": duration,
         "fits_json": np.array(json.dumps(fits, ensure_ascii=False,
                                           default=_jsonable)),
         "analysis_label": np.array(label),
         "weighting": np.array("poisson" if weighted else "none")},
        extra_upstream=extra, movie=store.movie_id(reference), manual=manual)
    figures = store.figure_dir("step8", out)
    detail = os.path.join(figures, "langmuir_particles.png")
    overview = os.path.join(figures, "langmuir_summary.png")
    langmuir_fit.plot(fits, conc, rates, detail)
    langmuir_fit.summary_figure(summary, overview)
    print(f"主拟合：v = v0 + kK[S]/(1+K[S])，{'泊松加权' if weighted else '未加权'}")
    if label == "absolute_no_zero_control":
        print("  ★ 没有零浓度对照：v0 由浓度序列外推，结果标记为绝对动力学。")
    print("wrote", path)
    print("wrote", detail)
    print("wrote", overview)
    safi_progress.emit(len(datasets) + 1, len(datasets) + 1, "阶段", "拟合完成")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except (store.MissingProduct, store.MissingMovie) as exc:
        store.report(exc)
        sys.exit(2)
