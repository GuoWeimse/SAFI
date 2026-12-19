"""Prepare exactly the particle table stage 4 would analyse.

The event catalogue is resolved by fingerprint, not by name. Previewing centres
picked off one run's density map and then analysing another run's is the failure
this whole layer exists to prevent, and the editor is where it would be least
visible.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_config as scfg  # noqa: E402
import safi_store  # noqa: E402

from .drift_flow import FlowError  # noqa: E402


def reference_dataset(cfg):
    return (cfg.get("reference_dataset") or cfg["signal"]
            or (cfg["datasets"][0] if cfg["datasets"] else ""))


def prepare(model, log=print):
    """Everything ``ParticleEditor`` needs, or a ``FlowError`` explaining why not.

    Returns a dict with ``density``, ``centres``, ``source``, ``registration``
    and the prior ``ids``/``included``/``status`` when an existing master is
    being reopened.
    """
    cfg = model.collect()
    dataset = reference_dataset(cfg)
    out = model.out_path()
    stem = f"events_{dataset}_th{scfg.k_for_dataset(dataset, cfg):g}"

    try:
        movie = safi_store.movie_id(dataset, cfg)
        product, _ = safi_store.load("step3", stem, cfg_dict=cfg, out=out,
                                     movie=movie, dataset=dataset)
        with product:
            density = product["density"]
    except (safi_store.MissingProduct, safi_store.MissingMovie) as exc:
        log(str(exc))
        raise FlowError("参考数据集的 1c 产物缺失或不可读", str(exc)) from exc

    existing = model.get("particle_master").strip()
    prior = {}
    if existing and os.path.isfile(existing):
        # the full table, exclusions and all -- the editor is where an excluded
        # particle gets restored, so it must not see a filtered list
        try:
            master = safi_store.load_particle_master(existing)
        except Exception as exc:
            raise FlowError("主表无法使用", str(exc)) from exc
        centres = master["centres"]
        source = master["source"]
        registration = master["registration"]
        # Carry the ids and exclusions back in. The file always stored them;
        # this call used to take only the coordinates, so reopening a master
        # renumbered it from zero and re-included everything that had been
        # excluded -- silently, and with no way to tell.
        prior = {"ids": master["ids"], "included": master["included"],
                 "status": master["edit_status"]}
        log(f"载入主表 {os.path.basename(existing)}："
            f"{int(master['included'].sum())}/{len(master['ids'])} 个纳入，"
            "编号与排除状态保持不变")
    else:
        try:
            table = safi_store.particle_table(cfg, out, log=log)
        except (safi_store.MissingProduct, safi_store.MissingMovie) as exc:
            log(str(exc))
            raise FlowError("上游产物缺失或不可读", str(exc)) from exc
        centres = table["centres"]
        registration = table["registration"]
        source = table["draft"] or os.path.basename(
            safi_store.filename("step3", stem, cfg_dict=cfg, out=out,
                                movie=movie, dataset=dataset))

    if centres is None:
        centres = _auto_pick(density, cfg)
    if not len(centres):
        raise FlowError("没有可选颗粒",
                        "事件密度图上找不到候选点，检查阶段 1 的结果。")

    return dict(density=density, centres=centres, source=source,
                registration=registration,
                pixel_nm=scfg.pixel_for(dataset, cfg),     # the reference's own (D-068)
                out=out, **prior)


def _auto_pick(density, cfg):
    """The same three config keys stage 4 uses, so the preview matches the run."""
    import safi_traj
    positive = density[density > 0]
    floor = int(cfg["particle_min_count"])
    percentile = float(cfg["particle_pick_percentile"])
    threshold = (max(floor, int(np.percentile(positive, percentile)))
                 if positive.size else 1)
    return safi_traj.pick_particles(
        density, min_count=threshold,
        min_sep=int(cfg["particle_min_sep_px"]),
        max_particles=int(cfg["n_particles"]))
