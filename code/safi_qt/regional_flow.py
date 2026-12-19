"""Stage 6B regional super-resolution: ROI state, mapping and confirmation.

The rule the whole flow protects: automatic coordinates and confirmations
describe one particular upstream product at one particular pixel size. When
either changes, the reference drawing is still a useful draft but the mapped
coordinates are evidence about something else, so they are invalidated rather
than carried over.

Pure functions over the model plus a small set of results the panel renders, so
the invalidation rules can be tested without a window.
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_regional  # noqa: E402

from . import model as M  # noqa: E402
from .drift_flow import FlowError  # noqa: E402

import safi_store  # noqa: E402


class ContextLoader:
    """Loads 6B's Step 1/3/5 closure. No version choice, no inheritance.

    Products are no longer fingerprinted, so there is nothing to verify and no
    historical batch to pick between -- whatever product carries the matching
    name is the one that gets read. What can still fail is the product being
    absent or unreadable, and that is reported rather than worked around.
    """

    def __init__(self, model, prompter):
        self.model = model
        self.prompt = prompter

    def resolve_regional(self, cfg_dict):
        try:
            return cfg_dict, safi_regional.load_context(
                cfg_dict, self.model.out_path())
        except (safi_store.MissingProduct, safi_store.MissingMovie,
                safi_store.InvalidProduct) as exc:
            self.prompt.error("上游产物缺失或不可读", str(exc))
            return None

STALE_NOTE = "上游版本或像元变化，参考 ROI 需重新人工确认"
READY_NOTE = ("先在参考图选择区域，再映射；"
              "每个非参考浓度须保存确认后才能出图。")


def state(model) -> dict:
    try:
        value = json.loads(model.get("regional_roi_state") or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def set_state(model, value) -> None:
    model.set("regional_roi_state", M.fmt(value))


def rows(model):
    """``(dataset, roi, confirmed)`` triples for the ROI table."""
    current = state(model)
    datasets = current.get("datasets", {})
    if not isinstance(datasets, dict):
        return []
    out = []
    for dataset, row in datasets.items():
        final = row.get("final_rois", []) if isinstance(row, dict) else []
        confirmed = bool(row.get("confirmed")) if isinstance(row, dict) else False
        for roi in final:
            out.append((dataset, roi, confirmed))
    return out


def note(model):
    return (STALE_NOTE if state(model).get("reference_confirmed") is False
            else READY_NOTE)


def state_for_context(model, context):
    """The stored state, invalidated in memory when the context moved on."""
    current = state(model)
    if safi_regional.context_changed(current, context):
        return safi_regional.invalidated_state(current, context)
    return current


def invalidate(model, context):
    """Persist a stale notice, for the explicit mapping/adjustment flow only."""
    current = state(model)
    if not safi_regional.context_changed(current, context):
        return current
    invalidated = safi_regional.invalidated_state(current, context)
    set_state(model, invalidated)
    return invalidated


# --------------------------------------------------------------- reference
def reference_request(model, resolver):
    """What the reference-ROI editor needs, or ``None`` when upstream refused."""
    resolved = resolver.resolve_regional(model.collect())
    if resolved is None:
        return None
    cfg, context = resolved
    reference = context["reference_dataset"]
    current = state_for_context(model, context)
    initial = current if current.get("reference_dataset") == reference else []
    return dict(cfg=cfg, context=context, reference=reference, initial=initial,
                density=context["densities"][reference],
                pixel_nm=context.get("pixel_nm", 1.0))


def store_reference(model, request, result):
    context, cfg = request["context"], request["cfg"]
    set_state(model, safi_regional.mapped_state(
        result, request["reference"], cfg["datasets"], context["registration"],
        context["source"], context.get("pixel_nm")))


# ----------------------------------------------------------------- mapping
def map_to_all(model, resolver):
    """Project the confirmed reference ROIs onto every concentration."""
    resolved = resolver.resolve_regional(model.collect())
    if resolved is None:
        return False
    cfg, context = resolved
    current = state(model)
    working = (invalidate(model, context)
               if safi_regional.context_changed(current, context)
               else state_for_context(model, context))
    reference_rois = working.get("reference_rois", [])
    if (not reference_rois
            or working.get("reference_dataset") != context["reference_dataset"]):
        raise FlowError("需要参考 ROI", "请先在参考数据集上选择并保存 ROI。")
    if working.get("reference_confirmed") is not True:
        raise FlowError("需要重新确认参考 ROI", STALE_NOTE)
    set_state(model, safi_regional.mapped_state(
        {"rois": reference_rois,
         "next_roi_id": working.get("next_roi_id")},
        context["reference_dataset"], cfg["datasets"],
        context["registration"], context["source"], context.get("pixel_nm")))
    return True


# -------------------------------------------------------------- adjustment
def adjust_request(model, resolver, dataset=None):
    """What the per-concentration tweak editor needs."""
    resolved = resolver.resolve_regional(model.collect())
    if resolved is None:
        return None
    _cfg, context = resolved
    current = state(model)
    if safi_regional.context_changed(current, context):
        invalidate(model, context)
        raise FlowError("需要重新确认参考 ROI", STALE_NOTE)
    working = state_for_context(model, context)
    chosen = (dataset if dataset in context["densities"]
              else context["reference_dataset"])
    row = working.get("datasets", {}).get(chosen)
    if row is None:
        raise FlowError("需要映射", "请先把参考 ROI 映射到所有浓度。")
    return dict(context=context, state=working, dataset=chosen,
                density=context["densities"][chosen],
                initial={"rois": row["final_rois"],
                         "next_roi_id": working.get("next_roi_id")},
                ghost=row["auto_rois"],
                pixel_nm=context.get("pixel_nm", 1.0))


def store_adjustment(model, request, result):
    working = json.loads(json.dumps(request["state"]))
    dataset = request["dataset"]
    try:
        working["datasets"][dataset]["final_rois"] = \
            safi_regional.merge_geometry(
                working["datasets"][dataset]["final_rois"], result)
    except ValueError as exc:
        raise FlowError("ROI 身份无效", str(exc)) from exc
    working["datasets"][dataset]["confirmed"] = True
    working["next_roi_id"] = result["next_roi_id"]
    working["updated_at"] = time.time()
    set_state(model, working)


# ------------------------------------------------------------------ reorder
def move_roi(model, roi_id, direction):
    """Reorder one stable ROI identity across reference, auto and final rows."""
    current = state(model)
    reference = current.get("reference_rois", [])
    index = next((i for i, roi in enumerate(reference)
                  if roi.get("id") == roi_id), None)
    if index is None:
        return False
    target = index + int(direction)
    if target < 0 or target >= len(reference):
        return False

    identity = [(roi.get("id"), roi.get("name")) for roi in reference]
    order = list(range(len(reference)))
    order[index], order[target] = order[target], order[index]
    changed = json.loads(json.dumps(current))
    try:
        changed["reference_rois"] = [changed["reference_rois"][i]
                                     for i in order]
        for row in changed.get("datasets", {}).values():
            for key in ("auto_rois", "final_rois"):
                listed = row.get(key, [])
                if (len(listed) != len(order)
                        or [(roi.get("id"), roi.get("name"))
                            for roi in listed] != identity):
                    raise ValueError("ROI 顺序状态不完整")
                row[key] = [listed[i] for i in order]
    except (KeyError, ValueError) as exc:
        raise FlowError("无法重排",
                        "ROI 身份或顺序不完整，未修改保存状态。") from exc

    now = time.time()
    groups = [changed["reference_rois"]]
    groups += [row[key] for row in changed["datasets"].values()
               for key in ("auto_rois", "final_rois")]
    for group in groups:
        for roi in group:
            roi["updated_at"] = now
    changed["updated_at"] = now
    set_state(model, changed)
    return True


# --------------------------------------------------------------- accept all
def accept_all_auto(model, resolver):
    """Make every mapped automatic ROI final, after a confirmed reference."""
    resolved = resolver.resolve_regional(model.collect())
    if resolved is None:
        return False
    _cfg, context = resolved
    current = state(model)
    reference = current.get("reference_rois", [])
    if (current.get("reference_dataset") != context.get("reference_dataset")
            or current.get("reference_confirmed") is not True
            or current.get("source") != context.get("source")
            or not isinstance(reference, list) or not reference
            or any(not isinstance(roi, dict)
                   or roi.get("pixel_nm_at_creation") != context.get("pixel_nm")
                   for roi in reference)):
        raise FlowError("需要重新确认参考 ROI",
                        "请重新编辑并确认当前来源和像元的参考 ROI。")
    try:
        identity = safi_regional._identity(
            [safi_regional.validate_roi(roi) for roi in reference])
    except ValueError as exc:
        raise FlowError("需要重新确认参考 ROI",
                        "参考 ROI 几何或身份无效，请重新编辑确认。") from exc

    changed = json.loads(json.dumps(current))
    datasets = changed.get("datasets", {})
    if set(datasets) != set(context.get("densities", {})):
        raise FlowError("需要映射", "请先把参考 ROI 映射到全部浓度。")
    for row in datasets.values():
        try:
            auto_identity = safi_regional._identity(
                [safi_regional.validate_roi(roi) for roi in row["auto_rois"]])
        except (KeyError, TypeError, ValueError) as exc:
            raise FlowError("需要映射", "自动 ROI 状态不完整。") from exc
        if auto_identity != identity:
            raise FlowError("需要映射", "自动 ROI 身份或顺序与参考不一致。")
        row["final_rois"] = json.loads(json.dumps(row["auto_rois"]))
        row["confirmed"] = True
    changed["updated_at"] = time.time()
    set_state(model, changed)
    return True
