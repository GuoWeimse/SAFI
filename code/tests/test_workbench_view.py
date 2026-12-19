"""The preview worker's workbench requests (D-065): view, frame and pick.

On the synthetic experiment of workbench_fixture (1a run for real):

* ``view`` sends the pass's events by category -- flt_new, passed but not
  in flt_new, rejected -- whose counts add up to what 1a fitted and match
  the pass's own numbers; each range control's distribution, with edges
  that stay put when a bound moves; the ROI outlines; on request the
  reference image and 1c's event density as pictures of the movie's size;
* tightening a bound shows in the tally and in flt_new;
* ``frame`` sends one raw frame at fixed grey levels, clamped to the movie;
* ``pick`` finds the event under a point, among the categories shown;
* nothing is written.
"""
from __future__ import annotations

import base64
import io
import os
import sys
import tempfile

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))

import workbench_fixture as fx  # noqa: E402
from test_filter_preview import Worker, snapshot  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def png(text):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(text))))


def points(text):
    return np.frombuffer(base64.b64decode(text), "<f4").reshape(-1, 3)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        settings, runs = fx.build(tmp, thresholds=(4.0,))
        for k, code, tail in runs:
            check(f"1a k={k:g} 正常结束", code == 0, tail)
        before = snapshot(tmp)
        worker = Worker(settings)
        try:
            run_checks(worker, settings)
        finally:
            check("预览进程正常退出", worker.quit() == 0)
        check("什么都没写", snapshot(tmp) == before)
    total = passed + failed
    print(f"workbench view requests (D-065): {passed}/{total} passed")
    return 1 if failed else 0


def run_checks(worker, settings):
    ds = fx.DATASET
    values = fx.filter_values(settings)
    reply = worker.ask({"id": 1, "event": "view", "dataset": ds, "k": 4.0, "row": -1,
                        "values": values, "reference": True, "density": True})
    check("view 请求成功", reply.get("ok"), str(reply.get("error")))
    view = reply["view"]
    counts = view["counts"]
    m = view["metrics"]
    check("三类事件加起来 = 1a 拟合数",
          sum(c[0] for c in counts.values()) == m["fitted"], f"{counts} {m['fitted']}")
    check("flt_new 数与本遍的数字一致", counts["flt_new"][0] == m["flt_new"], str(counts))
    check("过筛 = flt_new 内外两类之和", counts["flt_new"][0] + counts["passed"][0] == m["passed"])
    check("三类都有事件（测试数据两边都有）",
          all(counts[k][0] > 0 for k in ("flt_new", "rejected")), str(counts))
    h, w = view["shape"]
    check("画面尺寸是影片的", [h, w] == list(fx.SHAPE), str(view["shape"]))
    for name, (total, sent) in counts.items():
        xy = points(view["points"][name])
        check(f"{name} 的点数与说明一致", len(xy) == sent == total, f"{len(xy)} {sent} {total}")
        check(f"{name} 的帧号在影片内", len(xy) == 0 or (
            xy[:, 2].min() >= 0 and xy[:, 2].max() < fx.FRAMES))
        check(f"{name} 的坐标在画面内", len(xy) == 0 or (
            xy[:, 0].min() >= -1 and xy[:, 0].max() <= w and xy[:, 1].min() >= -1
            and xy[:, 1].max() <= h))
    hist = view["hist"]
    check("三个范围控件都有分布", set(hist) == {"sigma", "err", "intensity"}
          and all(hist[k] for k in hist), str(list(hist)))
    for name, d in hist.items():
        check(f"{name}：64 个区间", len(d["all"]) == 64 and len(d["edges"]) == 65)
        check(f"{name}：区间内 + 两侧 = 全部拟合",
              sum(d["all"]) + d["below"] + d["above"] == m["fitted"],
              f"{sum(d['all'])} {d['below']} {d['above']} {m['fitted']}")
        check(f"{name}：其他条件都通过的不多于全部",
              all(o <= a for o, a in zip(d["others"], d["all"])))
    check("强度用对数轴", hist["intensity"]["log"] and not hist["sigma"]["log"])
    reference = png(view["reference"])
    check("参考图是影片大小的灰度图", reference.shape == tuple(fx.SHAPE), str(reference.shape))
    check("参考图上棒比背景暗", reference[fx.mask_image() < 120].mean()
          < reference[fx.mask_image() > 180].mean())
    dens = view["density"]
    layer = png(dens["image"])
    check("密度图是 2 倍网格的 RGBA", layer.shape == (h * dens["up"], w * dens["up"], 4),
          str(layer.shape))
    check("密度图没有事件处透明", (layer[..., 3] == 0).mean() > 0.3)
    check("每次结果带上游产物身份", view["source"]["product"].startswith(f"fitted_{ds}_th4"),
          str(view["source"]))
    check("全图没有 ROI 轮廓", view["rois"] == [])

    tight = dict(values, sigma_max=float(np.percentile(
        hist["sigma"]["edges"], 30)))
    reply = worker.ask({"id": 2, "event": "view", "dataset": ds, "k": 4.0, "row": -1,
                        "values": tight})
    check("收紧 σ 上限的 view 成功", reply.get("ok"), str(reply.get("error")))
    narrow = reply["view"]
    tally = {name: rejected for name, rejected, _sole in narrow["metrics"]["tally"]}
    before = {name: rejected for name, rejected, _sole in m["tally"]}
    check("σ 条件排除得更多", tally.get("sigma", 0) > before.get("sigma", 0),
          f"{tally} {before}")
    check("flt_new 不增加", narrow["counts"]["flt_new"][0] <= counts["flt_new"][0])
    check("改界限不改分布的区间", narrow["hist"]["sigma"]["edges"] == hist["sigma"]["edges"])
    check("不要参考图和密度时不发", "reference" not in narrow and "density" not in narrow)

    roi = {"id": 1, "name": "rod", "center": [27.0, 42.0], "width_px": 60.0,
           "height_px": 14.0, "angle_deg": 14.0}
    inside = dict(values, mask_whole_im=False, analysis_rois_by_dataset={ds: [roi]},
                  analysis_roi_index=1)
    reply = worker.ask({"id": 3, "event": "view", "dataset": ds, "k": 4.0, "row": -1,
                        "values": inside})
    check("ROI 的 view 成功", reply.get("ok"), str(reply.get("error")))
    in_roi = reply["view"]
    check("ROI 轮廓随结果发出", len(in_roi["rois"]) == 1
          and len(in_roi["rois"][0]["polygon"]) == 4, str(in_roi["rois"]))
    check("ROI 里的拟合少于全图", in_roi["metrics"]["fitted"] < m["fitted"])

    reply = worker.ask({"id": 4, "event": "frame", "dataset": ds, "index": 5})
    check("frame 请求成功", reply.get("ok"), str(reply.get("error")))
    frame = reply["frame"]
    check("帧数是影片的", frame["frames"] == fx.FRAMES and frame["index"] == 5)
    check("帧是影片大小的灰度图", png(frame["image"]).shape == tuple(fx.SHAPE))
    reply = worker.ask({"id": 5, "event": "frame", "dataset": ds, "index": 10_000})
    check("超出的帧号夹到最后一帧", reply.get("ok") and reply["frame"]["index"] == fx.FRAMES - 1)
    check("各帧用同一灰度范围", reply["frame"]["levels"] == frame["levels"])

    kept = points(view["points"]["flt_new"])
    x, y = (float(v) for v in kept[0][:2])
    reply = worker.ask({"id": 6, "event": "pick", "dataset": ds, "k": 4.0, "row": -1,
                        "values": values, "x": x + 0.2, "y": y - 0.1, "radius": 2.0})
    check("pick 请求成功", reply.get("ok"), str(reply.get("error")))
    hit = reply["pick"]
    check("点中 flt_new 事件", hit["index"] is not None and hit["flt_new"]
          and abs(hit["fields"]["col"] - x) < 1e-3
          and hit["fields"]["frame"] == int(kept[0][2]), str(hit))
    reply = worker.ask({"id": 7, "event": "pick", "dataset": ds, "k": 4.0, "row": -1,
                        "values": values, "x": -50.0, "y": -50.0, "radius": 2.0})
    check("远处什么也没点中", reply.get("ok") and reply["pick"]["index"] is None)
    rejected = points(view["points"]["rejected"])
    rx, ry = (float(v) for v in rejected[0][:2])
    reply = worker.ask({"id": 8, "event": "pick", "dataset": ds, "k": 4.0, "row": -1,
                        "values": values, "x": rx, "y": ry, "radius": 0.5,
                        "layers": ["rejected"]})
    hit = reply["pick"]
    check("只看被排除的：点中的是被排除事件", hit["index"] is not None and not hit["passed"]
          and hit["reasons"], str(hit))
    reply = worker.ask({"id": 9, "event": "inspect", "dataset": ds, "k": 4.0, "row": -1,
                        "values": values, "index": hit["index"],
                        "expect": {"frame": hit["fields"]["frame"], "row": hit["fields"]["row"],
                                   "col": hit["fields"]["col"]}})
    check("点中的事件可直接查看拟合", reply.get("ok") and reply["inspect"]["index"] == hit["index"],
          str(reply.get("error")))


if __name__ == "__main__":
    sys.exit(main())
