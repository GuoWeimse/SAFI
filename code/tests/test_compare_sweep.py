"""1c parameter A/B comparison and sensitivity sweep (D-063, review 5.3 / 6.3).

On a synthetic movie that 1a ran on at two thresholds and 1c at one:

* the worker's numbers-only request counts what 1c's product holds;
* A/B on one threshold matches events row by row, across thresholds by
  frame and position; the figure comes back; nothing is written;
* a sweep returns one row per value, and a bound whose tick is off changes
  nothing;
* the window's pure helpers: value lists, the panel's values, the table,
  the export files.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import safi_config as cfg  # noqa: E402
import test_analysis_roi_end_to_end as roi_test  # noqa: E402
from test_filter_preview import Worker, snapshot  # noqa: E402

DATASET = "Cy5_1nM"
passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def test_worker(tmp):
    source = os.path.join(tmp, DATASET)
    os.makedirs(source)
    roi_test.movie(source)
    settings = dict(cfg.DEFAULTS)
    settings.update(
        src=tmp, out=os.path.join(tmp, "output"), datasets=[DATASET],
        dataset_paths=f"{DATASET}={DATASET}", signal=DATASET, control="",
        fluorophores=["Cy5"], active_fluorophore="Cy5", concentrations=[1.0],
        start=1, stop=15, bkg_back=1, bkg_fwd=1, use_drift=False, workers=1,
        chunk_auto=False, chunk=20, k=4.0, show_figs=False, log_frames=False,
        engine="matlab", auto_matlab_fig=False, use_recon=False, err_min=0.0)
    for k, scripts in ((5.0, ("step3a_detect.py",)),
                       (4.0, ("step3a_detect.py", "step3c_filter.py"))):
        config = os.path.join(tmp, f"config_{k:g}.json")
        with open(config, "w", encoding="utf-8") as stream:
            json.dump(dict(settings, k=k), stream)
        for script in scripts:
            run = roi_test.run(script, config)
            check(f"{script} k={k:g} 正常结束", run.returncode == 0,
                  run.stdout[-800:] + run.stderr[-800:])
    import scipy.io as sio
    table = sio.loadmat(os.path.join(
        source, f"events_{DATASET}_th4_MATLAB", "flt_new_sgm100_th4.mat"))["flt_new"]
    n_flt_new = int(np.asarray(table).reshape(-1, 22).shape[0])

    before = snapshot(tmp)
    worker = Worker(settings)
    check("两个阈值的 1a 都找得到", worker.ready["datasets"][DATASET]["thresholds"] == [4.0, 5.0],
          str(worker.ready))
    values = {key: settings[key] for key in (
        *cfg.FILTER_INPUTS, *cfg.SAMPLE_INPUTS, "fit_max", "fig2_marker_size",
        "fig2_mask_brightness", "fig2_mask_contrast", "delta_nm", "step_size1",
        "step_pixel_size")}
    whole = {"mask_whole_im": True, "analysis_rois_by_dataset": {},
             "analysis_roi_index": 0, "par_frame_select": [0, 0]}
    values.update(whole)

    reply = worker.ask({"id": 1, "event": "evaluate", "dataset": DATASET, "row": -1,
                        "runs": [{"label": "A", "k": 4.0, "values": values}]})
    check("只算数字的请求成功", reply.get("ok"), str(reply.get("error")))
    one = reply["runs"][0]
    check("flt_new 数与 1c 产物相同", one["flt_new"] == n_flt_new,
          f"{one['flt_new']} vs {n_flt_new}")
    check("给出密度、事件率、中位数", one["density"] and one["rate"]
          and one["err_x"] is not None and one["sigma_x"] is not None, str(one))
    check("单组不画图", reply["figure"] == "")
    check("每组结果带上游产物身份", one["source"]["product"].startswith(f"fitted_{DATASET}_th4"),
          str(one.get("source")))

    narrow = dict(values, use_err=True, err_max=float(np.percentile([1, 2], 50)) * 0 + 6.0)
    reply = worker.ask({"id": 2, "event": "evaluate", "dataset": DATASET, "row": -1,
                        "pair": True,
                        "runs": [{"label": "A", "k": 4.0, "values": values},
                                 {"label": "B", "k": 4.0, "values": narrow}]})
    check("同阈值 A/B 成功", reply.get("ok"), str(reply.get("error")))
    a, b = reply["runs"]
    pair = reply["pair"]
    check("同一批 1a 逐条比对", pair["matched_by"].startswith("同一批"), pair["matched_by"])
    check("两者都有 + 只有 A = A 的 flt_new", pair["both"] + pair["only_a"] == a["flt_new"],
          f"{pair} {a['flt_new']}")
    check("两者都有 + 只有 B = B 的 flt_new", pair["both"] + pair["only_b"] == b["flt_new"],
          f"{pair} {b['flt_new']}")
    check("收紧定位误差上限后 B 不多于 A", b["flt_new"] <= a["flt_new"])
    figure = base64.b64decode(reply["figure"] or "")
    check("A/B 返回对比图（PNG）", figure[:8] == b"\x89PNG\r\n\x1a\n")

    reply = worker.ask({"id": 3, "event": "evaluate", "dataset": DATASET, "row": -1,
                        "pair": True, "figure": False,
                        "runs": [{"label": "th4", "k": 4.0, "values": values},
                                 {"label": "th5", "k": 5.0, "values": values}]})
    check("跨阈值 A/B 成功", reply.get("ok"), str(reply.get("error")))
    pair = reply["pair"]
    a, b = reply["runs"]
    check("跨阈值按帧与位置配对", pair["matched_by"].startswith("不同阈值"), pair["matched_by"])
    check("跨阈值配对计数自洽", pair["both"] + pair["only_a"] == a["flt_new"]
          and pair["both"] + pair["only_b"] == b["flt_new"], f"{pair} {a['flt_new']} {b['flt_new']}")
    check("阈值高的 1a 拟合数不多于阈值低的", b["fitted"] <= a["fitted"])
    check("不要图时不画", reply["figure"] == "")

    sweep_values = [4.0, 8.0, 12.0]
    runs = [{"label": f"err_max={v:g}", "k": 4.0, "x": v,
             "values": dict(values, use_err=True, err_max=v)} for v in sweep_values]
    reply = worker.ask({"id": 4, "event": "evaluate", "dataset": DATASET, "row": -1,
                        "parameter": "err_max", "runs": runs})
    check("敏感性请求成功", reply.get("ok"), str(reply.get("error")))
    counts = [r["flt_new"] for r in reply["runs"]]
    check("每个取值一行", len(counts) == 3, str(counts))
    check("上限放宽，flt_new 不减少", counts == sorted(counts), str(counts))
    check("敏感性返回曲线图", base64.b64decode(reply["figure"] or "")[:4] == b"\x89PNG")
    off = [dict(r, values=dict(r["values"], use_err=False)) for r in runs]
    reply = worker.ask({"id": 5, "event": "evaluate", "dataset": DATASET, "row": -1,
                        "parameter": "err_max", "figure": False, "runs": off})
    counts = {r["flt_new"] for r in reply["runs"]}
    check("勾选关着时改上限不影响结果", len(counts) == 1, str(counts))

    reply = worker.ask({"id": 6, "event": "evaluate", "dataset": DATASET, "row": -1,
                        "runs": [{"label": "x", "k": 9.0, "values": values}]})
    check("没有的阈值：这一组报错，进程照常", reply.get("ok") and "th9" in reply["runs"][0]["error"],
          str(reply))
    reply = worker.ask({"id": 8, "event": "qc", "dataset": DATASET, "k": 4.0, "row": -1,
                        "values": values})
    check("质量摘要请求成功", reply.get("ok"), str(reply.get("error")))
    qc = reply["qc"]
    check("质量摘要：拟合数与 1c 一致", qc["fitted"] == one["fitted"]
          and qc["filter"]["flt_new"] == n_flt_new, f"{qc['fitted']} {one['fitted']}")
    check("质量摘要：候选 ≥ 拟合，比例在 0–1", qc["candidates"] >= qc["fitted"]
          and 0 < qc["fit_share"] <= 1, f"{qc['candidates']} {qc['fit_share']}")
    check("质量摘要：分布给四分位", len(qc["sigma_x"]) == 3 and qc["sigma_x"][0] <= qc["sigma_x"][2])
    check("质量摘要：没开漂移校正时不给漂移", qc["drift"] is None)
    check("质量摘要：没跑步骤 4 时说明", "没有步骤 4" in qc["kinetics"]["missing"])
    check("质量摘要返回图", base64.b64decode(qc["figure"])[:4] == b"\x89PNG")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication(sys.argv)
    from safi_qt.dialogs import qc as QC
    rows = {caption: values for caption, _hint, values in QC.table_rows([qc])}
    check("QC 表：候选 → 拟合一行", rows["候选 → 拟合"][0].startswith(f"{qc['candidates']:,} → "),
          str(rows["候选 → 拟合"]))
    check("QC 表：每行都有值", all(len(v) == 1 for v in rows.values()))
    report = os.path.join(os.path.dirname(tmp), "qc_report", "QC.html")
    written = QC.save_report(report, [qc, {"dataset": "x", "k": 1.0, "error": "坏了"}],
                             {"generated": "now", "version": "V", "src": tmp, "region": "全图"})
    with open(report, encoding="utf-8") as fh:
        page = fh.read()
    check("QC 报告是带图的网页", "<img src='data:image/png;base64," in page and "坏了" in page)
    with open(written[1], encoding="utf-8") as fh:
        check("QC 的 JSON 不含图", "figure" not in json.load(fh)["datasets"][0])
    base = {"dataset": DATASET, "k": 4.0, "row": -1, "values": values}
    reply = worker.ask(dict(base, id=9, event="events", subset="flt_new"))
    check("列出 flt_new 事件", reply.get("ok") and reply["events"]["total"] == n_flt_new,
          str(reply.get("error") or reply["events"]["total"]))
    first = reply["events"]["rows"][0]
    check("事件行带序号、帧、位置、状态", len(first) == 9 and first[7] == "flt_new" and first[8] == [],
          str(first))
    rejected = worker.ask(dict(base, id=10, event="events", subset="rejected"))["events"]
    check("被否决的行写明未通过的条件", rejected["total"] > 0 and all(
        r[7] == "否决" and r[8] for r in rejected["rows"]), str(rejected["rows"][:2]))
    reply = worker.ask(dict(base, id=11, event="inspect", index=first[0]))
    check("检查一条 flt_new 事件", reply.get("ok"), str(reply.get("error")))
    one_event = reply["inspect"]
    check("检查结果：帧与位置对得上", one_event["fields"]["frame"] == first[1]
          and abs(one_event["fields"]["col"] - first[2]) < 1e-6)
    check("检查结果：flt_new、无否决原因", one_event["flt_new"] and one_event["passed"]
          and one_event["reasons"] == [])
    check("检查结果带图", base64.b64decode(one_event["figure"])[:4] == b"\x89PNG")
    check("残差比信号小", one_event["residual_rms"] < one_event["fields"]["amp"],
          f"{one_event['residual_rms']} {one_event['fields']['amp']}")
    bad = rejected["rows"][0]
    reply = worker.ask(dict(base, id=12, event="inspect", index=bad[0]))
    check("检查被否决的：写明哪条没过", reply.get("ok") and not reply["inspect"]["passed"]
          and reply["inspect"]["reasons"] == bad[8], str(reply.get("inspect", {}).get("reasons")))
    check("回复带上游产物身份（1a 文件名与大小）",
          one_event["source"]["product"].startswith(f"fitted_{DATASET}_th4")
          and one_event["source"]["k"] == 4.0, str(one_event.get("source")))
    wrong = worker.ask(dict(base, id=14, event="inspect", index=first[0],
                            expect={"frame": first[1] + 1, "col": first[2], "row": first[3]}))
    check("D-064：列表里的那条与现在的对不上就拒绝", not wrong.get("ok")
          and "对不上" in wrong.get("error", ""), str(wrong.get("error")))
    right = worker.ask(dict(base, id=15, event="inspect", index=first[0],
                            expect={"frame": first[1], "col": first[2], "row": first[3]}))
    check("对得上就照常检查", right.get("ok"), str(right.get("error")))
    reply = worker.ask(dict(base, id=13, event="inspect", index=10 ** 9))
    check("序号越界：报错、进程照常", not reply.get("ok") and "没有第" in reply.get("error", ""))
    check("预览请求照常可用", worker.ask({"id": 7, "dataset": DATASET, "k": 4.0, "row": -1,
                                          "dpi": 72, "density": False,
                                          "values": values}).get("ok"))
    check("进程正常退出", worker.quit() == 0)
    check("全程没有写任何文件", snapshot(tmp) == before)


def test_helpers(tmp):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication(sys.argv)
    from safi_qt import model as M
    from safi_qt.dialogs import compare as CP
    check("逗号取值", CP.parse_values("80, 100，150") == [80.0, 100.0, 150.0])
    check("范围取值含终点", CP.parse_values("80:100:10") == [80.0, 90.0, 100.0])
    for bad in ("80:70:5", "1:2", "0:100:1"):
        try:
            CP.parse_values(bad)
            check(f"非法范围 {bad} 报错", False)
        except ValueError:
            check(f"非法范围 {bad} 报错", True)
    model = M.Model()
    model.set("sigma_max", "800, 1000")
    values = CP.panel_values(model, model.collect())
    check("逗号多遍的字段取最后一遍", values["sigma_max"] == 1000.0, str(values["sigma_max"]))
    check("取到全部 1c 参数", set(CP.KEYS) <= set(values))
    model.set("analysis_rois_by_dataset", json.dumps({"*": [{"name": "r1"}, {"name": "r2"}]}))
    region = CP.region_values(model, "A", 2)
    check("区域取面板的第 i 个 ROI", region["analysis_roi_index"] == 2
          and region["analysis_rois_by_dataset"] == {"A": [{"name": "r1"}, {"name": "r2"}]}
          and region["mask_whole_im"] is False)
    check("全图区域", CP.region_values(model, "A", 0)["mask_whole_im"] is True)
    a = {"k": 4.0, "values": {"err_max": 100.0, "use_err": True}}
    b = {"k": 5.0, "values": {"err_max": 60.0, "use_err": True}}
    diff = CP.differences(model, a, b)
    check("差异列出 k 和改过的字段", diff[0] == "1a 阈值 k：4 → 5"
          and any("err_max" in line and "100.0 → 60.0" in line for line in diff), str(diff))
    run_a = {"flt_new": 200, "pass_share": 0.5, "err_x": 30.0, "near_sample": None}
    run_b = {"flt_new": 150, "pass_share": 0.4, "err_x": 25.0}
    rows = {r[0]: r for r in CP.comparison_rows(run_a, run_b)}
    check("表里写变化量与百分比", rows["flt_new 事件数"][3] == "-50（-25.0%）", str(rows["flt_new 事件数"]))
    check("比例的变化写百分点", rows["过筛比例"][3] == "-10.0 个百分点", rows["过筛比例"][3])
    table = CP.sweep_table([1.0, 2.0], [run_a, {"error": "没有 th9"}])
    check("敏感性表：指标为行、取值为列", table[0] == ["指标", "1", "2"]
          and table[4][1:] == ["200", "没有 th9"], str(table[:5]))
    check("比例按百分数显示", rows["过筛比例"][1] == "50.00%")
    check("缺的值显示 —", rows["密度（个/µm²）"][1] == "—")
    path = os.path.join(tmp, "x", "ab.csv")
    os.makedirs(os.path.dirname(path))
    written = CP.write_export(path, {"table": [["a", "b"], ["1", "2"]], "note": "n"},
                              base64.b64encode(b"\x89PNG\r\n\x1a\nxx").decode())
    check("导出 csv、json、png", sorted(os.path.basename(p) for p in written)
          == ["ab.csv", "ab.json", "ab.png"])
    with open(path, encoding="utf-8-sig") as fh:
        check("csv 可读", fh.read().splitlines()[1] == "1,2")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "worker"))
        os.makedirs(os.path.join(tmp, "helpers"))
        test_helpers(os.path.join(tmp, "helpers"))
        test_worker(os.path.join(tmp, "worker"))
    total = passed + failed
    print(f"compare / sweep / QC / events (D-063): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
