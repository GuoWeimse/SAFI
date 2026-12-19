"""Run bookkeeping the review of 2026-12-18 found wanting (D-062).

2.1  a step read 已完成 although a later run had overwritten its products;
2.2  a step finishing recorded the panel's parameters at that moment, not the
     ones it was launched with;
2.3  「全选」 ticked 5a with one concentration and the launch then refused;
2.4  every run shared one config file; closing the window left the step
     running; nothing noticed a second window writing the same folder.

Plus two found on the way: 中断 between two steps was ignored, and the runner
counted as idle in that gap. Everything runs in temporary folders; the
operator's status file, settings and timing history are never touched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import safi_config as scfg  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from safi_qt import model as M  # noqa: E402
from safi_qt import run_guard  # noqa: E402
from safi_qt import runner as R  # noqa: E402
from safi_qt import steps as ST  # noqa: E402
from safi_qt.panels.run import RunPage  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def stamp(path):
    st = os.stat(path)
    return [st.st_size, st.st_mtime_ns]


def touch(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def old_signature(model):
    """The signature exactly as before D-062, to prove old records still match."""
    import hashlib
    cfg = model.collect()
    payload = {k: v for k, v in cfg.items()
               if k not in model.SIGNATURE_EXCLUDES
               and not (k in model.SIGNATURE_LATE_KEYS and v == scfg.DEFAULTS[k])}
    return hashlib.sha256(scfg.canonical_json(payload).encode("utf-8")).hexdigest()


def test_signature_unchanged_and_frozen(tmp):
    model = M.Model()
    model.set("src", tmp)
    check("签名算法与旧版逐位相同（已有记录仍然认得）",
          model.run_signature() == old_signature(model))
    cfg = dict(model.collect(), no_mask_datasets=["x"])
    check("运行配置里的「不用 mask」不进签名", model.run_signature(cfg) == model.run_signature())

    # review 2.2: launched with k=4, panel edited to k=6 before the step ends
    model.set("k", "4")
    launched = model.run_signature()
    root = model._status_root()
    model.set("k", "6")
    from safi_qt import app as A
    win = SimpleNamespace(model=model, log=lambda _t: None,
                          run_page=SimpleNamespace(set_status=lambda *_a: None,
                                                   set_last_run=lambda *_a, **_k: None),
                          refresh_step_status=lambda *_a: None,
                          _run={"signature": launched, "root": root,
                                "inputs": {"step3a_detect.py": [{"k": 4}]}})
    A.MainWindow._on_step_finished(win, "step3a_detect.py", 1.0, {})
    states = model.step_states(["step3a_detect.py"])
    check("运行中改成 k=6：k=6 显示「参数已变化」",
          states["step3a_detect.py"][0] == "参数已变化", str(states))
    model.set("k", "4")
    check("启动时的 k=4 显示「已完成」",
          model.step_states(["step3a_detect.py"])["step3a_detect.py"][0] == "已完成")
    model.set("src", os.path.join(tmp, "elsewhere"))
    check("记录用启动时的实验目录，不用结束时面板上的",
          model.step_states(["step3a_detect.py"])["step3a_detect.py"][0] == "未运行")
    model.set("src", tmp)


def test_products_decide_done(tmp):
    """Review 2.1: k=4 → k=6 → back to k=4 must not read 已完成 if k=6
    overwrote what k=4 wrote."""
    model = M.Model()
    model.set("src", tmp)
    shared = os.path.join(tmp, "events_ds.mat")       # name without k
    own4 = os.path.join(tmp, "fit_th4.mat")
    script = "step3c_filter.py"

    model.set("k", "4")
    sig4 = model.run_signature()
    touch(shared, "k4")
    touch(own4, "k4")
    model.record_step_success(script, sig4, products={shared: stamp(shared),
                                                     own4: stamp(own4)})
    state = model.step_states([script])[script]
    check("刚跑完：已完成，提示写下的文件数", state[0] == "已完成" and "2 个文件" in state[2],
          str(state))

    model.set("k", "6")
    sig6 = model.run_signature()
    time.sleep(0.02)
    touch(shared, "k6 overwrites")
    model.record_step_success(script, sig6, products={shared: stamp(shared)})
    model.set("k", "4")
    state = model.step_states([script])[script]
    check("改回 k=4：同名产物已被 k=6 覆盖 → 产物已改写，点名文件",
          state[:2] == ("产物已改写", "warn") and "events_ds.mat" in state[2], str(state))

    os.remove(own4)
    state = model.step_states([script])[script]
    check("文件被删 → 产物缺失", state[:2] == ("产物缺失", "err") and "fit_th4.mat" in state[2],
          str(state))

    model.set("k", "6")
    check("k=6 的那次仍然完好", model.step_states([script])[script][0] == "已完成")


def test_legacy_and_upstream(tmp):
    model = M.Model()
    model.set("src", tmp)
    sig = model.run_signature()
    root = model._status_root()
    status = M.STEP_STATUS
    # a record written before D-062: no product list
    with open(status, encoding="utf-8") as fh:
        state = json.load(fh)
    state["legacy"] = {"root": root, "script": "step4_kinetics.py",
                       "signature": sig, "finished": time.time() - 100}
    state["later"] = {"root": root, "script": "step4_kinetics.py",
                      "signature": "other", "finished": time.time() - 50}
    with open(status, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    got = model.step_states(["step4_kinetics.py"])["step4_kinetics.py"]
    check("旧记录之后又用别的参数跑过 → 可能已覆盖", got[0] == "可能已覆盖", str(got))
    del state["later"]
    with open(status, "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    got = model.step_states(["step4_kinetics.py"])["step4_kinetics.py"]
    check("旧记录、之后没再跑 → 仍是已完成（升级后不误报）", got[0] == "已完成", str(got))

    # upstream rerun with the same parameters after this step
    model.record_step_success("step3c_filter.py", sig, products={})
    got = model.step_states(["step4_kinetics.py"])["step4_kinetics.py"]
    check("1c 在 4 之后又按同样参数跑过 → 4 显示上游已更新",
          got[0] == "上游已更新" and "1c" in got[2], str(got))
    check("从没跑过 → 未运行",
          model.step_states(["step7_autocorr.py"])["step7_autocorr.py"][0] == "未运行")
    model.set("k", "not a number")
    got = model.step_states(["step4_kinetics.py"])["step4_kinetics.py"]
    check("参数读不了：显示参数有误而不是抛异常", got[:2] == ("参数有误", "err"), str(got))


def test_ownership_and_pruning(tmp):
    model = M.Model()
    model.set("src", tmp)
    sig = model.run_signature()
    shared = os.path.join(tmp, "XYZ_all_combo.mat")
    touch(shared, "1a")
    model.record_step_success("step3a_detect.py", sig, products={shared: stamp(shared)})
    time.sleep(0.02)
    touch(shared, "1c rewrote it")
    model.record_step_success("step3c_filter.py", sig, products={shared: stamp(shared)})
    check("别的步骤改写的文件转归它，1a 不因此报改写",
          model.step_states(["step3a_detect.py"])["step3a_detect.py"][0] == "已完成")
    for i in range(M.Model.STATUS_KEEP + 5):
        model.record_step_success("step1_survey.py", f"sig{i}", products={})
    with open(M.STEP_STATUS, encoding="utf-8") as fh:
        kept = [v for v in json.load(fh).values() if v.get("script") == "step1_survey.py"]
    check("每个实验每步只留最近 20 条", len(kept) == M.Model.STATUS_KEEP, str(len(kept)))
    check("留下的是最近的", any(v["signature"] == f"sig{M.Model.STATUS_KEEP + 4}" for v in kept))


def test_upstream_issues(tmp):
    model = M.Model()
    model.set("src", tmp)
    cfg = model.collect()
    fitted = os.path.join(tmp, "fitted_ds_th5.mat")
    touch(fitted, "b100")
    model.record_step_success(
        "step3a_detect.py", model.run_signature(), products={fitted: stamp(fitted)},
        inputs=[model.step_inputs("step3a_detect.py", cfg)])
    passes = {s: [cfg] for s in ST.SCRIPTS}
    check("1a 按当前参数跑过且文件没变：不提醒",
          model.upstream_issues(["step3c_filter.py"], passes) == [])
    check("1a 一起跑：不查它", model.upstream_issues(
        ["step3a_detect.py", "step3c_filter.py"], passes) == [])

    model.set("bkg_back", str(int(cfg["bkg_back"]) + 100))
    cfg2 = model.collect()
    issues = model.upstream_issues(["step3c_filter.py"], {s: [cfg2] for s in ST.SCRIPTS})
    check("改了 1a 的背景窗口只跑 1c：提醒，并说出改了哪个参数",
          len(issues) == 1 and "1c 要读 1a" in issues[0] and "bkg_back" in issues[0],
          str(issues))
    model.set("mask_whole_im", "0")
    model.set("bkg_back", str(cfg["bkg_back"]))
    cfg3 = model.collect()
    check("只改分析 ROI 不算 1a 的参数（1a 总按全图检测）",
          model.upstream_issues(["step3c_filter.py"], {s: [cfg3] for s in ST.SCRIPTS}) == [])

    time.sleep(0.02)
    touch(fitted, "b200 overwrote it")
    issues = model.upstream_issues(["step3c_filter.py"], passes)
    check("参数改回去了但文件被之后的运行改写：提醒并点名文件",
          len(issues) == 1 and "fitted_ds_th5.mat" in issues[0] and "改写" in issues[0],
          str(issues))
    drift = dict(cfg, use_drift=True)
    model.record_step_success(
        "step3b_drift.py", "drift-run", products={},
        inputs=[model.step_inputs("step3b_drift.py", dict(drift, drift_stride=99))])
    with_drift = model.upstream_issues(["step3c_filter.py"],
                                       {s: [drift] for s in ST.SCRIPTS})
    without = model.upstream_issues(["step3c_filter.py"],
                                    {s: [dict(drift, use_drift=False)] for s in ST.SCRIPTS})
    check("开了漂移：1b 的参数改过要提醒", any("1b" in i for i in with_drift), str(with_drift))
    check("没开漂移：1c 不施加漂移表，不查 1b", not any("1b" in i for i in without),
          str(without))
    check("从没记录过参数的上游不评判（旧记录、MATLAB 导入）",
          model.upstream_issues(["step4_kinetics.py"], passes) == [])


def test_run_page_availability():
    model = M.Model()
    page = RunPage(model)
    model.set("dataset_structure", "single")
    check8 = page.checks["step8_concentration.py"]
    check("单浓度：5a 置灰并说明原因",
          not check8.isEnabled() and "单浓度" in check8.toolTip()
          and not page.single_buttons["step8_concentration.py"].isEnabled())
    page._select_all(True)
    chosen = page.selected_scripts()
    check("「全选可用」不勾 5a，其余全勾",
          "step8_concentration.py" not in chosen and len(chosen) == len(ST.STEPS) - 1,
          str(chosen))
    errors = []
    from safi_qt import app as A
    stub = SimpleNamespace(model=model, runner=SimpleNamespace(busy=False),
                           shell=SimpleNamespace(console=None))
    with patch.object(A, "QMessageBox", SimpleNamespace(
            critical=lambda *a: errors.append(a[1:]),
            information=lambda *a: errors.append(a[1:]))):
        A.MainWindow.run(stub, ["step4_kinetics.py", "step8_concentration.py"])
    check("单独运行 5a 也被拦下并说明", errors and "5a" in errors[0][1], str(errors))

    model.set("dataset_structure", "multi")
    check("改回多浓度：5a 可选", check8.isEnabled() and check8.toolTip() == "")
    titles = [t for t, _s in ST.PRESETS]
    page._apply_preset(titles.index("只重新筛选：1c") + 1)
    check("常用流程「只重新筛选」只勾 1c", page.selected_scripts() == ["step3c_filter.py"])
    check("选完回到提示项", page.presets.currentIndex() == 0)
    model.set("dataset_structure", "single")
    page._apply_preset(titles.index("颗粒动力学与统计：3 → 4 → 5a/5b/5c") + 1)
    check("单浓度选统计流程：不勾 5a", page.selected_scripts() == [
        "step5_paired.py", "step4_kinetics.py", "step9_crosscorr.py", "step7_autocorr.py"],
        str(page.selected_scripts()))
    page.set_status("step1_survey.py", "产物已改写", "warn", "原因")
    check("状态带悬停说明", page.status_chips["step1_survey.py"].toolTip() == "原因")
    page.deleteLater()


def test_run_guard(tmp):
    out, src = os.path.join(tmp, "out"), os.path.join(tmp, "src")
    folders = run_guard.marker_dirs(out, src, out)
    check("标记目录去重", len(folders) == 2)
    paths = run_guard.claim("run_a", folders, scripts=["step3a_detect.py"], labels=["1a"])
    check("两处都写了标记", len(paths) == 2 and all(os.path.isfile(p) for p in paths))
    running, unfinished = run_guard.scan(folders)
    check("本窗口空闲时看到自己的标记 = 残留，不算另一个窗口在跑",
          not running and len(unfinished) == 1 and run_guard.is_own(unfinished[0]))
    run_guard.release(paths)
    check("结束后标记与空目录都删掉",
          not any(os.path.exists(os.path.dirname(p)) for p in paths))

    # another window: a live process that is not this one
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        paths = run_guard.claim("run_b", folders, scripts=["step3a_detect.py"],
                                labels=["1a"])
        for path in paths:
            with open(path, encoding="utf-8") as fh:
                record = json.load(fh)
            record.update(pid=other.pid, created=run_guard.process_created(other.pid))
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(record, fh)
        run_guard.update(paths, current="step3a_detect.py", current_label="1a")
        running, unfinished = run_guard.scan(folders)
        check("另一个活着的进程的运行算进行中，按运行去重",
              len(running) == 1 and not unfinished and len(running[0]["_paths"]) == 2)
        check("描述写明步骤、当前步和进程", "1a" in run_guard.describe(running[0])
              and "当时在跑 1a" in run_guard.describe(running[0])
              and str(other.pid) in run_guard.describe(running[0]))
    finally:
        other.kill()
        other.wait()
    running, unfinished = run_guard.scan(folders)
    check("那个进程结束后，它的标记变成未正常结束", not running and len(unfinished) == 1)
    run_guard.release(unfinished[0]["_paths"])

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    check("退出的进程不算活着", not run_guard.process_alive(dead.pid))
    check("本进程活着", run_guard.process_alive(os.getpid(), run_guard.process_created()))
    if os.name == "nt":
        check("同 pid、启动时间不同（pid 被复用）不算", not run_guard.process_alive(
            os.getpid(), (run_guard.process_created() or 0) + 1))
    os.makedirs(os.path.join(out, run_guard.MARKER_DIR), exist_ok=True)
    with open(os.path.join(out, run_guard.MARKER_DIR, "run_x.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"run_id": "run_x", "pid": dead.pid, "scripts": ["step4_kinetics.py"],
                   "labels": ["4"], "current_label": "4", "started": time.time()}, fh)
    running, unfinished = run_guard.scan(folders)
    check("进程已不在的标记 = 上次没有正常结束",
          not running and len(unfinished) == 1 and unfinished[0]["run_id"] == "run_x")

    from safi_qt import app as A
    logs, statuses = [], []
    win = SimpleNamespace(
        model=SimpleNamespace(out_path=lambda: out, get=lambda _k: src),
        log=logs.append,
        shell=SimpleNamespace(console=SimpleNamespace(
            set_status=lambda *a: statuses.append(a))))
    win._clear_unfinished = lambda found: A.MainWindow._clear_unfinished(win, found)
    with patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")):
        os.makedirs(M.RUNS_DIR)
        stale = os.path.join(M.RUNS_DIR, f"run_20261218-000000_{dead.pid}_abcdef.json")
        mine = os.path.join(M.RUNS_DIR, f"run_20261218-000000_{os.getpid()}_abcdef.json")
        touch(stale, "{}")
        touch(mine, "{}")
        A.MainWindow._report_unfinished_runs(win)
        check("启动时报告未正常结束的运行并清掉标记",
              logs and "没有正常结束" in logs[0] and "4" in logs[0]
              and not run_guard.scan(folders)[1] and statuses, str(logs))
        check("清掉已退出窗口的运行配置，不动活着的",
              not os.path.exists(stale) and os.path.exists(mine))


def fake_step(code):
    return lambda script: [sys.executable, "-c", code, script]


def drive(runner, until, seconds=20):
    deadline = time.time() + seconds
    while not until() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)


def test_runner(tmp):
    out = os.path.join(tmp, "runner_out")
    os.makedirs(out)
    cfg = M.Model().collect()
    est = {s: {"seconds": 1.0, "source": "测试"} for s in ST.SCRIPTS}
    events = {"finished": [], "steps": [], "logs": []}
    runner = R.Runner()
    runner.step_finished.connect(lambda s, sec, prod: events["steps"].append((s, prod)))
    runner.finished.connect(lambda ok: events["finished"].append(ok))
    runner.logged.connect(lambda line: events["logs"].append(line))
    config_path = os.path.join(tmp, "runs", "run_test.json")
    code = ("import os, sys, time; time.sleep(0.4); "
            f"open(os.path.join({out!r}, sys.argv[1] + '.out'), 'w')"
            ".write(os.environ['SAFI_CONFIG'])")
    with patch.object(ST, "step_command", fake_step(code)), \
            patch.object(M, "TIMING_HISTORY", os.path.join(tmp, "timing.json")):
        runner.start(["step1_survey.py", "step4_kinetics.py"], out, False, cfg, [],
                     est, None, config_path)
        check("start 之后立刻算在运行（还没起进程也算）", runner.busy)
        drive(runner, lambda: events["finished"])
        check("两步都跑完", events["finished"] == [True], str(events["finished"]))
        check("运行全程 busy，结束后空闲", not runner.busy)
        with open(os.path.join(out, "step1_survey.py.out"), encoding="utf-8") as fh:
            used = fh.read()
        check("步骤读本次运行自己的配置文件", os.path.normcase(used) == os.path.normcase(
            config_path) and os.path.isfile(config_path), used)
        products = dict(events["steps"]).get("step1_survey.py", {})
        check("步骤结束带回它写的文件",
              any(p.endswith("step1_survey.py.out") for p in products)
              and not any(p.endswith("step4_kinetics.py.out") for p in products),
              str(products))

        # 中断 right after the first step: the second must never run
        events.update(finished=[], steps=[], logs=[])
        for name in os.listdir(out):
            os.remove(os.path.join(out, name))
        runner.step_finished.connect(lambda *_a: runner.stop())
        runner.start(["step1_survey.py", "step4_kinetics.py"], out, False, cfg, [],
                     est, None, config_path)
        drive(runner, lambda: events["finished"])
        check("两步之间点中断：结束且标为失败", events["finished"] == [False],
              str(events["finished"]))
        check("第二步没有跑出结果", not os.path.exists(
            os.path.join(out, "step4_kinetics.py.out")))
        check("日志写明已中断", any("中断" in line for line in events["logs"]))


def test_close_while_running(tmp):
    from PySide6.QtGui import QCloseEvent
    from safi_qt import app as A
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs_close")):
        window = A.MainWindow()
        window.model.set("src", tmp)
        stopped, ended = [], []
        window.runner.running = True
        window.runner.stop = lambda: stopped.append(True)
        window._end_run = lambda: ended.append(True)
        window._confirm_close_while_running = lambda: False
        event = QCloseEvent()
        window.closeEvent(event)
        check("运行中关窗选「继续运行」：不关、不中断",
              not event.isAccepted() and not stopped)
        window._confirm_close_while_running = lambda: True
        event = QCloseEvent()
        window.closeEvent(event)
        check("选「中断并关闭」：先中断步骤再关", event.isAccepted() and stopped and ended)
        window.runner.running = False
        window._run = {"scripts": ["step4_kinetics.py"]}
        window.run_page.set_last_run("step4_kinetics.py", "running")
        window.runner.running = True
        window.refresh_step_status()
        check("运行中刷新状态不盖掉本次运行的进度（D-064：进度在状态下面一行）",
              window.run_page.last_run("step4_kinetics.py").startswith("本次：▶ 运行中"))
        window.runner.running = False
        window.deleteLater()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")):
            with open(M.STEP_STATUS, "w", encoding="utf-8") as fh:
                json.dump({}, fh)
            for test in (test_signature_unchanged_and_frozen, test_products_decide_done,
                         test_legacy_and_upstream, test_ownership_and_pruning,
                         test_upstream_issues, test_run_guard, test_runner,
                         test_close_while_running):
                folder = os.path.join(tmp, test.__name__)
                os.makedirs(folder)
                test(folder)
            test_run_page_availability()
    total = passed + failed
    print(f"run state (D-062): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
