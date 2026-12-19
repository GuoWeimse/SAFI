"""2a's pool follows the memory actually free, not only the typed budget.

2026-10-09: a 5-worker plan inside a 16 GB budget died on its 5th chunk with
"Unable to allocate 2.11 GiB" -- other programs held the memory the budget
assumed. The pool now starts a chunk only when the memory free at that moment
covers it, climbs back when memory is released, and puts a chunk that hit
MemoryError back in the queue instead of ending the run.

The scheduler is driven with threads and a scripted "free memory" reading, so
the checks are exact and fast; one check reads the real machine.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import safi_run as sr  # noqa: E402

COST = 1000.0
UNIT = COST + sr.WORKER_OVERHEAD_MB
count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


class Probe:
    """A worker that records how many copies of itself run at once."""

    def __init__(self, seconds=0.05, fail_once=(), fail_always=()):
        self.lock = threading.Lock()
        self.active = 0
        self.peaks = []           # concurrency seen as each job started
        self.seconds = seconds
        self.fail_once = set(fail_once)
        self.fail_always = set(fail_always)

    def __call__(self, job):
        with self.lock:
            if job in self.fail_always:
                raise MemoryError("Unable to allocate (scripted)")
            if job in self.fail_once:
                self.fail_once.discard(job)
                raise MemoryError("Unable to allocate (scripted)")
            self.active += 1
            self.peaks.append(self.active)
        time.sleep(self.seconds)
        with self.lock:
            self.active -= 1
        return job * 10


def run(probe, jobs, free, max_workers=4, **kw):
    out, logs = [], []
    kw.setdefault("poll", 0.01)
    kw.setdefault("settle", 1e9)      # every running chunk counts as allocating
    sr.run_adaptive(probe, jobs, max_workers, COST,
                    lambda j, result, _n: out.append((j, result)),
                    available=free, executor=ThreadPoolExecutor,
                    log=lambda *a, **k: logs.append(a[0]), **kw)
    return out, logs


def main():
    real = sr.available_memory_mb()
    check("读得到本机当前可用内存", real is not None and real > 0, str(real))

    jobs = list(range(12))

    def plenty():
        return 1e9
    probe = Probe()
    out, _ = run(probe, jobs, plenty)
    check("内存充足时开满上限", max(probe.peaks) == 4, str(probe.peaks))
    check("结果按分块顺序交回", [j for j, _ in out] == jobs)
    check("结果内容不变", [r for _, r in out] == [j * 10 for j in jobs])

    probe = Probe()
    run(probe, jobs, lambda: sr.MEMORY_RESERVE_MB + 2 * UNIT)
    check("可用内存只够两块时同时只跑两块", max(probe.peaks) == 2,
          str(probe.peaks))

    probe = Probe()
    run(probe, jobs, lambda: 0.0)
    check("可用内存不够一块时也保持一块在跑（不卡死）",
          max(probe.peaks) == 1 and len(probe.peaks) == len(jobs))

    # memory released mid-run: the pool climbs back to the cap
    calls = {"n": 0}

    def recovering():
        calls["n"] += 1
        return (sr.MEMORY_RESERVE_MB + UNIT) if calls["n"] < 15 else 1e9
    probe = Probe(seconds=0.03)
    out, logs = run(probe, list(range(40)), recovering)
    check("内存紧时先单块运行", probe.peaks[:3] == [1, 1, 1], str(probe.peaks[:6]))
    check("内存释放后自动拉回上限", max(probe.peaks) == 4, str(probe.peaks))
    check("并行数变化写进日志", any("并行 1 → " in line for line in logs), str(logs))

    # memory taken mid-run: the pool steps down
    calls["n"] = 0

    def shrinking():
        calls["n"] += 1
        return 1e9 if calls["n"] < 4 else sr.MEMORY_RESERVE_MB + UNIT
    probe = Probe(seconds=0.03)
    run(probe, list(range(40)), shrinking)
    check("内存被占用后自动降下来", probe.peaks[0] >= 1 and max(probe.peaks) > 1
          and probe.peaks[-1] == 1,
          f"{probe.peaks[:6]} ... {probe.peaks[-4:]}")

    probe = Probe(fail_once={3, 7})
    out, logs = run(probe, jobs, plenty, backoff=0.01)
    check("单块内存不足时放回队列重试，整次运行不中止",
          [j for j, _ in out] == jobs and len(probe.peaks) == len(jobs))
    check("重试写进日志", sum("申请内存失败" in line for line in logs) == 2, str(logs))

    probe = Probe(fail_always={0})
    try:
        run(probe, jobs, plenty, backoff=0.0, retries=2)
    except MemoryError as exc:
        check("只跑一块也一直申请不到时停下并说明原因", "关闭其他占内存的程序" in str(exc))
    else:
        raise AssertionError("持续内存不足没有报错")

    check("按可用内存估算可开的进程数",
          sr.workers_that_fit(sr.MEMORY_RESERVE_MB + 3 * UNIT, COST, 8) == 3
          and sr.workers_that_fit(0.0, COST, 8) == 1
          and sr.workers_that_fit(None, COST, 8) == 8)
    check("单块开销等于单进程的估算",
          sr.chunk_cost_mb(157, (512, 512))
          == sr.estimated_payload_mb(1, 157, (512, 512)))

    # the real process pool, end to end: 2a with 3 workers must give exactly
    # what 1 worker gives. No other test drives the pool path.
    import glob
    import json
    import subprocess
    import tempfile
    import numpy as np
    from scipy.io import loadmat
    import safi_config as cfg
    sys.path.insert(0, os.path.join(CODE, "tests"))
    import test_analysis_roi_end_to_end as roi_test
    fitted = {}
    for workers in (1, 3):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "Cy5_1nM")
            os.makedirs(source)
            roi_test.movie(source)
            settings = dict(cfg.DEFAULTS)
            settings.update(
                src=tmp, out=os.path.join(tmp, "output"), datasets=["Cy5_1nM"],
                dataset_paths="Cy5_1nM=Cy5_1nM", signal="Cy5_1nM", control="",
                fluorophores=["Cy5"], active_fluorophore="Cy5",
                concentrations=[1.0], start=1, stop=15, bkg_back=1, bkg_fwd=1,
                use_drift=False, workers=workers, chunk_auto=False, chunk=4,
                mem_budget_mb=4096, k=4.0, show_figs=False, log_frames=False,
                engine="matlab", auto_matlab_fig=False)
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(settings, stream)
            result = subprocess.run(
                [sys.executable, "step3a_detect.py"], cwd=CODE,
                env=dict(os.environ, SAFI_CONFIG=path), capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=300)
            check(f"{workers} 个进程跑 2a 正常结束", result.returncode == 0,
                  result.stdout[-1500:] + result.stderr[-1500:])
            if workers > 1:
                check("多进程时日志报告内存自适应",
                      "内存自适应：上限允许 3 个进程" in result.stdout,
                      result.stdout[-1500:])
            name = glob.glob(os.path.join(source, "fitted_*.mat"))[0]
            fitted[workers] = loadmat(name)["events_fitted"]
    a, b = fitted[1], fitted[3]
    check("3 个进程与 1 个进程的 2a 结果逐点一致",
          a.shape == b.shape and len(a) > 0
          and np.allclose(a, b, equal_nan=True), f"{a.shape} vs {b.shape}")

    print(f"\n内存自适应调度: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
