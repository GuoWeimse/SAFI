"""Step execution, ported from the tkinter panel with its behaviour intact.

The worker stays a plain thread feeding a queue, and the queue is drained on a
timer. That is deliberate: rewriting it on QProcess would have to reproduce
several things that are easy to get subtly wrong and that no redesign of the
window needs touched --

* ``taskkill /T`` takes the whole process tree. ``terminate()`` kills only the
  script, and steps 2a/2b run a ProcessPoolExecutor whose children would keep
  burning CPU after the log said the run had stopped;
* step 6B is asked to stop by creating a flag file and given 0.75 s to notice,
  so it can finish writing what it already computed;
* a step 3 sweep runs the same script once per variant and has to report one
  merged progress fraction across the passes;
* new figures are detected by comparing (size, mtime_ns) stamps rather than
  ``mtime > start``: a figure rewritten with identical content still gets a new
  mtime, and a slow clock or a network drive can report one just before the
  step began.

Only the delivery of drained events changed: Tk's ``after`` became a QTimer,
and the events are re-emitted as Qt signals.
"""
from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
import uuid

from PySide6.QtCore import QObject, QTimer, Signal

from . import model as M
from . import steps as ST

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import safi_live_figure  # noqa: E402
import safi_progress  # noqa: E402
import safi_step3_sweep  # noqa: E402


def png_stamps(folder):
    """``{relative path: (size, mtime_ns)}`` for every PNG below ``folder``."""
    out = {}
    try:
        for current, dirs, files in os.walk(folder):
            dirs.sort()
            for name in sorted(files):
                if name.lower().endswith(".png"):
                    path = os.path.join(current, name)
                    stat = os.stat(path)
                    out[os.path.relpath(path, folder)] = (stat.st_size,
                                                          stat.st_mtime_ns)
    except OSError:
        pass
    return out


#: caches and bookkeeping, not products: 1a's checkpoints, run markers
SKIP_DIRS = {".safi_checkpoints", ".safi_running", "safi_run_log", "__pycache__"}


def file_stamps(folders):
    """``{absolute path: (size, mtime_ns)}`` for every file below ``folders``.

    Taken before and after each step, the difference is what the step wrote
    (D-062). ``scandir`` carries the size and time on Windows, so the
    thousands of frames in a movie folder cost a directory listing, not a
    ``stat`` each.
    """
    out = {}
    pending = [os.path.abspath(f) for f in folders if f and os.path.isdir(f)]
    seen = set()
    while pending:
        folder = pending.pop()
        key = os.path.normcase(folder)
        if key in seen:
            continue
        seen.add(key)
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in SKIP_DIRS:
                        pending.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    if entry.name.endswith(".tmp"):
                        continue
                    stat = entry.stat(follow_symlinks=False)
                    out[entry.path] = (stat.st_size, stat.st_mtime_ns)
            except OSError:
                continue
    return out


def written_files(before, after):
    """Files created or rewritten between two :func:`file_stamps`."""
    return {path: stamp for path, stamp in after.items()
            if before.get(path) != stamp}


class Runner(QObject):
    """Runs pipeline steps in sequence and reports progress."""

    logged = Signal(str)
    figures_ready = Signal(list)
    step_started = Signal(str, float)          # script, estimated seconds
    step_finished = Signal(str, float, object)  # script, seconds, files written
    progressed = Signal(float, str)            # percent (-1 = busy), caption
    finished = Signal(bool)                    # everything succeeded
    elapsed_tick = Signal(str, str)            # elapsed, eta

    def __init__(self, parent=None):
        super().__init__(parent)
        self.queue = queue.Queue()
        self.proc = None
        self.stopping = False
        #: from start() until the worker's "done" is delivered; ``proc`` alone
        #: is None between two steps, which let a second run start (and a
        #: 中断 go unheard) in that gap
        self.running = False
        self.config_path = M.RUN_CONFIG
        self.step6b_stop_flag = ""
        self._logged_labels = set()
        self._started_at = None
        self._estimate = None
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._drain)
        self._timer.start()

    @property
    def busy(self):
        return self.running

    # ------------------------------------------------------------------ start
    def start(self, scripts, out_dir, show_figs, run_cfg, rows, estimates,
              step3_configs=None, config_path=None, watch=None):
        """``config_path``: this run's own configuration file (D-062).
        ``watch``: folders besides ``out_dir`` the steps write into (the
        movie folders), snapshotted to learn which files each step wrote."""
        self.stopping = False
        self.running = True
        self.config_path = config_path or M.RUN_CONFIG
        threading.Thread(
            target=self._worker, daemon=True,
            args=(scripts, out_dir, show_figs, run_cfg, rows, estimates,
                  step3_configs, watch)).start()

    # ----------------------------------------------------------------- worker
    def _worker(self, scripts, out_dir, show_figs, run_cfg, rows, estimates,
                step3_configs=None, watch=None):
        try:
            self._run_steps(scripts, out_dir, show_figs, run_cfg, rows,
                            estimates, step3_configs, watch)
        except Exception as exc:        # never leave the panel "running"
            self.proc = None
            self.queue.put(("log", f"运行出错: {exc}"))
            self.queue.put(("done", False))

    def _run_steps(self, scripts, out_dir, show_figs, run_cfg, rows, estimates,
                   step3_configs=None, watch=None):
        env = dict(os.environ)
        env["SAFI_CONFIG"] = self.config_path
        watched = [out_dir, *(watch or ())]
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        if show_figs:
            # where steps keep zoomable copies when no .pyzw is saved (D-055)
            env[safi_live_figure.CACHE_ENV] = safi_live_figure.session_cache()
        ok = True
        started_all = time.time()
        timings = []
        put = self.queue.put

        for script in scripts:
            if self.stopping:           # 中断 between two steps
                put(("log", f"── 已中断，{script} 及之后的步骤未启动"))
                ok = False
                break
            started_step = time.time()
            estimate = estimates[script]
            # one pass per ROI, then per pixel size (D-068): each process
            # holds one pixel size
            roi_configs = M.roi_passes(
                script, (step3_configs or [run_cfg]
                         if script in ST.STEP3_SCRIPTS else [run_cfg]))
            active_configs = M.pixel_passes(script, roi_configs)
            pass_count = len(active_configs)
            if (script in M.WHOLE_FIELD_SCRIPTS
                    and any(not c.get("mask_whole_im") for c in
                            (step3_configs or [run_cfg]))):
                put(("log", "1a 按全图检测一次（存图像文件夹）；各分析 ROI 在 1c "
                            "起逐个提取，分别存进 ROI-<名称> 文件夹"))
            display_keys = [
                key for key in (*safi_step3_sweep.STEP3_FLOAT_KEYS,
                                *safi_step3_sweep.STEP3_INT_KEYS, "dataset_k",
                                "analysis_roi_index", "pixel_nm", "datasets")
                if pass_count > 1 and any(
                    config.get(key) != active_configs[0].get(key)
                    for config in active_configs[1:])
            ]
            # pixel passes split the datasets, they add no work
            expected = estimate["seconds"] * len(roi_configs)
            put(("step_start", {"script": script, "started": started_step,
                                "estimate": expected}))
            finish = time.strftime("%H:%M:%S",
                                   time.localtime(started_step + expected))
            put(("log", f"预计用时 {M.fmt_dur(expected)}，预计 {finish} 完成；"
                        f"{estimate['source']}"))
            before = file_stamps(watched)
            step_good = True

            for pass_index, active_cfg in enumerate(active_configs):
                if self.stopping:
                    put(("log", f"── 已中断，{script} 未启动"
                                if pass_index == 0 else
                                f"── 已中断，{script} 第 {pass_index + 1} 轮未启动"))
                    ok = step_good = False
                    break
                M.write_run_config(active_cfg, self.config_path)
                pass_started = time.time()
                stop_flag = ""
                if script == "step6_regional_recon.py":
                    os.makedirs(out_dir, exist_ok=True)
                    stop_flag = os.path.join(
                        out_dir, ".safi_step6b_stop_" + uuid.uuid4().hex)
                    self.step6b_stop_flag = stop_flag
                    env["SAFI_STEP6B_STOP"] = stop_flag
                else:
                    # a stale 6B flag would be created by 中断 of this step
                    self.step6b_stop_flag = ""
                    env.pop("SAFI_STEP6B_STOP", None)
                if pass_count > 1:
                    changed = ", ".join(f"{key}={M.fmt(active_cfg.get(key))}"
                                        for key in display_keys)
                    put(("log", f"\n第 {pass_index + 1}/{pass_count} 轮"
                                + (f" · {changed}" if changed else "")))
                put(("log", f"\n{'=' * 60}\n运行 {script}\n{'=' * 60}"))
                try:
                    self.proc = subprocess.Popen(
                        ST.step_command(script), cwd=HERE, env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace",
                        bufsize=1)
                except Exception as exc:
                    if stop_flag:
                        self._unlink(stop_flag)
                    put(("log", f"启动失败: {exc}"))
                    ok = step_good = False
                    break
                if self.stopping:
                    # 中断 arrived while this pass was being launched
                    self._kill(self.proc)

                for line in self.proc.stdout:
                    line = line.rstrip("\n")
                    event = safi_progress.parse(line)
                    if event and pass_count > 1 and event.get("total"):
                        event = dict(event)
                        fraction = ((pass_index
                                     + event.get("done", 0) / event["total"])
                                    / pass_count)
                        event["done"], event["total"] = fraction, 1.0
                        event["label"] = (f"第 {pass_index + 1}/{pass_count} 轮"
                                          " · " + event.get("label", ""))
                    put(("progress", event) if event else ("log", line))

                code = self.proc.wait()
                if stop_flag:
                    self._unlink(stop_flag)
                pass_seconds = time.time() - pass_started
                if code != 0 or self.stopping:
                    if self.stopping:
                        put(("log", f"── {script} 已中断，"
                                    f"用时 {M.fmt_dur(pass_seconds)}"))
                    else:
                        put(("log", f"── {script} 退出码 {code}，"
                                    f"用时 {M.fmt_dur(pass_seconds)}"))
                    ok = step_good = False
                    break
                if script in ST.STEP3_SCRIPTS:
                    safi_progress.record_success(M.TIMING_HISTORY, script,
                                                 active_cfg, rows, pass_seconds)

            seconds = time.time() - started_step
            timings.append((script, seconds, step_good))
            if not step_good:
                break
            put(("log", f"── {script} 完成，用时 {M.fmt_dur(seconds)}"))
            if script not in ST.STEP3_SCRIPTS:
                safi_progress.record_success(M.TIMING_HISTORY, script, run_cfg,
                                             rows, seconds)
            written = written_files(before, file_stamps(watched))
            put(("step_end", {"script": script, "seconds": seconds,
                              "products": written}))

            root = os.path.abspath(out_dir)
            new = sorted(os.path.relpath(p, root) for p in written
                         if p.lower().endswith(".png")
                         and os.path.normcase(p).startswith(
                             os.path.normcase(os.path.join(root, ""))))
            if new:
                put(("log", f"   出图 {len(new)} 张: " + ", ".join(new)))
                if show_figs:
                    put(("figs", [os.path.join(root, p) for p in new]))

        self.proc = None
        if len(timings) > 1 or (timings and ok):
            lines = ["", "─" * 60, "各步骤用时"]
            for script, seconds, good in timings:
                lines.append(f"  {'✓' if good else '✗'} {script:<24s}"
                             f"{M.fmt_dur(seconds):>16s}")
            lines.append(f"  {'总计':<26s}"
                         f"{M.fmt_dur(time.time() - started_all):>16s}")
            put(("log", "\n".join(lines)))
        put(("done", ok))

    @staticmethod
    def _unlink(path):
        try:
            os.unlink(path)
        except OSError:
            pass

    # ------------------------------------------------------------------- stop
    def stop(self):
        """Kill the step and everything it spawned; launch nothing more.

        Also between two steps, when no process is running: the worker then
        sees ``stopping`` before it starts the next one.
        """
        if not self.running:
            return
        if not self.stopping:
            self.queue.put(("log", "已请求中断…"))
            self.stopping = True
        proc = self.proc                # a second click retries the kill
        if proc is not None and proc.poll() is None:
            self._kill(proc)

    def _kill(self, proc):
        stop_flag = self.step6b_stop_flag
        if stop_flag:
            try:
                with open(stop_flag, "x", encoding="utf-8"):
                    pass
                deadline = time.time() + 0.75
                while proc.poll() is None and time.time() < deadline:
                    time.sleep(0.05)
            except OSError:
                pass
        if proc.poll() is not None:
            return
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, timeout=15)
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception as exc:
                self.queue.put(("log", f"中断失败: {exc}"))

    # ------------------------------------------------------------------ drain
    def _drain(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "log":
                    self.logged.emit(payload)
                elif kind == "figs":
                    self.figures_ready.emit(payload)
                elif kind == "step_start":
                    self._logged_labels.clear()
                    self._started_at = payload["started"]
                    self._estimate = payload["estimate"]
                    self.step_started.emit(payload["script"],
                                           payload["estimate"])
                    self.progressed.emit(0.0, "准备中")
                elif kind == "progress":
                    self._emit_progress(payload)
                elif kind == "step_end":
                    self.progressed.emit(100.0, "已完成")
                    self._started_at = self._estimate = None
                    self.step_finished.emit(payload["script"],
                                            payload["seconds"],
                                            payload.get("products") or {})
                elif kind == "done":
                    self.running = False
                    self.finished.emit(bool(payload))
        except queue.Empty:
            pass

        if self._started_at is not None:
            elapsed = max(0.0, time.time() - self._started_at)
            remaining = max(0.0, (self._estimate or 0.0) - elapsed)
            eta = time.strftime("%H:%M:%S",
                                time.localtime(time.time() + remaining))
            self.elapsed_tick.emit(M.fmt_dur(elapsed),
                                   f"{eta}（余 {M.fmt_dur(remaining)}）")

    def _emit_progress(self, payload):
        total = payload["total"]
        caption = (payload.get("label") or "").strip()
        if caption and caption not in self._logged_labels:
            self._logged_labels.add(caption)
            self.logged.emit(caption)
        if total:
            percent = 100 * payload["done"] / total
            self.progressed.emit(
                percent,
                f"{payload['done']:g} / {total:g} {payload['unit']}")
        else:
            # an indeterminate phase: -1 tells the bar to go busy
            self.progressed.emit(-1.0, caption or "阶段进行中")
