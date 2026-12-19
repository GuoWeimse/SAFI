"""Who is running what, where: one marker file per run (review 2.4, D-062).

A run drops ``.safi_running/<run id>.json`` into its output folder (and into
the experiment folder, when that is a different one) and removes it when it
ends. Another SAFI window -- this install or the backup on another drive --
that is about to write into the same folder finds the marker and asks first;
a marker whose process is gone means that run never finished, which the next
start of the panel reports.

The markers live beside the products rather than in the install folder
because two installs (E: and the T7 backup) share data folders, not code
folders. Nothing here reads or changes analysis settings or products.
"""
from __future__ import annotations

import json
import os
import socket
import time

MARKER_DIR = ".safi_running"
#: Windows: GetExitCodeProcess reports this while the process runs
_STILL_ACTIVE = 259


def _windows_creation(pid):
    """The process's creation FILETIME, "alive" when it runs but may not be
    queried, or None when there is no such running process."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE,
                                          ctypes.POINTER(wintypes.DWORD))
    kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,
                                       *(ctypes.POINTER(wintypes.FILETIME),) * 4)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, int(pid))   # QUERY_LIMITED_INFORMATION
    if not handle:
        # access denied: the process exists but belongs to someone else
        return "alive" if ctypes.get_last_error() == 5 else None
    try:
        code = wintypes.DWORD()
        if (kernel.GetExitCodeProcess(handle, ctypes.byref(code))
                and code.value != _STILL_ACTIVE):
            return None
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return "alive"
        return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        kernel.CloseHandle(handle)


def process_created(pid=None):
    """An identity for ``pid`` (this process by default) that a recycled pid
    does not share; None where the platform gives none."""
    if os.name != "nt":
        return None
    created = _windows_creation(os.getpid() if pid is None else pid)
    return created if isinstance(created, int) else None


def process_alive(pid, created=None, host=None):
    """Whether the process that wrote a marker still runs.

    A marker from another computer (a shared drive) cannot be checked from
    here, so it counts as running: asking once too often is the safe side.
    Never ``os.kill(pid, 0)`` on Windows -- signal 0 there is CTRL_C_EVENT.
    """
    if host and host != socket.gethostname():
        return True
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        now = _windows_creation(pid)
        if now is None:
            return False
        # the same pid with another start time is a different program
        return not (isinstance(now, int) and created and now != created)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def marker_dirs(*folders):
    """The distinct existing-or-creatable folders a run marks, absolute."""
    out = []
    for folder in folders:
        if not folder:
            continue
        path = os.path.abspath(folder)
        if os.path.normcase(path) not in {os.path.normcase(p) for p in out}:
            out.append(path)
    return out


def _write(path, info):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def claim(run_id, folders, **info):
    """Mark this run in each folder; returns the marker paths written.

    A folder that cannot be written to is skipped: the run still goes ahead,
    it just cannot be seen from another window.
    """
    record = {"run_id": run_id, "pid": os.getpid(),
              "created": process_created(), "host": socket.gethostname(),
              "started": time.time(), **info}
    paths = []
    for folder in folders:
        target = os.path.join(folder, MARKER_DIR)
        try:
            os.makedirs(target, exist_ok=True)
            path = os.path.join(target, f"{run_id}.json")
            _write(path, record)
            paths.append(path)
        except OSError:
            continue
    return paths


def update(paths, **fields):
    """Note progress (the step now running) in this run's markers."""
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                record = json.load(fh)
            record.update(fields)
            _write(path, record)
        except (OSError, ValueError):
            continue


def release(paths):
    """Remove this run's markers, and the marker folder once it is empty."""
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass
        try:
            os.rmdir(os.path.dirname(path))
        except OSError:
            pass                    # another run's marker is still there


def is_own(record):
    """Whether a marker was written by this very process."""
    return (record.get("pid") == os.getpid()
            and record.get("host") in (None, socket.gethostname())
            and record.get("created") == process_created())


def scan(folders):
    """``(running, unfinished)``: markers of runs still going, and of runs
    whose process is gone without removing them. One entry per run.

    Called by a window that is not running anything, so a marker of its
    own process is a leftover and counts as unfinished, not as running.
    """
    running, unfinished, seen = [], [], set()
    for folder in folders:
        target = os.path.join(folder, MARKER_DIR)
        try:
            names = sorted(os.listdir(target))
        except OSError:
            continue
        for name in names:
            if not name.endswith(".json"):
                continue
            path = os.path.join(target, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    record = json.load(fh)
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            record["_paths"] = [path]
            run_id = record.get("run_id") or name
            if run_id in seen:
                for item in running + unfinished:
                    if (item.get("run_id") or "") == run_id:
                        item["_paths"].append(path)
                continue
            seen.add(run_id)
            alive = (not is_own(record)
                     and process_alive(record.get("pid"), record.get("created"),
                                       record.get("host")))
            (running if alive else unfinished).append(record)
    return running, unfinished


def describe(record):
    """One line for a marker: when it started, what it ran, where it was."""
    started = record.get("started")
    when = (time.strftime("%m-%d %H:%M", time.localtime(started))
            if isinstance(started, (int, float)) else "时间不明")
    steps = "、".join(record.get("labels") or record.get("scripts") or []) or "步骤不明"
    current = record.get("current_label") or record.get("current") or ""
    tail = f"；当时在跑 {current}" if current else ""
    host = record.get("host")
    where = (f"（另一台电脑 {host}）" if host and host != socket.gethostname()
             else f"（进程 {record.get('pid')}）")
    return f"{when} 开始的 {steps}{tail}{where}"
