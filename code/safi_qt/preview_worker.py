"""A step3_preview.py worker for windows that only ask for numbers (D-063).

The 1c preview window drives its worker itself (dialogs/filter_preview.py).
The comparison and sweep window needs the same process -- the 1a product and
its burst linking kept in memory, the settings sent over stdin -- but one
request at a time and no figures to keep in step with typing, so this is the
small part of that window's protocol it needs.

One process holds one pixel size: step3_preview imports safi_detect, which
reads ``pixel_nm`` once (D-068). A dataset analysed at another size
(``dataset_pixel_nm``) has its requests sent to a second process started at
that size, the first time one is asked for, exactly as a run gives it a pass
of its own. With one size there is one process, as before.
"""
from __future__ import annotations

import json

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from . import model as M
from . import steps as ST

import safi_config as scfg  # noqa: E402  (model put code/ on sys.path)


class _Process:
    """One step3_preview.py process and what has come back from it."""

    def __init__(self, nm):
        self.nm = nm                    # None: the configuration's own pixel_nm
        self.proc = None
        self.ready = False
        self.stdout = b""
        self.stderr: list[str] = []
        self.queued = None              # a request waiting for this one to be ready


class PreviewWorker(QObject):
    ready = Signal(dict)            # the datasets and their 1a thresholds
    status = Signal(str)            # what the request in flight is doing
    result = Signal(dict)           # the reply to the request in flight
    failed = Signal(str)            # the process could not start or died

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = dict(config)
        self.procs = {}                 # pixel size (None: pixel_nm) -> _Process
        self.is_ready = False
        self.inflight = None
        self.request_id = 0
        self.closing = False

    @property
    def proc(self):
        """The process at the configuration's own pixel size."""
        entry = self.procs.get(None)
        return entry.proc if entry is not None else None

    def pixel_key(self, dataset):
        """Which process serves ``dataset``: None (pixel_nm) or its own size."""
        raw = scfg._dataset_mapping_value(self.config.get("dataset_pixel_nm"), dataset)
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def config_for(self, nm):
        """The settings a process at size ``nm`` starts with."""
        return (self.config if nm is None
                else dict(self.config, pixel_nm=float(nm), pixel_auto=False))

    def start(self):
        self.is_ready = False
        self.inflight = None
        self._open(None)

    def _open(self, nm):
        entry = _Process(nm)
        self.procs[nm] = entry
        config = self.config_for(nm)
        command = ST.step_command("step3_preview.py")
        proc = QProcess(self)
        entry.proc = proc
        env = QProcessEnvironment.systemEnvironment()
        env.remove("SAFI_CONFIG")          # the settings come over stdin
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(M.HERE)
        proc.readyReadStandardOutput.connect(lambda e=entry: self._read_stdout(e))
        proc.readyReadStandardError.connect(lambda e=entry: self._read_stderr(e))
        proc.finished.connect(lambda code, status, e=entry: self._finished(e, code, status))
        proc.errorOccurred.connect(lambda error, e=entry: self._error(e, error))
        proc.start(command[0], command[1:])
        proc.write((json.dumps({"event": "config", "values": config},
                               default=str) + "\n").encode("ascii"))
        return entry

    def busy(self):
        return self.inflight is not None

    def ask(self, request):
        """Send one request; False when the worker cannot take it now."""
        if self.proc is None or not self.is_ready or self.inflight is not None:
            return False
        self.request_id += 1
        request = dict(request, id=self.request_id)
        self.inflight = self.request_id
        nm = self.pixel_key(request.get("dataset"))
        entry = self.procs.get(nm)
        if entry is None or entry.proc is None:
            entry = self._open(nm)
            self.status.emit(f"按这个数据集的像元 {nm:g} nm 启动计算进程…")
        if entry.ready:
            self._write(entry, request)
        else:
            entry.queued = request
        return True

    def _write(self, entry, request):
        entry.proc.write((json.dumps(request, default=str) + "\n").encode("ascii"))

    def stop(self):
        self.closing = True
        procs, self.procs = list(self.procs.values()), {}
        for entry in procs:
            proc = entry.proc
            if proc is None or proc.state() == QProcess.NotRunning:
                continue
            proc.write(b'{"event": "quit"}\n')
            if not proc.waitForFinished(1500):
                proc.kill()
                proc.waitForFinished(2000)

    # ----------------------------------------------------------- protocol
    def _read_stdout(self, entry):
        if entry.proc is None or self.procs.get(entry.nm) is not entry:
            return
        entry.stdout += bytes(entry.proc.readAllStandardOutput())
        *lines, entry.stdout = entry.stdout.split(b"\n")
        for line in lines:
            try:
                message = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue
            self.handle(message, entry)

    def handle(self, message, entry=None):
        entry = entry if entry is not None else self.procs.get(None)
        event = message.get("event")
        if event == "ready":
            if entry is not None:
                entry.ready = True
            if entry is None or entry.nm is None:
                self.is_ready = True
                self.ready.emit(message.get("datasets") or {})
            elif entry.queued is not None:
                request, entry.queued = entry.queued, None
                self._write(entry, request)
        elif event == "status" and message.get("id") == self.inflight:
            self.status.emit(message.get("text", ""))
        elif event == "result" and message.get("id") == self.inflight:
            self.inflight = None
            self.result.emit(message)

    def _read_stderr(self, entry):
        if entry.proc is None:
            return
        text = bytes(entry.proc.readAllStandardError()).decode("utf-8", "replace")
        entry.stderr = (entry.stderr + text.splitlines())[-40:]

    def _finished(self, entry, code, _status):
        if self.closing or self.procs.get(entry.nm) is not entry:
            return
        if entry.nm is None:
            self.is_ready = False
        else:
            # the next request for this size starts a new one
            self.procs.pop(entry.nm, None)
        self.inflight = None
        tail = "\n".join(entry.stderr[-6:])
        where = "" if entry.nm is None else f"（{entry.nm:g} nm 的）"
        self.failed.emit(f"计算进程{where}已退出（代码 {code}）" + (f"：\n{tail}" if tail else ""))

    def _error(self, entry, error):
        if error == QProcess.FailedToStart and not self.closing:
            if entry.nm is None:
                self.is_ready = False
            else:
                self.procs.pop(entry.nm, None)
            self.inflight = None
            self.failed.emit("计算进程无法启动：" + (entry.proc.errorString()
                                                    if entry.proc else ""))
