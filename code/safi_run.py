"""Parallel driver: detect bursts over a frame range of a movie.

Each worker reads its own frames (plus the background margin) straight from disk,
so nothing large is pickled between processes.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import safi_mat

import safi_io as sio
import safi_detect as sd
import safi_config as cfg
import safi_store as store

# num_frame_bkg = [back, forward] in the group's scripts
BKG_BACK = int(cfg.get("bkg_back"))
BKG_FWD = int(cfg.get("bkg_fwd"))
MARGIN = max(BKG_BACK, BKG_FWD)   # kept for callers that reason about overlap


def _ts_config_for_run():
    """Every ``ts_*`` key, resolved, as handed to the ThunderSTORM worker.

    A named function rather than a comprehension inside run_multi so a test
    can assert on the same object the run uses. The previous version built a
    six-key subset inline, and the regression test grepped _ts_worker's source
    instead of looking at the dict -- so it stayed green while most of the
    panel's ThunderSTORM fields had no effect on a run at all.
    """
    return {key: cfg.get(key) for key in cfg.DEFAULTS
            if key.startswith("ts_")}


def _threshold_tag(thresholds):
    """A filename-safe tag for the threshold set a checkpoint covers."""
    return "k" + "-".join(f"{float(t):g}" for t in thresholds)


def _checkpoint_path(root, run_key, dataset, k, lo, hi):
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(dataset))
    return os.path.join(root, ".safi_checkpoints", str(run_key), safe,
                        f"{k if isinstance(k, str) else f'k{k:g}'}"
                        f"_{int(lo)}-{int(hi)}.mat")


def _save_checkpoint(path, identity, result):
    """Store one chunk's rows for every threshold it was fitted at.

    A chunk now covers a whole threshold set, so each threshold gets its own
    keyed arrays and the identity records the set. Half a set would silently
    drop a threshold on resume.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"identity": np.array(json.dumps(identity, sort_keys=True)),
               "thresholds": np.array(sorted(result), float)}
    for index, k in enumerate(sorted(result)):
        arr, raw, bk, frames = result[k]
        payload[f"events_{index}"] = arr
        payload[f"raw_{index}"] = np.array(raw)
        payload[f"bkstats_{index}"] = bk
        payload[f"frames_{index}"] = np.array(frames)
    fd, tmp = tempfile.mkstemp(prefix=".safi_chunk_", suffix=".mat",
                               dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as fh:
            safi_mat.save(fh, **payload)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load_checkpoint(path, expected):
    try:
        if not os.path.isfile(path) and path.endswith(".mat"):
            legacy = path[:-4] + ".npz"
            if os.path.isfile(legacy):
                path = legacy
        with safi_mat.load(path) as z:
            if json.loads(str(z["identity"])) != expected:
                return None
            thresholds = np.asarray(z["thresholds"], float).ravel()
            out = {}
            for index, k in enumerate(thresholds):
                out[float(k)] = (np.asarray(z[f"events_{index}"]),
                                 int(z[f"raw_{index}"]),
                                 np.asarray(z[f"bkstats_{index}"]),
                                 int(z[f"frames_{index}"]))
            return out or None
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _worker(args):
    """Detect one chunk at every requested threshold.

    The thresholds share the chunk read and the background subtraction, which
    is what ``s1_v9_iQpalm.m`` does: it reads a segment once and then loops
    ``th_all`` around ``iQ_ProtnCount_v9``. Sweeping by re-running the whole
    step per threshold re-read and re-subtracted the entire movie each time.

    The fitting is *not* shared -- a lower threshold admits more candidates and
    costs proportionally more -- so the saving here is the I/O and the
    background pass, not the Gaussian fits.
    """
    (folder, lo, hi, thresholds, mask_sz, pixel_nm, mode, fit_method, seg_sz,
     bkg_mode, ref, th_mode, th_abs, region) = args
    thresholds = tuple(thresholds)
    src = sio.open_source(folder)
    if bkg_mode == "insitu":
        a, b = max(0, lo - BKG_BACK), min(len(src), hi + BKG_FWD)
        stack = src.read_range(a, b)
        corrected, first = sio.insitu_background(stack, BKG_BACK, BKG_FWD)
        base = a + first                  # movie index of corrected[0]
        del stack     # a fresh array, not a view -- drop it before the fitting
    else:
        # a single reference image for the whole movie, as bkgsub_1000.m does;
        # no margins to read, so this path is also the cheaper one
        stack = src.read_range(lo, hi)
        corrected = stack if ref is None else stack - ref
        base = lo

    rows = {k: [] for k in thresholds}
    bk = {k: [] for k in thresholds}
    raw_total = {k: 0 for k in thresholds}
    for i, frame in enumerate(corrected):
        idx = base + i
        if idx < lo or idx >= hi:
            continue
        for k in thresholds:
            fits, n_raw, stats = sd.detect_frame(
                frame, k, mask_sz, pixel_nm, mode, seg_sz=seg_sz,
                th_mode=th_mode, th_abs=th_abs, fit_method=fit_method,
                region=region,
                fit_max_iter=int(cfg.get("fit_max_iter", 100)),
                fit_tol=float(cfg.get("fit_tol", 1e-7)),
                fit_sigma_step=float(cfg.get("fit_sigma_step", 0.3)),
                fit_sigma_range=float(cfg.get("fit_sigma_range", 1.0)))
            raw_total[k] += n_raw
            # [frame, candidates, fitted, passed, threshold, mean, std] --
            # passed is filled in below, once the whole chunk can be filtered
            # in one call
            bk[k].append((idx, n_raw, len(fits), 0) + stats)
            for f in fits:
                f["frame"] = idx
            rows[k].extend(fits)

    out = {}
    for k in thresholds:
        arr = sd.to_array(rows[k])
        per = np.array(bk[k], float).reshape(-1, 7)
        if len(arr):
            passed = arr[sd.apply_filter(arr)]
            if len(passed):
                fr, cnt = np.unique(passed[:, sd.COL["frame"]].astype(int),
                                    return_counts=True)
                pos = np.searchsorted(per[:, 0], fr)
                ok = (pos < len(per)) & (per[np.clip(pos, 0, len(per) - 1), 0] == fr)
                per[pos[ok], 3] = cnt[ok]
        out[k] = (arr, raw_total[k], per, hi - lo)
    return out


def _ts_worker(args):
    """ThunderSTORM engine: same chunk/bkg framework, TS pipeline per frame.

    Returns exactly the same format as ``_worker`` so ``run_multi`` and the
    checkpoint system need no engine-specific handling downstream.  The
    TS engine has its own threshold formula (``ts_*`` config keys) so the
    MATLAB threshold ``k`` only labels the output products.
    """
    (folder, lo, hi, thresholds, bkg_mode, ref, ts_cfg, pixel_nm, region) = args
    thresholds = tuple(thresholds)
    from safi_thunderstorm import pipeline as tsp
    from safi_thunderstorm import bridge as tsb
    src = sio.open_source(folder)
    # ts_input=raw skips SAFI's background subtraction entirely: the plugin's
    # wavelet filter is itself the background removal, and pre-subtracting
    # means doing it twice. It also avoids the zero-clip below, which deflates
    # std(Wave.F1) and so multiplies the candidate count fivefold. See the
    # ts_input note in safi_config.
    raw_input = str(ts_cfg.get("ts_input", "insitu")) == "raw"
    if raw_input:
        corrected = src.read_range(lo, hi)
        base = lo
    elif bkg_mode == "insitu":
        a, b = max(0, lo - BKG_BACK), min(len(src), hi + BKG_FWD)
        stack = src.read_range(a, b)
        corrected, first = sio.insitu_background(stack, BKG_BACK, BKG_FWD)
        base = a + first
        del stack
    else:
        stack = src.read_range(lo, hi)
        corrected = stack if ref is None else stack - ref
        base = lo
    # Built once for the whole chunk, but from ts_cfg rather than from a
    # hand-picked subset of it. The previous version passed build_filter only
    # a name, so every filter parameter -- wavelet order and scale, the DoG
    # and DoB sizes, the median window -- was silently the factory default;
    # it dropped the operator's ts_threshold formula unless the filter had
    # been changed away from the wavelet; and it never passed connectivity,
    # NMS radius, watershed or any crowded-field key. All of those are keys
    # the GUI writes, so the panel was showing settings the run ignored.
    filt = tsp.build_filter(config=ts_cfg)
    var_name = tsp._filter_var_name(filt)
    det_name = ts_cfg.get("ts_detector", "local_maximum")
    threshold = ts_cfg.get("ts_threshold") or tsp.defaults.DETECTORS.get(
        det_name, {}).get("threshold", "std(Wave.F1)")
    # auto-fix the threshold formula when the filter is not the wavelet one.
    # filter_variable_names, not export_variables: the variable planes only
    # exist after a frame has been filtered, and this prelude runs before
    # the loop (with a non-wavelet filter the old call raised AttributeError
    # and took the whole 2a worker down).
    if "Wave." in threshold and var_name != "Wave":
        names = tsp.filter_variable_names(filt)
        threshold = threshold.replace("Wave.", var_name + ".")
        if "F1" in threshold and "F1" not in names and "F" in names:
            threshold = threshold.replace(".F1", ".F")
    det = tsp.build_detector(det_name, config=ts_cfg, threshold=threshold)
    # keep_window: MATLAB's Int and std_b are defined over the fit window,
    # so the MATLAB-compatible columns can only be computed where the
    # window still exists -- here, per frame, freed as soon as the frame's
    # molecules become events. Nothing crosses a process boundary.
    fit_radius, fitter = tsp.build_estimator(config=ts_cfg, keep_window=True)
    sigma_default = ts_cfg.get("ts_sigma", 1.6)
    from safi_thunderstorm.camera import Camera
    camera = Camera.from_ts_config(ts_cfg)
    if camera is not None and not raw_input:
        # The in-situ/mean path already removed the baseline (offset included);
        # subtracting the ImageJ offset again would make the baseline-zero
        # frame ≈ -offset/gain photons: negative WLSQ weights, NaN fits.
        camera.offset = 0.0
    rows = {k: [] for k in thresholds}
    bk = {k: [] for k in thresholds}
    raw_total = {k: 0 for k in thresholds}
    for i, corrected_frame in enumerate(corrected):
        idx = base + i
        if idx < lo or idx >= hi:
            continue
        # A background-subtracted frame carries negatives, which the WLSQ
        # weights (1/image) cannot take, so it is clipped at zero. The clip is
        # also what deflates std(Wave.F1) -- see the ts_input note. A raw frame
        # is already non-negative and needs no clip.
        frame = (np.asarray(corrected_frame, float) if raw_input
                 else np.maximum(corrected_frame, 0.0))
        # the same image-level step run_analysis (and so the preview) applies,
        # instead of the two paths diverging
        frame = tsp.prepare_frame(frame, camera)
        filtered = filt.filter_image(frame)
        planes = {var_name: filt.export_variables()}
        candidates = det.detect_molecule_candidates(filtered, planes)
        if region is not None and len(candidates):
            # the analysis ROI, applied where the matlab engine applies it:
            # to the candidate's peak pixel, before fitting. This engine used
            # to receive no region at all, so a ROI run analysed the whole
            # field while the log reported the ROI.
            inside = region_contains(region, [c[0] for c in candidates],
                                    [c[1] for c in candidates])
            candidates = [c for c, keep in zip(candidates, inside) if keep]
        molecules = tsp._fit_candidates(fitter, fit_radius, frame,
                                        candidates, idx,
                                        default_sigma=sigma_default,
                                        camera=camera)
        events = tsb.molecules_to_events(molecules, pixel_nm=pixel_nm,
                                         camera=camera)
        n_cand = len(candidates)
        n_fit = len(events)
        stats = (0.0, 0.0, 0.0)
        for k in thresholds:
            raw_total[k] += n_cand
            bk[k].append((idx, n_cand, n_fit, 0) + stats)
            if len(events):
                for row in events:
                    rows[k].append({name: row[j]
                                    for j, name in enumerate(
                                        [n for n in sd.COL])})
    out = {}
    for k in thresholds:
        arr = sd.to_array(rows[k])
        per = np.array(bk[k], float).reshape(-1, 7)
        if len(arr):
            passed = arr[sd.apply_filter(arr)]
            if len(passed):
                fr, cnt = np.unique(passed[:, sd.COL["frame"]].astype(int),
                                    return_counts=True)
                pos = np.searchsorted(per[:, 0], fr)
                ok = (pos < len(per)) & (per[np.clip(pos, 0, len(per) - 1), 0] == fr)
                per[pos[ok], 3] = cnt[ok]
        out[k] = (arr, raw_total[k], per, hi - lo)
    return out


def region_contains(region, rows, cols):
    """Whether each (row, col) pixel lies in ``region``; NaN or off-frame is out.

    The one test both places use: 2a on a candidate's peak pixel before
    fitting (sd.detect_frame does the same for the matlab engine), and 2c on
    an event's recorded ``peak_row``/``peak_col`` when it extracts a ROI from
    a whole-field 2a product -- so the two give the same localisations.
    """
    rows = np.asarray(rows, float).ravel()
    cols = np.asarray(cols, float).ravel()
    ok = np.isfinite(rows) & np.isfinite(cols)
    r = np.where(ok, np.round(rows), -1).astype(int)
    c = np.where(ok, np.round(cols), -1).astype(int)
    ok &= (r >= 0) & (r < region.shape[0]) & (c >= 0) & (c < region.shape[1])
    out = np.zeros(len(rows), bool)
    out[ok] = region[r[ok], c[ok]]
    return out


MIN_CHUNK = 150     # below this the re-read of the two margins dominates
PAYLOAD_FRACTION = 0.75  # leave 25% for Python, workers, GUI, and intermediates
# Live-memory scheduling (2026-10-09). The budget above is a number the
# operator types; it says nothing about what the machine has free right now.
# A 5-worker plan inside a 16 GB budget died on its 5th chunk with "Unable to
# allocate 2.11 GiB" because other programs held the memory. So the pool now
# starts a chunk only when the memory free at that moment covers it.
WORKER_OVERHEAD_MB = 300.0   # one worker's interpreter + numpy/scipy, measured ~250
MEMORY_RESERVE_MB = 1024.0   # left to the OS, the GUI and the main process
MEMORY_POLL_S = 2.0          # how often a memory-held queue looks again
MEMORY_SETTLE_S = 20.0       # a chunk this new may not have allocated yet
MEMORY_RETRIES = 6           # MemoryError retries of one chunk with nothing else running
MEMORY_BACKOFF_S = 15.0


def estimated_payload_mb(n_workers: int, chunk: int, frame_shape) -> float:
    """Estimated scientific-array payload for concurrent in-situ workers."""
    frame_mb = float(np.prod(frame_shape)) * 4 / 1e6
    return (max(int(n_workers), 1)
            * (2 * int(chunk) + BKG_BACK + BKG_FWD) * frame_mb)


def available_memory_mb():
    """Memory the OS can hand out right now, in MB (1e6 bytes); None if unknown.

    On Windows the smaller of free physical memory and remaining commit: an
    allocation fails on commit -- the 2.11 GiB one did -- and physical memory
    is what keeps it from paging. Elsewhere psutil's ``available``.
    """
    try:
        if os.name == "nt":
            status = _windows_memory_status()
            if status is None:
                return None
            return min(status.ullAvailPhys, status.ullAvailPageFile) / 1e6
        import psutil
        return psutil.virtual_memory().available / 1e6
    except Exception:                                   # noqa: BLE001
        return None


def physical_memory_mb():
    """Installed physical memory in MB (1e6 bytes); None if unknown."""
    try:
        if os.name == "nt":
            status = _windows_memory_status()
            return None if status is None else status.ullTotalPhys / 1e6
        import psutil
        return psutil.virtual_memory().total / 1e6
    except Exception:                                   # noqa: BLE001
        return None


def _windows_memory_status():
    """GlobalMemoryStatusEx's numbers, or None."""
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    status = _Status()
    status.dwLength = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status


def chunk_cost_mb(chunk: int, frame_shape) -> float:
    """One worker's arrays for one chunk: the estimated_payload_mb of a single worker."""
    return estimated_payload_mb(1, chunk, frame_shape)


def workers_that_fit(available_mb, cost_mb, cap):
    """How many chunks of ``cost_mb`` the free memory holds, in [1, cap]."""
    if available_mb is None:
        return int(cap)
    room = available_mb - MEMORY_RESERVE_MB
    return int(max(1, min(int(cap), room // (cost_mb + WORKER_OVERHEAD_MB))))


def run_adaptive(worker_fn, jobs, max_workers, cost_mb, on_result, *,
                 available=available_memory_mb, executor=None,
                 poll=MEMORY_POLL_S, settle=MEMORY_SETTLE_S,
                 retries=MEMORY_RETRIES, backoff=MEMORY_BACKOFF_S, log=print):
    """Run ``jobs`` at most ``max_workers`` at a time, as many as memory allows.

    Before each start the free memory is read again: a chunk starts only if,
    after what the recently started ones are about to allocate, it still fits
    with ``MEMORY_RESERVE_MB`` to spare. So the pool runs fewer chunks when
    other programs take memory and climbs back to ``max_workers`` when they
    let it go. One chunk always runs -- the planner already checked a single
    chunk fits the budget. A chunk that fails with MemoryError goes back to
    the queue; with nothing else running it waits ``backoff`` seconds before
    the retry, and after ``retries`` such failures the run stops.

    ``on_result(j, result)`` is called in job order, whatever order chunks
    finish in, so per-frame rows reach the progress bar in frame order.
    """
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, wait
    if executor is None:
        executor = ProcessPoolExecutor
    queue = deque(range(len(jobs)))
    running, finished, failures = {}, {}, {}
    next_out = 0
    level = None
    with executor(max_workers=max_workers) as ex:
        while queue or running:
            while queue and len(running) < max_workers:
                if running:
                    free = available()
                    if free is not None:
                        now = time.monotonic()
                        pending_mb = sum(cost_mb + WORKER_OVERHEAD_MB
                                         for _j, t in running.values()
                                         if now - t < settle)
                        if (free - pending_mb - MEMORY_RESERVE_MB
                                < cost_mb + WORKER_OVERHEAD_MB):
                            break
                j = queue.popleft()
                running[ex.submit(worker_fn, jobs[j])] = (j, time.monotonic())
            if queue and len(running) != level:
                if level is not None:
                    free = available()
                    log(f"  内存自适应：并行 {level} → {len(running)}"
                        + (f"（当前可用 {free / 1024:.1f} GB，每块约 "
                           f"{(cost_mb + WORKER_OVERHEAD_MB) / 1024:.1f} GB）"
                           if free is not None else ""), flush=True)
                level = len(running)
            done, _ = wait(list(running), timeout=poll,
                           return_when=FIRST_COMPLETED)
            for future in done:
                j, _t = running.pop(future)
                error = future.exception()
                if isinstance(error, MemoryError):
                    alone = not running
                    failures[j] = failures.get(j, 0) + (1 if alone else 0)
                    if failures[j] > retries:
                        raise MemoryError(
                            f"内存不足：只跑这一块（约 {cost_mb / 1024:.1f} GB）也已"
                            f"连续 {retries} 次申请失败。请关闭其他占内存的程序后"
                            f"用相同参数重跑，已完成的分块会恢复；改小分块帧数或背景窗口"
                            f"也能省内存，但已完成的分块要重算（背景窗口还会改变检测结果）"
                        ) from error
                    log(f"  内存不足：分块 {j + 1} 申请内存失败，放回队列稍后重试"
                        + ("" if running else f"（{backoff:g} 秒后）"), flush=True)
                    queue.appendleft(j)
                    if alone:
                        # nothing of ours will free memory; give the OS and
                        # other programs time before trying again
                        time.sleep(backoff)
                    continue
                if error is not None:
                    raise error
                finished[j] = future.result()
            while next_out in finished:
                on_result(next_out, finished.pop(next_out), len(running))
                next_out += 1


def enforce_resource_budget(n_workers: int, chunk: int, frame_shape,
                            budget_mb: float) -> float:
    """Reject a manual worker/chunk combination that exceeds the total cap."""
    usable = float(budget_mb) * PAYLOAD_FRACTION
    used = estimated_payload_mb(n_workers, chunk, frame_shape)
    if used > usable:
        raise ValueError(
            f"手动设置预计需要 {used / 1024:.1f} GB 科学数组内存，"
            f"超过 {float(budget_mb) / 1024:.1f} GB 总内存上限中可用的 "
            f"{PAYLOAD_FRACTION:.0%}（{usable / 1024:.1f} GB）。"
            "请减少并行进程数或分块帧数，或改用自动分块。")
    return used


def plan_resources(n_frames: int, requested_workers: int, frame_shape,
                   budget_mb: float):
    """Choose worker count and chunk while respecting the total memory cap."""
    if float(budget_mb) <= 0:
        raise ValueError("总内存上限必须大于 0 MB")
    usable = float(budget_mb) * PAYLOAD_FRACTION
    max_useful = max(1, int(np.ceil(max(int(n_frames), 1) / MIN_CHUNK)))
    first = min(max(int(requested_workers), 1), max_useful)
    for workers in range(first, 0, -1):
        chunk, why = auto_chunk(n_frames, workers, frame_shape, usable)
        used = estimated_payload_mb(workers, chunk, frame_shape)
        if used <= usable:
            return (workers, chunk,
                    f"实际进程 {workers}；{why}；总上限 {budget_mb:.0f} MB "
                    f"中科学数组最多使用 {PAYLOAD_FRACTION:.0%}")
    raise ValueError(
        f"即使只用 1 个进程和最小分块 {MIN_CHUNK}，仍无法满足 "
        f"{float(budget_mb):.0f} MB 总内存上限")


def auto_chunk(n_frames: int, n_workers: int, frame_shape, budget_mb: float):
    """Pick a chunk size. Returns (chunk, one-line reason).

    Three pressures, measured on this data (2400 frames, 6 workers):

      * too small and every chunk re-reads both background margins --
        chunk 100 reads 3.0x the frames and took 32 s against 20 s at 150;
      * too large and there are fewer chunks than workers, so cores sit idle --
        chunk 1200 left only 2 chunks for 6 workers, also 32 s;
      * memory is workers x (2*chunk + back + fwd) frames. With the current
        +/-1000-frame background window, 6 workers need ~14 GB even at the
        150-frame floor; chunk 1200 would need ~27 GB.

    Between those, 150-600 was flat at 20-22 s, so the choice is really about
    memory. The 16 GB default therefore selects about 300 frames for a
    512x512 movie with 6 workers. Take the largest chunk that fits the budget,
    capped so every worker still gets at least one chunk.
    """
    frame_mb = float(np.prod(frame_shape)) * 4 / 1e6
    per_frame_cost = 2 * frame_mb * max(n_workers, 1)
    room = (budget_mb - (BKG_BACK + BKG_FWD) * frame_mb * max(n_workers, 1))
    by_mem = int(room / per_frame_cost) if per_frame_cost > 0 else MIN_CHUNK
    by_work = int(np.ceil(n_frames / max(n_workers, 1)))
    chunk = max(MIN_CHUNK, min(by_mem, by_work))
    est = max(n_workers, 1) * (2 * chunk + BKG_BACK + BKG_FWD) * frame_mb / 1024
    if chunk == MIN_CHUNK and est * 1024 > budget_mb:
        # the floor wins over the budget: below it the margin re-reads dominate,
        # so say the budget cannot be met rather than quietly exceeding it
        why = (f"已到下限 {MIN_CHUNK}，预计占用 {est:.1f} GB "
               f"已超出 {budget_mb:.0f} MB 上限 —— 减少并行进程数才降得下来")
    elif by_mem < by_work:
        why = f"受 {budget_mb:.0f} MB 内存上限约束，预计占用 {est:.1f} GB"
    else:
        why = f"每个进程恰好一块，预计占用 {est:.1f} GB"
    return chunk, why


def run(dataset: str, k: float, start: int, stop: int, **kwargs):
    """Detect in ``[start, stop)`` at one threshold. Returns (events, info).

    A thin wrapper over :func:`run_multi`, kept because every existing caller
    and test passes a single threshold.
    """
    return run_multi(dataset, [k], start, stop, **kwargs)[float(k)]


def run_multi(dataset: str, thresholds, start: int, stop: int,
              n_workers: int = None, chunk: int = None, mask_sz: int = None,
              pixel_nm: float = None, mode: str = None, fit_method: str = None,
              quiet: bool = False, seg_sz="cfg", bkg_mode: str = None,
              progress=None, checkpoint_key=None, checkpoint_root=None,
              region=None):
    """Detect in ``[start, stop)`` at several thresholds in one pass.

    Returns ``{threshold: (events, info)}``. Each chunk is read and background
    subtracted once and then fitted at every threshold, the way
    ``s1_v9_iQpalm.m`` loops ``th_all`` inside its segment loop.

    Anything left as None comes from the config, so a caller that does not spell
    out mask_sz/mode still honours whatever the GUI wrote -- these used to be
    hardcoded here, which silently overrode the panel. ``region`` is a boolean
    analysis mask (s1's create_mask ROIs); None analyses the whole field.
    """
    thresholds = [float(k) for k in dict.fromkeys(float(t) for t in thresholds)]
    if not thresholds:
        raise ValueError("至少要给一个检测阈值")
    if n_workers is None:
        n_workers = int(cfg.get("workers"))
    if mask_sz is None:
        mask_sz = int(cfg.get("mask_sz"))
    if pixel_nm is None:
        pixel_nm = float(cfg.get("pixel_nm"))
    if mode is None:
        mode = cfg.get("mode")
    if fit_method is None:
        fit_method = cfg.get("fit_method")
    if seg_sz == "cfg":     # None is a meaningful value here, so use a sentinel
        seg_sz = ((int(cfg.get("seg_row")), int(cfg.get("seg_col")))
                  if cfg.get("use_seg") else None)
    if bkg_mode is None:
        bkg_mode = cfg.get("bkg_mode")
    folder = store.dataset_path(dataset)
    # resolve here, not in the caller: stop=-1 has to mean "this movie's last
    # frame", and the two datasets are not the same length
    _src0 = sio.open_source(folder)
    n_frames_total, src_shape = len(_src0), _src0.shape[1:]
    req_start, req_stop = start, stop
    start, stop = sio.frame_range(n_frames_total, start, stop)
    if bkg_mode == "insitu":
        # every analysed frame needs BKG_BACK frames before it and BKG_FWD
        # after, so the first and last margins cannot be analysed. mv_splitting.m
        # does the same thing by ending at num_frame_read - num_frame_bkg(2).
        lo_ok, hi_ok = BKG_BACK, n_frames_total - BKG_FWD
        if start < lo_ok or stop > hi_ok:
            if hi_ok - lo_ok < 2:
                raise ValueError(
                    f"{dataset}: 只有 {n_frames_total} 帧，扣掉前 {BKG_BACK} / "
                    f"后 {BKG_FWD} 帧的背景窗口后没有可分析的帧")
            start, stop = max(start, lo_ok), min(stop, hi_ok)
            if not quiet:
                print(f"  {dataset}: 为留出前 {BKG_BACK} / 后 {BKG_FWD} 帧的"
                      f"背景窗口，分析范围收到 {start}-{stop-1}", flush=True)
    if not quiet and (req_stop != stop or req_start != start):
        print(f"  {dataset}: 共 {n_frames_total} 帧，实际分析 {start}-{stop-1}"
              + ("（stop=-1 → 到最后）" if req_stop <= 0 else ""), flush=True)
    if stop <= start:
        raise ValueError(f"{dataset}: 帧范围为空 ({start}, {stop})")
    budget_mb = float(cfg.get("mem_budget_mb"))
    if chunk is None:
        n_workers, chunk, why = plan_resources(
            stop - start, n_workers, src_shape, budget_mb)
        if not quiet:
            print(f"  自动资源规划: 分块帧数 {chunk}（{why}）", flush=True)
    free_mb = available_memory_mb()
    if not quiet and n_workers > 1:
        # the budget caps the pool; what is free now decides how many of
        # those start, and the pool follows it up and down while running
        fit = workers_that_fit(free_mb, chunk_cost_mb(chunk, src_shape),
                               n_workers)
        print(f"  内存自适应：上限允许 {n_workers} 个进程"
              + (f"，当前可用 {free_mb / 1024:.1f} GB → 先开 {fit} 个，"
                 f"运行中随可用内存增减" if free_mb is not None
                 else "，读不到当前可用内存，按上限运行"), flush=True)
    else:
        used = enforce_resource_budget(n_workers, chunk, src_shape, budget_mb)
        if not quiet:
            print(f"  手动资源设置: 实际进程 {n_workers}，分块帧数 {chunk}，"
                  f"预计科学数组 {used / 1024:.1f} GB", flush=True)
    bounds = [(lo, min(lo + chunk, stop)) for lo in range(start, stop, chunk)]

    # the static reference is built once here, not once per worker: every worker
    # would otherwise re-read the same 1000 frames
    ref = None
    if bkg_mode in ("first", "last"):
        src = sio.open_source(folder)
        rng = sio.reference_range(len(src), bkg_mode, int(cfg.get("bkg_ref_n")))
        ref = sio.static_background(src, *rng)
        if not quiet:
            print(f"  背景参考: {bkg_mode} {rng[1]-rng[0]} 帧 "
                  f"(第 {rng[0]}-{rng[1]-1} 帧), 均值 {ref.mean():.1f}", flush=True)

    th_mode, th_abs = cfg.get("th_mode"), float(cfg.get("th_abs"))
    if not quiet and th_mode == "abs":
        print(f"  阈值方式: 固定计数 mean + {th_abs:g}（k 不生效）", flush=True)
    engine = str(cfg.get("engine", "matlab"))
    if engine == "thunderstorm":
        # Every ts_* key, not a hand-picked six. Naming six here was the real
        # reason the panel's other 27 fields did nothing in a run: moving the
        # key->parameter mapping into the builders (V3.0) was pointless while
        # the dict handed to them had already been truncated upstream, because
        # the builders fall back to the factory defaults for whatever is
        # missing. The threshold formula, every filter parameter, connectivity,
        # the whole crowded-field group, the camera and ts_input all arrived
        # absent -- while still counting towards DETECTION_INPUTS, so changing
        # them invalidated checkpoints without changing any number.
        ts_cfg = _ts_config_for_run()
        # per-dataset formula (dataset_ts_threshold), mirroring dataset_k.
        # The k list still labels the products; for the TS engine the formula
        # is the threshold, so that is what a per-dataset override must set.
        _ts_override = cfg.ts_threshold_for_dataset(dataset)
        if _ts_override:
            ts_cfg = dict(ts_cfg)
            ts_cfg["ts_threshold"] = _ts_override
        _w_order, _w_scale = cfg.ts_wavelet_for_dataset(dataset)
        if _w_order is not None or _w_scale is not None:
            ts_cfg = dict(ts_cfg)
            if _w_order is not None:
                ts_cfg["ts_wavelet_order"] = _w_order
            if _w_scale is not None:
                ts_cfg["ts_wavelet_scale"] = _w_scale
            if ts_cfg.get("ts_filter", "compound_wavelet") != "compound_wavelet":
                print("  ⚠ 按样品小波阶/尺度已设，但滤波器不是 Compound wavelet，"
                      "覆盖不生效", flush=True)
        # per-tile threshold (the 分块 local-threshold extension): the TS
        # formula's statistic is evaluated per seg tile. The plugin has no
        # such option, so this is a SAFI extension behind the same use_seg
        # toggle the matlab engine reads.
        if cfg.get("use_seg"):
            ts_cfg = dict(ts_cfg)
            ts_cfg["use_seg"] = True
            ts_cfg["seg_row"] = int(cfg.get("seg_row", 10))
            ts_cfg["seg_col"] = int(cfg.get("seg_col", 50))
        pixel_nm = float(cfg.get("pixel_nm"))
        if not quiet:
            print(f"  定位引擎: ThunderSTORM v1.3（{ts_cfg['ts_filter']} / "
                  f"{ts_cfg['ts_detector']} / {ts_cfg['ts_estimator']}）"
                  + (f"  阈值公式（按样品）: {_ts_override}"
                     if _ts_override else "")
                  + (f"  分块阈值 {ts_cfg.get('seg_row', 10)}×"
                     f"{ts_cfg.get('seg_col', 50)}（SAFI 扩展，插件无此参数）"
                     if cfg.get("use_seg") else ""), flush=True)
        jobs = [(folder, lo, hi, tuple(thresholds), bkg_mode, ref,
                 ts_cfg, pixel_nm, region) for lo, hi in bounds]
        worker_fn = _ts_worker
    else:
        jobs = [(folder, lo, hi, tuple(thresholds), mask_sz, pixel_nm, mode,
                 fit_method, seg_sz, bkg_mode, ref, th_mode, th_abs, region)
                for lo, hi in bounds]
        worker_fn = _worker
    tag = _threshold_tag(thresholds)

    results = [None] * len(jobs)
    pending = []
    recovered = 0
    if checkpoint_key and checkpoint_root:
        for i, ((lo, hi), job) in enumerate(zip(bounds, jobs)):
            # the set, not one member: a checkpoint holds every threshold's
            # rows, so reusing it for a different set would drop or invent one
            identity = {"run_key": str(checkpoint_key), "dataset": str(dataset),
                        "thresholds": [float(t) for t in thresholds],
                        "lo": int(lo), "hi": int(hi)}
            path = _checkpoint_path(checkpoint_root, checkpoint_key, dataset,
                                    tag, lo, hi)
            cached = _load_checkpoint(path, identity)
            if cached is None:
                pending.append((i, job, path, identity))
            else:
                results[i] = cached
                recovered += 1
        if recovered and not quiet:
            print(f"  已恢复 {recovered}/{len(jobs)} 个完成分块，只计算剩余部分", flush=True)
    else:
        pending = [(i, job, None, None) for i, job in enumerate(jobs)]

    t0 = time.time()
    if progress and recovered:
        progress(recovered, len(jobs), bounds[recovered - 1], np.empty((0, 7)), 0.0, 0.0)

    # The TS engine used to be pinned to the main process, on the grounds that
    # Windows spawn children "cannot reliably re-import" safi_thunderstorm.
    # Measured: they can -- four spawned workers imported it and returned
    # results identical to the serial run. Meanwhile the panel was reporting
    # the 5 workers the memory planner had budgeted for while one process did
    # all the work, and 83% of that work is the per-candidate fit, so the
    # engine was about five times slower than it needed to be. Both engines
    # now go through the pool; n_workers == 1 keeps the serial path for
    # anything that needs it.
    if n_workers <= 1:
        for j, item in enumerate(pending):
            i, _job, path, identity = item
            result = worker_fn(_job)
            results[i] = result
            if path:
                _save_checkpoint(path, identity, result)
            arr, n_raw, bk, nf = result[thresholds[0]]
            if progress:
                el = time.time() - t0
                completed = recovered + j + 1
                # bk and the ETA used to be stubbed out here -- an empty
                # (0, 7) array and a hardcoded 0.0 -- so the panel reported
                # "candidates 0, passed 0, ETA 0.0s" for every chunk however
                # many molecules the engine had actually found.
                done = j + 1
                eta = el / max(done, 1) * (len(pending) - done)
                progress(completed, len(jobs), bounds[i], bk, el, eta)
        seconds = time.time() - t0
    else:
        cost_mb = chunk_cost_mb(chunk, src_shape)
        state = {"done": 0}

        def on_result(j, result, n_running):
            i, _job, path, identity = pending[j]
            results[i] = result
            if path:
                _save_checkpoint(path, identity, result)
            # the progress bar shows one threshold's counts; the first is
            # the one the operator is usually watching
            arr, n_raw, bk, nf = result[thresholds[0]]
            state["done"] += 1
            if progress:
                el = time.time() - t0
                done = state["done"]
                # batches at the current parallelism: chunks finish together,
                # so counting chunks would have the first batch predict a
                # serial run
                level = max(n_running + 1, 1)
                done_b = int(np.ceil(done / level))
                left_b = int(np.ceil((len(pending) - done) / level))
                eta = el / max(done_b, 1) * left_b
                progress(recovered + done, len(jobs), bounds[i], bk, el, eta)

        run_adaptive(worker_fn, [item[1] for item in pending], n_workers,
                     cost_mb, on_result,
                     log=(lambda *a, **k: None) if quiet else print)
        seconds = time.time() - t0
    out = {}
    for k in thresholds:
        parts, raw, bks, n_frames = [], 0, [], 0
        for chunk_result in results:
            arr, n_raw, bk, nf = chunk_result[k]
            parts.append(arr)
            raw += n_raw
            n_frames += nf
            if len(bk):
                bks.append(bk)

        events = np.vstack(parts) if parts else np.empty((0, len(sd.COLUMNS)))
        if len(events):
            events = events[np.argsort(events[:, sd.COL["frame"]])]
        info = {
            "dataset": dataset, "k": k, "frames": n_frames,
            "start": start, "stop": stop, "n_frames_total": n_frames_total,
            "workers": n_workers, "chunk": chunk,
            "raw_candidates": raw,
            # one shared pass, so the wall clock is not divisible per threshold
            "seconds": seconds, "thresholds": list(thresholds),
            # [frame, candidates, fitted, passed, threshold, mean, std] per frame
            "bkstats": np.vstack(bks) if bks else np.empty((0, 7)),
        }
        if not quiet:
            keep = sd.apply_filter(events)
            print(f"  {dataset} k={k:g}: {n_frames} frames, "
                  f"{raw} raw candidates ({raw/max(n_frames,1):.2f}/frame), "
                  f"{len(events)} fitted, {keep.sum()} pass "
                  f"({keep.sum()/max(n_frames,1):.2f}/frame)", flush=True)
        out[k] = (events, info)
    return out
