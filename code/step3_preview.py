"""2c preview: refilter one 2a product while its parameters are edited.

The 事件筛选 page's preview window starts this when it opens and kills it
when it closes; in between it answers one request per edit. Requests are
JSON lines on stdin, replies JSON lines on stdout:

  -> {"event": "config", "values": {...}}   the panel's settings, first
  <- {"event": "ready", "datasets": {"rz50": {"thresholds": [6.2]}}}
  -> {"id": 4, "dataset": "rz50", "k": 6.2, "row": -1, "dpi": 144,
      "density": false, "values": {"use_sigma": true, "sigma_max": 1000.0, ...}}
  <- {"id": 4, "event": "status", "text": "..."}
  <- {"id": 4, "event": "result", "ok": true, "fig1": <PNG, base64>,
      "fig2": <PNG, base64>, "fig2_density": <PNG, base64> | null, "stats": {...}}

The events and the figures come from the code 2c itself runs -- load_fitted,
filter_events, filter_pass, nine_panel_figure, fig2_overlay,
safi_fig2_density -- so the picture is the one 2c would save with these
values. The density Fig.2 costs about a second, so it is drawn only when the
request asks for it ("density", default true); otherwise it comes back null,
not "" (which means: no picture, e.g. an unusable mask). Nothing is written:
no product, no MATLAB export, no mask. A dataset without a mask (chosen on
the data page, or mask.tif / .tiff / .png in its folder) gets its Fig.2 over
a blank field and a note, as 2c draws it when the operator goes without one
(D-039); one whose mask cannot be used gets no Fig.2 and the reason, as 2c
would refuse it. Between requests the worker keeps the
loaded 2a product and its burst linking: loading and linking rz50's 1.5 M
detections takes about 20 s, refiltering after that a fraction of a second
and the two figures a few.

The settings come over stdin rather than in a file: a file beside the
program could be rewritten by a second panel between one window writing it
and its worker reading it. They arrive before the pipeline is imported,
because step3_events and safi_detect copy some (frame range, pixel size,
figure bins) when they are. SAFI_CONFIG, when set, is read first and the
config message is applied on top of it.

``row`` indexes the sgm_flt rows in ``values`` (-1, the last, is the pass
saved under the canonical name). Everything the pipeline modules print goes
to stderr; stdout carries the replies only.

``"live": true`` (the window since D-055) asks for the figures themselves:
each field is then a base64 .pyzw archive (safi_live_figure) at the dpi 1c
saves that figure with, which the window draws on a zoomable canvas. A figure
that cannot be sent that way comes as a PNG; the window tells them apart.

The image analysis workbench (D-065) asks for three more, all read-only:
``view`` (the pass's events as points by category -- flt_new, passed but
not in flt_new, rejected -- each range control's distribution, the ROI
outlines, the numbers, and on request the reference image and 1c's density
grid as pictures), ``frame`` (one raw frame at fixed grey levels) and
``pick`` (the event nearest a point, among the categories shown).

With ``sample_mode`` on (D-058/D-059) both Fig.2s outline the region near
the sample of the dataset's mask -- found by 1c's own code and kept between
requests. ``keep`` keeps only its events; ``highlight`` keeps them all and
picks those out on Fig.2. ``stats["near_sample"]`` says where flt_new lies
without the rule (near the sample and off it) and how the alignment check
came out.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import traceback

CHANNEL = sys.stdout
sys.stdout = sys.stderr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import safi_config as cfg  # noqa: E402

# imported by load_pipeline(), once the settings are in
sd = safi_figures = store = s3 = plt = density = live_figure = sample_mask = None
C = {}

#: the 1a product being previewed, whole field, at most one (rz50's is
#: ~300 MB in memory); and the pass input cut from it for the current ROIs.
#: Trying another ROI does not read the product again (D-057)
_base = {}
_cache = {}
#: the near-sample region of the last mask and settings asked for (D-059)
_samples = {}


def load_pipeline():
    global sd, safi_figures, store, s3, plt, density, live_figure, sample_mask, C
    import safi_detect as sd
    import safi_figures
    import safi_store as store
    import step3_events as s3
    import safi_fig2_density as density
    import safi_live_figure as live_figure
    import safi_sample_mask as sample_mask
    import matplotlib.pyplot as plt
    C = sd.COL


def send(message):
    CHANNEL.write(json.dumps(message, ensure_ascii=True) + "\n")
    CHANNEL.flush()


def png_base64(fig, dpi):
    safi_figures.apply_arial(fig)      # what save_figure does before saving
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, metadata={"Software": "SAFI"})
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def figure_base64(fig, dpi, live):
    """The figure as the window shows it: itself as a .pyzw (live) or a PNG."""
    if live:
        safi_figures.apply_arial(fig)
        try:
            data = live_figure.pyzw_bytes(fig, dpi=dpi)
        except Exception as exc:                  # noqa: BLE001
            print(f"可缩放的图做不出来，改发 PNG：{type(exc).__name__}: {exc}",
                  flush=True)
        else:
            plt.close(fig)
            return base64.b64encode(data).decode("ascii")
    return png_base64(fig, dpi)


def available():
    """The 2a thresholds of each configured dataset, as 2c would find them."""
    out = {}
    for ds in cfg.get("datasets") or []:
        try:
            thresholds, _variant = s3.filter_sources(ds)
            out[ds] = {"thresholds": thresholds}
        except Exception as exc:                  # noqa: BLE001
            out[ds] = {"thresholds": [], "error": str(exc)}
    return out


def loaded(ds, k, status):
    """The 1a product of (ds, k) as read from disk, with what every ROI shares.

    Read as the whole field when 1a ran on it, so any ROI can then be cut
    from memory; a product 1a detected inside its own ROIs is read for those
    (``detected_in``), the only ROIs it can show.
    """
    key = (ds, float(k), bool(cfg.get("use_drift")))
    if key in _base:
        return _base[key]
    _base.clear()
    _cache.clear()
    status(f"载入 {ds} 的 1a 定位结果 th{k:g}…")
    movie = store.movie_id(ds)
    folder = store.dataset_path(ds)
    thresholds, variant = s3.filter_sources(ds)
    if not any(abs(float(k) - have) < 1e-9 for have in thresholds):
        raise ValueError(f"{ds}: 1a 没有 th{k:g} 的定位产物（现有 "
                         + "、".join(f"th{x:g}" for x in thresholds) + "）")
    try:
        saved, stamp, _region = s3.load_fitted(ds, float(k), movie, folder,
                                               variant, rois=None)
        detected_in = None
    except ValueError:
        # 1a detected inside its ROIs: those, or the reason they cannot be
        saved, stamp, _region = s3.load_fitted(ds, float(k), movie, folder,
                                               variant)
        detected_in = s3._rois_text(cfg.analysis_rois_for_dataset(ds))
    drift = drift_lo = None
    if cfg.get("use_drift"):
        drift, drift_lo, _members = s3.load_drift_table(
            ds, movie, (int(saved["start"]), int(saved["stop"])))
    has_mask = False
    if not store.reference_image(ds)[1]:
        # what 2c draws when the operator goes without a mask (D-039)
        reference = s3.blank_reference(folder)
        mask_note = (f"{ds}：没有光学参考图（mask），图 2 画在空白底上；"
                     "运行 1c 时会先提示，可选择不用 mask")
    else:
        try:
            mask_path, _how = s3.reference_image(ds)
            reference, _hash = s3.load_reference_image(mask_path, folder)
            mask_note = ""
            has_mask = True
        except ValueError as exc:    # no Fig.2, and 2c would refuse the same way
            reference, mask_note = None, str(exc)
    # which file the numbers come from (D-064): name:size as 1c records it,
    # plus the folder and the time it was written
    name = str(stamp).split(":")[0]
    path = os.path.join(folder, name)
    source = {"dataset": ds, "k": float(k), "product": str(stamp), "folder": folder,
              "modified": (time.strftime("%Y-%m-%d %H:%M:%S",
                                         time.localtime(os.path.getmtime(path)))
                           if os.path.isfile(path) else None)}
    base = {"saved": saved, "detected_in": detected_in, "movie": movie, "source": source,
            "folder": folder, "drift": drift, "drift_lo": drift_lo,
            "reference": reference, "mask_note": mask_note, "has_mask": has_mask,
            "n_frames": int(movie["n_frames"]),
            "shape": tuple(movie.get("shape") or s3.sio.open_source(folder).shape)}
    _base[key] = base
    return base


def prepared(ds, k, status):
    """1c's input for (ds, k) under the current ROIs, cut from loaded()."""
    rois = cfg.analysis_rois_for_dataset(ds)
    base = loaded(ds, k, status)
    key = (ds, float(k), s3._rois_text(rois), bool(cfg.get("use_drift")))
    if key in _cache:
        return _cache[key]
    _cache.clear()
    saved = base["saved"]
    height, width = int(base["shape"][-2]), int(base["shape"][-1])
    area_px = height * width
    if base["detected_in"] is not None:
        if s3._rois_text(rois) != base["detected_in"]:
            raise ValueError(f"{ds}: 1a 是在 ROI 内检测的，预览只能看那组 ROI；"
                             "用全图跑 1a 之后，可以在预览里试任意 ROI")
        if rois:
            area_px = int(sd.analysis_region(base["shape"], rois).sum())
    elif rois:
        # the rule 1c cuts a ROI by, from memory (step3_events.extract_rois)
        saved, region, _kept, _total = s3.extract_rois(
            saved, base["movie"], base["folder"], rois)
        area_px = int(region.sum())
    ev, info = s3.filter_events(saved, base["drift"], base["drift_lo"])
    item = {"ev": ev, "info": info, "n_frames": base["n_frames"],
            "reference": base["reference"], "mask_note": base["mask_note"],
            "has_mask": base["has_mask"],
            "rois": rois, "drift": base["drift"] is not None,
            "roi_source": saved["roi_source"], "linking": {}, "area_px": area_px,
            "source": base["source"]}
    _cache[key] = item
    return item


def sample_near(ds, item, status):
    """The near-sample region 1c would use for this pass (D-059), cached.

    Found in the same mask 1c reads, by the same code (step3_events.
    sample_region); no mask, or one with no sample in it, is refused as 1c
    refuses it.
    """
    if not item["has_mask"]:
        raise ValueError(
            item["mask_note"] if item["reference"] is None else
            f"{ds}：没有 mask，找不到样品。「样品附近的事件」要用 mask："
            "请在数据页给它选一张，或改回「不区分」")
    key = (ds, s3._rois_text(item["rois"]), float(cfg.get("sample_near_nm")),
           float(cfg.get("sample_k_mad")), float(sd.PIXEL_NM))
    if key not in _samples:
        _samples.clear()
        status("在 mask 里找样品…")
        try:
            _samples[key] = s3.sample_region(item["reference"], item["rois"])
        except ValueError as exc:
            raise ValueError(f"{ds}: {exc}") from None
    return _samples[key]


def filtered(request, status):
    """One 1c pass of ``request`` (dataset, k, row, values): the events, the
    keep mask, the reasons, flt_new and the near-sample numbers. Shared by
    the picture (render) and the numbers-only requests (evaluate, D-063)."""
    values = dict(request.get("values") or {})
    cfg.update(values)
    # module-level copies, read once at import by the run itself
    if "step_size1" in values:
        s3.STEP_SIZE1 = float(values["step_size1"])
    if "step_pixel_size" in values:
        s3.STEP_PX = float(values["step_pixel_size"])
    ds, k = str(request["dataset"]), float(request["k"])
    item = prepared(ds, k, status)
    ev, info = item["ev"], item["info"]

    rows = cfg.parse_sgm_flt()
    row = None
    if rows:
        index = int(request.get("row", -1))
        if not -len(rows) <= index < len(rows):
            raise ValueError(f"sgm_flt 只有 {len(rows)} 行，没有第 {index + 1} 行")
        row = rows[index]
    delta = float(cfg.get("delta_nm"))
    linking = item["linking"].get(delta)
    # a linking over events with same-position twins is never reused
    relink = linking is None or not linking.get("reusable")
    if relink:
        status(f"连接 burst（Δ = {delta:g} nm，{len(ev)} 条定位）…")
    mode = s3.sample_mode()
    near = None if mode == "off" else sample_near(ds, item, status)
    kept_only = near is not None and mode == "keep"
    t = time.perf_counter()
    keep, why, selection = s3.filter_pass(
        ev, row, linking, cfg.exp_time_for(ds),
        near=near["region"] if kept_only else None)
    item["linking"] = {delta: selection}
    near_stats = None
    if near is not None:
        # where the events lie without the rule, and the alignment check
        numbers, scan = s3.near_sample_numbers(ev, why, selection, near,
                                            cfg.exp_time_for(ds))
        near_stats = {"mode": mode, "objects": len(near["pieces"]),
                      "near_nm": near["distance_nm"],
                      "near_px": near["distance_px"], "share": near["share"],
                      **numbers, "alignment": sample_mask.scan_summary(scan)}
    return {"ds": ds, "k": k, "item": item, "ev": ev, "info": info, "row": row,
            "relink": relink, "near": near, "kept_only": kept_only, "keep": keep,
            "why": why, "selection": selection, "near_stats": near_stats,
            "t_filter": time.perf_counter() - t}


def render(request, status):
    clock = time.perf_counter()
    f = filtered(request, status)
    ds, k, item, ev, info, row = f["ds"], f["k"], f["item"], f["ev"], f["info"], f["row"]
    relink, near, kept_only = f["relink"], f["near"], f["kept_only"]
    keep, why, selection = f["keep"], f["why"], f["selection"]
    near_stats, t_filter = f["near_stats"], f["t_filter"]
    outline = None if near is None else near["outline"]
    near_px = None if near is None else s3.kept_region(near)
    highlight = near_px if near is not None and not kept_only else None
    chosen = ev[selection["index"]]
    sigma_lo = float(cfg.get("sigma_min")) if row is None else float(row[0])
    live = bool(request.get("live"))
    # a live figure carries the dpi 1c saves it with: 「另存」 draws at that
    dpi = float(s3._FIG1_DPI if live else (request.get("dpi") or s3._FIG1_DPI))

    fig1 = ""
    t = time.perf_counter()
    if len(chosen):
        status(f"绘制图 1（{len(chosen)} 个 flt_new 事件）…")
        fig1 = figure_base64(s3.nine_panel_figure(
            chosen, sigma_lo=sigma_lo, start=info["start"],
            n_frames=item["n_frames"]), dpi, live)
    t_fig1 = time.perf_counter() - t
    t = time.perf_counter()
    # flt_new's columns 1 and 2, as 2c's Fig.2 reads them from the export
    fig2 = ""
    if item["reference"] is not None:
        status("绘制图 2…")
        fig2 = figure_base64(s3.fig2_overlay(
            item["reference"], chosen[:, C["col"]] + 1.0,
            chosen[:, C["row"]] + 1.0, item["rois"], outline=outline,
            highlight=highlight), dpi, live)
    t_fig2 = time.perf_counter() - t
    t = time.perf_counter()
    fig2_density = None                  # not asked for
    if request.get("density", True):
        fig2_density = ""
        if item["reference"] is not None:
            status("绘制图 2 密度版…")
            # labelled as 2c labels it, so the two pictures are the same
            fig, _sites = density.figure(
                item["reference"], chosen[:, C["col"]] + 1.0,
                chosen[:, C["row"]] + 1.0, sd.PIXEL_NM, item["rois"],
                label=f"{ds} · sgm{sigma_lo:g}_th{k:g}",
                brightness=float(cfg.get("fig2_mask_brightness")),
                contrast=float(cfg.get("fig2_mask_contrast")), outline=outline,
                region=s3.site_region(np.asarray(item["reference"]).shape[:2],
                                      item["rois"], near_px if kept_only else None),
                dim=highlight)
            fig2_density = figure_base64(fig, density.DPI if live else dpi, live)
    t_density = time.perf_counter() - t

    g = ev[keep]
    # the pixels the pass covers -- the ROIs' as 1c cuts them, else the frame;
    # keeping only the events near the sample, the part of those near it
    area_um2 = item["area_px"] * (sd.PIXEL_NM / 1000.0) ** 2
    if kept_only:
        area_um2 = near_stats["near_area_um2"]
    stats = {
        "area_um2": area_um2,
        "density": (len(chosen) / area_um2) if area_um2 > 0 else None,
        "fitted": int(len(ev)), "passed": int(keep.sum()),
        "flt_new": int(len(chosen)), "frames": int(info["frames"]),
        "per_frame": float(keep.sum() / max(info["frames"], 1)),
        "sigma_x": float(np.median(g[:, C["sigma_x_nm"]])) if len(g) else None,
        "err_x": float(np.median(g[:, C["err_x_nm"]])) if len(g) else None,
        "tally": [list(t) for t in sd.reason_tally(why, keep)],
        "sigma_lo": ([float(row[0]), float(row[1])] if row is not None
                     else [sigma_lo, sigma_lo]),
        "sigma_hi": float(cfg.get("sigma_max")),
        "drift": item["drift"], "roi_source": item["roi_source"],
        "mask_note": item["mask_note"], "linked": relink,
        "near_sample": near_stats,
        "seconds": {"filter": t_filter, "fig1": t_fig1, "fig2": t_fig2,
                    "fig2_density": t_density, "total": time.perf_counter() - clock},
    }
    return fig1, fig2, fig2_density, stats


# ------------------------------------------------- numbers only (D-063)
#: the time series in the A/B figure: flt_new per stretch of frames
SERIES_BINS = 100
#: two detections are one molecule across thresholds when in the same frame
#: and this close (pixels); the same threshold compares the very rows
MATCH_PX = 0.5


def metrics(f):
    """The numbers of one pass a comparison or a sweep reports."""
    ev, keep, info, item = f["ev"], f["keep"], f["info"], f["item"]
    chosen = ev[f["selection"]["index"]]
    g = ev[keep]
    frames = max(int(info["frames"]), 1)
    exposure = float(cfg.exp_time_for(f["ds"]))
    area_um2 = item["area_px"] * (sd.PIXEL_NM / 1000.0) ** 2
    if f["kept_only"]:
        area_um2 = f["near_stats"]["near_area_um2"]

    def median(column, rows):
        return float(np.median(rows[:, C[column]])) if len(rows) else None

    out = {
        "k": f["k"], "fitted": int(len(ev)), "passed": int(keep.sum()),
        "pass_share": float(keep.sum() / len(ev)) if len(ev) else None,
        "flt_new": int(len(chosen)), "frames": int(info["frames"]),
        "per_frame": float(len(chosen) / frames),
        "area_um2": float(area_um2),
        "density": float(len(chosen) / area_um2) if area_um2 > 0 else None,
        # events per µm² per second: what a background comparison reads
        "rate": (float(len(chosen) / area_um2 / (frames * exposure))
                 if area_um2 > 0 and exposure > 0 else None),
        "sigma_x": median("sigma_x_nm", g), "err_x": median("err_x_nm", g),
        "intensity": median("intensity", chosen),
        "tally": [list(t) for t in sd.reason_tally(f["why"], keep)],
        "source": f["item"].get("source"),
    }
    ns = f["near_stats"]
    if ns:
        out["near_sample"] = {key: ns.get(key) for key in
                              ("mode", "near_nm", "near", "off", "near_density",
                               "off_density", "ratio")}
    return out


def match(a_rows, b_rows, same_product):
    """flt_new of A against B: (both, only_a, only_b) as index arrays into each."""
    if same_product:
        a, b = np.asarray(a_rows["index"]), np.asarray(b_rows["index"])
        both = np.intersect1d(a, b)
        return (np.isin(a, both), np.isin(b, both))
    ev_a, ev_b = a_rows["events"], b_rows["events"]
    in_a = np.zeros(len(ev_a), bool)
    in_b = np.zeros(len(ev_b), bool)
    order_b = np.argsort(ev_b[:, C["frame"]], kind="stable")
    frames_b = ev_b[order_b, C["frame"]]
    for i, row in enumerate(ev_a):
        lo, hi = np.searchsorted(frames_b, [row[C["frame"]], row[C["frame"]] + 0.5])
        if lo == hi:
            continue
        cand = order_b[lo:hi]
        d = np.hypot(ev_b[cand, C["row"]] - row[C["row"]],
                     ev_b[cand, C["col"]] - row[C["col"]])
        j = int(np.argmin(d))
        if d[j] <= MATCH_PX and not in_b[cand[j]]:
            in_a[i] = True
            in_b[cand[j]] = True
    return in_a, in_b


def series(events, start, frames):
    edges = np.linspace(start, start + max(frames, 1), SERIES_BINS + 1)
    counts, _ = np.histogram(events[:, C["frame"]], bins=edges)
    return edges, counts


def pair_figure(runs, item, flags, dpi):
    """Where A and B differ (left) and their flt_new over time (right)."""
    from matplotlib.figure import Figure
    (la, ea, _ma, fa), (lb, eb, _mb, fb) = runs
    fig = Figure(figsize=(10.5, 4.6))
    ax, ts = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    reference = item.get("reference")
    if reference is not None:
        ax.imshow(np.asarray(reference), cmap="gray", origin="upper")
    common = ea[flags[0]]
    ax.scatter(common[:, C["col"]], common[:, C["row"]], s=4, c="#9ca3af",
               label=f"both {len(common):,}", linewidths=0)
    for rows, mask, colour, marker, name in ((ea, ~flags[0], "#d62728", "x", la),
                                             (eb, ~flags[1], "#1f77b4", "+", lb)):
        only = rows[mask]
        ax.scatter(only[:, C["col"]], only[:, C["row"]], s=10, c=colour,
                   marker=marker, linewidths=0.8, label=f"only {name} {len(only):,}")
    if reference is None:
        ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title("flt_new events", fontsize=9)
    ax.legend(fontsize=7, loc="upper right", markerscale=1.5)
    ax.tick_params(labelsize=7)
    for rows, info, colour, name in ((ea, fa, "#d62728", la), (eb, fb, "#1f77b4", lb)):
        edges, counts = series(rows, info["start"], info["frames"])
        ts.step(edges[:-1], counts, where="post", color=colour, lw=1, label=name)
    ts.set_xlabel("Frame", fontsize=8)
    ts.set_ylabel(f"flt_new per {max(fa['frames'] // SERIES_BINS, 1)} frames", fontsize=8)
    ts.set_title("flt_new over time", fontsize=9)
    ts.legend(fontsize=7)
    ts.tick_params(labelsize=7)
    fig.tight_layout()
    safi_figures.apply_arial(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, metadata={"Software": "SAFI"})
    return base64.b64encode(buf.getvalue()).decode("ascii")


#: the curves a sweep draws, by the metric key, with their captions
SWEEP_CURVES = (("flt_new", "flt_new events"), ("rate", "Event rate (µm$^{-2}$ s$^{-1}$)"),
                ("err_x", "Median localization error (nm)"), ("sigma_x", "Median σx (nm)"))


def sweep_figure(parameter, values, results, dpi):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8.4, 5.4))
    axes = fig.subplots(2, 2).ravel()
    for ax, (key, caption) in zip(axes, SWEEP_CURVES):
        y = [r.get(key) if r else None for r in results]
        pts = [(v, yy) for v, yy in zip(values, y) if yy is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="#2563eb",
                    lw=1.2, ms=4)
        ax.set_title(caption, fontsize=9)
        ax.set_xlabel(parameter, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    safi_figures.apply_arial(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, metadata={"Software": "SAFI"})
    return base64.b64encode(buf.getvalue()).decode("ascii")


def evaluate(request, status):
    """Numbers, not pictures (D-063): each of ``runs`` -- {"label", "k",
    "values"} -- filtered on the same dataset and region as 1c would. Two
    runs ("pair") are also matched event by event; a sweep ("parameter")
    draws each metric against the swept value. Nothing is written."""
    base = {key: request[key] for key in ("dataset", "row") if key in request}
    runs, out = [], []
    for number, run in enumerate(request["runs"]):
        status(f"计算 {run.get('label', number + 1)}（{number + 1}/{len(request['runs'])}）…")
        try:
            f = filtered(dict(base, k=run["k"], values=run.get("values") or {}), status)
        except ValueError as exc:
            out.append({"label": run.get("label"), "error": str(exc)})
            runs.append(None)
            continue
        numbers = metrics(f)
        numbers["label"] = run.get("label")
        out.append(numbers)
        runs.append({"index": np.array(f["selection"]["index"]),
                     "events": f["ev"][f["selection"]["index"]],
                     "item_key": id(f["item"]), "item": f["item"], "info": f["info"],
                     "label": run.get("label")})
    reply = {"runs": out, "figure": ""}
    dpi = float(request.get("dpi") or 110)
    if request.get("pair") and len(runs) == 2 and all(runs):
        a, b = runs
        same = a["item_key"] == b["item_key"] or (
            a["item"]["ev"] is b["item"]["ev"])
        flags = match(a, b, same)
        reply["pair"] = {"both": int(flags[0].sum()), "only_a": int((~flags[0]).sum()),
                         "only_b": int((~flags[1]).sum()),
                         "matched_by": "同一批 1a 定位，逐条比" if same else
                         f"不同阈值的 1a：同一帧、相距 ≤ {MATCH_PX:g} 像素算同一个"}
        if request.get("figure", True):
            status("绘制对比图…")
            reply["figure"] = pair_figure(
                [(a["label"], a["events"], None, a["info"]),
                 (b["label"], b["events"], None, b["info"])], a["item"], flags, dpi)
    elif request.get("parameter") and request.get("figure", True):
        status("绘制敏感性曲线…")
        reply["figure"] = sweep_figure(request["parameter"],
                                       [r.get("x") for r in request["runs"]], out, dpi)
    return reply


# ------------------------------------------------------- QC summary (D-063)
def quartiles(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    return [float(q1), float(q2), float(q3)]


def ends_ratio(values):
    """Mean of the last tenth over the first: 1 = steady."""
    values = np.asarray(values, float)
    if len(values) < 20:
        return None
    width = max(len(values) // 10, 1)
    first, last = float(np.mean(values[:width])), float(np.mean(values[-width:]))
    return last / first if first > 0 else None


def kinetics_summary(ds, k):
    """Step 4's product for (ds, k), if there is one: particles and bursts."""
    try:
        source, _meta = store.load("step4", f"bursts_{ds}_th{k:g}",
                                   movie=store.movie_id(ds), dataset=ds)
    except Exception as exc:                      # noqa: BLE001
        return {"missing": f"没有步骤 4 的结果（{type(exc).__name__}）"}
    with source:
        counts = np.asarray(source["burst_count_all"], float)
        pp = np.asarray(source["per_particle"], float)
        columns = [str(c) for c in np.asarray(source["per_particle_columns"]).ravel()]
        duration = float(np.asarray(source["duration"]).ravel()[0]) \
            if "duration" in source else None
    rate = (pp[:, columns.index("burst_rate")] if len(pp) and "burst_rate" in columns
            else np.empty(0))
    return {"particles": int(len(counts)),
            "particles_3plus": int(len(pp)),
            "zero_event_particles": int((counts == 0).sum()),
            "bursts_per_particle": quartiles(counts),
            "burst_rate": quartiles(rate), "duration_s": duration}


def qc_figure(f, bk, chosen, drift, dpi):
    from matplotlib.figure import Figure
    info = f["info"]
    fig = Figure(figsize=(11, 6.2))
    axes = fig.subplots(2, 3).ravel()
    ax = axes[0]
    if len(bk):
        ax.plot(bk[:, 0], bk[:, 1], lw=0.6, color="0.6", label="candidates")
        ax.plot(bk[:, 0], bk[:, 2], lw=0.6, color="#2563eb", label="fitted")
    edges, counts = series(chosen, info["start"], info["frames"])
    width = max((edges[1] - edges[0]), 1.0)
    ax.step(edges[:-1], counts / width, where="post", color="#d62728", lw=1,
            label="flt_new (per frame)")
    ax.set_title("a  Detections per frame", fontsize=9, loc="left")
    ax.set_xlabel("Frame", fontsize=8)
    ax.legend(fontsize=6)
    ax = axes[1]
    if len(bk):
        ax.plot(bk[:, 0], bk[:, 5], lw=0.7, color="#2563eb", label="mean")
        ax2 = ax.twinx()
        ax2.plot(bk[:, 0], bk[:, 6], lw=0.7, color="#a65d00", label="std")
        ax2.tick_params(labelsize=7)
        ax2.set_ylabel("Background std", fontsize=8, color="#a65d00")
    ax.set_title("b  Background", fontsize=9, loc="left")
    ax.set_xlabel("Frame", fontsize=8)
    ax.set_ylabel("Background mean", fontsize=8, color="#2563eb")
    ev, keep = f["ev"], f["keep"]
    for ax, column, caption, log in ((axes[2], "sigma_x_nm", "c  σx (nm)", False),
                                     (axes[3], "err_x_nm", "d  Localization error x (nm)", False),
                                     (axes[4], "intensity", "e  Intensity (counts)", True)):
        values = ev[:, C[column]]
        values = values[np.isfinite(values)]
        if len(values):
            hi = np.percentile(values, 99.5)
            lo = max(np.percentile(values, 0.5), 1e-9) if log else np.percentile(values, 0.5)
            bins = (np.geomspace(lo, hi, 60) if log and hi > lo else
                    np.linspace(lo, hi, 60) if hi > lo else 30)
            ax.hist(values, bins=bins, color="0.75", label="fitted")
            ax.hist(ev[keep, C[column]], bins=bins, color="#2563eb", alpha=0.8,
                    label="passed")
            if log:
                ax.set_xscale("log")
        ax.set_title(caption, fontsize=9, loc="left")
        ax.legend(fontsize=6)
    ax = axes[5]
    if drift is not None and len(drift):
        frames = np.arange(len(drift)) + int(info["start"])
        ax.plot(frames, drift[:, 1] * sd.PIXEL_NM, lw=0.8, label="x")
        ax.plot(frames, drift[:, 0] * sd.PIXEL_NM, lw=0.8, label="y")
        ax.legend(fontsize=6)
        ax.set_ylabel("Drift (nm)", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No drift table applied", ha="center", va="center",
                fontsize=8, transform=ax.transAxes)
    ax.set_title("f  Drift", fontsize=9, loc="left")
    ax.set_xlabel("Frame", fontsize=8)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    safi_figures.apply_arial(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, metadata={"Software": "SAFI"})
    return base64.b64encode(buf.getvalue()).decode("ascii")


def quality(request, status):
    """A QC summary of one dataset at one threshold (D-063, review 6.1):
    numbers to look at, not a verdict -- no threshold here is calibrated."""
    f = filtered(request, status)
    ev, info, item = f["ev"], f["info"], f["item"]
    chosen = ev[f["selection"]["index"]]
    bk = np.asarray(info["bkstats"], float).reshape(-1, 7)
    numbers = metrics(f)
    candidates = float(bk[:, 1].sum()) if len(bk) else float(info["raw_candidates"])
    fitted_frame = bk[:, 2] if len(bk) else np.empty(0)
    _edges, flt_series = series(chosen, info["start"], info["frames"])
    out = {
        "dataset": f["ds"], "k": f["k"], "start": int(info["start"]),
        "stop": int(info["stop"]), "frames": int(info["frames"]),
        "candidates": int(candidates), "fitted": int(len(ev)),
        "fit_share": (float(len(ev) / candidates) if candidates else None),
        "fitted_cv": (float(np.std(fitted_frame) / np.mean(fitted_frame))
                      if len(fitted_frame) and np.mean(fitted_frame) > 0 else None),
        "fitted_trend": ends_ratio(fitted_frame),
        "flt_new_trend": ends_ratio(flt_series),
        "bg_mean": quartiles(bk[:, 5]) if len(bk) else None,
        "bg_trend": ends_ratio(bk[:, 5]) if len(bk) else None,
        "bg_std": quartiles(bk[:, 6]) if len(bk) else None,
        "sigma_x": quartiles(ev[:, C["sigma_x_nm"]]),
        "err_x": quartiles(ev[:, C["err_x_nm"]]),
        "intensity": quartiles(ev[:, C["intensity"]]),
        "r2": quartiles(ev[:, C["r2"]]), "snr": quartiles(ev[:, C["snr"]]),
        "filter": numbers, "mask_note": item["mask_note"], "drift": None,
        "near_sample": None, "kinetics": kinetics_summary(f["ds"], f["k"]),
        "source": item.get("source"),
    }
    # the table itself; the pass input only says whether one was applied
    drift = loaded(f["ds"], f["k"], status)["drift"]
    if drift is not None and len(drift):
        drift = np.asarray(drift, float)
        moved = np.hypot(drift[:, 0] - drift[0, 0], drift[:, 1] - drift[0, 1])
        jumps = np.hypot(*np.diff(drift[:, :2], axis=0).T) if len(drift) > 1 else [0.0]
        out["drift"] = {"max_nm": float(moved.max() * sd.PIXEL_NM),
                        "jump_nm": float(np.max(jumps) * sd.PIXEL_NM)}
    if f["near_stats"]:
        out["near_sample"] = {"ratio": f["near_stats"].get("ratio"),
                              "alignment": f["near_stats"].get("alignment")}
    status("绘制质量摘要图…")
    out["figure"] = qc_figure(f, bk, chosen, drift, float(request.get("dpi") or 110))
    return out


# ----------------------------------------------- single events (D-063)
#: rows an event list sends at most, spread evenly over the pass
EVENT_ROWS = 3000
#: the inspected window: (2 HALF + 1)^2 pixels, and frames either side
HALF = 7
AROUND = 10
#: what an event row carries, as the event list sends it
EVENT_FIELDS = ("frame", "row", "col", "x_nm", "y_nm", "amp", "offset", "intensity",
                "sigma_x_nm", "sigma_y_nm", "ellipticity", "r2", "snr", "err_x_nm",
                "err_y_nm", "ring_ratio")


def reasons(bits):
    return [name for name, bit in sd.FILTER_BITS.items() if int(bits) & bit]


def event_list(request, status):
    """A pass's events as rows to pick one from: flt_new, rejected or all."""
    f = filtered(request, status)
    ev, keep, why = f["ev"], f["keep"], f["why"]
    in_new = np.zeros(len(ev), bool)
    in_new[np.asarray(f["selection"]["index"], int)] = True
    subset = request.get("subset", "flt_new")
    pick = (np.flatnonzero(in_new) if subset == "flt_new" else
            np.flatnonzero(~keep) if subset == "rejected" else np.arange(len(ev)))
    total = int(len(pick))
    if total > EVENT_ROWS:
        pick = pick[np.linspace(0, total - 1, EVENT_ROWS).round().astype(int)]
    rows = [[int(i), int(ev[i, C["frame"]]), float(ev[i, C["col"]]),
             float(ev[i, C["row"]]), float(ev[i, C["sigma_x_nm"]]),
             float(ev[i, C["err_x_nm"]]), float(ev[i, C["intensity"]]),
             "flt_new" if in_new[i] else "过筛" if keep[i] else "否决",
             reasons(why[i])] for i in pick]
    return {"total": total, "rows": rows, "subset": subset,
            "source": f["item"].get("source")}


def inspect(request, status):
    """One event: its pixels, the fitted Gaussian, the residual, profiles,
    the frames around it, and what the filter said."""
    f = filtered(request, status)
    ev, keep, why = f["ev"], f["keep"], f["why"]
    i = int(request["index"])
    if not 0 <= i < len(ev):
        raise ValueError(f"没有第 {i} 条定位（共 {len(ev)} 条）")
    row = ev[i]
    # the row the list showed (D-064): a list made for other data or other
    # settings must not open whatever happens to sit at this index now
    expect = request.get("expect")
    if expect and (int(row[C["frame"]]) != int(expect["frame"])
                   or abs(float(row[C["row"]]) - float(expect["row"])) > 1e-3
                   or abs(float(row[C["col"]]) - float(expect["col"])) > 1e-3):
        raise ValueError(f"第 {i} 条定位与列表里的那条对不上（列表生成后数据或参数已变），请重新列出")
    base = loaded(f["ds"], f["k"], status)
    frame = int(row[C["frame"]])
    # 1c moved the event back by the drift; the movie has it where 1a fitted it
    dr = dc = 0.0
    if base["drift"] is not None and base["drift_lo"] is not None:
        at = int(np.clip(frame - int(base["drift_lo"]), 0, len(base["drift"]) - 1))
        dr, dc = float(base["drift"][at, 0]), float(base["drift"][at, 1])
    y0, x0 = float(row[C["row"]]) + dr, float(row[C["col"]]) + dc
    source = s3.sio.open_source(base["folder"])
    n = len(source)
    lo, hi = max(0, frame - AROUND), min(n, frame + AROUND + 1)
    status(f"读取帧 {lo}–{hi - 1}…")
    stack = np.asarray(source.read_range(lo, hi), float)
    height, width = stack.shape[-2:]
    pr, pc = int(round(y0)), int(round(x0))
    r0, r1 = max(0, pr - HALF), min(height, pr + HALF + 1)
    c0, c1 = max(0, pc - HALF), min(width, pc + HALF + 1)
    crops = stack[:, r0:r1, c0:c1]
    crop = crops[frame - lo]

    def border(img):
        edge = np.concatenate([img[0], img[-1], img[1:-1, 0], img[1:-1, -1]])
        return float(np.median(edge))

    background = border(crop)
    corrected = crop - background
    gy, gx = np.mgrid[r0:r1, c0:c1]
    sx, sy = float(row[C["sigma_x_px"]]), float(row[C["sigma_y_px"]])
    model = float(row[C["amp"]]) * np.exp(-0.5 * (((gx - x0) / sx) ** 2
                                                  + ((gy - y0) / sy) ** 2))
    residual = corrected - model
    box = (slice(max(0, pr - r0 - 2), pr - r0 + 3), slice(max(0, pc - c0 - 2), pc - c0 + 3))
    trace = [float(c[box].sum() - border(c) * c[box].size) for c in crops]
    in_new = i in set(np.asarray(f["selection"]["index"], int).tolist())
    same = (ev[:, C["frame"]] == row[C["frame"]])
    near = same & (np.abs(ev[:, C["row"]] - row[C["row"]]) <= HALF) & \
        (np.abs(ev[:, C["col"]] - row[C["col"]]) <= HALF)
    near[i] = False
    status("绘制单事件图…")
    figure = inspect_figure(crop, corrected, model, residual, (r0, c0), (y0, x0),
                            (sx, sy), ev[near], (dr, dc), list(range(lo, hi)), trace,
                            frame, float(request.get("dpi") or 110))
    fields = {name: float(row[C[name]]) for name in EVENT_FIELDS}
    fields["frame"] = frame
    return {"index": i, "source": f["item"].get("source"), "fields": fields,
            "passed": bool(keep[i]), "flt_new": in_new,
            "reasons": reasons(why[i]), "background": background,
            "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
            "drift_px": [dr, dc], "neighbours": int(near.sum()), "figure": figure}


def inspect_figure(crop, corrected, model, residual, origin, centre, sigma,
                   neighbours, drift, frames, trace, frame, dpi):
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse
    r0, c0 = origin
    y0, x0 = centre
    extent = (c0 - 0.5, c0 + crop.shape[1] - 0.5, r0 + crop.shape[0] - 0.5, r0 - 0.5)
    fig = Figure(figsize=(11, 6))
    axes = fig.subplots(2, 3).ravel()
    vmax = float(np.percentile(corrected, 99.5)) or 1.0
    for ax, image, caption, cmap, limits in (
            (axes[0], crop, "a  Raw frame", "gray", None),
            (axes[1], corrected, "b  Minus local background + fit", "gray", (-0.2 * vmax, vmax)),
            (axes[2], residual, "c  Residual (data − Gaussian)", "RdBu_r",
             (-np.abs(residual).max(), np.abs(residual).max()))):
        kwargs = {} if limits is None else {"vmin": limits[0], "vmax": limits[1]}
        shown = ax.imshow(image, cmap=cmap, extent=extent, interpolation="nearest", **kwargs)
        fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
        ax.set_title(caption, fontsize=9, loc="left")
        ax.plot(x0, y0, "+", color="#f59e0b", ms=10, mew=1.5)
    axes[1].add_patch(Ellipse((x0, y0), 4 * sigma[0], 4 * sigma[1], fill=False,
                              color="#f59e0b", lw=1))
    if len(neighbours):
        axes[1].plot(neighbours[:, C["col"]] + drift[1], neighbours[:, C["row"]] + drift[0],
                     "x", color="#22c55e", ms=7, label="other fits")
        axes[1].legend(fontsize=6, loc="lower right")
    pr, pc = int(round(y0)) - r0, int(round(x0)) - c0
    pr = min(max(pr, 0), corrected.shape[0] - 1)
    pc = min(max(pc, 0), corrected.shape[1] - 1)
    cols = np.arange(c0, c0 + corrected.shape[1])
    rows = np.arange(r0, r0 + corrected.shape[0])
    ax = axes[3]
    ax.plot(cols, corrected[pr], "o", ms=3, color="#2563eb", label="data, x")
    ax.plot(cols, model[pr], "-", color="#2563eb", lw=1, label="fit, x")
    ax.plot(rows, corrected[:, pc], "s", ms=3, color="#d62728", label="data, y")
    ax.plot(rows, model[:, pc], "-", color="#d62728", lw=1, label="fit, y")
    ax.set_title("d  Profiles through the centre", fontsize=9, loc="left")
    ax.set_xlabel("Pixel", fontsize=8)
    ax.legend(fontsize=6)
    ax = axes[4]
    ax.plot(frames, trace, "o-", ms=3, lw=1, color="#2563eb")
    ax.axvline(frame, color="#f59e0b", lw=1)
    ax.set_title("e  5×5 sum minus background, nearby frames", fontsize=9, loc="left")
    ax.set_xlabel("Frame", fontsize=8)
    axes[5].hist(residual.ravel(), bins=30, color="0.6")
    axes[5].set_title("f  Residual distribution", fontsize=9, loc="left")
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    safi_figures.apply_arial(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, metadata={"Software": "SAFI"})
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ------------------------------------------------ the workbench (D-065)
#: points one layer carries at most; beyond that an even sample, and the
#: reply says how many there were
VIEW_POINTS = 400_000
#: bins of a range control's distribution
VIEW_BINS = 64
#: the workbench's range controls: the cut they set, the column drawn, and
#: whether the axis is logarithmic. The cuts test x and y alike; the
#: distribution is drawn on x, as the QC figure draws it
VIEW_PARAMS = (("sigma", "sigma_x_nm", False), ("err", "err_x_nm", False),
               ("intensity", "intensity", True))
#: the frames the raw image's grey levels are taken from, spread over the movie
LEVEL_FRAMES = 5
#: one movie kept open between frame requests (a folder of TIFFs is listed
#: once); a repacked .npy is memory-mapped and opened afresh each time
_movies = {}
_levels = {}


def png_base64_array(array):
    """An 8-bit grey (h, w) or RGBA (h, w, 4) array as a base64 PNG."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def stretched(image, lo, hi):
    """``image`` scaled from [lo, hi] to 0..255 grey."""
    span = (hi - lo) or 1.0
    return (np.clip((np.asarray(image, float) - lo) / span, 0.0, 1.0) * 255.0
            ).round().astype(np.uint8)


def edges_for(values, log):
    """A distribution's bin edges: 0.5 to 99.5 percentile of what was fitted."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if log:
        values = values[values > 0]
    if not len(values):
        return None
    lo, hi = np.percentile(values, [0.5, 99.5])
    if not hi > lo:
        lo, hi = (lo / 2.0, lo * 2.0) if log else (lo - 1.0, hi + 1.0)
    if log:
        return np.geomspace(max(lo, 1e-9), hi, VIEW_BINS + 1)
    return np.linspace(lo, hi, VIEW_BINS + 1)


def distributions(f):
    """Each range control's distribution: every fitted event, and those that
    pass every other cut -- the ones this control alone decides. The edges
    are fixed per pass input, so dragging a bound does not move the bars."""
    ev, why, item = f["ev"], np.asarray(f["why"], np.uint16), f["item"]
    union = sd.FILTER_BITS["sgm_or_int"]
    edges = item.setdefault("view_edges", {})
    out = {}
    for name, column, log in VIEW_PARAMS:
        if name not in edges:
            edges[name] = edges_for(ev[:, C[column]], log)
        bins = edges[name]
        if bins is None:
            out[name] = None
            continue
        own = sd.FILTER_BITS[name] | (union if name in ("sigma", "intensity") else 0)
        others = (why & np.uint16(0xFFFF ^ own)) == 0
        values = ev[:, C[column]]
        out[name] = {"edges": bins.tolist(), "log": log, "column": column,
                     "all": np.histogram(values, bins=bins)[0].tolist(),
                     "others": np.histogram(values[others], bins=bins)[0].tolist(),
                     "below": int((values < bins[0]).sum()),
                     "above": int((values > bins[-1]).sum())}
    return out


def view(request, status):
    """What the workbench draws for one pass (D-065): its events as points
    by category, each range control's distribution, the filter's tally and
    the pass's numbers; on request the optical reference and the event
    density. The pass is 1c's own (``filtered``); nothing is written."""
    f = filtered(request, status)
    ev, keep, item = f["ev"], f["keep"], f["item"]
    base = loaded(f["ds"], f["k"], status)
    height, width = int(base["shape"][-2]), int(base["shape"][-1])
    in_new = np.zeros(len(ev), bool)
    in_new[np.asarray(f["selection"]["index"], int)] = True
    points, counts = {}, {}
    for name, mask in (("flt_new", in_new), ("passed", keep & ~in_new),
                       ("rejected", ~keep)):
        index = np.flatnonzero(mask)
        total = len(index)
        if total > VIEW_POINTS:
            index = index[np.linspace(0, total - 1, VIEW_POINTS).round().astype(int)]
        # (col, row, frame) per event: frame is the 0-based movie index
        xyf = np.column_stack([ev[index, C["col"]], ev[index, C["row"]],
                               ev[index, C["frame"]]]).astype("<f4")
        points[name] = base64.b64encode(xyf.tobytes()).decode("ascii")
        counts[name] = [int(total), int(len(index))]
    import safi_regional as regional
    rois = [{"id": int(roi["id"]), "name": str(roi.get("name") or f"ROI {roi['id']}"),
             "polygon": regional.roi_polygon(roi).tolist()} for roi in (item["rois"] or [])]
    reply = {"source": item.get("source"), "shape": [height, width],
             "pixel_nm": float(sd.PIXEL_NM), "n_frames": int(item["n_frames"]),
             "start": int(f["info"]["start"]), "frames": int(f["info"]["frames"]),
             "points": points, "counts": counts, "hist": distributions(f),
             "metrics": metrics(f), "rois": rois, "mask_note": item["mask_note"],
             "has_mask": bool(item["has_mask"]), "drift": item["drift"]}
    if request.get("reference"):
        reference = item["reference"]
        if reference is not None and item["has_mask"]:
            grey = np.asarray(reference, float)
            if grey.ndim == 3:
                grey = grey[..., :3].mean(axis=2)
            lo, hi = np.percentile(grey, [0.5, 99.5])
            reply["reference"] = png_base64_array(stretched(grey, lo, hi))
        else:
            reply["reference"] = None
    if request.get("density"):
        status("计算活性密度…")
        chosen = ev[in_new]
        # 1c's density Fig.2 grid (safi_fig2_density.density, full_vmax,
        # PowerNorm, 'hot'), as a layer: transparent where nothing happened
        dens = density.density(chosen[:, C["col"]] + 1.0, chosen[:, C["row"]] + 1.0,
                               (height, width), sd.PIXEL_NM)
        vmax = density.full_vmax(dens, sd.PIXEL_NM)
        from matplotlib.colors import PowerNorm
        level = np.ma.filled(PowerNorm(gamma=density.GAMMA, vmin=0.0, vmax=vmax,
                                       clip=True)(dens), 0.0).astype(float)
        rgba = plt.get_cmap("hot")(level)
        rgba[..., 3] = np.clip(level * 1.6, 0.0, 1.0)
        reply["density"] = {"image": png_base64_array((rgba * 255).round().astype(np.uint8)),
                            "up": int(density.UP), "vmax": float(vmax)}
    return reply


def _movie(folder):
    source = _movies.get(folder)
    if source is None:
        source = s3.sio.open_source(folder)
        if isinstance(source, s3.sio.FolderSource):
            _movies.clear()
            _movies[folder] = source
    return source


def frame_view(request, status):
    """One raw frame of a dataset's movie as grey (D-065). The grey levels
    are fixed per movie -- taken from a few frames spread over it -- so
    stepping through frames does not flicker."""
    ds = str(request["dataset"])
    folder = store.dataset_path(ds)
    source = _movie(folder)
    n = len(source)
    if not n:
        raise ValueError(f"{ds}: 影片里没有帧")
    index = int(np.clip(int(request.get("index", 0)), 0, n - 1))
    if folder not in _levels:
        status("读取几帧确定灰度范围…")
        picks = np.unique(np.linspace(0, n - 1, min(LEVEL_FRAMES, n)).round().astype(int))
        sample = np.asarray(source.read_indices(picks) if hasattr(source, "read_indices")
                            else source.read_range(0, 1), float)
        _levels.clear()
        _levels[folder] = [float(v) for v in np.percentile(sample, [1.0, 99.9])]
    lo, hi = _levels[folder]
    image = np.asarray(source.read_range(index, index + 1), float)[0]
    return {"dataset": ds, "index": index, "frames": n, "levels": [lo, hi],
            "image": png_base64_array(stretched(image, lo, hi))}


def pick(request, status):
    """The event nearest a point of the picture (D-065): of the categories
    shown, within ``radius`` pixels; None when there is none."""
    f = filtered(request, status)
    ev, keep, why = f["ev"], f["keep"], f["why"]
    in_new = np.zeros(len(ev), bool)
    in_new[np.asarray(f["selection"]["index"], int)] = True
    shown = set(request.get("layers") or ("flt_new", "passed", "rejected"))
    allowed = np.zeros(len(ev), bool)
    if "flt_new" in shown:
        allowed |= in_new
    if "passed" in shown:
        allowed |= keep & ~in_new
    if "rejected" in shown:
        allowed |= ~keep
    candidates = np.flatnonzero(allowed)
    reply = {"index": None, "source": f["item"].get("source")}
    if not len(candidates):
        return reply
    d = np.hypot(ev[candidates, C["col"]] - float(request["x"]),
                 ev[candidates, C["row"]] - float(request["y"]))
    best = int(np.argmin(d))
    if d[best] > float(request.get("radius", 3.0)):
        return reply
    i = int(candidates[best])
    fields = {name: float(ev[i, C[name]]) for name in EVENT_FIELDS}
    fields["frame"] = int(ev[i, C["frame"]])
    reply.update({"index": i, "distance_px": float(d[best]), "fields": fields,
                  "passed": bool(keep[i]), "flt_new": bool(in_new[i]),
                  "reasons": reasons(why[i])})
    return reply


def requests():
    stream = sys.stdin
    if stream is None:          # a windowed PyInstaller child has no sys.stdin
        stream = open(0, "r", encoding="utf-8", errors="replace", closefd=False)
    for line in stream:
        line = line.strip()
        if line:
            yield line


def main():
    lines = requests()
    try:
        first = json.loads(next(lines))
    except StopIteration:
        return 0
    if first.get("event") != "config":
        print("预览进程要先收到配置（event: config）", file=sys.stderr)
        return 2
    cfg.update(first.get("values") or {})
    load_pipeline()
    send({"event": "ready", "datasets": available()})
    for line in lines:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            if request.get("event") == "quit":
                break

            def status(text, _id=request_id):
                print(text, flush=True)
                send({"id": _id, "event": "status", "text": text})

            if request.get("event") in ("view", "frame", "pick"):
                handler = {"view": view, "frame": frame_view, "pick": pick}[request["event"]]
                send({"id": request_id, "event": "result", "ok": True,
                      request["event"]: handler(request, status)})
                continue
            if request.get("event") in ("events", "inspect"):
                handler = event_list if request["event"] == "events" else inspect
                send({"id": request_id, "event": "result", "ok": True,
                      request["event"]: handler(request, status)})
                continue
            if request.get("event") == "qc":
                send({"id": request_id, "event": "result", "ok": True,
                      "qc": quality(request, status)})
                continue
            if request.get("event") == "evaluate":
                send({"id": request_id, "event": "result", "ok": True,
                      **evaluate(request, status)})
                continue
            fig1, fig2, fig2_density, stats = render(request, status)
            send({"id": request_id, "event": "result", "ok": True, "fig1": fig1,
                  "fig2": fig2, "fig2_density": fig2_density, "stats": stats})
        except Exception as exc:                  # noqa: BLE001
            traceback.print_exc()
            send({"id": request_id, "event": "result", "ok": False,
                  "error": str(exc) or type(exc).__name__})
    return 0


if __name__ == "__main__":
    sys.exit(main())
