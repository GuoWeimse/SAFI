"""Resume-safe, figure-only regional reconstructions for confirmed ROIs."""
import gc
import hashlib
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_config as cfg
import safi_figures
import safi_progress
import safi_regional as regional
import safi_store as store


_FILENAME_HASH_LENGTH = 12


def _image_complete(base, fingerprint):
    """The PNG at ``base`` is whole and carries this fingerprint (D-056: no SVG)."""
    return safi_figures.image_is_complete(base + ".png", fingerprint)


def _owned_base(folder, stem, render_fingerprint, artifact_fingerprint):
    """Use the readable short name unless another artifact already owns it."""
    short = render_fingerprint[:_FILENAME_HASH_LENGTH]
    short_base = os.path.join(folder, f"{stem}_{short}")
    collision_base = os.path.join(
        folder, f"{stem}_{short}_{render_fingerprint[_FILENAME_HASH_LENGTH:]}")

    def files(base):
        return [base + ".png"] if os.path.isfile(base + ".png") else []

    def owned(base):
        # the fingerprint a PNG declares: an image of ours with damaged pixels
        # is still ours, and is repaired in place (D-056; no SVG to vouch)
        return any(safi_figures.image_fingerprint(path) == artifact_fingerprint
                   for path in files(base))

    if owned(short_base):
        return short_base
    if owned(collision_base):
        return collision_base
    if not files(short_base):
        return short_base
    if files(collision_base):
        raise ValueError("区域重建碰撞文件已存在但所有权无法核对")
    return collision_base


def _cleanup_stale_temps(folder):
    """Reap only clearly stale atomic-save leftovers, never a live peer's tmp."""
    if not os.path.isdir(folder):
        return
    cutoff = time.time() - 24 * 3600
    for name in os.listdir(folder):
        if name.startswith(".safi_figure_"):
            try:
                path = os.path.join(folder, name)
                if os.path.getmtime(path) < cutoff:
                    os.unlink(path)
            except OSError:
                pass


def _artifact_fingerprint(render_fingerprint, role):
    return hashlib.sha256(
        f"{render_fingerprint}:{role}".encode("utf-8")).hexdigest()


def _event_bytes(context, datasets):
    """Largest one-dataset event table; metadata contexts never decompress it."""
    sizes = []
    for dataset in datasets:
        if dataset in context.get("events", {}):
            sizes.append(np.asarray(context["events"][dataset]).nbytes)
        else:
            item = context.get("arrays", {}).get(dataset, {}).get("events")
            if item is not None:
                sizes.append(int(np.prod(item["shape"], dtype=np.int64))
                             * np.dtype(item["dtype"]).itemsize)
            else:
                raise ValueError(f"数据集 {dataset} 缺少事件数组元数据")
    return max(sizes, default=0)


def _event_rows(context, datasets):
    rows = []
    for dataset in datasets:
        if dataset in context.get("events", {}):
            rows.append(np.asarray(context["events"][dataset]).shape[0])
        else:
            item = context.get("arrays", {}).get(dataset, {}).get("events")
            if item is not None:
                rows.append(int(item["shape"][0]))
    return max(rows, default=0)


def _required_memory_mb(cfg_dict, context, state, datasets, roi_missing,
                        overview_missing):
    """Peak of the frozen ROI and overview phases, never their sum."""
    pixel_nm = float(cfg_dict["pixel_nm"])
    recon_px_nm = float(cfg_dict["recon_px_nm"])
    grid_bytes = 0
    for roi_id, missing in zip((roi["id"] for roi in state["reference_rois"]),
                               roi_missing):
        if not missing:
            continue
        _sets, _concs, rois, _fov, _px, _extent = regional._comparison_inputs(
            cfg_dict, context, state, roi_id)
        row_bytes = 0
        for roi in rois:
            own = regional._own_extent(roi, pixel_nm)
            camera = regional._grid_spec(own, pixel_nm)
            recon = regional._grid_spec(own, recon_px_nm)
            regional._check_pixels(camera[0], camera[1], pixel_nm)
            regional._check_pixels(recon[0], recon[1], recon_px_nm)
            # reconstruction, camera, masks and Matplotlib image conversion.
            row_bytes += camera[0] * camera[1] * 16 + recon[0] * recon[1] * 40
        grid_bytes = max(grid_bytes, row_bytes)
    # render_region keeps a boolean mask, global row/col/error vectors, local
    # x/y/error vectors and selected temporary rows.  Eight float64 vectors
    # plus mask/index bookkeeping is a 72 B/event lower bound; double it for
    # NumPy ufunc temporaries and Matplotlib conversion before plotting.
    roi_canvas = (int(np.ceil(16.4 * 140))
                  * int(np.ceil(max(3.8, 3.7 * len(datasets)) * 140)) * 4)
    roi_phase = (_event_bytes(context, datasets) + _event_rows(context, datasets) * 160
                 + grid_bytes + roi_canvas * 2 + 16 * 1024**2
                 if any(roi_missing) else 0)
    density_phase = 0
    if overview_missing:
        raw_bytes, pixels = [], []
        for dataset in datasets:
            item = context.get("arrays", {}).get(dataset, {}).get("density")
            if item is not None:
                count = int(np.prod(item["shape"], dtype=np.int64))
                raw_bytes.append(count * np.dtype(item["dtype"]).itemsize)
                pixels.append(count)
            elif dataset in context.get("densities", {}):
                density = np.asarray(context["densities"][dataset])
                raw_bytes.append(density.nbytes)
                pixels.append(density.size)
            else:
                raise ValueError(f"数据集 {dataset} 缺少 density 数组元数据")
        # The raw compressed-NPZ member is streamed one dataset at a time,
        # while every AxesImage retains its float64 log1p array.
        held_axis_images = sum(pixels) * 8
        figure_overhead = 16 * 1024**2
        canvas = (int(np.ceil(6.2 * len(datasets) * 140))
                  * int(np.ceil(5.8 * 140)) * 4)
        largest = max(pixels, default=0)
        plot_peak = (held_axis_images + max(raw_bytes, default=0)
                     + largest * 16 + figure_overhead)
        # Matplotlib's save path normalises one scalar image as float64
        # (8 B/px), maps it with bytes=False to float64 RGBA (32 B/px),
        # then holds indexing/mask or RGBA-resample intermediates.  A 24 B/px
        # allowance makes this 64 B/px, enough for the observed overlapping
        # workspaces (including two float64 RGBA arrays after norm releases).
        save_pipeline_scratch = largest * (8 + 32 + 24)
        # Agg owns an RGBA canvas and PNG encoding may hold a second copy.
        save_peak = (held_axis_images + save_pipeline_scratch
                     + canvas * 2 + figure_overhead)
        density_phase = max(plot_peak, save_peak)
    return float(max(roi_phase, density_phase)) / 1024**2


def _check_memory_budget(cfg_dict, context, state, datasets, roi_missing,
                         overview_missing):
    try:
        budget = min(float(cfg_dict.get("mem_budget_mb", 16384)), 16384.0)
    except (TypeError, ValueError) as exc:
        raise ValueError("内存预算必须是正数 MB") from exc
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("内存预算必须是正数 MB")
    required = _required_memory_mb(cfg_dict, context, state, datasets,
                                   roi_missing, overview_missing)
    if required > budget:
        raise ValueError(f"内存预算不足：需要约 {required:.1f} MB，预算 {budget:.1f} MB")


def run(cfg_dict, context=None, out=None, stop_check=None):
    """Render only missing/incomplete fingerprinted figure files."""
    out = os.fspath(out or cfg.out_dir())
    context = context or regional.load_context(cfg_dict, out, metadata_only=True)
    state = regional.validate_state(cfg_dict["regional_roi_state"], cfg_dict,
                                    context["source"])
    datasets = [str(value) for value in cfg_dict["datasets"]]
    if (str(context.get("reference_dataset")) != state["reference_dataset"]
            or set(regional.context_fov_shapes(context, datasets)) != set(datasets)):
        raise ValueError("区域重建上下文与已确认 ROI 状态的数据集不一致")
    fov_shapes = regional.context_fov_shapes(context, datasets)
    render_fingerprint = regional.regional_fingerprint(
        cfg_dict, context["source"], state, fov_shape_px=fov_shapes)
    multi = cfg_dict.get("dataset_structure") == "multi" and len(datasets) > 1
    dataset = None if multi else str(context["reference_dataset"])
    folder = os.path.join(store.figure_dir("step6", out, dataset),
                          "regional_reconstruction")
    rois = state["reference_rois"]
    expected = []
    for roi in rois:
        fingerprint = _artifact_fingerprint(render_fingerprint, f"roi:{roi['id']}")
        stem = (f"roi{roi['id']:02d}_{regional.safe_name(roi['name'])}"
                "_reconstruction")
        base = _owned_base(folder, stem, render_fingerprint, fingerprint)
        expected.append((base, fingerprint))
    overview_fingerprint = _artifact_fingerprint(render_fingerprint, "overview")
    overview = _owned_base(
        folder, "roi_overview", render_fingerprint, overview_fingerprint)
    expected.append((overview, overview_fingerprint))
    roi_missing = [not _image_complete(base, fingerprint)
                   for base, fingerprint in expected[:-1]]
    overview_missing = not _image_complete(overview, overview_fingerprint)
    stream_overview = (overview_missing
                       and set(context.get("densities", {})) != set(datasets))
    total = (1 + sum((len(datasets) * 2 + 1) if missing else 1
                     for missing in roi_missing)
             + ((len(datasets) * 2 + 1) if stream_overview
                else len(datasets) + 1 if overview_missing else 1))
    started = time.monotonic()
    progress_done = 0

    def tick(unit, label):
        nonlocal progress_done
        progress_done += 1
        elapsed = time.monotonic() - started
        safi_progress.emit(progress_done, total, unit,
                           f"{label} · {elapsed:.1f}s")

    safi_progress.emit(0, total, "元数据", "元数据/预检完成")
    _cleanup_stale_temps(folder)
    if all(_image_complete(base, fingerprint) for base, fingerprint in expected):
        safi_progress.emit(total, total, "阶段",
                           f"复用 {len(rois)} 个 ROI 与全视野图 · 0.0s")
        return 0

    _check_memory_budget(cfg_dict, context, state, datasets, roi_missing,
                         overview_missing)
    os.makedirs(folder, exist_ok=True)
    def stopped():
        if stop_check is not None and stop_check():
            raise KeyboardInterrupt("区域重建已中断")
    for index, roi in enumerate(rois, 1):
        base, fingerprint = expected[index - 1]
        complete_now = _image_complete(base, fingerprint)
        if not roi_missing[index - 1] and not complete_now:
            raise ValueError("输出被并发修改，请重跑")
        if roi_missing[index - 1] and not complete_now:
            stopped()
            (row_datasets, concentrations, selected_rois, fov_shapes,
             pixel_nm, extent) = regional._comparison_inputs(
                 cfg_dict, context, state, roi["id"])
            rendered = []
            for dataset_index, (row_dataset, selected_roi) in enumerate(
                    zip(row_datasets, selected_rois), 1):
                stopped()
                position = (f"dataset {dataset_index}/{len(row_datasets)}"
                            f" · ROI {index}/{len(rois)}")
                events = context.get("events", {}).get(row_dataset)
                if events is None:
                    events = regional.load_events(context, row_dataset)
                try:
                    item = regional.render_comparison_row(
                        cfg_dict, row_dataset, selected_roi,
                        fov_shapes[row_dataset], extent, events)
                    # plot_comparison_rendered consumes only the compact grids,
                    # extents and n.  Do not retain per-event mask/x/y for every
                    # dataset row until the figure is saved.
                    item.pop("mask", None)
                    item.pop("x_nm", None)
                    item.pop("y_nm", None)
                    rendered.append(item)
                    tick("数据集", f"{position} · {row_dataset}"
                         f" · n={item['n']} · 读取事件")
                    tick("ROI", f"{position} · {row_dataset} · n={item['n']} · 渲染")
                finally:
                    del events
            fig = regional.plot_comparison_rendered(
                cfg_dict, context, state, roi["id"], rendered,
                datasets=row_datasets, concentrations=concentrations,
                pixel_nm=pixel_nm)
            try:
                stopped()
                safi_figures.save_images_only(
                    fig, base + ".png", artifact_fingerprint=fingerprint, dpi=140)
            finally:
                plt.close(fig)
                fig = None
            del rendered, item
            gc.collect()
            tick("保存", f"ROI {index}/{len(rois)} · {roi['name']} 保存 PNG")
        else:
            tick("复用", f"ROI {index}/{len(rois)} · {roi['name']} 已有效")
        if not _image_complete(base, fingerprint):
            raise ValueError(f"ROI {roi['id']} 图像保存不完整")
    overview_complete = _image_complete(overview, overview_fingerprint)
    if not overview_missing and not overview_complete:
        raise ValueError("输出被并发修改，请重跑")
    if overview_missing and not overview_complete:
        stopped()
        densities = context.get("densities", {})
        dataset_positions = {
            dataset: f"dataset {index}/{len(datasets)}"
            for index, dataset in enumerate(datasets, 1)}
        if set(densities) == set(datasets):
            density_loader = densities.__getitem__
        else:
            def density_loader(row_dataset):
                stopped()
                tick("数据集", f"{dataset_positions[row_dataset]}"
                     f" · {row_dataset} · 全视野读取 density")
                return regional.load_density(context, row_dataset)
        fig = regional.plot_overview(
            context, state, datasets=datasets, density_loader=density_loader,
            concentrations=regional._concentrations(cfg_dict, datasets),
            row_done=lambda row_dataset: tick(
                "数据集", f"{dataset_positions[row_dataset]}"
                f" · {row_dataset} · 全视野完成"))
        try:
            stopped()
            safi_figures.save_images_only(
                fig, overview + ".png", artifact_fingerprint=overview_fingerprint,
                dpi=140)
        finally:
            plt.close(fig)
            fig = None
        tick("保存", "全视野图保存 PNG")
    else:
        tick("复用", "全视野图已有效")
    if not all(_image_complete(base, fingerprint)
               for base, fingerprint in expected):
        raise ValueError("区域重建图像集合保存不完整")
    # The frozen plan can become reusable while another process finishes a
    # target; always close the public progress protocol at exactly 100%.
    safi_progress.emit(total, total, "阶段",
                       f"区域重建完成 · {time.monotonic() - started:.1f}s")
    return 0


def main():
    cfg_dict = {key: cfg.get(key) for key in cfg.DEFAULTS}
    stop_path = os.environ.get("SAFI_STEP6B_STOP", "")
    try:
        return run(cfg_dict, stop_check=(
            lambda: bool(stop_path) and os.path.exists(stop_path)))
    except MemoryError as exc:
        store.report(exc)
        return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (store.MissingProduct, store.MissingMovie, ValueError, KeyboardInterrupt) as exc:
        store.report(exc)
        sys.exit(2)
