"""Pure geometry, render inputs, and provenance for regional reconstructions."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import zipfile

import numpy as np
import safi_mat

import safi_config as cfg
from safi_lazy import lazy

sd = lazy("safi_detect")              # imported on first use (D-071)
import safi_recon
import safi_store as store


SCHEMA = 1
# An upstream identity used to be a 64-hex configuration fingerprint. It is
# now "<product file name>:<mtime>" -- see safi_regional._product_stamp -- so
# the shape to accept is a non-empty string that names a file, not a hash.
_STAMP = re.compile(r"\S.*\Z", re.S)
_WINDOWS_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = re.compile(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)")
_SAFE_NAME_UNITS = 80


def _npz_array_header(path, name):
    """Read one compressed NPY header without materialising its array."""
    try:
        if str(path).lower().endswith(".mat"):
            with safi_mat.load(path) as data:
                spec = data.layout[name]
                return tuple(spec["shape"]), np.dtype(spec["dtype"])
        with zipfile.ZipFile(path) as archive, archive.open(name + ".npy") as fh:
            version = np.lib.format.read_magic(fh)
            reader = (np.lib.format.read_array_header_1_0
                      if version == (1, 0) else np.lib.format.read_array_header_2_0)
            shape, _fortran, dtype = reader(fh)
        return tuple(int(part) for part in shape), np.dtype(dtype)
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise store.InvalidProduct(f"1c 产物成员 {name} 的 NPY 头不可读") from exc


def _metadata_context(cfg_dict, out):
    """Resolve the exact closure while reading only NPZ metadata and headers."""
    datasets = list(cfg_dict["datasets"])
    needs_step5 = store.regional_needs_step5(cfg_dict)
    needs_step1 = store.regional_needs_step1(cfg_dict)
    source = {"step1": {}, "step3": {}, "step5": ""}
    arrays, products, fov_shape_px = {}, {}, {}

    def open_product(step, stem, dataset=None, manual=None):
        z, meta = store.load(step, stem, cfg_dict=cfg_dict, out=out,
                             movie=store.movie_id(dataset or reference, cfg_dict),
                             manual=manual, dataset=dataset,
                             validate_structure=True)
        try:
            return os.fspath(z.path if hasattr(z, "path") else z.zip.filename), meta, z
        except Exception:
            z.close()
            raise

    reference = str(cfg_dict.get("reference_dataset") or datasets[0])
    if needs_step1:
        for dataset in datasets:
            path, meta, z = open_product("step1", f"survey_{dataset}", dataset)
            z.close()
            products.setdefault(dataset, {})["step1"] = path
            source["step1"][dataset] = _product_stamp(path)
    for dataset in datasets:
        k = cfg.k_for_dataset(dataset, cfg_dict)
        path, meta, z = open_product("step3", f"events_{dataset}_th{k:g}", dataset)
        z.close()
        event_shape, event_dtype = _npz_array_header(path, "events")
        density_shape, density_dtype = _npz_array_header(path, "density")
        if len(event_shape) != 2 or len(density_shape) != 2 or not all(density_shape):
            raise store.InvalidProduct(f"{dataset} 的 1c 产物结构不可读")
        arrays[dataset] = {"events": {"shape": event_shape, "dtype": event_dtype},
                           "density": {"shape": density_shape, "dtype": density_dtype}}
        products[dataset] = {"step3": path}
        fov_shape_px[dataset] = density_shape
        source["step3"][dataset] = _product_stamp(path)
    registration = {dataset: [0.0, 0.0, 1.0] for dataset in datasets}
    if needs_step5:
        path, meta, z = open_product("step5", "paired_comparison", manual=store.step5_manual(cfg_dict))
        try:
            registration = json.loads(str(z["registration_json"]))
        except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
            raise store.InvalidProduct("步骤 3（配准与固定颗粒）的配准产物结构或内容不可读") from exc
        finally:
            z.close()
        products[reference] = dict(products.get(reference, {}), step5=path)
        source["step5"] = _product_stamp(path)
    return {"densities": {}, "events": {}, "arrays": arrays, "products": products,
            "registration": registration, "reference_dataset": reference,
            "source": source, "pixel_nm": float(cfg_dict["pixel_nm"]),
            "fov_shape_px": fov_shape_px}


def _archive_path(z):
    """The file behind an opened product, for stamping before it is closed."""
    try:
        return os.fspath(z.path if hasattr(z, "path") else z.zip.filename)
    except Exception:
        return ""


def _product_stamp(path):
    """Identity of an upstream product without a configuration fingerprint.

    Name plus byte size, deliberately not the modification time. A config hash
    was stable across a re-run with the same parameters, so mapped ROIs
    survived one; an mtime is not, and would invalidate every ROI set on any
    re-run even when nothing scientific changed. Size keeps that stability and
    still moves when different parameters produce a different number of
    events.

    What it cannot catch is a re-run whose product happens to be the same size.
    That is the cost of dropping the fingerprint.
    """
    try:
        return f"{os.path.basename(path)}:{os.path.getsize(path)}"
    except OSError:
        return os.path.basename(path)


def load_context(cfg_dict, out, include_events=False, metadata_only=False):
    """Load only the exact Step 1/3/5 closure used by regional ROI work."""
    if metadata_only:
        return _metadata_context(cfg_dict, out)
    datasets = list(cfg_dict["datasets"])
    needs_step5 = store.regional_needs_step5(cfg_dict)
    needs_step1 = store.regional_needs_step1(cfg_dict)
    densities, events, fov_shape_px = {}, {}, {}
    source = {"step1": {}, "step3": {}, "step5": ""}
    if needs_step1:
        for dataset in datasets:
            z, meta = store.load("step1", f"survey_{dataset}", cfg_dict=cfg_dict,
                                 out=out, movie=store.movie_id(dataset, cfg_dict),
                                 dataset=dataset, validate_structure=True)
            step1_path = _archive_path(z)
            try:
                with z:
                    np.asarray(z["mean"])
            except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
                raise store.InvalidProduct(
                    f"步骤 2（概览投影）{dataset} 的投影产物结构或内容不可读") from exc
            source["step1"][dataset] = _product_stamp(step1_path)
    for dataset in datasets:
        k = cfg.k_for_dataset(dataset, cfg_dict)
        z, meta = store.load("step3", f"events_{dataset}_th{k:g}", cfg_dict=cfg_dict,
                             out=out, movie=store.movie_id(dataset, cfg_dict),
                             dataset=dataset, validate_structure=True)
        step3_path = _archive_path(z)
        try:
            with z:
                density = np.asarray(z["density"]).copy()
                if density.ndim != 2 or not all(density.shape):
                    raise ValueError("density 必须是非空二维图")
                densities[dataset] = density
                fov_shape_px[dataset] = [int(part) for part in density.shape]
                loaded_events = np.asarray(z["events"])
                if include_events:
                    events[dataset] = loaded_events.copy()
        except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
            raise store.InvalidProduct(
                f"{dataset} 的 1c 产物结构或内容不可读") from exc
        source["step3"][dataset] = _product_stamp(step3_path)
    reference = str(cfg_dict.get("reference_dataset") or datasets[0])
    registration = ({dataset: [0.0, 0.0, 1.0] for dataset in datasets}
                    if not needs_step5 else {reference: [0.0, 0.0, 1.0]})
    if needs_step5:
        z, meta = store.load("step5", "paired_comparison", cfg_dict=cfg_dict,
                             out=out, movie=store.movie_id(reference, cfg_dict),
                             manual=store.step5_manual(cfg_dict),
                             validate_structure=True)
        step5_path = _archive_path(z)
        try:
            with z:
                registration = json.loads(str(z["registration_json"]))
        except (KeyError, OSError, ValueError, json.JSONDecodeError,
                zipfile.BadZipFile) as exc:
            raise store.InvalidProduct("步骤 3（配准与固定颗粒）的配准产物结构或内容不可读") from exc
        source["step5"] = _product_stamp(step5_path)
    return {"densities": densities, "events": events,
            "registration": registration, "reference_dataset": reference,
            "source": source, "pixel_nm": float(cfg_dict["pixel_nm"]),
            "fov_shape_px": fov_shape_px}


def _load_step3_array(context, dataset, name):
    """Materialise exactly one Step 3 member from a metadata-only context."""
    try:
        path = os.fspath(context["products"][dataset]["step3"])
        expected = context["arrays"][dataset][name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"数据集 {dataset} 缺少可按需读取的 1c 产物") from exc
    try:
        with safi_mat.load(path) as z:
            # NpzFile materialises an independent ndarray for a compressed
            # member; retaining it after close needs no second full-size copy.
            array = np.asarray(z[name])
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise store.InvalidProduct(f"{dataset} 的 1c 产物成员 {name} 不可读") from exc
    if tuple(array.shape) != tuple(expected["shape"]) or array.dtype != expected["dtype"]:
        raise store.InvalidProduct(f"{dataset} 的 1c 产物成员 {name} 与元数据不一致")
    return array


def load_events(context, dataset):
    """Load one dataset's events only when its ROI row is about to render."""
    return _load_step3_array(context, dataset, "events")


def load_density(context, dataset):
    """Load one dataset's density only when its overview panel is about to draw."""
    return _load_step3_array(context, dataset, "density")


def validate_roi(value):
    """Normalise one finite, positive, rotated camera-pixel rectangle."""
    if not isinstance(value, dict):
        raise ValueError("ROI 必须是对象")
    try:
        centre = np.asarray(value["center"], float).reshape(2)
        width = float(value["width_px"])
        height = float(value["height_px"])
        angle = float(value["angle_deg"])
        raw_id = value["id"]
        if isinstance(raw_id, (bool, np.bool_)):
            raise ValueError
        roi_id = int(raw_id)
        if float(raw_id) != roi_id:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ROI 缺少有效的编号、中心、宽、高或角度") from exc
    if (not np.isfinite(centre).all() or not np.isfinite([width, height, angle]).all()
            or width <= 0 or height <= 0 or roi_id < 1):
        raise ValueError("ROI 几何必须是有限值，宽高为正且编号大于 0")
    return {"id": roi_id, "name": str(value.get("name") or f"ROI {roi_id}"),
            "center": centre.tolist(), "width_px": width, "height_px": height,
            "angle_deg": ((angle + 180.0) % 360.0) - 180.0}


def roi_polygon(value):
    """Return rectangle corners as (row, col), in stable winding order."""
    roi = validate_roi(value)
    half = np.array([[-roi["width_px"] / 2, -roi["height_px"] / 2],
                     [roi["width_px"] / 2, -roi["height_px"] / 2],
                     [roi["width_px"] / 2, roi["height_px"] / 2],
                     [-roi["width_px"] / 2, roi["height_px"] / 2]])
    theta = np.deg2rad(roi["angle_deg"])
    col = half[:, 0] * np.cos(theta) - half[:, 1] * np.sin(theta)
    row = half[:, 0] * np.sin(theta) + half[:, 1] * np.cos(theta)
    return np.column_stack((row + roi["center"][0], col + roi["center"][1]))


def map_roi(value, stored_registration):
    """Map a reference ROI into a moving dataset using the Step 5 convention."""
    roi = validate_roi(value)
    shift = np.asarray(stored_registration, float).reshape(-1)
    if len(shift) < 2 or not np.isfinite(shift[:2]).all():
        raise ValueError("配准平移必须包含有限的 row/col")
    roi["center"] = (np.asarray(roi["center"]) - shift[:2]).tolist()
    return roi


def select_roi_points(row_col, value):
    """Select closed-boundary points and return their straightened local axes."""
    roi = validate_roi(value)
    points = np.asarray(row_col, float).reshape(-1, 2)
    dr = points[:, 0] - roi["center"][0]
    dc = points[:, 1] - roi["center"][1]
    theta = np.deg2rad(roi["angle_deg"])
    local_x = dc * np.cos(theta) + dr * np.sin(theta)
    local_y = -dc * np.sin(theta) + dr * np.cos(theta)
    scale = max(1.0, float(np.max(np.abs(points))) if points.size else 1.0,
                *np.abs(roi["center"]), roi["width_px"], roi["height_px"])
    tol = 32 * np.spacing(scale)
    mask = ((np.abs(local_x) <= roi["width_px"] / 2 + tol)
            & (np.abs(local_y) <= roi["height_px"] / 2 + tol))
    return mask, local_x[mask], local_y[mask]


def common_extent_nm(rois, pixel_nm, recon_px_nm=20.0):
    """Centred shared axes covering each raster's actual fixed grid."""
    checked = [validate_roi(roi) for roi in rois]
    if not checked:
        raise ValueError("至少需要一个 ROI")
    pixel_nm = _positive(pixel_nm, "像元尺寸")
    recon_px_nm = _positive(recon_px_nm, "渲染像元")
    width = height = 0.0
    for roi in checked:
        own = _own_extent(roi, pixel_nm)
        for grid_nm in (pixel_nm, recon_px_nm):
            raster = _grid_extent(own, grid_nm)
            width = max(width, raster[2] - raster[0])
            height = max(height, raster[3] - raster[1])
    return (-width / 2, -height / 2, width / 2, height / 2)


def camera_histogram(x_nm, y_nm, pixel_nm, extent):
    """Unsmoothed camera-pixel counts on a fixed physical extent."""
    pixel_nm = _positive(pixel_nm, "像元尺寸")
    requested = _extent(extent)
    ny, nx, x0, y0 = _grid_spec(extent, pixel_nm)
    _check_pixels(ny, nx, pixel_nm)
    x = np.asarray(x_nm, float)
    y = np.asarray(y_nm, float)
    tol = 32 * np.spacing(max(1.0, *np.abs(requested)))
    keep = (np.isfinite(x) & np.isfinite(y)
            & (x >= requested[0] - tol) & (x <= requested[2] + tol)
            & (y >= requested[1] - tol) & (y <= requested[3] + tol))
    hist, _, _ = np.histogram2d(
        y[keep], x[keep],
        bins=[y0 + np.arange(ny + 1) * pixel_nm,
              x0 + np.arange(nx + 1) * pixel_nm])
    return hist.astype(np.float32)


def render_region(row_col, err_nm, roi, *, pixel_nm, recon_px_nm=20.0,
                  recon_mode="precision", recon_fixed_sigma_nm=30.0, extent=None,
                  dataset=None, fov_shape_px=None):
    """Render one straightened ROI without inventing events or stretching it.

    Every dataset uses the same physical extent. Pixels outside its own final
    ROI are set to black after rendering so Gaussian tails cannot enter padding.
    """
    roi = validate_roi(roi)
    pixel_nm = _positive(pixel_nm, "像元尺寸")
    recon_px_nm = _positive(recon_px_nm, "渲染像元")
    points = np.asarray(row_col, float).reshape(-1, 2)
    errors = np.asarray(err_nm, float).reshape(-1)
    if len(errors) != len(points):
        raise ValueError("定位误差数量必须与事件数一致")
    fov_shape_px = _fov_shape(fov_shape_px)
    mask, x_px, y_px = select_roi_points(points, roi)
    if fov_shape_px is not None:
        selected = points[mask]
        in_fov = ((selected[:, 0] >= 0) & (selected[:, 0] < fov_shape_px[0])
                  & (selected[:, 1] >= 0) & (selected[:, 1] < fov_shape_px[1]))
        selected_indices = np.flatnonzero(mask)
        mask = np.zeros(len(points), dtype=bool)
        mask[selected_indices[in_fov]] = True
        x_px, y_px = x_px[in_fov], y_px[in_fov]
    x_px, y_px, width_px, height_px, swapped = _render_axes(x_px, y_px, roi)
    selected_errors = errors[mask]
    if len(selected_errors) and (not np.isfinite(selected_errors).all()
                                 or not (selected_errors > 0).all()):
        label = f"数据集 {dataset}，" if dataset is not None else ""
        raise ValueError(
            f"{label}ROI {roi['id']} ({roi['name']}) 内定位误差必须是有限正值")
    own_extent = (-width_px * pixel_nm / 2, -height_px * pixel_nm / 2,
                  width_px * pixel_nm / 2, height_px * pixel_nm / 2)
    common = (common_extent_nm([roi], pixel_nm, recon_px_nm)
              if extent is None else _extent(extent))
    camera_extent = _grid_extent(own_extent, pixel_nm)
    render_extent = _grid_extent(own_extent, recon_px_nm)
    _validate_render_extent(common, camera_extent, render_extent)
    image, info = safi_recon.reconstruct(
        x_px * pixel_nm, y_px * pixel_nm, selected_errors, px_nm=recon_px_nm,
        mode=recon_mode, fixed_sigma_nm=recon_fixed_sigma_nm,
        extent=render_extent)
    recon_extent = (info["x0"], info["y0"],
                    info["x0"] + image.shape[1] * info["px_nm"],
                    info["y0"] + image.shape[0] * info["px_nm"])
    camera = camera_histogram(x_px * pixel_nm, y_px * pixel_nm, pixel_nm,
                              camera_extent)
    recon_valid = _region_mask(
        image.shape, recon_extent, own_extent,
        grid_px_nm=info["px_nm"], camera_pixel_nm=pixel_nm,
        roi=roi, swapped=swapped, fov_shape_px=fov_shape_px)
    image = np.where(recon_valid, image, 0)
    return {"n": int(mask.sum()), "mask": mask, "x_nm": x_px * pixel_nm,
            "y_nm": y_px * pixel_nm, "extent": recon_extent,
            "requested_extent": common, "reconstruction": image,
            "reconstruction_info": info, "camera": camera,
            "camera_extent": camera_extent,
            "shared_xlim": (common[0], common[2]),
            "shared_ylim": (common[1], common[3]),
            "reconstruction_valid_mask": recon_valid,
            "camera_valid_mask": np.ones(camera.shape, dtype=bool)}


def display_limit(images):
    """Positive-value p99.5 used by both independent and shared colour scales."""
    positive = []
    for image in images:
        values = np.asarray(image, float)
        values = values[np.isfinite(values) & (values > 0)]
        if len(values):
            positive.append(values)
    return float(np.percentile(np.concatenate(positive), 99.5)) if positive else 1.0


def _scale_bar(axis, extent):
    """Draw a physical-length bar without coupling it to raster dimensions."""
    width = extent[2] - extent[0]
    target = width / 4
    candidates = (10000, 5000, 2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1)
    length = next((value for value in candidates if value <= target), candidates[-1])
    x0 = extent[0] + width * .06
    y0 = extent[1] + (extent[3] - extent[1]) * .08
    axis.plot([x0, x0 + length], [y0, y0], color="white", linewidth=3,
              solid_capstyle="butt")
    label = f"{length / 1000:g} µm" if length >= 1000 else f"{length:g} nm"
    axis.text(x0 + length / 2, y0 - (extent[3] - extent[1]) * .04, label,
              color="white", ha="center", va="top", fontsize=8)


def context_fov_shapes(context, datasets):
    """Return audited FOV shapes, deriving only from already-loaded densities."""
    explicit = context.get("fov_shape_px")
    explicit = explicit if isinstance(explicit, dict) else {}
    densities = context.get("densities")
    densities = densities if isinstance(densities, dict) else {}
    shapes = {}
    for dataset in datasets:
        if dataset in explicit:
            shapes[dataset] = _fov_shape(explicit[dataset])
            continue
        density = np.asarray(densities.get(dataset))
        if density.ndim != 2 or not all(density.shape):
            raise ValueError(
                f"数据集 {dataset} 缺少可靠 FOV shape_px；请使用含二维 density 的 1c 产物重新加载")
        shapes[dataset] = tuple(int(part) for part in density.shape)
    return shapes


def _concentrations(cfg_dict, datasets):
    values = [float(value) for value in cfg_dict["concentrations"]]
    if (len(values) != len(datasets)
            or not np.isfinite(values).all() or any(value < 0 for value in values)):
        raise ValueError("浓度必须是与数据集一一对应的非负有限 nM 值")
    return values


def _source_caption(source):
    def short(value):
        if not value:
            return "none"
        if isinstance(value, dict) and len(value) == 1:
            value = next(iter(value.values()))
        elif isinstance(value, dict):
            value = hashlib.sha256(
                cfg.canonical_json(value).encode("utf-8")).hexdigest()
        return str(value)[:6]

    return " · ".join(f"S{step[-1]}:{short(source.get(step))}"
                       for step in ("step1", "step3", "step5"))


def _comparison_inputs(cfg_dict, context, state, roi_id):
    datasets = [str(value) for value in cfg_dict["datasets"]]
    concentrations = _concentrations(cfg_dict, datasets)
    validate_state(state, cfg_dict, context.get("source"))
    fov_shapes = context_fov_shapes(context, datasets)
    selected_rois = []
    for dataset in datasets:
        matches = [roi for roi in state["datasets"][dataset]["final_rois"]
                   if roi["id"] == roi_id]
        if len(matches) != 1:
            raise ValueError(f"数据集 {dataset} 缺少 ROI {roi_id}")
        selected_rois.append(matches[0])
    pixel_nm = _positive(cfg_dict["pixel_nm"], "像元尺寸")
    extent = common_extent_nm(selected_rois, pixel_nm, cfg_dict["recon_px_nm"])
    return datasets, concentrations, selected_rois, fov_shapes, pixel_nm, extent


def render_comparison_row(cfg_dict, dataset, roi, fov_shape_px, extent, events):
    """Render one dataset row, allowing callers to release its events promptly."""
    events = np.asarray(events, float)
    if events.ndim != 2 or events.shape[1] < len(sd.COLUMNS):
        raise ValueError(f"数据集 {dataset} 的 1c 事件列不完整")
    rows = events[:, sd.COL["row"]]
    cols = events[:, sd.COL["col"]]
    error_nm = np.hypot(events[:, sd.COL["err_x_nm"]],
                        events[:, sd.COL["err_y_nm"]]) / np.sqrt(2.0)
    return render_region(
        np.column_stack((rows, cols)), error_nm, roi,
        pixel_nm=_positive(cfg_dict["pixel_nm"], "像元尺寸"),
        recon_px_nm=cfg_dict["recon_px_nm"], recon_mode=cfg_dict["recon_mode"],
        recon_fixed_sigma_nm=cfg_dict["recon_fixed_sigma_nm"], extent=extent,
        dataset=dataset, fov_shape_px=fov_shape_px)


def plot_comparison(cfg_dict, context, state, roi_id):
    """Plot every dataset for one ROI with independent and shared scales."""
    datasets, concentrations, selected_rois, fov_shapes, pixel_nm, extent = (
        _comparison_inputs(cfg_dict, context, state, roi_id))
    if set(context.get("events", {})) != set(datasets):
        raise ValueError("区域重建缺少一个或多个数据集的 1c 事件")
    rendered = [render_comparison_row(cfg_dict, dataset, roi, fov_shapes[dataset],
                                      extent, context["events"][dataset])
                for dataset, roi in zip(datasets, selected_rois)]
    return plot_comparison_rendered(cfg_dict, context, state, roi_id, rendered,
                                    datasets=datasets, concentrations=concentrations,
                                    pixel_nm=pixel_nm)


def plot_comparison_rendered(cfg_dict, context, state, roi_id, rendered, *,
                             datasets=None, concentrations=None, pixel_nm=None):
    """Draw a comparison from compact per-row render results."""
    import matplotlib.pyplot as plt

    if datasets is None or concentrations is None or pixel_nm is None:
        datasets, concentrations, _rois, _fov, pixel_nm, _extent = (
            _comparison_inputs(cfg_dict, context, state, roi_id))
    if len(rendered) != len(datasets):
        raise ValueError("区域重建行数与数据集不一致")

    recon_shared = display_limit([item["reconstruction"] for item in rendered])
    camera_shared = display_limit([item["camera"] for item in rendered])
    titles = ("super-resolution · independent",
              "camera pixels · independent",
              "super-resolution · shared scale",
              "camera pixels · shared scale")
    fig, axes = plt.subplots(len(datasets), 4, squeeze=False,
                             figsize=(16.4, max(3.8, 3.7 * len(datasets))))
    for row, (dataset, concentration, item) in enumerate(
            zip(datasets, concentrations, rendered)):
        recon = item["reconstruction"]
        camera = item["camera"]
        panels = (
            (recon, item["extent"], display_limit([recon]), "none",
             cfg_dict["recon_px_nm"], "render pixel"),
            (camera, item["camera_extent"], display_limit([camera]), "nearest",
             pixel_nm, "camera pixel"),
            (recon, item["extent"], recon_shared, "none",
             cfg_dict["recon_px_nm"], "render pixel"),
            (camera, item["camera_extent"], camera_shared, "nearest",
             pixel_nm, "camera pixel"),
        )
        for column, (array, panel_extent, limit, interpolation, px, label) in enumerate(panels):
            axis = axes[row, column]
            image = axis.imshow(
                array, cmap="hot", vmin=0, vmax=max(float(limit), np.finfo(float).tiny),
                origin="upper", aspect="equal", interpolation=interpolation,
                extent=(panel_extent[0], panel_extent[2],
                        panel_extent[3], panel_extent[1]))
            axis.set_facecolor("black")
            if row == 0:
                axis.set_title(titles[column], fontsize=10)
            axis.set_xlabel(f"{float(px):g} nm/{label} · n={item['n']}")
            axis.set_ylabel(f"{dataset} · {concentration:g} nM\ny (nm)")
            axis.tick_params(labelsize=7)
            axis.set_xlim(item["shared_xlim"])
            axis.set_ylim(item["shared_ylim"][1], item["shared_ylim"][0])
            _scale_bar(axis, item["requested_extent"])
            fig.colorbar(image, ax=axis, fraction=.046, pad=.03)
    reference = next(roi for roi in state["reference_rois"] if roi["id"] == roi_id)
    width_nm = max(reference["width_px"], reference["height_px"]) * pixel_nm
    height_nm = min(reference["width_px"], reference["height_px"]) * pixel_nm
    fig.suptitle(
        f"ROI {roi_id}: {reference['name']} · reference: {state['reference_dataset']}"
        f" · {width_nm:g}×{height_nm:g} nm\n"
        f"upstream · {_source_caption(context.get('source', {}))}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .91))
    return fig


def plot_overview(context, state, *, datasets=None, density_loader=None,
                  row_done=None, concentrations=None):
    """Show full-field density plus automatic and final ROI polygons."""
    import matplotlib.pyplot as plt

    datasets = (list(context.get("densities", {})) if datasets is None
                else list(datasets))
    if not datasets or set(state.get("datasets", {})) != set(datasets):
        raise ValueError("ROI 状态与全视野数据集不一致")
    if density_loader is None:
        density_loader = context.get("densities", {}).__getitem__
    if concentrations is not None:
        concentrations = [float(value) for value in concentrations]
        if (len(concentrations) != len(datasets)
                or not np.isfinite(concentrations).all()
                or any(value < 0 for value in concentrations)):
            raise ValueError("浓度必须是与数据集一一对应的非负有限 nM 值")
    else:
        concentrations = [None] * len(datasets)
    reference = context.get("reference_dataset")
    colours = plt.get_cmap("tab10")
    colour_by_id = {roi["id"]: colours((roi["id"] - 1) % 10)
                    for roi in state["reference_rois"]}
    fig, axes = plt.subplots(1, len(datasets), squeeze=False,
                             figsize=(6.2 * len(datasets), 5.8))
    for axis, dataset, concentration in zip(axes[0], datasets, concentrations):
        density = density_loader(dataset)
        try:
            values = np.asarray(density, float)
            display = np.log1p(values)
            axis.imshow(display, cmap="gray", origin="upper",
                        interpolation="nearest", aspect="equal")
        finally:
            del density
        row = state["datasets"][dataset]
        for kind, linestyle, alpha, linewidth in (("final_rois", "-", 1.0, 1.6),
                                                   ("auto_rois", "--", .75, 3.0)):
            for roi in row[kind]:
                polygon = roi_polygon(roi)
                polygon = np.vstack((polygon, polygon[0]))
                colour = colour_by_id[roi["id"]]
                axis.plot(polygon[:, 1], polygon[:, 0], linestyle=linestyle,
                          color=colour, linewidth=linewidth, alpha=alpha)
                if kind == "final_rois":
                    axis.text(roi["center"][1], roi["center"][0], roi["name"],
                              color=colour, fontsize=9, ha="center", va="center")
        suffix = " (reference dataset)" if dataset == reference else ""
        concentration_label = ("" if concentration is None else
                               f" · {concentration:g} nM")
        axis.set_title(dataset + concentration_label + suffix)
        axis.set_xlabel("camera column (px)")
        axis.set_ylabel("camera row (px)")
        if row_done is not None:
            row_done(dataset)
    fig.suptitle(
        f"Full-field ROI overview · reference: {reference}\n"
        f"upstream · {_source_caption(context.get('source', {}))}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .90))
    return fig


def regional_fingerprint(cfg_dict, source, state, *, fov_shape_px):
    """Stable identity of every scientific/geometry input to a regional figure."""
    datasets = [str(value) for value in cfg_dict["datasets"]]
    concentrations = _concentrations(cfg_dict, datasets)
    payload = {
        "plot_algorithm": cfg.ALGO_VERSION["step6b"],
        "reference_dataset": str(cfg_dict["reference_dataset"]),
        "datasets": datasets, "source": source,
        "fov_shape_px": [[dataset, list(_fov_shape(fov_shape_px[dataset]))]
                         for dataset in datasets],
        "concentrations": concentrations, "concentration_unit": "nM",
        "rois": {
            "reference": [validate_roi(roi) for roi in state["reference_rois"]],
            "datasets": [
                {"dataset": dataset,
                 "auto": [validate_roi(roi) for roi in
                          state["datasets"][dataset]["auto_rois"]],
                 "final": [validate_roi(roi) for roi in
                           state["datasets"][dataset]["final_rois"]]}
                for dataset in datasets
            ],
        },
        "pixel_nm": float(cfg_dict["pixel_nm"]),
        "recon_px_nm": float(cfg_dict["recon_px_nm"]),
        "reconstruction": {
            "mode": str(cfg_dict["recon_mode"]),
            "fixed_sigma_nm": (float(cfg_dict["recon_fixed_sigma_nm"])
                               if cfg_dict["recon_mode"] == "fixed" else None),
        },
        "colour_rule": "positive-p99.5-v1",
    }
    return hashlib.sha256(cfg.canonical_json(payload).encode("utf-8")).hexdigest()


def validate_state(state, cfg_dict, source=None):
    """Reject stale or incomplete ROI state before rendering."""
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise ValueError("ROI 状态版本无效")
    datasets = [str(value) for value in cfg_dict.get("datasets", [])]
    reference = str(cfg_dict.get("reference_dataset") or "")
    if not datasets or not reference or reference not in datasets:
        raise ValueError("当前配置缺少有效参考数据集")
    if state.get("reference_dataset") != reference:
        raise ValueError("ROI 保存的参考数据集与当前配置不同")
    rois = _roi_list(state.get("reference_rois"), "参考 ROI")
    if not rois:
        raise ValueError("至少需要一个参考 ROI")
    ids = _ids(rois)
    _state_next_id(state.get("next_roi_id"), ids)
    rows = state.get("datasets")
    if not isinstance(rows, dict) or set(rows) != set(datasets):
        raise ValueError("ROI 状态缺少或多出数据集")
    for dataset in datasets:
        row = rows[dataset]
        if not isinstance(row, dict):
            raise ValueError(f"数据集 {dataset} 的 ROI 状态无效")
        auto = _roi_list(row.get("auto_rois"), f"{dataset} 自动 ROI")
        final = _roi_list(row.get("final_rois"), f"{dataset} 最终 ROI")
        if _identity(auto) != _identity(rois) or _identity(final) != _identity(rois):
            raise ValueError(f"数据集 {dataset} 的 ROI 身份、名称或顺序与参考不一致")
        if row.get("confirmed") is not True:
            raise ValueError(f"数据集 {dataset} 的 ROI 尚未确认")
    saved_source = state.get("source")
    needs_step5 = store.regional_needs_step5(cfg_dict)
    needs_step1 = store.regional_needs_step1(cfg_dict)
    if isinstance(saved_source, dict) and "step3" in saved_source:
        _context_source_hashes(saved_source, datasets, needs_step5, needs_step1)
    else:
        _source_hashes(saved_source, datasets)
    if source is not None:
        _context_source_hashes(source, datasets, needs_step5, needs_step1)
        if saved_source != source:
            raise ValueError("ROI 保存的上游来源闭包与当前的 1c 产物或配准结果（步骤 3）不同")
    return state


def mapped_state(reference_rois, reference_dataset, datasets, registrations, source,
                 pixel_nm=None):
    """Build a newly mapped state; moving datasets remain explicitly unconfirmed."""
    reference_rois, next_roi_id = _result_rois(reference_rois)
    reference_rois = _roi_list(reference_rois, "参考 ROI")
    ids = _ids(reference_rois)
    next_roi_id = _state_next_id(next_roi_id, ids)
    datasets = [str(value) for value in datasets]
    if not datasets or reference_dataset not in datasets:
        raise ValueError("参考数据集不在数据集列表中")
    rows = {}
    for dataset in datasets:
        mapped = (reference_rois if dataset == reference_dataset else
                  [map_roi(roi, registrations.get(dataset)) for roi in reference_rois])
        rows[dataset] = {"auto_rois": _copy_rois(mapped),
                         "final_rois": _copy_rois(mapped),
                         "confirmed": dataset == reference_dataset}
    now = time.time()
    return {"schema": SCHEMA, "reference_dataset": reference_dataset,
            "reference_rois": [dict(roi, pixel_nm_at_creation=pixel_nm)
                               for roi in _copy_rois(reference_rois)], "datasets": rows,
            "source": source, "next_roi_id": next_roi_id,
            "reference_confirmed": True, "created_at": now, "updated_at": now,
            "pixel_nm_at_creation": pixel_nm}


def context_changed(state, context):
    """Whether mappings are tied to a different upstream or pixel scale."""
    return bool(state) and (state.get("source") != context.get("source")
                            or state.get("pixel_nm_at_creation") != context.get("pixel_nm"))


def invalidated_state(state, context):
    """Keep only the reference draft after scientific inputs have changed."""
    now = time.time()
    return {"schema": SCHEMA, "reference_dataset": state.get("reference_dataset"),
            "reference_rois": state.get("reference_rois", []), "datasets": {},
            "source": context["source"], "next_roi_id": state.get("next_roi_id", 1),
            "reference_confirmed": False,
            "created_at": state.get("created_at", now), "updated_at": now,
            "pixel_nm_at_creation": context.get("pixel_nm")}


def _result_rois(value):
    """Accept the current confirmed-editor result and legacy bare ROI lists."""
    if isinstance(value, dict) and "rois" in value:
        return value["rois"], value.get("next_roi_id")
    return value, None


def _state_next_id(value, ids):
    """Validate the persistent ID watermark; old state infers the safe value."""
    floor = max(ids) + 1 if ids else 1
    if value is None:
        return floor
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("ROI 下一个编号必须是正整数")
    try:
        next_id = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ROI 下一个编号必须是正整数") from exc
    if next_id != value or next_id < floor:
        raise ValueError("ROI 下一个编号不能复用已有编号")
    return next_id


def safe_name(value):
    """Return a readable, bounded Windows-safe filename component."""
    raw = str(value).strip()
    name = _WINDOWS_INVALID.sub("_", raw).rstrip(" .") or "roi"
    if _WINDOWS_RESERVED.match(name):
        name = "_" + name
    if len(name.encode("utf-16-le")) // 2 <= _SAFE_NAME_UNITS:
        return name
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    budget = _SAFE_NAME_UNITS - len(digest) - 1
    prefix, used = [], 0
    for character in name:
        width = 2 if ord(character) > 0xffff else 1
        if used + width > budget:
            break
        prefix.append(character)
        used += width
    return ("".join(prefix).rstrip(" .") or "roi") + "_" + digest


def _positive(value, label):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(label + "必须是有限正值")
    return value


def _extent(value):
    values = np.asarray(value, float).reshape(4)
    if not np.isfinite(values).all() or values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError("渲染范围必须是有限且有正宽高")
    return tuple(values.tolist())


def _grid_spec(extent, pixel_nm):
    x0, y0, x1, y1 = _extent(extent)
    nx = safi_recon.grid_count(x1 - x0, pixel_nm)
    ny = safi_recon.grid_count(y1 - y0, pixel_nm)
    return ny, nx, (x0 + x1 - nx * pixel_nm) / 2, (y0 + y1 - ny * pixel_nm) / 2


def _grid_extent(extent, pixel_nm):
    ny, nx, x0, y0 = _grid_spec(extent, pixel_nm)
    return x0, y0, x0 + nx * pixel_nm, y0 + ny * pixel_nm


def _own_extent(roi, pixel_nm):
    width = max(roi["width_px"], roi["height_px"]) * pixel_nm
    height = min(roi["width_px"], roi["height_px"]) * pixel_nm
    return (-width / 2, -height / 2, width / 2, height / 2)


def _validate_render_extent(common, *raster_extents):
    scale = max(1.0, *np.abs(common),
                *(value for item in raster_extents for value in np.abs(item)))
    tolerance = 32 * np.spacing(scale)
    for raster in raster_extents:
        if (common[0] > raster[0] + tolerance or common[1] > raster[1] + tolerance
                or common[2] < raster[2] - tolerance
                or common[3] < raster[3] - tolerance):
            raise ValueError("共同画布不能小于规范化 ROI 的固定像元网格")


def _check_pixels(nr, nc, pixel_nm):
    if nr * nc > safi_recon.MAX_PIXELS:
        raise MemoryError(
            f"渲染网格 {nr}×{nc} = {nr*nc/1e6:.0f}M 像素，超过 "
            f"{safi_recon.MAX_PIXELS/1e6:.0f}M 上限。把「事件筛选」页的「渲染像元」调大 —— "
            f"当前 {pixel_nm:g} nm，改成 "
            f"{pixel_nm*np.sqrt(nr*nc/safi_recon.MAX_PIXELS):.0f} nm 即可")


def _render_axes(x_px, y_px, roi):
    """Straighten every ROI so its physical long axis is the horizontal axis."""
    if roi["height_px"] > roi["width_px"]:
        return y_px, -x_px, roi["height_px"], roi["width_px"], True
    return x_px, y_px, roi["width_px"], roi["height_px"], False


def _fov_shape(value):
    if value is None:
        return None
    shape = np.asarray(value, float).reshape(2)
    if (not np.isfinite(shape).all() or np.any(shape <= 0)
            or not np.all(shape == np.floor(shape))):
        raise ValueError("FOV shape_px 必须是两个正整数")
    return tuple(int(part) for part in shape)


def _region_mask(shape, grid_extent, roi_extent, *, grid_px_nm,
                 camera_pixel_nm, roi, swapped, fov_shape_px):
    x0, y0, _, _ = grid_extent
    rx0, ry0, rx1, ry1 = roi_extent
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    inside = ((x0 + (xx + .5) * grid_px_nm >= rx0)
              & (x0 + (xx + .5) * grid_px_nm <= rx1)
              & (y0 + (yy + .5) * grid_px_nm >= ry0)
              & (y0 + (yy + .5) * grid_px_nm <= ry1))
    if fov_shape_px is None:
        return inside
    local_x = (x0 + (xx + .5) * grid_px_nm) / camera_pixel_nm
    local_y = (y0 + (yy + .5) * grid_px_nm) / camera_pixel_nm
    if swapped:
        local_x, local_y = -local_y, local_x
    theta = np.deg2rad(roi["angle_deg"])
    rows = roi["center"][0] + local_x * np.sin(theta) + local_y * np.cos(theta)
    cols = roi["center"][1] + local_x * np.cos(theta) - local_y * np.sin(theta)
    return inside & (rows >= 0) & (rows < fov_shape_px[0]) & (cols >= 0) & (cols < fov_shape_px[1])


def _roi_list(value, label):
    if not isinstance(value, list):
        raise ValueError(label + "必须是列表")
    return [validate_roi(roi) for roi in value]


def _ids(rois):
    ids = [roi["id"] for roi in rois]
    if len(ids) != len(set(ids)):
        raise ValueError("ROI 编号不能重复")
    return set(ids)


def _identity(rois):
    """Ordered stable identity; geometry may vary across concentrations."""
    _ids(rois)
    return [(roi["id"], roi["name"]) for roi in rois]


def merge_geometry(baseline, edited):
    """Keep stable identity/audit fields while accepting only edited geometry."""
    baseline = list(baseline)
    expected = _roi_list(baseline, "原 ROI")
    rows, _next = _result_rois(edited)
    actual = _roi_list(rows, "编辑 ROI")
    if _identity(actual) != _identity(expected):
        raise ValueError("微调不能改变 ROI 的编号、名称或顺序")
    merged = []
    for raw, value in zip(baseline, actual):
        row = dict(raw)
        row.update(width_px=value["width_px"], height_px=value["height_px"],
                   angle_deg=value["angle_deg"], center=list(value["center"]))
        merged.append(row)
    return merged


def _copy_rois(rois):
    return [dict(roi, center=list(roi["center"])) for roi in rois]


def _source_hashes(value, datasets):
    if (not isinstance(value, dict) or not isinstance(value.get("events"), dict)
            or set(value["events"]) != set(datasets)
            or not isinstance(value.get("registration"), str)
            or any(not isinstance(event_hash, str)
                   or not _STAMP.fullmatch(event_hash)
                   for event_hash in value["events"].values())):
        raise ValueError("ROI 来源标识无效")
    def visit(item):
        if isinstance(item, dict):
            return bool(item) and all(visit(child) for child in item.values())
        return isinstance(item, str) and bool(_STAMP.fullmatch(item))
    if not visit(value):
        raise ValueError("ROI 来源标识无效")


def _context_source_hashes(value, datasets, needs_step5, needs_step1):
    """Validate the exact source closure returned by ``load_context``."""
    if not isinstance(value, dict) or set(value) != {"step1", "step3", "step5"}:
        raise ValueError("ROI 来源闭包无效")
    expected_step1 = set(datasets) if needs_step1 else None
    if (not isinstance(value["step1"], dict)
            or (set(value["step1"]) != expected_step1 if expected_step1 is not None
                else set(value["step1"]) not in (set(), set(datasets)))
            or not isinstance(value["step3"], dict)
            or set(value["step3"]) != set(datasets)
            or any(not isinstance(item, str) or not _STAMP.fullmatch(item)
                   for item in list(value["step1"].values())
                   + list(value["step3"].values()))
            or not isinstance(value["step5"], str)
            or (needs_step5 and not _STAMP.fullmatch(value["step5"]))
            or (not needs_step5 and value["step5"] != "")):
        raise ValueError("ROI 来源闭包无效")
