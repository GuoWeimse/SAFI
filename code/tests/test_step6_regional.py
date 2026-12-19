"""Figure-only regional reconstruction rendering and resumable routing."""
import contextlib
import copy
import gc
import io
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import weakref

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg
import safi_detect as sd
import safi_figures
import safi_progress
import safi_regional as regional
import safi_store as store
import step6_regional_recon as worker


checks = []


def check(label, condition):
    checks.append(bool(condition))
    if not condition:
        raise AssertionError(label)
    print("  ok  " + label)


def rejected(label, fn, text=""):
    try:
        fn()
    except ValueError as exc:
        check(label, not text or text in str(exc))
    else:
        check(label, False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_identity(path):
    stat = Path(path).stat()
    return digest(path), stat.st_size, stat.st_mtime_ns


def _matrix_name_and_data(payload, at):
    """A miMATRIX element's variable name and the offset of its first data byte.

    Its subelements are array flags, dimensions, name, then the data; any of
    them may be in the 4-byte small-element form.
    """
    import struct
    fields = []
    for _ in range(4):
        word = struct.unpack_from('<I', payload, at)[0]
        if word >> 16:                  # small element: size and type in one word
            nbytes, data, at = word >> 16, at + 4, at + 8
        else:
            nbytes = struct.unpack_from('<I', payload, at + 4)[0]
            data, at = at + 8, at + 8 + ((nbytes + 7) // 8) * 8
        fields.append((data, nbytes))
    name_at, name_len = fields[2]
    return bytes(payload[name_at:name_at + name_len]).decode('latin1'), fields[3][0]


def corrupt_member_crc(path, member):
    if str(path).endswith('.mat'):
        # Flip one byte of what SAFI reads for ``member``, header intact: the
        # array's data, or for a text member the layout that carries the text
        # (MAT products are uncompressed since 2026-10-22, checked by CRC-32).
        # A compressed product is damaged inside its zlib stream instead.
        import struct
        import zlib
        import safi_mat
        with safi_mat.load(path) as archive:
            spec = archive.layout.get(member, {})
        target = "SAFI_layout_json" if "text" in spec else spec.get("name", member)
        payload = bytearray(Path(path).read_bytes())
        offset = 128
        while offset + 8 <= len(payload):
            kind, size = struct.unpack_from('<II', payload, offset)
            if kind == 15:
                raw = zlib.decompress(payload[offset + 8:offset + 8 + size])
                if member.encode() in raw:
                    payload[offset + 8 + size - 1] ^= 1
                    Path(path).write_bytes(payload)
                    return
                offset += 8 + size
                continue
            name, data_at = _matrix_name_and_data(payload, offset + 8)
            if name == target:
                payload[data_at] ^= 1
                Path(path).write_bytes(payload)
                return
            offset += 8 + ((size + 7) // 8) * 8
        raise AssertionError(f'MAT member not found: {member}')
    import zipfile
    with zipfile.ZipFile(path) as archive:
        crc = archive.getinfo(member + ".npy").CRC.to_bytes(4, "little")
    payload = bytearray(Path(path).read_bytes())
    payload[payload.rfind(crc)] ^= 1
    Path(path).write_bytes(payload)


def event(row, col, error):
    value = np.zeros(len(sd.COLUMNS), float)
    value[sd.COL["row"]] = row
    value[sd.COL["col"]] = col
    value[sd.COL["err_x_nm"]] = error
    value[sd.COL["err_y_nm"]] = error
    return value


def fixture(structure, control_state):
    datasets = ["A"] if structure == "single" else ["A", "B"]
    source = {
        "step1": ({name: ("1" if name == "A" else "2") * 64
                   for name in datasets} if structure == "multi" else {}),
        "step3": {name: ("3" if name == "A" else "4") * 64
                  for name in datasets},
        "step5": "5" * 64 if structure == "multi" else "",
    }
    reference_rois = [
        {"id": 1, "name": "active", "center": [8.0, 8.0],
         "width_px": 6.0, "height_px": 4.0, "angle_deg": 0.0},
        {"id": 2, "name": "empty", "center": [20.0, 20.0],
         "width_px": 4.0, "height_px": 3.0, "angle_deg": 10.0},
    ]
    rows = {}
    for index, dataset in enumerate(datasets):
        auto = copy.deepcopy(reference_rois)
        final = copy.deepcopy(reference_rois)
        if index:
            for roi in auto + final:
                roi["center"][1] += 1.0
        rows[dataset] = {"auto_rois": auto, "final_rois": final,
                         "confirmed": True}
    state = {"schema": 1, "reference_dataset": "A",
             "reference_rois": copy.deepcopy(reference_rois),
             "datasets": rows, "source": copy.deepcopy(source),
             "next_roi_id": 3}
    value = dict(cfg.DEFAULTS, datasets=datasets, dataset_structure=structure,
                 control_state=control_state, reference_dataset="A",
                 regional_roi_state=state, pixel_nm=106.4, recon_px_nm=20.0,
                 recon_mode="precision", recon_fixed_sigma_nm=30.0)
    value["concentrations"] = ([13.7] if structure == "single" else
                               [13.7, 0.0] if control_state == "with_control" else
                               [13.7, 42.9])
    context = {
        "densities": {name: np.arange(24 * 24, dtype=float).reshape(24, 24)
                      + index for index, name in enumerate(datasets)},
        "events": {name: np.vstack([event(8.0, 8.0 + index, 12.0)])
                   for index, name in enumerate(datasets)},
        "registration": {name: [0.0, -float(index), 1.0]
                         for index, name in enumerate(datasets)},
        "reference_dataset": "A", "source": copy.deepcopy(source),
    }
    return value, context


excluded = (".pdf", ".csv", ".xlsx", ".npz", ".pkl", ".h5", ".vsz", ".py",
            ".svg")


def images(paths):
    """6B's images: fingerprinted PNGs (no SVG since D-056); the .pyzw
    beside each PNG (D-055) is counted on its own."""
    return [p for p in paths if str(p).lower().endswith(".png")]

with tempfile.TemporaryDirectory() as root:
    first_cfg = first_context = first_out = multi_out = None
    for number, (structure, control_state) in enumerate((
            ("single", "without_control"),
            ("multi", "without_control"),
            ("multi", "with_control")), 1):
        value, context = fixture(structure, control_state)
        out = Path(root, f"out{number}")
        result = worker.run(value, context, out=str(out))
        figures = sorted(path for path in out.rglob("*") if path.is_file())
        names = [path.name for path in figures]
        check(f"{structure}/{control_state} worker succeeds", result == 0)
        check(f"{structure}/{control_state} writes overview and one PNG per ROI",
              sum(name.endswith(".png") and "reconstruction" in name
                  for name in names) == 2
              and sum(name.startswith("roi_overview_") and name.endswith(".png")
                      for name in names) == 1
              and len(images(figures)) == 3)
        check(f"{structure}/{control_state} keeps a .pyzw beside every PNG",
              sorted(p.stem for p in figures if p.suffix == ".pyzw")
              == sorted(p.stem for p in figures if p.suffix == ".png"))
        check(f"{structure}/{control_state} creates no excluded output type",
              not any(path.name.lower().endswith(excluded) for path in figures))
        if structure == "single":
            check("single concentration writes inside the flat output root",
                  all(path.parent.parent == out for path in figures))
            first_cfg, first_context, first_out = value, context, out
        else:
            check(f"{control_state} multi concentration writes inside the flat output root",
                  all(path.parent.parent == out for path in figures))
            if control_state == "without_control":
                multi_out = out

    movie_dir = Path(root, "real-movies")
    movie_dir.mkdir()
    real_cfg, _ = fixture("multi", "without_control")
    real_cfg.update(src=str(movie_dir), dataset_paths="A=A.npy;B=B.npy",
                    k=5, dataset_k="A=5;B=5")
    real_out = Path(root, "real-load-output")
    real_products = []
    for index, dataset in enumerate(real_cfg["datasets"]):
        np.save(movie_dir / f"{dataset}.npy",
                np.full((2, 24, 24), index + 1, dtype=np.uint16))
        movie = store.movie_id(dataset, real_cfg)
        real_products.append(store.save(
            "step1", f"survey_{dataset}", {"mean": np.ones((3, 3))},
            cfg_dict=real_cfg, movie=movie, out=real_out, dataset=dataset))
        real_products.append(store.save(
            "step3", f"events_{dataset}_th5",
            {"events": np.vstack([event(8.0, 8.0 + index, 12.0)]),
             "density": np.ones((24, 24))}, cfg_dict=real_cfg, movie=movie,
            out=real_out, dataset=dataset))
    registration = {"A": [0.0, 0.0, 1.0], "B": [0.0, -1.0, 0.95]}
    real_products.append(store.save(
        "step5", "paired_comparison",
        {"centres": np.array([[8.0, 8.0]]),
         "registration_json": np.array(json.dumps(registration))},
        cfg_dict=real_cfg, movie=store.movie_id("A", real_cfg), out=real_out,
        manual=store.step5_manual(real_cfg)))
    real_context = regional.load_context(real_cfg, real_out, include_events=True)
    metadata_context = regional.load_context(real_cfg, real_out, metadata_only=True)
    check("metadata-only closure records paths headers FOV and provenance without arrays",
          not metadata_context["events"] and not metadata_context["densities"]
          and metadata_context["fov_shape_px"] == {"A": (24, 24), "B": (24, 24)}
          and metadata_context["arrays"]["A"]["events"]["shape"] == (1, len(sd.COLUMNS))
          and metadata_context["arrays"]["A"]["events"]["dtype"] == np.dtype(float)
          and os.path.isfile(metadata_context["products"]["A"]["step3"])
          and metadata_context["source"] == real_context["source"])
    real_state = regional.mapped_state(
        real_cfg["regional_roi_state"]["reference_rois"], "A",
        real_cfg["datasets"], real_context["registration"], real_context["source"])
    for row in real_state["datasets"].values():
        row["confirmed"] = True
    real_cfg["regional_roi_state"] = real_state
    real_before = {path: file_identity(path) for path in real_products}
    check("worker succeeds through the real load_context path",
          worker.run(real_cfg, out=str(real_out)) == 0)
    check("real Step 1/3/5 products remain byte-size-time identical after worker read",
          real_before == {path: file_identity(path) for path in real_products})
    damaged_members = (
        (real_products[1], "events"),
        (real_products[1], "density"),
        (real_products[-1], "centres"),
        (real_products[-1], "registration_json"),
    )
    for damaged_path, member in damaged_members:
        original_bytes = Path(damaged_path).read_bytes()
        try:
            corrupt_member_crc(damaged_path, member)
            # make the run read the member: with every figure still in place
            # it reuses them, and they were drawn before the damage. (The
            # compressed format once failed at open here, but only because
            # these synthetic arrays are tiny: opening reads no array, and a
            # full-size compressed array is checked only when it is read too.)
            for drawn in list(Path(real_out).rglob("regional_reconstruction")):
                shutil.rmtree(drawn)
            try:
                worker.run(real_cfg, out=str(real_out))
            except store.InvalidProduct as exc:
                check(f"production worker rejects CRC-damaged {member} structurally",
                      "不可读" in str(exc))
            else:
                check(f"production worker rejects CRC-damaged {member} structurally", False)
        finally:
            Path(damaged_path).write_bytes(original_bytes)

    mean_bytes = Path(real_products[0]).read_bytes()
    try:
        corrupt_member_crc(real_products[0], "mean")
        check("production worker ignores unrelated Step1 survey corruption",
              worker.run(real_cfg, out=str(real_out)) == 0)
    finally:
        Path(real_products[0]).write_bytes(mean_bytes)

    figure = regional.plot_comparison(first_cfg, first_context,
                                      first_cfg["regional_roi_state"], 1)
    data_axes = [axis for axis in figure.axes if axis.images]
    titles = ("super-resolution · independent",
              "camera pixels · independent",
              "super-resolution · shared scale",
              "camera pixels · shared scale")
    check("comparison has four fixed columns per dataset",
          len(data_axes) == 4 and tuple(axis.get_title() for axis in data_axes) == titles)
    check("comparison adds no display smoothing",
          [axis.images[0].get_interpolation() for axis in data_axes]
          == ["none", "nearest", "none", "nearest"])
    check("comparison labels actual render and camera pixels and n=1",
          sum("n=1" in axis.get_xlabel() for axis in data_axes) == 4
          and "20 nm" in data_axes[0].get_xlabel()
          and "106.4 nm" in data_axes[1].get_xlabel())
    comparison_title = figure._suptitle.get_text()
    figure.canvas.draw()
    title_bounds = figure._suptitle.get_window_extent()
    check("comparison title includes ROI reference size and Step 3/5 provenance",
          all(text in comparison_title for text in
              ("ROI 1", "active", "reference: A", "638.4×425.6 nm",
               "S3:", "S5:")))
    check("comparison title remains inside the rendered PNG canvas",
          title_bounds.x0 >= figure.bbox.x0 and title_bounds.x1 <= figure.bbox.x1
          and title_bounds.y0 >= figure.bbox.y0 and title_bounds.y1 <= figure.bbox.y1)
    check("all four comparison panels share identical physical axis limits",
          len({axis.get_xlim() for axis in data_axes}) == 1
          and len({axis.get_ylim() for axis in data_axes}) == 1)
    check("comparison uses a physical scale bar in every panel",
          all(axis.lines and any("nm" in text.get_text() or "µm" in text.get_text()
                                 for text in axis.texts) for axis in data_axes))
    plt.close(figure)

    concentration_cfg, concentration_context = fixture("multi", "without_control")
    concentration_figure = regional.plot_comparison(
        concentration_cfg, concentration_context,
        concentration_cfg["regional_roi_state"], 1)
    concentration_axes = [axis for axis in concentration_figure.axes if axis.images]
    concentration_labels = [axis.get_ylabel() for axis in concentration_axes]
    check("13.7 and 42.9 nM reach the rendered axes",
          concentration_labels.count("A · 13.7 nM\ny (nm)") == 4
          and concentration_labels.count("B · 42.9 nM\ny (nm)") == 4
          and any("roi01_" in path.name for path in multi_out.rglob("*.png")))
    plt.close(concentration_figure)

    control_cfg, control_context = fixture("multi", "with_control")
    control_figure = regional.plot_comparison(
        control_cfg, control_context, control_cfg["regional_roi_state"], 1)
    control_labels = [axis.get_ylabel() for axis in control_figure.axes if axis.images]
    check("zero-concentration control is explicitly labelled with nM units",
          control_labels.count("B · 0 nM\ny (nm)") == 4)
    plt.close(control_figure)

    bar_cfg = copy.deepcopy(first_cfg)
    bar_roi = {"id": 1, "name": "scale", "center": [8.0, 8.0],
               "width_px": 20.3, "height_px": 8.1, "angle_deg": 0.0}
    bar_state = copy.deepcopy(first_cfg["regional_roi_state"])
    bar_state["reference_rois"] = [copy.deepcopy(bar_roi)]
    bar_state["next_roi_id"] = 2
    for row in bar_state["datasets"].values():
        row["auto_rois"] = [copy.deepcopy(bar_roi)]
        row["final_rois"] = [copy.deepcopy(bar_roi)]
    bar_cfg["regional_roi_state"] = bar_state
    bar_figure = regional.plot_comparison(bar_cfg, first_context, bar_state, 1)
    bar_axes = [axis for axis in bar_figure.axes if axis.images]
    def scale_length(axis):
        line = axis.lines[0]
        points = np.column_stack((line.get_xdata(), line.get_ydata()))
        return np.ptp(axis.transData.inverted().transform(
            line.get_transform().transform(points))[:, 0])
    check("20.3px camera and SR panels draw the same 500nm data scale bar",
          len(bar_axes) == 4 and np.allclose([scale_length(axis) for axis in bar_axes],
                                              500.0))
    plt.close(bar_figure)

    check("legacy context safely derives FOV shape from loaded density",
          regional.context_fov_shapes(first_context, ["A"])["A"] == (24, 24))
    rejected("missing FOV and density is refused before figure generation",
             lambda: regional.context_fov_shapes({"events": {"A": np.empty((0, 1))}}, ["A"]),
             "FOV")
    missing_fov_context = copy.deepcopy(first_context)
    missing_fov_context["densities"] = {"A": np.array(0)}
    missing_fov_out = Path(root, "missing-fov-output")
    rejected("worker refuses a context without an auditable FOV before output",
             lambda: worker.run(first_cfg, missing_fov_context, out=str(missing_fov_out)),
             "FOV")
    check("missing-FOV rejection creates no output folder", not missing_fov_out.exists())

    empty_figure = regional.plot_comparison(first_cfg, first_context,
                                            first_cfg["regional_roi_state"], 2)
    empty_axes = [axis for axis in empty_figure.axes if axis.images]
    check("empty ROI is rendered honestly as n=0 black panels",
          all("n=0" in axis.get_xlabel() and not np.asarray(axis.images[0].get_array()).any()
              for axis in empty_axes))
    plt.close(empty_figure)

    overview = regional.plot_overview(first_context,
                                      first_cfg["regional_roi_state"])
    overview_axes = [axis for axis in overview.axes if axis.images]
    check("overview shows log1p full-field density",
          len(overview_axes) == 1
          and np.array_equal(np.asarray(overview_axes[0].images[0].get_array()),
                             np.log1p(first_context["densities"]["A"])))
    check("overview distinguishes final solid and automatic dashed ROIs",
          "-" in [line.get_linestyle() for line in overview_axes[0].lines]
          and "--" in [line.get_linestyle() for line in overview_axes[0].lines])
    overview_styles = [line.get_linestyle() for line in overview_axes[0].lines]
    overview_widths = [line.get_linewidth() for line in overview_axes[0].lines]
    check("coincident automatic outlines remain visible over final outlines",
          overview_styles == ["-", "-", "--", "--"]
          and min(overview_widths[2:]) > max(overview_widths[:2]))
    check("overview explicitly marks the reference dataset",
          "reference" in overview_axes[0].get_title().lower())
    overview_title = overview._suptitle.get_text()
    overview.canvas.draw()
    overview_bounds = overview._suptitle.get_window_extent()
    check("overview title includes reference and Step 3/5 provenance",
          all(text in overview_title for text in ("reference: A", "S3:", "S5:")))
    check("overview title remains inside the rendered PNG canvas",
          overview_bounds.x0 >= overview.bbox.x0 and overview_bounds.x1 <= overview.bbox.x1
          and overview_bounds.y0 >= overview.bbox.y0 and overview_bounds.y1 <= overview.bbox.y1)
    labelled_state = copy.deepcopy(concentration_cfg["regional_roi_state"])
    labelled_state["datasets"]["C"] = copy.deepcopy(
        labelled_state["datasets"]["B"])
    labelled_context = dict(
        concentration_context,
        densities=dict(concentration_context["densities"], C=np.ones((24, 24))))
    labelled_overview = regional.plot_overview(
        labelled_context, labelled_state, datasets=["A", "B", "C"],
        concentrations=[13.7, 42.9, 0.0])
    labelled_titles = [axis.get_title() for axis in labelled_overview.axes if axis.images]
    labelled_paths = safi_figures.save_images_only(
        labelled_overview, str(Path(root, "labelled-overview.png")),
        artifact_fingerprint="a" * 64)
    check("overview PNG rows show dataset and concentration while retaining reference",
          labelled_titles == ["A · 13.7 nM (reference dataset)",
                              "B · 42.9 nM", "C · 0 nM"]
          and set(labelled_paths) == {"png"}
          and Path(labelled_paths["png"]).is_file())
    plt.close(labelled_overview)
    streamed_overview = regional.plot_overview(
        dict(first_context, densities={}), first_cfg["regional_roi_state"],
        datasets=["A"], density_loader=first_context["densities"].__getitem__)
    streamed_image = next(axis for axis in streamed_overview.axes if axis.images).images[0]
    check("streamed overview preserves density values and image extent",
          np.array_equal(np.asarray(streamed_image.get_array()),
                         np.asarray(overview_axes[0].images[0].get_array()))
          and tuple(streamed_image.get_extent())
          == tuple(overview_axes[0].images[0].get_extent()))
    plt.close(streamed_overview)
    plt.close(overview)

    expected_render = regional.regional_fingerprint(
        first_cfg, first_context["source"], first_cfg["regional_roi_state"],
        fov_shape_px=regional.context_fov_shapes(first_context, ["A"]))
    expected_overview = hashlib.sha256(
        f"{expected_render}:overview".encode("utf-8")).hexdigest()
    check("regional filenames carry a collision-resistant render fingerprint",
          all(expected_render[:12] in path.stem
              for path in first_out.rglob("*.png")))
    expected_roi = hashlib.sha256(
        f"{expected_render}:roi:1".encode("utf-8")).hexdigest()
    roi_png = next(path for path in first_out.rglob("*.png")
                   if path.name.startswith("roi01_"))
    overview_png = next(path for path in first_out.rglob("*.png")
                        if path.name.startswith("roi_overview_"))
    check("ROI and overview PNGs carry their own artifact fingerprints",
          safi_figures.image_is_complete(str(roi_png), expected_roi)
          and safi_figures.image_is_complete(str(overview_png), expected_overview)
          and not safi_figures.image_is_complete(str(roi_png), expected_overview))

    original_context_loader = regional.load_context
    context_modes = []
    try:
        regional.load_context = lambda *args, **kwargs: (
            context_modes.append(kwargs.get("metadata_only", False))
            or original_context_loader(*args, **kwargs))
        check("complete resume loads only the metadata closure",
              worker.run(real_cfg, out=str(real_out)) == 0
              and context_modes == [True])
    finally:
        regional.load_context = original_context_loader

    missing_real = next(path for path in real_out.rglob("*.png")
                        if path.name.startswith("roi01_"))
    missing_real.unlink()
    event_loads, density_loads = [], []
    original_load_events = regional.load_events
    original_load_density = regional.load_density
    try:
        regional.load_events = lambda context, dataset: (
            event_loads.append(dataset)
            or original_load_events(context, dataset))
        regional.load_density = lambda context, dataset: (
            density_loads.append(dataset)
            or original_load_density(context, dataset))
        check("one missing ROI streams one event table per dataset without density loads",
              worker.run(real_cfg, out=str(real_out)) == 0
              and event_loads == ["A", "B"] and not density_loads)
    finally:
        regional.load_events = original_load_events
        regional.load_density = original_load_density

    five_cfg, _five_context = fixture("multi", "without_control")
    five_datasets = ["A", "B", "C", "D", "E"]
    five_source = {"step1": {name: (str(index + 1) * 64)
                              for index, name in enumerate(five_datasets)},
                   "step3": {name: (str(index + 5) * 64)
                              for index, name in enumerate(five_datasets)},
                   "step5": "a" * 64}
    five_roi = copy.deepcopy(five_cfg["regional_roi_state"]["reference_rois"][:1])
    five_cfg.update(datasets=five_datasets, concentrations=[1., 2., 3., 4., 5.],
                    regional_roi_state={
                        "schema": 1, "reference_dataset": "A",
                        "reference_rois": copy.deepcopy(five_roi),
                        "datasets": {name: {"auto_rois": copy.deepcopy(five_roi),
                                              "final_rois": copy.deepcopy(five_roi),
                                              "confirmed": True}
                                     for name in five_datasets},
                        "source": copy.deepcopy(five_source), "next_roi_id": 2})
    five_full = {"events": {name: np.vstack([event(8., 8., 12.)])
                              for name in five_datasets},
                 "densities": {name: np.ones((24, 24)) for name in five_datasets},
                 "fov_shape_px": {name: (24, 24) for name in five_datasets},
                 "registration": {name: [0., 0., 1.] for name in five_datasets},
                 "reference_dataset": "A", "source": copy.deepcopy(five_source)}
    five_product_dir = Path(root, "five-products")
    five_product_dir.mkdir()
    five_products, five_arrays = {}, {}
    for index, name in enumerate(five_datasets):
        path = five_product_dir / f"{name}.npz"
        np.savez_compressed(
            path, events=five_full["events"][name],
            density=np.full((24, 24), index + 1, dtype=np.int32))
        event_shape, event_dtype = regional._npz_array_header(path, "events")
        density_shape, density_dtype = regional._npz_array_header(path, "density")
        five_products[name] = {"step3": str(path)}
        five_arrays[name] = {
            "events": {"shape": event_shape, "dtype": event_dtype},
            "density": {"shape": density_shape, "dtype": density_dtype},
        }
    five_metadata = dict(
        five_full, events={}, densities={}, products=five_products,
        arrays=five_arrays)
    five_out = Path(root, "five-streaming")
    check("five-dataset fixture creates its initial figures",
          worker.run(five_cfg, five_full, out=str(five_out)) == 0)
    no_loads = []
    original_load_events = regional.load_events
    original_load_density = regional.load_density
    try:
        regional.load_events = lambda *_args: no_loads.append("events")
        regional.load_density = lambda *_args: no_loads.append("density")
        check("all-valid five-dataset resume loads no arrays",
              worker.run(five_cfg, five_metadata, out=str(five_out)) == 0
              and not no_loads)
    finally:
        regional.load_events = original_load_events
        regional.load_density = original_load_density
    missing_five_roi = next(path for path in five_out.rglob("*.png")
                            if path.name.startswith("roi01_"))
    missing_five_roi.unlink()
    one_state = five_cfg["regional_roi_state"]
    roi_mb = worker._required_memory_mb(
        five_cfg, five_metadata, one_state, five_datasets, [True], False)
    rejected("five-dataset ROI real path rejects just below its budget",
             lambda: worker.run(dict(five_cfg, mem_budget_mb=roi_mb - .01),
                                five_metadata, out=str(five_out)),
             "内存预算不足")
    check("near-budget ROI refusal leaves the missing figure untouched",
          not missing_five_roi.exists())
    live_events = {"now": 0, "peak": 0}

    class TrackedEvents:
        def __init__(self, value):
            self.value = value
            live_events["now"] += 1
            live_events["peak"] = max(live_events["peak"], live_events["now"])

        def __array__(self, dtype=None):
            return np.asarray(self.value, dtype=dtype)

        def __del__(self):
            live_events["now"] -= 1

    try:
        regional.load_events = lambda _context, dataset: TrackedEvents(
            five_full["events"][dataset])
        regional.load_density = lambda *_args: (_ for _ in ()).throw(
            AssertionError("valid overview must not load density"))
        check("five datasets keep at most one event table live near the ROI budget",
              worker.run(dict(five_cfg, mem_budget_mb=roi_mb + .01),
                         five_metadata, out=str(five_out)) == 0
              and live_events == {"now": 0, "peak": 1})
    finally:
        regional.load_events = original_load_events
        regional.load_density = original_load_density

    tiny_budget = copy.deepcopy(five_cfg)
    tiny_budget["mem_budget_mb"] = 0.001
    tiny_out = Path(root, "tiny-regional-budget")
    rejected("regional memory budget is rejected before any output",
             lambda: worker.run(tiny_budget, five_full, out=str(tiny_out)),
             "内存预算不足")
    check("regional memory rejection creates no output folder", not tiny_out.exists())

    overview_mb = worker._required_memory_mb(
        five_cfg, five_metadata, one_state, five_datasets, [False], True)
    roi_low = dict(five_cfg, mem_budget_mb=roi_mb - .01)
    roi_high = dict(five_cfg, mem_budget_mb=roi_mb + .01)
    overview_low = dict(five_cfg, mem_budget_mb=overview_mb - .01)
    overview_high = dict(five_cfg, mem_budget_mb=overview_mb + .01)
    rejected("ROI-only near-budget low edge rejects",
             lambda: worker._check_memory_budget(roi_low, five_metadata, one_state,
                                                   five_datasets, [True], False),
             "内存预算不足")
    worker._check_memory_budget(roi_high, five_metadata, one_state,
                                five_datasets, [True], False)
    rejected("overview-only near-budget low edge rejects",
             lambda: worker._check_memory_budget(overview_low, five_metadata, one_state,
                                                   five_datasets, [False], True),
             "内存预算不足")
    worker._check_memory_budget(overview_high, five_metadata, one_state,
                                five_datasets, [False], True)
    runtime_events = dict(five_metadata, events={"A": np.zeros((5000, len(sd.COLUMNS)))})
    check("runtime event nbytes raises the ROI-only dynamic estimate",
          worker._required_memory_mb(five_cfg, runtime_events, one_state,
                                     five_datasets, [True], False) > roi_mb)

    two_roi_required = worker._required_memory_mb(
        first_cfg, first_context, first_cfg["regional_roi_state"], ["A"],
        [True, True], False)
    one_roi_required = worker._required_memory_mb(
        first_cfg, first_context, first_cfg["regional_roi_state"], ["A"],
        [True, False], False)
    check("two sequential ROIs use the largest per-ROI peak, not their sum",
          two_roi_required == one_roi_required)
    two_roi_run_required = worker._required_memory_mb(
        first_cfg, first_context, first_cfg["regional_roi_state"], ["A"],
        [True, True], True)
    rejected("two-ROI near-budget low edge rejects before output",
             lambda: worker.run(
                 dict(first_cfg, mem_budget_mb=two_roi_run_required - .01),
                 first_context, out=str(Path(root, "two-roi-budget-low"))),
             "内存预算不足")

    release_out = Path(root, "two-roi-release")
    figure_refs = []
    original_plot_rendered = regional.plot_comparison_rendered
    try:
        def tracked_plot_rendered(*args, **kwargs):
            if figure_refs:
                gc.collect()
                check("the first ROI figure is unreachable before plotting ROI 2",
                      figure_refs[-1]() is None)
            figure = original_plot_rendered(*args, **kwargs)
            figure_refs.append(weakref.ref(figure))
            return figure
        regional.plot_comparison_rendered = tracked_plot_rendered
        check("two-ROI run succeeds just above its peak budget",
              worker.run(dict(first_cfg, mem_budget_mb=two_roi_run_required + .01),
                         first_context, out=str(release_out)) == 0)
    finally:
        regional.plot_comparison_rendered = original_plot_rendered

    oversized = copy.deepcopy(first_cfg)
    for roi in oversized["regional_roi_state"]["reference_rois"]:
        roi["width_px"] = roi["height_px"] = 1465.0
    for row in oversized["regional_roi_state"]["datasets"].values():
        for roi in row["auto_rois"] + row["final_rois"]:
            roi["width_px"] = roi["height_px"] = 1465.0
    oversized_out = Path(root, "oversized-regional")
    render_calls = []
    original_render_row = regional.render_comparison_row
    try:
        regional.render_comparison_row = lambda *args, **kwargs: (
            render_calls.append(True) or original_render_row(*args, **kwargs))
        try:
            worker.run(oversized, first_context, out=str(oversized_out))
        except MemoryError as exc:
            message = str(exc)
            check("60M grid refusal reports required and allowed pixels",
                  "超过" in message and "60M 上限" in message)
        else:
            check("60M grid refusal reports required and allowed pixels", False)
    finally:
        regional.render_comparison_row = original_render_row
    check("60M grid refusal happens before renderer and output directory",
          not render_calls and not oversized_out.exists())

    original_run = worker.run
    memory_report = io.StringIO()
    try:
        def out_of_memory(*_args, **_kwargs):
            raise MemoryError("渲染网格 61M 像素，超过 60M 上限")
        worker.run = out_of_memory
        with contextlib.redirect_stdout(memory_report):
            memory_status = worker.main()
    except MemoryError:
        memory_status = None
    finally:
        worker.run = original_run
    check("worker main reports MemoryError structurally and returns status 2",
          memory_status == 2 and "61M" in memory_report.getvalue()
          and "Traceback" not in memory_report.getvalue())

    runtime_memory_out = Path(root, "runtime-plot-memory")
    original_plot_rendered = regional.plot_comparison_rendered
    try:
        def plot_out_of_memory(*_args, **_kwargs):
            raise MemoryError("plot allocation failed")
        regional.plot_comparison_rendered = plot_out_of_memory
        try:
            worker.run(first_cfg, first_context, out=str(runtime_memory_out))
        except MemoryError:
            pass
        else:
            check("plot MemoryError propagates to the structured main boundary", False)
    finally:
        regional.plot_comparison_rendered = original_plot_rendered
    check("plot MemoryError leaves no partial image or atomic-save temporary",
          not list(runtime_memory_out.rglob("*.png"))
          and not list(runtime_memory_out.rglob("*.svg"))
          and not list(runtime_memory_out.rglob(".safi_figure_*")))

    missing_five_overview = next(path for path in five_out.rglob("*.png")
                                 if path.name.startswith("roi_overview_"))
    missing_five_overview.unlink()
    live_densities = {"now": 0, "peak": 0}

    class TrackedDensity:
        def __init__(self, value):
            self.value = value
            live_densities["now"] += 1
            live_densities["peak"] = max(live_densities["peak"],
                                           live_densities["now"])

        def __array__(self, dtype=None):
            return np.asarray(self.value, dtype=dtype)

        def __del__(self):
            live_densities["now"] -= 1

    original_load_density = regional.load_density
    try:
        def tracked_density(context, dataset):
            with np.load(context["products"][dataset]["step3"],
                         allow_pickle=False) as archive:
                return TrackedDensity(np.asarray(archive["density"]))
        regional.load_density = tracked_density
        check("five-dataset overview keeps at most one raw density live",
              worker.run(dict(five_cfg, mem_budget_mb=overview_mb + .01),
                         five_metadata, out=str(five_out)) == 0
              and live_densities == {"now": 0, "peak": 1})
    finally:
        regional.load_density = original_load_density

    int_cfg, _int_full = fixture("single", "without_control")
    int_cfg["regional_roi_state"]["reference_rois"] = copy.deepcopy(
        int_cfg["regional_roi_state"]["reference_rois"][:1])
    int_cfg["regional_roi_state"]["next_roi_id"] = 2
    for row in int_cfg["regional_roi_state"]["datasets"].values():
        row["auto_rois"] = copy.deepcopy(row["auto_rois"][:1])
        row["final_rois"] = copy.deepcopy(row["final_rois"][:1])
    int_density = np.arange(1024 * 1024, dtype=np.int32).reshape(1024, 1024)
    int_product = Path(root, "int32-density.npz")
    int_events = np.vstack([event(8., 8., 12.)])
    np.savez_compressed(int_product, events=int_events, density=int_density)
    int_event_shape, int_event_dtype = regional._npz_array_header(
        int_product, "events")
    int_density_shape, int_density_dtype = regional._npz_array_header(
        int_product, "density")
    check("overview budget uses the actual int32 NPZ header nbytes",
          int_density_dtype == np.dtype(np.int32)
          and int(np.prod(int_density_shape, dtype=np.int64))
          * int_density_dtype.itemsize == int_density.nbytes)
    int_context = {
        "events": {}, "densities": {}, "products": {"A": {"step3": str(int_product)}},
        "arrays": {"A": {
            "events": {"shape": int_event_shape, "dtype": int_event_dtype},
            "density": {"shape": int_density_shape, "dtype": int_density_dtype}}},
        "fov_shape_px": {"A": int_density_shape},
        "registration": {"A": [0., 0., 1.]}, "reference_dataset": "A",
        "source": copy.deepcopy(int_cfg["regional_roi_state"]["source"]),
    }
    int_roi_mb = worker._required_memory_mb(
        int_cfg, int_context, int_cfg["regional_roi_state"], ["A"], [True], False)
    int_overview_mb = worker._required_memory_mb(
        int_cfg, int_context, int_cfg["regional_roi_state"], ["A"], [False], True)
    def independent_save_floor_mb(shapes):
        pixels = [int(np.prod(shape, dtype=np.int64)) for shape in shapes]
        held_axes = sum(pixels) * np.dtype(np.float64).itemsize
        largest = max(pixels)
        normalised = largest * np.dtype(np.float64).itemsize
        colourmapped = largest * 4 * np.dtype(np.float64).itemsize
        # Colormap indexing/masks and RGBA resampling coexist with the two
        # arrays above; 3 float64-equivalent words is a conservative floor.
        intermediates = largest * 3 * np.dtype(np.float64).itemsize
        canvas = (int(np.ceil(6.2 * len(shapes) * 140))
                  * int(np.ceil(5.8 * 140)) * 4)
        return float(held_axes + normalised + colourmapped + intermediates
                     + canvas * 2 + 16 * 1024**2) / 1024**2
    single_save_floor = independent_save_floor_mb([int_density_shape])
    three_shapes = [(1800, 1800)] * 3
    three_context = {
        "densities": {},
        "arrays": {name: {"density": {"shape": shape, "dtype": np.dtype(np.int32)}}
                   for name, shape in zip(("A", "B", "C"), three_shapes)},
    }
    three_guard = worker._required_memory_mb(
        five_cfg, three_context, one_state, ["A", "B", "C"], [False], True)
    three_save_floor = independent_save_floor_mb(three_shapes)
    check("overview guard covers independent Matplotlib save lower bounds",
          single_save_floor >= 83.93 and three_save_floor >= 287.04
          and int_overview_mb >= single_save_floor
          and three_guard >= three_save_floor)
    check("int32 overview log1p and rendering dominate the ROI phase budget",
          int_overview_mb > int_roi_mb)
    int_required_mb = worker._required_memory_mb(
        int_cfg, int_context, int_cfg["regional_roi_state"], ["A"], [True], True)
    int_pixels = int(np.prod(int_density_shape, dtype=np.int64))
    int_canvas = (int(np.ceil(6.2 * 140)) * int(np.ceil(5.8 * 140)) * 4)
    old_guard_mb = float(int_density.nbytes + int_pixels * (8 + 16)
                         + int_canvas * 2 + 16 * 1024**2) / 1024**2
    middle_budget_mb = (old_guard_mb + int_required_mb) / 2
    check("real-path regression budget lies above old guard and below new guard",
          old_guard_mb < middle_budget_mb < int_required_mb)
    int_low_out = Path(root, "int32-overview-low")
    rejected("int32 overview real path rejects a budget the old guard accepted",
             lambda: worker.run(dict(int_cfg, mem_budget_mb=middle_budget_mb),
                                int_context, out=str(int_low_out)),
             "内存预算不足")
    check("int32 overview budget refusal creates no directory or figure",
          not int_low_out.exists() and not list(int_low_out.rglob("*.png")))
    int_high_out = Path(root, "int32-overview-high")
    check("int32 overview real path succeeds just above its budget",
          worker.run(dict(int_cfg, mem_budget_mb=int_required_mb + .01),
                     int_context, out=str(int_high_out)) == 0
          and len(list(int_high_out.rglob("*.png"))) == 2)

    progress_out = Path(root, "regional-progress")
    progress_log = io.StringIO()
    with contextlib.redirect_stdout(progress_log):
        check("regional worker emits structured progress",
              worker.run(first_cfg, first_context, out=str(progress_out)) == 0)
    progress_rows = [safi_progress.parse(line) for line in progress_log.getvalue().splitlines()]
    progress_rows = [row for row in progress_rows if row]
    percentages = [100.0 * row["done"] / row["total"] for row in progress_rows]
    progress_labels = [row["label"] for row in progress_rows]
    check("regional progress is monotonic and reports metadata, datasets, ROI n and saves",
          percentages[0] == 0.0 and percentages[-1] == 100.0
          and percentages == sorted(percentages)
          and any("元数据" in label for label in progress_labels)
          and any("dataset 1/1" in label and "ROI 1/2" in label
                  and "n=1" in label for label in progress_labels)
          and any("dataset 1/1" in label and "全视野" in label
                  for label in progress_labels)
          and any("ROI 2/2" in label and "保存" in label
                  for label in progress_labels))

    original = sorted(path for path in first_out.rglob("*") if path.is_file())
    times = {path: path.stat().st_mtime_ns for path in original}
    missing = next(path for path in original
                   if path.suffix == ".png" and "roi01_" in path.name)
    missing.unlink()
    time.sleep(0.02)
    check("resume after one missing PNG succeeds",
          worker.run(first_cfg, first_context, out=str(first_out)) == 0)
    check("resume regenerates only the missing image (and its .pyzw)",
          missing.is_file()
          and all(path.stat().st_mtime_ns == stamp
                  for path, stamp in times.items()
                  if path not in (missing, missing.with_suffix(".pyzw"))))

    # an image of ours with damaged pixels still declares its fingerprint in
    # the PNG's text chunk, so the resume repairs it in place (D-056)
    current = sorted(path for path in first_out.rglob("*") if path.is_file())
    times = {path: path.stat().st_mtime_ns for path in current}
    damaged = next(path for path in current
                   if path.suffix == ".png" and "roi01_" in path.name)
    data = bytearray(damaged.read_bytes())
    data[data.index(b"IDAT") + 8] ^= 0xFF
    damaged.write_bytes(bytes(data))
    check("an own PNG with damaged pixels still says whose it is",
          safi_figures.image_fingerprint(str(damaged)) == expected_roi
          and not safi_figures.image_is_complete(str(damaged)))
    time.sleep(0.02)
    check("resume repairs the damaged own PNG under the same name",
          worker.run(first_cfg, first_context, out=str(first_out)) == 0
          and safi_figures.image_is_complete(str(damaged), expected_roi)
          and all(path.stat().st_mtime_ns == stamp
                  for path, stamp in times.items()
                  if path not in (damaged, damaged.with_suffix(".pyzw"))))

    current = sorted(path for path in first_out.rglob("*") if path.is_file())
    times = {path: path.stat().st_mtime_ns for path in current}
    wrong_figure = plt.figure()
    wrong_paths = safi_figures.save_images_only(
        wrong_figure, str(Path(root, "wrong", "other.png")),
        artifact_fingerprint="f" * 64)
    plt.close(wrong_figure)
    foreign_png = next(path for path in current
                       if path.suffix == ".png"
                       and path.name.startswith("roi_overview_"))
    shutil.copyfile(wrong_paths["png"], foreign_png)
    foreign_png_stamp = foreign_png.stat().st_mtime_ns
    check("valid foreign PNG is rejected for the expected overview",
          safi_figures.image_is_complete(foreign_png, "f" * 64)
          and not safi_figures.image_is_complete(foreign_png, expected_overview))
    time.sleep(0.02)
    check("resume after a valid foreign PNG succeeds",
          worker.run(first_cfg, first_context, out=str(first_out)) == 0)
    # a whole PNG of another fingerprint at our readable name proves no
    # ownership without the SVG that used to vouch (D-056): it is left
    # alone, and the overview is drawn under the full-hash name
    redrawn = [path for path in first_out.rglob("roi_overview_*.png")
               if path != foreign_png
               and safi_figures.image_is_complete(str(path), expected_overview)]
    check("a valid foreign PNG is left alone; the overview goes under the full-hash name",
          foreign_png.stat().st_mtime_ns == foreign_png_stamp
          and len(redrawn) == 1 and expected_render[12:] in redrawn[0].name
          and all(path.stat().st_mtime_ns == stamp for path, stamp in times.items()
                  if path != foreign_png))


    changed_cfg = copy.deepcopy(first_cfg)
    changed_state = changed_cfg["regional_roi_state"]
    changed_state["reference_rois"][0]["angle_deg"] = 17.0
    for row in changed_state["datasets"].values():
        row["auto_rois"][0]["angle_deg"] = 17.0
        row["final_rois"][0]["angle_deg"] = 17.0
    old_names = {path.name for path in first_out.rglob("*") if path.is_file()}
    check("changed ROI angle completes under a new fingerprint",
          worker.run(changed_cfg, first_context, out=str(first_out)) == 0)
    new_names = {path.name for path in first_out.rglob("*") if path.is_file()}
    check("changed ROI angle retains the first fingerprinted figure set",
          old_names < new_names and len(images(new_names - old_names)) == 3)

    collision_cfg = copy.deepcopy(first_cfg)
    collision_cfg["regional_roi_state"]["reference_rois"] = copy.deepcopy(
        collision_cfg["regional_roi_state"]["reference_rois"][:1])
    collision_cfg["regional_roi_state"]["next_roi_id"] = 2
    for row in collision_cfg["regional_roi_state"]["datasets"].values():
        row["auto_rois"] = copy.deepcopy(row["auto_rois"][:1])
        row["final_rois"] = copy.deepcopy(row["final_rois"][:1])
    collision_out = Path(root, "fingerprint-collision")
    shared_short = "abcdef123456"
    first_hash = shared_short + "1" * 52
    second_hash = shared_short + "2" * 52
    current_hash = [first_hash]
    original_regional_fingerprint = regional.regional_fingerprint
    try:
        regional.regional_fingerprint = lambda *_args, **_kwargs: current_hash[0]
        check("first collision fixture renders", worker.run(
            collision_cfg, first_context, out=str(collision_out)) == 0)
        first_generation = {path.name for path in collision_out.rglob("*")
                            if path.is_file()}
        first_roi_png = next(
            path for path in collision_out.rglob("roi01_*.png")
            if path.stem.endswith(shared_short))
        first_roi_base = str(first_roi_png.with_suffix(""))
        first_roi_fingerprint = worker._artifact_fingerprint(
            first_hash, "roi:1")
        check("first full hash owns the readable 12-digit base",
              worker._image_complete(first_roi_base, first_roi_fingerprint)
              and first_hash not in first_roi_png.name)

        current_hash[0] = second_hash
        check("second collision fixture renders", worker.run(
            collision_cfg, first_context, out=str(collision_out)) == 0)
        both_generations = {path.name for path in collision_out.rglob("*")
                            if path.is_file()}
        second_roi_png = next(
            path for path in collision_out.rglob("roi01_*.png")
            if second_hash[12:] in path.name)
        second_roi_base = str(second_roi_png.with_suffix(""))
        second_roi_fingerprint = worker._artifact_fingerprint(
            second_hash, "roi:1")
        roi_collision_files = list(collision_out.rglob("roi01_*.*"))
        check("same-12 full hashes keep two separately owned ROI PNGs",
              len(images(roi_collision_files)) == 2
              and first_generation < both_generations
              and len(images(both_generations - first_generation)) == 2
              and worker._image_complete(first_roi_base, first_roi_fingerprint)
              and worker._image_complete(second_roi_base, second_roi_fingerprint))

        stable_identities = {
            path: file_identity(path) for path in collision_out.rglob("*")
            if path.is_file()}
        current_hash[0] = first_hash
        check("first colliding hash rerun reuses its owned pair",
              worker.run(collision_cfg, first_context,
                         out=str(collision_out)) == 0
              and all(file_identity(path) == identity
                      for path, identity in stable_identities.items()))
        current_hash[0] = second_hash
        check("second colliding hash rerun reuses its collision pair",
              worker.run(collision_cfg, first_context,
                         out=str(collision_out)) == 0
              and all(file_identity(path) == identity
                      for path, identity in stable_identities.items()))

        first_roi_png.unlink()
        current_hash[0] = first_hash
        check("a deleted readable ROI PNG is drawn again under its short name",
              worker.run(collision_cfg, first_context,
                         out=str(collision_out)) == 0
              and worker._image_complete(first_roi_base, first_roi_fingerprint))
        first_owned = {
            path: file_identity(path) for path in collision_out.rglob("roi01_*.*")
            if second_hash[12:] not in path.name}
        second_roi_png.write_bytes(b"damaged PNG")
        current_hash[0] = second_hash
        # no SVG beside it to vouch for it any more (D-056): a damaged
        # collision PNG proves no owner, so it is refused, not overwritten
        rejected("a damaged collision PNG is refused rather than overwritten",
                 lambda: worker.run(collision_cfg, first_context,
                                    out=str(collision_out)),
                 "所有权")
        check("the refusal leaves the readable short image untouched",
              all(file_identity(path) == identity
                  for path, identity in first_owned.items()))
        second_roi_png.unlink()
        check("with the damaged file gone the collision image is drawn again",
              worker.run(collision_cfg, first_context,
                         out=str(collision_out)) == 0
              and worker._image_complete(second_roi_base, second_roi_fingerprint)
              and all(file_identity(path) == identity
                      for path, identity in first_owned.items()))

        third_hash = "fedcba654321" + "3" * 52
        current_hash[0] = third_hash
        before_third = {path.name for path in collision_out.rglob("*")
                        if path.is_file()}
        check("a changed full render fingerprint creates another generation",
              worker.run(collision_cfg, first_context,
                         out=str(collision_out)) == 0
              and len(images({path.name for path in collision_out.rglob("*")
                              if path.is_file()} - before_third)) == 2)

        current_hash[0] = first_hash
        legacy_png = first_roi_png.with_name(
            first_roi_png.name.replace(shared_short, first_hash[:6]))
        shutil.copyfile(first_roi_png, legacy_png)
        legacy_identity = file_identity(legacy_png)
        first_roi_png.unlink()
        check("six-digit historical output is not mistaken for current ownership",
              worker.run(collision_cfg, first_context,
                         out=str(collision_out)) == 0
              and first_roi_png.is_file()
              and file_identity(legacy_png) == legacy_identity)
    finally:
        regional.regional_fingerprint = original_regional_fingerprint

    stale = copy.deepcopy(first_context)
    stale["source"]["step3"]["A"] = "9" * 64
    rejected("stale upstream closure is refused before rendering",
             lambda: worker.run(first_cfg, stale, out=str(Path(root, "stale"))),
             "来源")
    unconfirmed = copy.deepcopy(first_cfg)
    unconfirmed["regional_roi_state"]["datasets"]["A"]["confirmed"] = False
    rejected("unconfirmed ROI state is refused before rendering",
             lambda: worker.run(unconfirmed, first_context,
                                out=str(Path(root, "unconfirmed"))),
             "尚未确认")
    no_rois = copy.deepcopy(first_cfg)
    no_rois["regional_roi_state"]["reference_rois"] = []
    for row in no_rois["regional_roi_state"]["datasets"].values():
        row["auto_rois"] = []
        row["final_rois"] = []
    no_rois_out = Path(root, "no-rois")
    rejected("empty ROI state is refused before worker creates output",
             lambda: worker.run(no_rois, first_context, out=str(no_rois_out)),
             "参考 ROI")
    check("empty ROI worker leaves no output directory", not no_rois_out.exists())

    interrupted_out = Path(root, "interrupted-regional")
    try:
        worker.run(first_cfg, first_context, out=str(interrupted_out),
                   stop_check=lambda: True)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("regional interrupt was ignored")
    check("dataset-boundary interruption writes no half figure",
          not list(interrupted_out.rglob("*.png")) and not list(interrupted_out.rglob("*.svg")))
    check("interrupted regional run resumes cleanly",
          worker.run(first_cfg, first_context, out=str(interrupted_out)) == 0)

    concurrent_out = Path(root, "concurrent-regional")
    check("concurrent fixture creates valid plan",
          worker.run(first_cfg, first_context, out=str(concurrent_out)) == 0)
    original_image = worker._image_complete
    calls = {"n": 0}
    try:
        def flips_valid_to_missing(base, fingerprint):
            calls["n"] += 1
            return original_image(base, fingerprint) and calls["n"] < 5
        worker._image_complete = flips_valid_to_missing
        rejected("planned-valid artifact changed concurrently never renders",
                 lambda: worker.run(first_cfg, first_context, out=str(concurrent_out)),
                 "并发修改")
    finally:
        worker._image_complete = original_image

    stale_tmp = concurrent_out / ".safi_figure_1_old.png"
    live_tmp = concurrent_out / ".safi_figure_2_live.png"
    stale_tmp.write_bytes(b"old"); live_tmp.write_bytes(b"live")
    os.utime(stale_tmp, (time.time() - 25 * 3600,) * 2)
    worker._cleanup_stale_temps(str(concurrent_out))
    check("temporary cleanup keeps active peer tmp and removes only stale tmp",
          not stale_tmp.exists() and live_tmp.exists())

print(f"\n{sum(checks)}/{len(checks)} passed")
