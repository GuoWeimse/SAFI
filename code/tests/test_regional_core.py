"""Deterministic geometry and rendering inputs for Step 6B regions."""
import copy
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg
import safi_recon as recon
import safi_regional as regional


checks = []


def check(label, condition):
    checks.append(bool(condition))
    if not condition:
        raise AssertionError(label)
    print("  ok  " + label)


def rejects(label, fn):
    try:
        fn()
    except ValueError:
        check(label, True)
    else:
        check(label, False)


def memory_limit(label, fn):
    try:
        fn()
    except MemoryError as exc:
        check(label, "超过" in str(exc))
    else:
        check(label, False)


def limited_memory(label, fn):
    old_limit = regional.safi_recon.MAX_PIXELS
    regional.safi_recon.MAX_PIXELS = 1
    try:
        memory_limit(label, fn)
    finally:
        regional.safi_recon.MAX_PIXELS = old_limit


roi = {"id": 1, "name": "rod", "center": [50.0, 70.0],
       "width_px": 20.0, "height_px": 8.0, "angle_deg": 30.0}
corners = regional.roi_polygon(roi)
check("polygon has four finite row/column corners",
      corners.shape == (4, 2) and np.isfinite(corners).all())

axis = np.deg2rad(roi["angle_deg"])
edge = [roi["center"][0] + np.sin(axis) * roi["width_px"] / 2,
        roi["center"][1] + np.cos(axis) * roi["width_px"] / 2]
outside = [edge[0] + np.sin(axis) * 0.001,
           edge[1] + np.cos(axis) * 0.001]
mask, x, y = regional.select_roi_points(np.array([edge, outside]), roi)
check("closed edge is included and just-outside point rejected",
      mask.tolist() == [True, False])

decimal_roi = dict(roi, width_px=20.3, height_px=8.1, angle_deg=33.3)
decimal_corners = regional.roi_polygon(decimal_roi)
check("floating point rotated corners retain the closed boundary",
      regional.select_roi_points(decimal_corners, decimal_roi)[0].tolist()
      == [True, True, True, True])

large_roi = dict(roi, center=[1000.1, 1000.2], width_px=1.1,
                 height_px=1.3, angle_deg=17.0)
check("large-coordinate rotated corners retain the closed boundary",
      regional.select_roi_points(regional.roi_polygon(large_roi), large_roi)[0].tolist()
      == [True, True, True, True])
for centre in ([1000.1, 1000.2], [10000.1, 10000.2]):
    boundary_roi = dict(large_roi, center=centre)
    boundary_points = regional.roi_polygon(boundary_roi)
    boundary_render = regional.render_region(boundary_points, np.full(4, 8.0),
                                             boundary_roi, pixel_nm=106.4)
    check("large-coordinate closed boundaries retain all camera counts",
          boundary_render["n"] == 4 and boundary_render["camera"].sum() == 4)

mapped = regional.map_roi(roi, [2.25, -1.5, 0.9])
check("Step5 alignment sign maps reference into moving coordinates",
      np.allclose(mapped["center"], [47.75, 71.5])
      and mapped["width_px"] == roi["width_px"]
      and mapped["angle_deg"] == roi["angle_deg"])

extent = regional.common_extent_nm([
    dict(roi, width_px=20.0, height_px=8.0),
    dict(roi, width_px=30.0, height_px=6.0)], 106.4)
check("common canvas takes max physical dimensions",
      np.allclose(extent, [-1600.0, -430.0, 1600.0, 430.0]))

camera_extent = (-20.3 * 106.4 / 2, -20.3 * 106.4 / 2,
                 20.3 * 106.4 / 2, 20.3 * 106.4 / 2)
camera = regional.camera_histogram([1000.0], [0.0], 106.4, camera_extent)
check("camera bins retain fixed physical 106.4 nm pixels",
      camera.shape == (21, 21) and camera[10, 19] == 1 and camera.sum() == 1)
check("camera bins exclude coordinates outside the requested extent",
      not regional.camera_histogram([1100.0], [0.0], 106.4, camera_extent).any())
integer_span = 3 * 106.4
integer_camera = regional.camera_histogram(
    [0.0], [0.0], 106.4,
    (-integer_span / 2, -106.4 / 2, integer_span / 2, 106.4 / 2))
wide_span = 100.3 * 106.4
wide_camera = regional.camera_histogram(
    [0.0], [0.0], 106.4,
    (-wide_span / 2, -106.4 / 2, wide_span / 2, 106.4 / 2))
check("one robust grid counter snaps only floating-point integer spans",
      recon.grid_count(integer_span, 106.4) == 3
      and integer_camera.shape == (1, 3)
      and wide_camera.shape == (1, 101)
      and np.isclose(regional._grid_extent(
          (-wide_span / 2, -106.4 / 2, wide_span / 2, 106.4 / 2),
          106.4)[2] - regional._grid_extent(
              (-wide_span / 2, -106.4 / 2, wide_span / 2, 106.4 / 2),
              106.4)[0], 101 * 106.4))
memory_limit("camera histogram obeys the render memory limit",
             lambda: regional.camera_histogram([], [], 1.0,
                                               (0.0, 0.0, 100000.0, 100000.0)))
limited_memory("actual camera canvas obeys the render memory limit",
               lambda: regional.render_region(np.empty((0, 2)), np.empty(0),
                                              dict(roi, width_px=2.0, height_px=2.0),
                                              pixel_nm=20.0,
                                              extent=(-40.0, -40.0, 40.0, 40.0)))

empty, info = recon.reconstruct([], [], [], px_nm=20.0,
                                extent=(-100.0, -60.0, 100.0, 60.0))
check("empty explicit extent keeps the requested canvas",
      empty.shape == (6, 10) and info["n"] == 0)
check("empty full-field reconstruction retains its safe fallback",
      recon.reconstruct([], [], [], px_nm=20.0)[0].shape == (1, 1))
memory_limit("empty explicit extent obeys the render memory limit",
             lambda: recon.reconstruct([], [], [], px_nm=1.0,
                                       extent=(0.0, 0.0, 100000.0, 100000.0)))

single = regional.render_region(np.array([[50.0, 70.0]]), np.array([12.0]), roi,
                                pixel_nm=106.4)
check("one event uses the default 20 nm precision render",
      single["n"] == 1 and single["reconstruction"].shape == (43, 107)
      and single["reconstruction_info"]["px_nm"] == 20.0)
check("one event camera image keeps the actual camera pixel",
      single["camera"].shape == (8, 20) and single["camera"].sum() == 1)
decimal_render = regional.render_region(decimal_corners, np.full(4, 8.0),
                                        decimal_roi, pixel_nm=106.4)
check("closed-boundary events retain their camera counts",
      decimal_render["n"] == 4 and decimal_render["camera"].sum() == 4)

outside_roi = dict(roi, center=[600.0, 700.0])
outside_render = regional.render_region(np.array([[50.0, 70.0]]),
                                        np.array([12.0]), outside_roi,
                                        pixel_nm=106.4)
check("entirely outside FOV produces an honest n=0 canvas",
      outside_render["n"] == 0
      and outside_render["reconstruction"].shape == (43, 107)
      and not outside_render["reconstruction"].any())

partial = regional.render_region(np.array([[50.0, 70.0], [60.0, 80.0]]),
                                 np.array([12.0, 12.0]),
                                 dict(roi, center=[50.0, 65.0]), pixel_nm=106.4)
check("partly outside FOV retains the fixed canvas",
      partial["reconstruction"].shape == (43, 107) and partial["n"] >= 0)
check("camera bins sum to selected events",
      partial["camera"].sum() == partial["n"])

check("positive p99.5 limits are independent of zeros",
      regional.display_limit([np.array([0.0, 1.0, 2.0, 100.0])])
      == np.percentile([1.0, 2.0, 100.0], 99.5))
check("empty image limits are a visible black scale",
      regional.display_limit([np.zeros((2, 2))]) == 1.0)
rejects("non-finite ROI geometry is rejected",
        lambda: regional.validate_roi(dict(roi, width_px=float("nan"))))
for bad_id in (True, 1.5):
    rejects("boolean and fractional ROI IDs are rejected",
            lambda bad_id=bad_id: regional.validate_roi(dict(roi, id=bad_id)))

cfg_dict = dict(cfg.DEFAULTS, datasets=["A", "B"], reference_dataset="A",
                concentrations=[13.7, 42.9], pixel_nm=106.4)
source = {"events": {"A": "a" * 64, "B": "b" * 64},
          "registration": "c" * 64}
state = {"schema": 1, "reference_dataset": "A", "reference_rois": [roi],
         "datasets": {
             "A": {"auto_rois": [roi], "final_rois": [roi], "confirmed": True},
             "B": {"auto_rois": [mapped], "final_rois": [mapped], "confirmed": True},
         }, "source": source}
fov_shapes = {"A": [64, 80], "B": [64, 80]}
fingerprint = regional.regional_fingerprint(
    cfg_dict, source, state, fov_shape_px=fov_shapes)
check("canonical fingerprint is deterministic",
      fingerprint == regional.regional_fingerprint(dict(reversed(list(cfg_dict.items()))),
                                                   source, state,
                                                   fov_shape_px=fov_shapes))
audit_state = copy.deepcopy(state)
audit_state.update(next_roi_id=99, created_at="yesterday", updated_at="today")
for row in audit_state["datasets"].values():
    row.update(confirmed_at="now", confirmation_note="audited")
check("non-render ROI audit fields do not change the figure fingerprint",
      fingerprint == regional.regional_fingerprint(
          cfg_dict, source, audit_state, fov_shape_px=fov_shapes))
precision_sigma_cfg = dict(cfg_dict, recon_fixed_sigma_nm=999.0)
check("unused fixed sigma does not change a precision-mode figure fingerprint",
      fingerprint == regional.regional_fingerprint(
          precision_sigma_cfg, source, state, fov_shape_px=fov_shapes))
fixed_cfg = dict(cfg_dict, recon_mode="fixed")
fixed_fingerprint = regional.regional_fingerprint(
    fixed_cfg, source, state, fov_shape_px=fov_shapes)
check("fixed-mode sigma changes its figure fingerprint",
      fixed_fingerprint != regional.regional_fingerprint(
          dict(fixed_cfg, recon_fixed_sigma_nm=31.0), source, state,
          fov_shape_px=fov_shapes))
fov_fingerprint = regional.regional_fingerprint(
    cfg_dict, source, state, fov_shape_px=fov_shapes)
changed_fov_fingerprint = regional.regional_fingerprint(
    cfg_dict, source, state, fov_shape_px={"A": [64, 80], "B": [65, 80]})
check("fingerprint changes for the rendered FOV",
      fov_fingerprint is not None and fov_fingerprint != changed_fov_fingerprint)
for label, changed in (
        ("pixel_nm", dict(cfg_dict, pixel_nm=107.0)),
        ("render mode", dict(cfg_dict, recon_mode="fixed")),
        ("concentration", dict(cfg_dict, concentrations=[13.7, 43.0])),
        ("geometry", cfg_dict),
        ("automatic geometry", cfg_dict),
        ("final geometry", cfg_dict),
        ("upstream hash", cfg_dict)):
    altered_state = copy.deepcopy(state)
    if label == "geometry":
        altered_state["reference_rois"][0]["width_px"] = 21.0
    elif label == "automatic geometry":
        altered_state["datasets"]["B"]["auto_rois"][0]["angle_deg"] = 12.0
    elif label == "final geometry":
        altered_state["datasets"]["B"]["final_rois"][0]["height_px"] = 13.0
    altered_source = (dict(source, registration="d" * 64)
                      if label == "upstream hash" else source)
    check("fingerprint changes for " + label,
          fingerprint != regional.regional_fingerprint(changed, altered_source,
                                                       altered_state,
                                                       fov_shape_px=fov_shapes))

validated = regional.validate_state(state, cfg_dict)
check("validated regional state retains the frozen reference",
      validated["reference_dataset"] == "A")
roi_two = dict(roi, id=2, name="square", center=[60.0, 80.0])
identity_state = dict(state, reference_rois=[roi, roi_two], datasets={
    dataset: dict(row, auto_rois=[roi, roi_two], final_rois=[roi, roi_two])
    for dataset, row in state["datasets"].items()})
check("every dataset retains reference ROI identity and order",
      regional.validate_state(identity_state, cfg_dict)["reference_rois"] == [roi, roi_two])
for label, broken in (
        ("renamed final ROI", dict(identity_state, datasets=dict(identity_state["datasets"], B=dict(
            identity_state["datasets"]["B"], final_rois=[roi, dict(roi_two, name="wrong")])))),
        ("reordered automatic ROI", dict(identity_state, datasets=dict(identity_state["datasets"], B=dict(
            identity_state["datasets"]["B"], auto_rois=[roi_two, roi])))),
        ("missing final ROI", dict(identity_state, datasets=dict(identity_state["datasets"], B=dict(
            identity_state["datasets"]["B"], final_rois=[roi])))),
        ("duplicate final ROI", dict(identity_state, datasets=dict(identity_state["datasets"], B=dict(
            identity_state["datasets"]["B"], final_rois=[roi, roi]))))):
    rejects(label + " identity is rejected", lambda broken=broken: regional.validate_state(
        broken, cfg_dict))
empty_state = dict(state, reference_rois=[], datasets={
    name: dict(row, auto_rois=[], final_rois=[])
    for name, row in state["datasets"].items()})
rejects("empty reference ROI state is rejected",
        lambda: regional.validate_state(empty_state, cfg_dict))
mapped_state = regional.mapped_state([roi], "A", ["A", "B"],
                                     {"B": [2.25, -1.5, 0.9]}, source)
check("mapped state copies reference and maps each moving dataset",
      mapped_state["datasets"]["A"]["auto_rois"] == [roi]
      and np.allclose(mapped_state["datasets"]["B"]["auto_rois"][0]["center"],
                      [47.75, 71.5]))
mapped_state["datasets"]["B"]["final_rois"][0]["center"][0] = 999.0
mapped_state["datasets"]["A"]["final_rois"][0]["center"][0] = 998.0
check("manual ROI edits do not mutate auto or reference geometry",
      mapped_state["datasets"]["B"]["auto_rois"][0]["center"][0] != 999.0
      and mapped_state["reference_rois"][0]["center"][0] != 998.0)
for label, broken in (
        ("duplicate ROI IDs", dict(state, reference_rois=[roi, roi])),
        ("missing dataset", dict(state, datasets={"A": state["datasets"]["A"]})),
        ("mismatched ROI IDs", dict(state, datasets=dict(
            state["datasets"], B=dict(state["datasets"]["B"],
                                        final_rois=[dict(mapped, id=2)])))),
        ("unconfirmed moving dataset", dict(state, datasets=dict(
            state["datasets"], B=dict(state["datasets"]["B"], confirmed=False)))),
        ("missing event source", dict(state, source={
            "events": {"A": "a" * 64}, "registration": "c" * 64})),
        ("nested event source", dict(state, source={
            "events": {"A": {"hash": "a" * 64}, "B": "b" * 64},
            "registration": "c" * 64})),
        ("malformed source hash", dict(state, source={"events": {"A": "bad"}})),
        ("stale reference", dict(state, reference_dataset="B"))):
    rejects(label + " state is rejected", lambda broken=broken: regional.validate_state(
        broken, cfg_dict))

check("ROI names are Windows safe without a second hash",
      regional.safe_name(' rod: 1? ') == "rod_ 1_")
long_ascii = regional.safe_name("a" * 300)
long_chinese_a = regional.safe_name("区域" * 150 + "甲")
long_chinese_b = regional.safe_name("区域" * 150 + "乙")
check("300-character ROI names keep a readable prefix and deterministic hash",
      long_ascii.startswith("a" * 20)
      and long_ascii == regional.safe_name("a" * 300)
      and len(long_ascii.rsplit("_", 1)[-1]) == 8)
check("different overlong Chinese ROI names do not collide",
      long_chinese_a.startswith("区域")
      and long_chinese_b.startswith("区域")
      and long_chinese_a != long_chinese_b)
long_component = f"roi01_{long_chinese_a}_reconstruction_abcdef.svg"
check("regional output filename stays below the conservative Windows threshold",
      len(long_component.encode("utf-16-le")) // 2 < 128)

small = regional.render_region(np.array([[50.0, 70.0]]), np.array([8.0]), roi,
                              pixel_nm=20.0,
                              extent=regional.common_extent_nm(
                                  [roi, dict(roi, width_px=30.0, height_px=12.0)], 20.0))
check("smaller ROI retains its own fixed grid inside the shared axis",
      small["reconstruction"].shape == (8, 20)
      and small["reconstruction_info"]["shape"] == (8, 20)
      and small["shared_xlim"] == (-300.0, 300.0)
      and small["shared_ylim"] == (-120.0, 120.0))
check("Gaussian tails stay inside the selected ROI on its own grid",
      not small["reconstruction"][~small["reconstruction_valid_mask"]].any())

strict = regional.render_region(
    regional.roi_polygon(decimal_roi), np.full(4, 8.0), decimal_roi,
    pixel_nm=106.4, recon_px_nm=20.0,
    extent=regional.common_extent_nm([decimal_roi,
                                      dict(decimal_roi, width_px=30.7,
                                           height_px=12.1)], 106.4))
rows, cols = strict["reconstruction"].shape
xx = strict["reconstruction_info"]["x0"] + (np.arange(cols) + .5) * 20.0
yy = strict["reconstruction_info"]["y0"] + (np.arange(rows) + .5) * 20.0
outside_grid = ((np.abs(xx)[None, :] > decimal_roi["width_px"] * 106.4 / 2)
                | (np.abs(yy)[:, None] > decimal_roi["height_px"] * 106.4 / 2))
check("rendered Gaussian is strictly masked to its own ROI",
      strict["n"] == 4 and not strict["reconstruction"][outside_grid].any())
check("common render origin and extent describe the actual ceil grid",
      strict["extent"][0] == strict["reconstruction_info"]["x0"]
      and strict["extent"][2] == strict["extent"][0] + cols * 20.0
      and strict["extent"][3] == strict["extent"][1] + rows * 20.0)

fov_roi = {"id": 3, "name": "edge", "center": [0.0, 20.0],
           "width_px": 10.0, "height_px": 4.0, "angle_deg": 30.0}
fov_render = regional.render_region(np.array([[0.0, 20.0]]), np.array([8.0]),
                                    fov_roi, pixel_nm=106.4,
                                    fov_shape_px=(40, 40))
check("FOV-external Gaussian mass is blacked out at a rotated top edge",
      not fov_render["reconstruction"][~fov_render["reconstruction_valid_mask"]].any()
      and not fov_render["camera"][~fov_render["camera_valid_mask"]].any()
      and fov_render["camera"].sum() == fov_render["n"] == 1)

full_fov_roi = {"id": 6, "name": "full FOV", "center": [32.0, 32.0],
                "width_px": 40.0, "height_px": 8.0, "angle_deg": 30.0}
theta = np.deg2rad(full_fov_roi["angle_deg"])
full_fov_events = np.array([
    [32.0 - 10.0 * np.sin(theta), 32.0 - 10.0 * np.cos(theta)],
    [32.0 + 10.0 * np.sin(theta), 32.0 + 10.0 * np.cos(theta)],
])
full_fov_render = regional.render_region(
    full_fov_events, np.full(2, 8.0), full_fov_roi,
    pixel_nm=106.4, recon_px_nm=20.0, fov_shape_px=(64, 64))
check("full-FOV mask maps reconstruction cells with the camera pixel size",
      full_fov_render["n"] == 2
      and np.isclose(full_fov_render["reconstruction"].sum(), 2.0, atol=1e-5))

fov_scan_roi = {"id": 5, "name": "FOV scan", "center": [10.0, 10.0],
                "width_px": 40.0, "height_px": 40.0, "angle_deg": 0.0}
fov_edges = ((0.0, 10.0), (np.nextafter(20.0, -np.inf), 10.0),
             (10.0, 0.0), (10.0, np.nextafter(20.0, -np.inf)))
fov_counts = []
for angle in range(0, 360, 5):
    for edge_point in fov_edges:
        scan = regional.render_region(np.array([edge_point]), np.array([8.0]),
                                      dict(fov_scan_roi, angle_deg=float(angle)),
                                      pixel_nm=20.0, fov_shape_px=(20, 20))
        fov_counts.append(scan["n"] == 1 and scan["camera"].sum() == 1)
check("all rotated FOV-edge events retain their camera counts", all(fov_counts))

rejects("an explicit extent cannot crop a normalized ROI",
        lambda: regional.render_region(np.array([[50.0, 70.0]]), np.array([8.0]),
                                       roi, pixel_nm=106.4,
                                       extent=(-1000.0, -400.0, 1000.0, 400.0)))
raw_decimal_extent = (-decimal_roi["width_px"] * 106.4 / 2,
                      -decimal_roi["height_px"] * 106.4 / 2,
                      decimal_roi["width_px"] * 106.4 / 2,
                      decimal_roi["height_px"] * 106.4 / 2)
rejects("an explicit extent must contain both fixed raster grids",
        lambda: regional.render_region(decimal_corners, np.full(4, 8.0), decimal_roi,
                                       pixel_nm=106.4, extent=raw_decimal_extent))
grid_common = regional.common_extent_nm([decimal_roi], 106.4)
grid_own = (-decimal_roi["width_px"] * 106.4 / 2,
            -decimal_roi["height_px"] * 106.4 / 2,
            decimal_roi["width_px"] * 106.4 / 2,
            decimal_roi["height_px"] * 106.4 / 2)
grid_camera = regional._grid_extent(grid_own, 106.4)
grid_sr = regional._grid_extent(grid_own, 20.0)
check("common extent is the maximum of independent camera and SR coverage",
      np.allclose(grid_common, [-1117.2, -478.8, 1117.2, 478.8])
      and grid_common[0] <= min(grid_camera[0], grid_sr[0])
      and grid_common[2] >= max(grid_camera[2], grid_sr[2]))
grid_render = regional.render_region(decimal_corners, np.full(4, 8.0), decimal_roi,
                                     pixel_nm=106.4, extent=grid_common)
check("a valid fixed-grid common extent retains every selected event",
      grid_render["n"] == 4 and grid_render["camera"].sum() == 4)
for width_px in (20.01, 20.001, 19.99):
    fractional_roi = dict(decimal_roi, width_px=width_px)
    fractional = regional.render_region(
        np.array([[50.0, 70.0]]), np.array([8.0]), fractional_roi,
        pixel_nm=106.4)
    check("nearby fractional ROI widths stay bounded on independent grids",
          fractional["n"] == 1
          and fractional["reconstruction"].shape == (44, 107)
          and fractional["camera"].shape == (9, 21 if width_px > 20 else 20))

tall_roi = {"id": 4, "name": "tall", "center": [20.0, 20.0],
            "width_px": 4.0, "height_px": 10.0, "angle_deg": 0.0}
tall_render = regional.render_region(np.array([[23.0, 20.0]]), np.array([8.0]),
                                     tall_roi, pixel_nm=20.0, fov_shape_px=(40, 40))
check("a tall ROI is normalized with its physical long axis horizontal",
      tall_render["reconstruction"].shape[1] > tall_render["reconstruction"].shape[0]
      and np.allclose(tall_render["x_nm"], [60.0])
      and np.allclose(tall_render["y_nm"], [0.0]))
tall_camera_render = regional.render_region(np.array([[23.0, 20.0]]), np.array([8.0]),
                                            tall_roi, pixel_nm=106.4)
check("a default 4x10 ROI remains horizontally long on its own SR grid",
      tall_camera_render["reconstruction"].shape == (22, 54)
      and tall_camera_render["reconstruction"].shape[1]
      > tall_camera_render["reconstruction"].shape[0])
for camera_px_nm, sr_columns in ((20.01, 11), (20.001, 11), (19.99, 10)):
    fractional_grid = regional.render_region(
        np.array([[20.0, 20.0]]), np.array([8.0]), tall_roi,
        pixel_nm=camera_px_nm, recon_px_nm=20.0)
    check("fractional camera grids keep every SR column inside the shared axis",
          fractional_grid["reconstruction"].shape[1] == sr_columns
          and fractional_grid["shared_xlim"][0] <= fractional_grid["extent"][0]
          and fractional_grid["shared_xlim"][1] >= fractional_grid["extent"][2])

shared = regional.render_region(np.array([[50.0, 70.0]]), np.array([8.0]),
                                  decimal_roi, pixel_nm=106.4, recon_px_nm=20.0,
                                  fov_shape_px=(512, 512))
check("camera and SR report one shared physical plotting range",
      shared["shared_xlim"] == (shared["requested_extent"][0],
                                 shared["requested_extent"][2])
      and shared["shared_ylim"] == (shared["requested_extent"][1],
                                     shared["requested_extent"][3])
      and np.isclose(shared["camera_extent"][2] - shared["camera_extent"][0],
                     shared["camera"].shape[1] * 106.4)
      and np.isclose(shared["extent"][2] - shared["extent"][0],
                     shared["reconstruction"].shape[1] * 20.0))

print(f"\n{sum(checks)}/{len(checks)} passed")
