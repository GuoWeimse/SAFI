"""1c and the events near the sample in the mask (D-058/D-059), off by default.

The sample is found in the mask (safi_sample_mask): a dark rod, a particle
with a dark ring round a bright centre and a bright blob all count, a speck
does not, a ring counts with its centre, and a dark line leaves no bright
halo to be taken for sample. "Near" is within ``sample_near_nm`` of a sample
pixel; the outline drawn on Fig.2 runs along the pixel edges, so a dot is
inside it exactly when it counts as near. The alignment check finds a
planted shift between sample and events.

Then a synthetic movie through 1a and 1c, on a mask with one rod under one
of three blinking spots, in the three modes: ``highlight`` leaves every
result as it was and only redraws Fig.2 -- the near events red, the outline
cyan -- with the numbers in near_sample.json; ``keep`` writes into a
sub-folder of its own and keeps only that spot, leaving the rest as it was;
the preview shows and counts what 1c does. On the panel: the card and its
greyed boxes, a launch refused for a dataset without a mask, and the step
status of a finished step unchanged while the new settings hold their
defaults.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.io import loadmat  # noqa: E402

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import safi_config as cfg  # noqa: E402
import safi_sample_mask as sm  # noqa: E402

count = 0
DATASET = "Cy5_1nM"


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def bright_field(shape, rng, lines=(), rings=(), blobs=(), depth=400.0):
    """A shaded, noisy bright field with dark lines, ringed particles and blobs.

    ``lines``: ((r0, c0), (r1, c1), half_width), dark; ``rings``: ((r, c),
    radius), a dark ring with a bright centre; ``blobs``: ((r, c), radius,
    sign), +1 bright, -1 dark.
    """
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
    image = 2000.0 + 300.0 * xx / shape[1] + 150.0 * yy / shape[0]
    image += rng.normal(0.0, 15.0, shape)
    for (r0, c0), (r1, c1), half in lines:
        d = np.array([r1 - r0, c1 - c0], float)
        t = np.clip(((yy - r0) * d[0] + (xx - c0) * d[1]) / (d @ d), 0.0, 1.0)
        dist = np.hypot(yy - (r0 + t * d[0]), xx - (c0 + t * d[1]))
        image -= depth * (dist <= half)
    for (r, c), radius in rings:
        dist = np.hypot(yy - r, xx - c)
        image -= depth * ((dist <= radius) & (dist > radius - 1.5))
        image += depth * (dist <= radius - 2.5)
    for (r, c), radius, sign in blobs:
        image += sign * depth * (np.hypot(yy - r, xx - c) <= radius)
    return image


def unit_edges(xs, ys):
    """The outline's segments broken into unit pixel edges."""
    edges = set()
    for i in range(0, len(xs), 3):
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if x0 == x1:
            for y in np.arange(min(y0, y1), max(y0, y1), 1.0):
                edges.add(("v", float(x0), float(y)))
        else:
            for x in np.arange(min(x0, x1), max(x0, x1), 1.0):
                edges.add(("h", float(x), float(y0)))
    return edges


def boundary_edges(region):
    """Every edge between a region pixel and one outside it, 1-based."""
    edges = set()
    h, w = region.shape
    for r in range(h):
        for c in range(w):
            if not region[r, c]:
                continue
            # pixel (r, c) spans x c+0.5..c+1.5, y r+0.5..r+1.5
            if c == 0 or not region[r, c - 1]:
                edges.add(("v", c + 0.5, r + 0.5))
            if c == w - 1 or not region[r, c + 1]:
                edges.add(("v", c + 1.5, r + 0.5))
            if r == 0 or not region[r - 1, c]:
                edges.add(("h", c + 0.5, r + 0.5))
            if r == h - 1 or not region[r + 1, c]:
                edges.add(("h", c + 0.5, r + 1.5))
    return edges


def test_samples():
    rng = np.random.default_rng(1)
    image = bright_field(
        (96, 96), rng,
        lines=(((30, 20), (30, 60), 1.0),),        # a rod
        rings=(((70, 25), 5.0),),                  # a particle: dark ring, bright centre
        blobs=(((70, 70), 3.0, +1),                # a bright blob
               ((10, 80), 0.8, -1)))               # a speck
    objects, pieces = sm.find_samples(image, 4.0)
    check("棒、带暗环的颗粒、亮斑都算样品，小点不算", len(pieces) == 3,
          str([(round(p["x_px"]), round(p["y_px"]), p["area_px"]) for p in pieces]))
    check("环形颗粒连中心一起算", objects[69, 24] and objects[70, 25])
    check("小点那里没有样品像素", not objects[7:14, 77:84].any())
    rows = np.nonzero(objects[:, 40])[0]
    check("暗棒两侧不带亮晕（中值去背景）", rows.min() >= 27 and rows.max() <= 33,
          str(rows.tolist()))
    check("RGB 的 mask 按灰度找，结果相同",
          np.array_equal(sm.find_samples(np.dstack([image] * 3), 4.0)[0], objects))
    check("阈值越高，样品像素越少",
          sm.find_samples(image, 8.0)[0].sum() < objects.sum())
    check("平场（空白底）没有样品", not sm.find_samples(np.full((40, 40), 80.0))[1])
    try:
        sm.near_samples(np.full((40, 40), 80.0), 300, 160, 4.0)
        raised = ""
    except ValueError as exc:
        raised = str(exc)
    check("找不到样品就拒绝，而不是什么都不留", "没找到样品" in raised, raised)
    try:
        sm.near_samples(image, 0, 160, 4.0)
        raised = ""
    except ValueError as exc:
        raised = str(exc)
    check("距离不大于 0 拒绝", "必须大于 0" in raised, raised)

    one = np.zeros((21, 21), bool)
    one[10, 10] = True
    region = sm.near_region(one, 300 / 160)
    check("距样品 1.875 px：中心到中心 ≤ 1.875 的 9 个像素（不含正对的 2 px）",
          region.sum() == 9 and not region[10, 12] and region[11, 11])
    near = sm.near_samples(image, 300, 160, 4.0)
    check("near_samples：区域包含样品，面积与占比一致",
          (near["region"] | near["objects"]).sum() == near["region"].sum()
          and near["area_px"] == near["region"].sum()
          and abs(near["share"] - near["region"].mean()) < 1e-12
          and abs(near["distance_px"] - 1.875) < 1e-12)


def test_outline():
    single = np.zeros((5, 6), bool)
    single[2, 3] = True
    xs, ys = sm.outline(single)
    check("一个像素 (2,3)：边线是 x 3.5–4.5、y 2.5–3.5 的方框（1 起）",
          unit_edges(xs, ys) == {("v", 3.5, 2.5), ("v", 4.5, 2.5),
                                 ("h", 3.5, 2.5), ("h", 3.5, 3.5)})
    rng = np.random.default_rng(4)
    blobby = sm.near_region(rng.random((30, 40)) > 0.97, 1.5)
    blobby[0, :5] = True                       # touching the frame's edge
    xs, ys = sm.outline(blobby)
    check("边线正好是区域与区域外之间的像素边（含画面边缘）",
          unit_edges(xs, ys) == boundary_edges(blobby))
    check("每段之间用 NaN 断开", np.isnan(xs[2::3]).all() and np.isnan(ys[2::3]).all())
    check("空区域没有边线", len(sm.outline(np.zeros((4, 4), bool))[0]) == 0)


def test_numbers():
    region = np.zeros((10, 10), bool)
    region[0, :] = True                        # 10 px of 100
    inside = np.array([True] * 5 + [False] * 10)
    numbers = sm.split(inside, region, None, 1000.0)       # 1 µm pixels
    check("样品附近与样品外：个数、面积、密度、比值",
          numbers["near"] == 5 and numbers["off"] == 10
          and numbers["near_area_um2"] == 10 and numbers["off_area_um2"] == 90
          and abs(numbers["ratio"] - 4.5) < 1e-12, str(numbers))
    field = np.zeros((10, 10), bool)
    field[:5, :] = True                        # an analysis ROI: rows 0-4
    numbers = sm.split(inside, region, field, 1000.0)
    check("有分析 ROI 时只在 ROI 里算面积",
          numbers["near_area_um2"] == 10 and numbers["off_area_um2"] == 40
          and abs(numbers["ratio"] - (5 / 10) / (10 / 40)) < 1e-12)

    rng = np.random.default_rng(7)
    objects = np.zeros((80, 80), bool)
    objects[20, 10:60] = True
    objects[30:70, 50] = True
    region = sm.near_region(objects, 1.5)
    rr, cc = np.nonzero(region)
    pick = rng.integers(0, len(rr), 600)
    rows = np.r_[rr[pick] + 2, rng.uniform(0, 79, 600)]
    cols = np.r_[cc[pick] - 3, rng.uniform(0, 79, 600)]
    scan = sm.alignment_scan(rows, cols, region)
    check("对齐检查找出事件相对样品的平移（下 2、左 3）",
          scan["best_shift"] == (2, -3) and scan["best"] > 3 * scan["at0"],
          str(sm.scan_summary(scan)))
    check("随机放样品（平移 ≥ 6 px）的比值在 1 附近",
          0.5 < scan["random_median"] < 2.0, str(scan["random_median"]))
    aligned = sm.alignment_scan(rows - 2, cols + 3, region)
    check("对齐时最高处在不平移的位置", aligned["best_shift"] == (0, 0)
          and aligned["at0"] == aligned["best"])
    first, second = sm.describe(numbers, scan)
    check("日志两行：密度比值与对齐检查", "样品附近" in first and "比值" in first
          and "对齐检查" in second and "下移 2、右移 -3" in second, second)
    empty = sm.alignment_scan(np.zeros(0), np.zeros(0), region)
    check("没有事件：对齐检查算不出，不报错",
          empty["best_shift"] is None and "算不出" in sm.describe(numbers, empty)[1])


def test_sites():
    """The density Fig.2's sites, judged against where the events can lie."""
    import safi_fig2_density as fd
    rng = np.random.default_rng(5)
    objects = np.zeros((200, 200), bool)
    objects[100, 30:170] = True
    region = sm.near_region(objects, 300 / 106.7)
    rr, cc = np.nonzero(region)
    pick = rng.integers(0, len(rr), 900)
    # an even spread over the near-sample strip, as keeping only it leaves
    x = cc[pick] + 1 + rng.uniform(-0.5, 0.5, 900)
    y = rr[pick] + 1 + rng.uniform(-0.5, 0.5, 900)
    over_frame = fd.find_sites(x, y, region.shape, 106.7)
    over_region = fd.find_sites(x, y, region.shape, 106.7, region=region)
    check("样品附近均匀的事件：按整幅算随机期望会冒出「位点」，按样品附近算就没有",
          len(over_frame) > 0 and not over_region,
          f"{[(s['events_within_300nm'], round(s['expected_by_chance'], 1)) for s in over_frame]}")
    # ~30 by chance in a 300 nm disc of the strip: 250 more on one spot is a site
    extra = np.r_[x, np.full(250, 100.0)], np.r_[y, np.full(250, 101.0)]
    found = fd.find_sites(*extra, region.shape, 106.7, region=region)
    check("真有一处扎堆时照样找到，期望按样品附近算",
          found and abs(found[0]["x_px"] - 100) <= 1 and abs(found[0]["y_px"] - 101) <= 1
          and found[0]["expected_by_chance"] > 5, str(found))


def test_filter_pass():
    import safi_detect as sd
    import step3_events as s3
    c = sd.COL
    n = 12
    ev = np.zeros((n, len(sd.COLUMNS)))
    ev[:, c["frame"]] = np.arange(n) * 5 + 1            # each its own burst
    ev[:, c["row"]] = np.linspace(5, 50, n)
    ev[:, c["col"]] = 20.0
    ev[:, c["x_nm"]] = ev[:, c["col"]] * sd.PIXEL_NM
    ev[:, c["y_nm"]] = ev[:, c["row"]] * sd.PIXEL_NM
    ev[:, c["sigma_x_nm"]] = ev[:, c["sigma_y_nm"]] = 150.0
    ev[:, c["intensity"]] = 1000.0
    ev[:, c["err_x_nm"]] = ev[:, c["err_y_nm"]] = 40.0
    ev[:, c["r2"]] = 0.9
    ev[:, c["ring_ratio"]] = 0.6
    ev[:, c["peak_row"]] = np.round(ev[:, c["row"]])
    ev[:, c["peak_col"]] = 20
    region = np.zeros((64, 64), bool)
    region[:25, :] = True
    keep0, why0, sel0 = s3.filter_pass(ev, None)
    keep1, why1, sel1 = s3.filter_pass(ev, None, near=region)
    inside = ev[:, c["row"]] < 24.5
    bit = sd.FILTER_BITS["near_sample"]
    check("不给区域：与原来同一结果（全部通过）", keep0.all() and not why0.any())
    check("只保留时：样品外的事件被否决，记 near_sample 位，其余位不变",
          np.array_equal(keep1, keep0 & inside)
          and np.array_equal((why1 & bit) != 0, ~inside)
          and np.array_equal(why1 & np.uint16(0xFFFF ^ bit), why0))
    check("flt_new 只剩样品附近的", np.array_equal(
        np.sort(sel1["index"]), np.sort(sel0["index"][inside[sel0["index"]]])))
    tally = dict((name, n) for name, n, _alone in sd.reason_tally(why1, keep1))
    check("否决统计里有 near_sample", tally.get("near_sample") == int((~inside).sum()))
    near = {"region": region, "field": None}
    for label, why, sel in (("只保留", why1, sel1), ("突出显示", why0, sel0)):
        numbers, _scan = s3.near_sample_numbers(ev, why, sel, near)
        check(f"{label}：不按样品筛时的 flt_new，样品附近与样品外的个数",
              numbers["near"] == int(inside.sum())
              and numbers["off"] == int((~inside).sum()), str(numbers))


def test_folders():
    import safi_store as store
    base = dict(cfg.DEFAULTS, datasets=[DATASET])
    check("默认不区分：不加子文件夹", store.sample_variant(base) == ""
          and store.result_dir("step3", "OUT", None, base) == "OUT")
    lit = dict(base, sample_mode="highlight", sample_near_nm=250.0)
    check("突出显示只改图：不加子文件夹", store.sample_variant(lit) == ""
          and store.result_dir("step6", "OUT", None, lit) == "OUT")
    on = dict(base, sample_mode="keep", sample_near_nm=250.0)
    check("只保留：1c 之后各步进 near-sample-250nm，1a 不动",
          store.result_dir("step3", "OUT", None, on) == os.path.join("OUT", "near-sample-250nm")
          and store.result_dir("step6", "OUT", None, on) == os.path.join("OUT", "near-sample-250nm")
          and store.result_dir("step3a", "OUT", None, on) == "OUT"
          and store.result_dir("step2", "OUT", None, on) == "OUT")
    roi = {"id": 1, "name": "A", "center": [20.0, 20.0], "width_px": 16,
           "height_px": 16, "angle_deg": 0.0}
    with_roi = dict(on, mask_whole_im=False, analysis_rois_by_dataset={DATASET: [roi]})
    tag = store.roi_variant(DATASET, with_roi)
    check("有 ROI 时放在 ROI 文件夹里面；1a 仍只按 ROI 分",
          tag.startswith("ROI-A_")
          and store.result_dir("step4", "OUT", DATASET, with_roi)
          == os.path.join("OUT", tag, "near-sample-250nm")
          and store.result_dir("step3a", "OUT", None, with_roi)
          == os.path.join("OUT", tag))
    check("显式指定的文件夹照旧（1c 读全图 1a 用）",
          store.result_dir("step3", "OUT", None, on, variant="") == "OUT")


def test_fig2_highlight():
    """突出显示 on the two Fig.2s, drawn directly."""
    import matplotlib.pyplot as plt
    import safi_fig2_density as fd
    import step3_events as s3
    rng = np.random.default_rng(3)
    reference = bright_field((64, 64), rng, lines=(((20, 8), (20, 32), 1.0),))
    region = np.zeros((64, 64), bool)
    region[17:24, 6:35] = True
    x = np.r_[rng.uniform(8, 30, 40), rng.uniform(40, 60, 60)]
    y = np.r_[rng.uniform(19, 22, 40), rng.uniform(40, 60, 60)]
    plain = s3.fig2_overlay(reference, x, y)
    lit = s3.fig2_overlay(reference, x, y, outline=sm.outline(region), highlight=region)
    colours = [line.get_color() for line in lit.axes[0].lines]
    near_line = [line for line in lit.axes[0].lines if line.get_color() == sm.NEAR_COLOUR]
    far_line = [line for line in lit.axes[0].lines if line.get_alpha() == sm.FAR_ALPHA]
    check("点图：样品附近的点红色画在上面，其余照旧蓝色但变淡，另有青色边线",
          len(plain.axes[0].lines) == 1 and near_line and far_line
          and len(near_line[0].get_xdata()) == 40 and len(far_line[0].get_xdata()) == 60
          and sm.COLOUR in colours, str(colours))
    check("点图上方写着两部分的个数",
          any("near sample (red): 40" in t.get_text() for t in lit.texts))
    plt.close(plain)
    plt.close(lit)
    base, _sites = fd.figure(reference, x, y, 160.0)
    dim, _sites = fd.figure(reference, x, y, 160.0, outline=sm.outline(region), dim=region)
    a = np.asarray(base.axes[0].images[0].get_array(), float)
    b = np.asarray(dim.axes[0].images[0].get_array(), float)
    up = np.kron(region, np.ones((fd.UP, fd.UP), bool))
    check("密度版：样品附近不变，其余变暗",
          np.allclose(a[up], b[up]) and np.allclose(a[~up] * sm.DIM, b[~up]))
    plt.close(base)
    plt.close(dim)


def write(settings, path):
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(settings, stream)


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def colour_pixels(path_or_bytes, colour):
    data = (path_or_bytes if isinstance(path_or_bytes, bytes)
            else open(path_or_bytes, "rb").read())
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
    if colour == "cyan":
        return int(((rgb[:, :, 0] < 90) & (rgb[:, :, 1] > 170) & (rgb[:, :, 2] > 200)).sum())
    return int(((rgb[:, :, 0] > 200) & (rgb[:, :, 1] < 110) & (rgb[:, :, 2] < 110)).sum())


def arrays(path, names=("events_fitted", "filter_pass", "filter_reasons", "events")):
    z = loadmat(path)
    return {name: np.asarray(z[name]) for name in names}


def base64_png(text):
    """A preview figure as PNG bytes, whether it came as .pyzw or PNG."""
    import base64
    import safi_live_figure as live
    data = base64.b64decode(text)
    if not live.is_archive(data):
        return data
    fig, info = live.read_pyzw(data)
    out = io.BytesIO()
    with live.rc_context(info):
        fig.savefig(out, format="png", dpi=info.get("dpi", 100))
    return out.getvalue()


def test_end_to_end():
    import test_analysis_roi_end_to_end as roi_test
    import test_filter_preview as preview_test
    import safi_detect as sd
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, DATASET)
        os.makedirs(source)
        roi_test.movie(source)
        # a bright field with one rod through the first spot (row 20) only
        rng = np.random.default_rng(11)
        mask = bright_field((64, 64), rng, lines=(((20, 8), (20, 32), 1.0),))
        Image.fromarray(np.clip(mask, 0, 65535).astype(np.uint16)).save(
            os.path.join(source, "mask.tif"))
        settings = dict(cfg.DEFAULTS)
        settings.update(
            src=tmp, out=os.path.join(tmp, "output"), datasets=[DATASET],
            dataset_paths=f"{DATASET}={DATASET}", signal=DATASET, control="",
            fluorophores=["Cy5"], active_fluorophore="Cy5", concentrations=[1.0],
            start=1, stop=15, bkg_back=1, bkg_fwd=1, use_drift=False, workers=1,
            chunk_auto=False, chunk=20, k=4.0, show_figs=False,
            log_frames=False, engine="matlab", auto_matlab_fig=False,
            use_recon=False, err_min=0.0)
        config = os.path.join(tmp, "config.json")
        write(settings, config)
        for script in ("step3a_detect.py", "step3c_filter.py"):
            run = roi_test.run(script, config)
            check(f"不区分：{script} 运行成功", run.returncode == 0,
                  run.stdout[-1500:] + run.stderr[-1500:])
        events = os.path.join(source, "events_Cy5_1nM_th4.mat")
        plain = arrays(events)
        fig2 = glob.glob(os.path.join(source, "Fig.2_Par_events_overlay_*_sgm100_th4_mask*.png"))
        plain_fig2 = digest(fig2[0])
        check("不区分时三个亮点都在、图 2 没有红点", len({
            (round(r / 10), round(c / 10)) for r, c in plain["events"][:, [1, 2]]}) >= 3
            and colour_pixels(fig2[0], "red") == 0)

        # 突出显示: every number as it was, Fig.2 redrawn
        write(dict(settings, sample_mode="highlight"), config)
        run = roi_test.run("step3c_filter.py", config)
        log = run.stdout + run.stderr
        check("突出显示：1c 运行成功，日志说明只改图", run.returncode == 0
              and "突出显示样品附近的事件" in log and "对齐检查" in log, log[-2500:])
        check("突出显示：没有子文件夹",
              not glob.glob(os.path.join(source, "near-sample-*")))
        lit = arrays(events)
        check("突出显示：事件、筛选结果与否决原因和不区分时逐项相同",
              all(np.array_equal(lit[name], plain[name], equal_nan=True) for name in plain))
        check("突出显示：图 2 重画，有红点和青色边线",
              digest(fig2[0]) != plain_fig2 and colour_pixels(fig2[0], "red") > 5
              and colour_pixels(fig2[0], "cyan") > 20)
        record = json.load(open(os.path.join(source, "near_sample.json"), encoding="utf-8"))
        check("突出显示：near_sample.json 记着模式、样品与数字",
              record["mode"] == "highlight" and len(record["objects"]) >= 1
              and record["passes"]["th4_sgm100"]["near"] > 0
              and record["passes"]["th4_sgm100"]["off"] > 0, str(record["passes"]))
        before_keep = {path: digest(path) for path in glob.glob(os.path.join(source, "*"))
                       if os.path.isfile(path)}

        # 只保留: a sub-folder of its own
        write(dict(settings, sample_mode="keep"), config)
        run = roi_test.run("step3c_filter.py", config)
        log = run.stdout + run.stderr
        check("只保留：1c 运行成功", run.returncode == 0, log[-2500:])
        folder = os.path.join(source, "near-sample-300nm")
        check("只保留：结果写进 near-sample-300nm 子文件夹", os.path.isdir(folder), log[-1500:])
        check("只保留：外面的结果一个字节都没变",
              {path: digest(path) for path in before_keep} == before_keep)
        z = loadmat(os.path.join(folder, "events_Cy5_1nM_th4.mat"))
        kept = z["events"]
        check("只保留：留下的只有棒上那个亮点（第 20 行）",
              len(kept) > 0 and np.all(np.abs(kept[:, 1] - 20.3) < 2.0),
              str(kept[:, [1, 2]]))
        why = np.asarray(z["filter_reasons"]).ravel()
        bit = sd.FILTER_BITS["near_sample"]
        check("只保留：另两个亮点记为「样品外」否决",
              ((why & bit) != 0).sum() == len(z["events_fitted"]) - len(kept)
              and ((why & bit) != 0).any())
        record = json.load(open(os.path.join(folder, "near_sample.json"), encoding="utf-8"))
        passes = record["passes"]
        check("只保留：near_sample.json 记着设置、mask 指纹、样品、每一遍的数字",
              record["mode"] == "keep" and record["near_nm"] == 300
              and len(record["objects"]) == 1 and len(record["mask_sha256_12"]) == 12
              and set(passes) == {"th4_sgm0", "th4_sgm100"}
              and passes["th4_sgm100"]["near"] > 0 and passes["th4_sgm100"]["off"] > 0
              and passes["th4_sgm100"]["ratio"] > 10
              # three point-like spots: any shift that keeps the one on the
              # rod inside wins, so only the unmoved ratio against moved
              # sample is checked here (the shift itself in test_numbers)
              and passes["th4_sgm100"]["alignment"]["at0"] > 10
              and passes["th4_sgm100"]["alignment"]["random_median"] < 1,
              str(passes))
        figs = glob.glob(os.path.join(folder, "Fig.2_Par_events_*_sgm100_th4_mask*.png"))
        dots = [p for p in figs if "_overlay_" in os.path.basename(p)]
        check("只保留：两张图 2 都在新文件夹里，都画了青色边线；点图不标红（没有要突出的）",
              len(figs) == 2 and all(colour_pixels(p, "cyan") > 20 for p in figs)
              and len(dots) == 1 and colour_pixels(dots[0], "red") == 0, str(figs))
        flt_new = loadmat(glob.glob(os.path.join(folder, "**", "flt_new_sgm100_th4.mat"),
                                    recursive=True)[0])["flt_new"]

        # the preview shows and counts what 1c does
        worker = preview_test.Worker(dict(settings, sample_mode="keep"))
        try:
            reply = worker.ask({"id": 1, "dataset": DATASET, "k": 4.0, "row": -1,
                                "density": True, "values": {}})
            stats = reply.get("stats") or {}
            near = stats.get("near_sample") or {}
            check("预览·只保留：flt_new 个数与 1c 存的相同",
                  reply.get("ok") and stats["flt_new"] == len(flt_new),
                  str(reply.get("error")))
            check("预览·只保留：样品附近 / 样品外的数字与 near_sample.json 相同",
                  near.get("mode") == "keep"
                  and all(near.get(key) == passes["th4_sgm100"][key]
                          for key in ("near", "off", "near_area_um2", "ratio")),
                  f"{near} vs {passes['th4_sgm100']}")
            check("预览·只保留：图 2 与密度版都画了青色边线",
                  colour_pixels(base64_png(reply["fig2"]), "cyan") > 20
                  and colour_pixels(base64_png(reply["fig2_density"]), "cyan") > 20)
            reply = worker.ask({"id": 2, "dataset": DATASET, "k": 4.0, "row": -1,
                                "density": False, "values": {"sample_mode": "highlight"}})
            stats = reply.get("stats") or {}
            check("预览·突出显示：事件一个不少，图 2 有红点，数字照给",
                  reply.get("ok") and stats["flt_new"] > len(flt_new)
                  and stats["near_sample"]["mode"] == "highlight"
                  and stats["near_sample"]["near"] == passes["th4_sgm100"]["near"]
                  and colour_pixels(base64_png(reply["fig2"]), "red") > 5, str(reply.get("error")))
            reply = worker.ask({"id": 3, "dataset": DATASET, "k": 4.0, "row": -1,
                                "density": False, "values": {"sample_mode": "off"}})
            check("预览·不区分：没有边线，没有样品附近的数字",
                  reply.get("ok") and reply["stats"]["near_sample"] is None
                  and colour_pixels(base64_png(reply["fig2"]), "cyan") == 0)
            reply = worker.ask({"id": 4, "dataset": DATASET, "k": 4.0, "row": -1,
                                "density": False,
                                "values": {"sample_mode": "keep", "sample_k_mad": 1e6}})
            check("预览：找不到样品时说明原因，进程还在",
                  not reply.get("ok") and "没找到样品" in reply.get("error", ""),
                  str(reply))
        finally:
            worker.quit()

        # a dataset without a mask cannot be told apart: refused, not guessed
        os.remove(os.path.join(source, "mask.tif"))
        write(dict(settings, sample_mode="keep", no_mask_datasets=[DATASET]), config)
        run = roi_test.run("step3c_filter.py", config)
        check("没有 mask 时选了样品附近：1c 拒绝并说明",
              run.returncode != 0 and "不用 mask" in run.stdout + run.stderr,
              (run.stdout + run.stderr)[-1200:])


def test_panel():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    from safi_qt import model as M
    from safi_qt.panels.filter_page import FilterPage
    from safi_qt.dialogs import filter_preview
    model = M.Model()
    signature = model.run_signature()
    # before the keys added later (D-058's sample keys, D-068's dataset_pixel_nm)
    payload = {key: value for key, value in model.collect().items()
               if key not in model.SIGNATURE_EXCLUDES
               and key not in model.SIGNATURE_LATE_KEYS}
    old = hashlib.sha256(cfg.canonical_json(payload).encode("utf-8")).hexdigest()
    check("新设置保持默认时，运行签名与加它们之前相同（已完成的步骤不变成「参数已变化」）",
          signature == old)
    model.set("sample_mode", "highlight")
    check("选「突出显示」就改变签名", model.run_signature() != signature)
    model.set("sample_mode", "off")
    model.set("sample_near_nm", "500")
    check("改距离也改变签名", model.run_signature() != signature)
    model.set("sample_near_nm", "300")
    check("改回默认，签名复原", model.run_signature() == signature)

    page = FilterPage(model)
    check("事件筛选页有样品附近的卡片：三档，默认不区分，两个框置灰",
          page.sample_box.count() == 3 and page.sample_box.currentData() == "off"
          and not page.sample_near_entry.isEnabled() and not page.sample_k_entry.isEnabled())
    page.sample_box.setCurrentIndex(page.sample_box.findData("highlight"))
    check("选突出显示：写回参数，两个框可编辑",
          model.get("sample_mode") == "highlight" and page.sample_near_entry.isEnabled()
          and page.sample_k_entry.isEnabled())
    model.set("sample_mode", "off")
    check("预览窗口带上这三个设置", all(key in filter_preview.KEYS
                                for key in cfg.SAMPLE_INPUTS))
    stats = {"fitted": 100, "passed": 40, "flt_new": 12, "per_frame": 1.0,
             "sigma_x": 150.0, "err_x": 30.0, "sigma_lo": [100, 100],
             "sigma_hi": 750.0, "area_um2": 2.5, "density": 4.8,
             "tally": [["near_sample", 50, 30]], "drift": None, "roi_source": "",
             "mask_note": "", "linked": False,
             "seconds": {"filter": 0.1, "fig1": 0.2, "fig2": 0.3, "fig2_density": 0},
             "near_sample": {"mode": "keep", "objects": 7, "near_nm": 300.0,
                             "near_px": 1.875, "share": 0.0039, "near": 12, "off": 300,
                             "near_density": 4.8, "off_density": 1.2, "ratio": 4.0,
                             "near_area_um2": 2.5, "off_area_um2": 250.0,
                             "alignment": {"max_shift": 10, "at0": 4.0, "best": 4.0,
                                           "best_shift": [0, 0], "random_median": 1.0,
                                           "random_max": 1.6}}}
    text = filter_preview.stats_text(stats)
    check("预览的数字·只保留：样品附近面积、比值、对齐检查、「样品外」否决",
          "样品附近面积 2.5" in text and "只保留样品附近" in text and "7 个样品" in text
          and "比值 4.00" in text and "对齐检查" in text and "样品外 50" in text, text)
    stats["near_sample"]["mode"] = "highlight"
    stats["tally"] = []
    text = filter_preview.stats_text(stats)
    check("预览的数字·突出显示：面积按全视野，写明是突出显示",
          "全视野面积 2.5" in text and "突出显示样品附近" in text, text)

    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, DATASET)
        os.makedirs(source)
        Image.new("L", (8, 8)).save(os.path.join(source, "0000.tif"))
        settings = dict(model.collect(), src=tmp, datasets=[DATASET],
                        dataset_paths=f"{DATASET}={DATASET}", sample_mode="highlight")
        problems = model.validate(settings, ["step3c_filter.py"])
        check("选了样品附近但数据集没有 mask：面板不启动 1c",
              any("没有 mask" in p and DATASET in p for p in problems), str(problems))
        problems = model.validate(dict(settings, sample_near_nm=0.0), ["step3c_filter.py"])
        check("距离为 0：面板不启动", any("距样品必须大于 0" in p for p in problems))
        problems = model.validate(dict(settings, sample_mode="nonsense"), ["step3c_filter.py"])
        check("模式写错：面板不启动", any("只能是不区分" in p for p in problems))
    page.deleteLater()
    app.processEvents()


def main():
    test_samples()
    test_outline()
    test_numbers()
    test_sites()
    test_filter_pass()
    test_folders()
    test_fig2_highlight()
    test_panel()
    test_end_to_end()
    print(f"\n样品附近（D-058/D-059）: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
