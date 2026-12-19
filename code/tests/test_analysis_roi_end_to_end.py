"""Analysis ROIs (mask_whole_im=0) hold from 2a through 2c's Fig.2, both engines.

Three blinking spots: one in each of two drawn ROIs (the second rotated, so
the region is a real union of rotated rectangles) and one outside both. With
the ROIs on, both inside spots must be found and nothing from the outside spot
may reach the fitted product, the 2c table or Fig.2; with them off, the
outside spot must be found (so the check is not passing because the outside
spot is simply undetectable).

The render pixel is coarse (200 nm): the super-resolution canvas is the full
512x512 camera field, and at the 10.64 nm default each 2c spent ~45 of ~60 s
drawing a ~5000x5000 picture this test never looks at. It is presentation
only -- it enters no product and no fingerprint.

Found 2026-10-08: on a TIFF folder the ROI crashed 2a before the first frame,
and the ThunderSTORM engine never received the region at all -- a ROI run
with that engine would have analysed the whole field.

2026-10-09: a ROI drawn after a whole-field 2a is extracted by 2c (same
peak-pixel rule), and must give the same localisations as drawing it before
2a; a ROI 2a cannot be re-cut to another region and is refused.

2026-10-10: ROI results live in their own ROI<n>_<hex> sub-folder; the
whole-field results beside the frames must come through a ROI run untouched.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy.io import loadmat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import safi_config as cfg  # noqa: E402
import safi_detect as sd  # noqa: E402

INSIDE = (20.3, 19.7)       # (row, col)
OUTSIDE = (46.2, 45.6)
INSIDE2 = (44.3, 16.4)
ROI = {"id": 1, "name": "A", "center": [20.0, 20.0], "width_px": 16,
       "height_px": 16, "angle_deg": 0.0}
ROI2 = {"id": 2, "name": "B", "center": [44.0, 16.0], "width_px": 12,
        "height_px": 12, "angle_deg": 30.0}
ROIS = [ROI, ROI2]
OTHER_ROI = dict(ROI, center=[40.0, 40.0])
count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def movie(folder):
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:64, :64]

    def spot(rc):
        return 2500 * np.exp(-.5 * (((xx - rc[1]) / 1.3) ** 2
                                    + ((yy - rc[0]) / 1.3) ** 2))
    for frame in range(16):
        image = rng.normal(100, 3, (64, 64))
        if frame % 3 == 1:
            image += spot(INSIDE)
        if frame % 3 == 2:
            image += spot(OUTSIDE)
        if frame % 3 == 0:
            image += spot(INSIDE2)
        Image.fromarray(np.maximum(image, 0).astype(np.uint16)).save(
            os.path.join(folder, f"{frame:04d}.tif"))
    Image.new("L", (64, 64), color=80).save(os.path.join(folder, "mask.tif"))


def run(script, config_path):
    env = dict(os.environ, SAFI_CONFIG=config_path)
    return subprocess.run([sys.executable, script], cwd=CODE, env=env,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=300, check=False)


def in_roi(rows, cols, margin=1.0):
    """Inside the union of the ROIs, allowing the sub-pixel fit shift."""
    import safi_regional
    points = np.column_stack([np.asarray(rows, float).ravel(),
                              np.asarray(cols, float).ravel()])
    inside = np.zeros(len(points), bool)
    for roi in ROIS:
        grown = dict(roi, width_px=roi["width_px"] + 2 * margin,
                     height_px=roi["height_px"] + 2 * margin)
        inside |= safi_regional.select_roi_points(points, grown)[0]
    return inside


def near(rows, cols, rc, tol=2.0):
    return np.hypot(np.asarray(rows) - rc[0], np.asarray(cols) - rc[1]) < tol


def one(engine, use_roi):
    tag = f"{engine}/{'ROI' if use_roi else '全图'}"
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, "Cy5_1nM")
        os.makedirs(source)
        movie(source)
        settings = dict(cfg.DEFAULTS)
        settings.update(
            src=tmp, out=os.path.join(tmp, "output"), datasets=["Cy5_1nM"],
            dataset_paths="Cy5_1nM=Cy5_1nM", signal="Cy5_1nM", control="",
            fluorophores=["Cy5"], active_fluorophore="Cy5",
            concentrations=[1.0], start=1, stop=15, bkg_back=1, bkg_fwd=1,
            use_drift=False, workers=1, chunk_auto=False, chunk=20,
            mem_budget_mb=1024, k=4.0, show_figs=False, log_frames=False,
            engine=engine, ts_input="raw", auto_matlab_fig=False,
            use_sigma=False, use_int=False, use_err=False, use_ellip=False,
            use_r2=False, use_sgmxy=False, use_sm=False,
            use_sgm_or_int=False,
            mask_whole_im=not use_roi, par_frame_select=[0, 0],
            recon_px_nm=200.0,
            analysis_rois_by_dataset={"Cy5_1nM": ROIS})
        config_path = os.path.join(tmp, "config.json")
        with open(config_path, "w", encoding="utf-8") as stream:
            json.dump(settings, stream)

        result = run("step3a_detect.py", config_path)
        check(f"[{tag}] 2a 正常结束", result.returncode == 0,
              result.stdout[-2000:] + result.stderr[-2000:])
        fitted = glob.glob(os.path.join(source, "**", "fitted_*.mat"),
                           recursive=True)
        check(f"[{tag}] 2a 产物{'在 ROI 文件夹' if use_roi else '在图像文件夹'}",
              len(fitted) == 1 and (os.path.dirname(fitted[0]) != source)
              == use_roi, str(fitted))
        ev = loadmat(fitted[0])["events_fitted"]
        rows, cols = ev[:, sd.COL["row"]], ev[:, sd.COL["col"]]
        check(f"[{tag}] 2a 定到了 ROI 内的点", near(rows, cols, INSIDE).any(),
              f"{len(ev)} 条")
        check(f"[{tag}] 2a 定到了第二个（旋转）ROI 内的点",
              near(rows, cols, INSIDE2).any(), f"{len(ev)} 条")
        if use_roi:
            check(f"[{tag}] 2a 产物全部在 ROI 内", in_roi(rows, cols).all(),
                  f"ROI 外 {(~in_roi(rows, cols)).sum()}/{len(ev)}")
        else:
            check(f"[{tag}] 不画 ROI 时 ROI 外的点也被定到（对照）",
                  near(rows, cols, OUTSIDE).any())

        result = run("step3c_filter.py", config_path)
        check(f"[{tag}] 2c 正常结束", result.returncode == 0,
              result.stdout[-2000:] + result.stderr[-2000:])
        tables = glob.glob(os.path.join(tmp, "**", "flt_new_sgm*_th4.mat"),
                           recursive=True)
        check(f"[{tag}] 2c 写出了图 2 的数据表", len(tables) >= 1, str(tables))
        for path in tables:
            table = loadmat(path)["flt_new"]
            # MATLAB origin: column 0 = x (col), 1 = y (row), 1-based
            r, c = table[:, 1] - 1, table[:, 0] - 1
            name = os.path.basename(path)
            check(f"[{tag}] {name} 非空", len(table) > 0)
            if use_roi:
                check(f"[{tag}] {name} 全部在 ROI 内", in_roi(r, c).all(),
                      f"ROI 外 {(~in_roi(r, c)).sum()}/{len(table)}")
        figs = glob.glob(os.path.join(tmp, "**", "Fig.2_*_matlab_data.mat"),
                         recursive=True)
        check(f"[{tag}] 图 2 已生成", len(figs) >= 1)
        for path in figs:
            S = loadmat(path)
            kinds = [str(np.asarray(v).ravel()[0])
                     for v in np.asarray(S["series_kinds"]).ravel()]
            keys = [str(np.asarray(v).ravel()[0])
                    for v in np.asarray(S["series_keys"]).ravel()]
            lines = [k for k, kind in zip(keys, kinds) if kind == "line"]
            points = S[lines[0] + "_x"].ravel(), S[lines[0] + "_y"].ravel()
            check(f"[{tag}] 图 2 有事件点", len(points[0]) > 0)
            if use_roi:
                check(f"[{tag}] 图 2 的事件点全部在 ROI 内",
                      in_roi(points[1], points[0]).all())
                check(f"[{tag}] 图 2 画出了每个 ROI 的边框",
                      len(lines) == 1 + len(ROIS), str(len(lines)))
            else:
                check(f"[{tag}] 图 2 无 ROI 时不画边框", len(lines) == 1)

        if use_roi:
            folder = roi_folder(source)
            check(f"[{tag}] ROI 文件夹里有 rois.json 说明是哪组 ROI",
                  json.load(open(os.path.join(folder, "rois.json"),
                                 encoding="utf-8"))["rois"] == ROIS)
            check(f"[{tag}] 图像文件夹根目录没有 ROI 运行的 2c 产物",
                  not glob.glob(os.path.join(source, "events_*.mat")))
            events = product(folder)
            check(f"[{tag}] 2c 产物记录 ROI 在 2a 施加",
                  events["roi_source"] == "2a")
            # 2a never fitted outside its own ROI: dropping the ROI or moving
            # it cannot be served from this product
            for label, change in (
                    ("改回全图", {"mask_whole_im": True}),
                    ("换一个 ROI", {"analysis_rois_by_dataset":
                                   {"Cy5_1nM": [OTHER_ROI]}})):
                write(dict(settings, **change), config_path)
                result = run("step3c_filter.py", config_path)
                said = result.stdout + result.stderr
                # the ROI 2a sits in its own folder, so the other region's
                # folder (or the whole field) simply has no 2a to filter --
                # and the refusal names that folder's old 1a rather than
                # claiming there is no 1a at all (2026-11-08)
                check(f"[{tag}] ROI 跑的 2a 后{label}只跑 2c 被拒绝，并指出是别的 ROI 的旧 1a",
                      result.returncode != 0
                      and "没有当前设置能用的 1a 结果" in said
                      and "旧 1a 结果" in said and "重跑 1a" in said,
                      said[-1500:])
            return events

        # whole-field 2a, ROI drawn afterwards: 2c extracts it
        whole = {os.path.basename(p): digest(p) for p in
                 glob.glob(os.path.join(source, "*.mat"))
                 + glob.glob(os.path.join(source, "*.png"))}
        settings["mask_whole_im"] = False
        write(settings, config_path)
        result = run("step3c_filter.py", config_path)
        check(f"[{tag}] 全图 2a 后画 ROI，2c 直接提取",
              result.returncode == 0 and "按当前 2 个 ROI 提取" in result.stdout,
              result.stdout[-1500:] + result.stderr[-1500:])
        folder = roi_folder(source)
        now = {name: digest(os.path.join(source, name)) for name in whole
               if os.path.isfile(os.path.join(source, name))}
        check(f"[{tag}→ROI] 全图结果原封不动（{len(whole)} 个文件）",
              now == whole, str(set(whole) ^ set(now)))
        tables = glob.glob(os.path.join(folder, "**", "flt_new_sgm*_th4.mat"),
                           recursive=True)
        check(f"[{tag}→ROI] ROI 结果写进 ROI 文件夹", len(tables) == 2,
              str(tables))
        for path in tables:
            table = loadmat(path)["flt_new"]
            r, c = table[:, 1] - 1, table[:, 0] - 1
            check(f"[{tag}→ROI] {os.path.basename(path)} 非空且全部在 ROI 内",
                  len(table) > 0 and in_roi(r, c).all())
        for path in glob.glob(os.path.join(folder, "**",
                                           "Fig.2_*_matlab_data.mat"),
                              recursive=True):
            kinds = [str(np.asarray(v).ravel()[0])
                     for v in np.asarray(loadmat(path)["series_kinds"]).ravel()]
            check(f"[{tag}→ROI] 图 2 画出了每个 ROI 的边框",
                  kinds.count("line") == 1 + len(ROIS))
        events = product(folder)
        check(f"[{tag}→ROI] 2c 产物记录 ROI 在 2c 提取",
              events["roi_source"] == "2c")
        return events


def write(settings, path):
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(settings, stream)


def roi_folder(source):
    """The one ROI<n>_<hex> sub-folder a ROI run wrote into."""
    found = [p for p in glob.glob(os.path.join(source, "ROI*"))
             if os.path.isdir(p)]
    check("只有一个 ROI 文件夹，名字带 ROI 个数",
          len(found) == 1
          and os.path.basename(found[0]).startswith(f"ROI{len(ROIS)}_"),
          str(found))
    return found[0]


def digest(path):
    import hashlib
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def product(folder):
    """2c's canonical events product: every fitted localisation it kept."""
    path = os.path.join(folder, "events_Cy5_1nM_th4.mat")
    z = loadmat(path)
    return {"events": z["events_fitted"],
            "roi_source": str(np.asarray(z["roi_source"]).ravel()[0])
            if np.asarray(z["roi_source"]).size else ""}


def main():
    for engine in ("matlab", "thunderstorm"):
        in_2a = one(engine, True)
        in_2c = one(engine, False)
        # the point of extracting in 2c: the same localisations as a ROI 2a.
        # Exact for both engines here -- the spots sit well inside the ROI;
        # the TS engine can differ only for a fit that moved its rounded
        # centre across the ROI edge.
        a, b = in_2a["events"], in_2c["events"]
        check(f"[{engine}] 2c 从全图提取 ROI 与 2a 内画 ROI 结果逐点一致",
              a.shape == b.shape and np.allclose(a, b, equal_nan=True),
              f"{a.shape} vs {b.shape}")
    print(f"\n分析 ROI 端到端: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
