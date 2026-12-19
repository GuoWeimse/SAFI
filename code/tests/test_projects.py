"""Experiment discovery and four-mode configuration checks."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from PIL import Image, TiffImagePlugin

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_projects as projects  # noqa: E402

checks = []


def check(name, condition):
    checks.append((name, bool(condition)))


check("10nM", projects.parse_concentration("10nM") == 10.0)
for name, dye, concentration in (("AR100", "AR", 100), ("AR200", "AR", 200),
                                  ("ar50", "AR", 50), ("RZ100", "RZ", 100),
                                  ("RZ200", "RZ", 200), ("RZ50", "RZ", 50)):
    check(name + " shorthand", projects.parse_fluorophore(name) == dye
          and projects.parse_concentration(name) == concentration)
check("Cy5 is not a concentration", projects.parse_fluorophore("Cy5") == "Cy5"
      and projects.parse_concentration("Cy5") is None)
# a movie of PBS alone has no dye: 无, not the folder above it (D-072)
check("PBS replicate has no dye", projects.parse_fluorophore("pbs2") == projects.NO_DYE)
for _rel in ("pttio2/pbs", "pdtio2/pbs", "Cy5/pbs", "pbs001", "Au/PBS_Buffer"):
    check(f"{_rel}: 无荧光分子、0 nM", projects.parse_fluorophore(_rel) == "无"
          and projects.parse_concentration(_rel.split("/")[-1]) == 0.0)
# Cy5 with the concentration after a separator; 637 is a laser line; a retaken
# 405 movie saved as 406 is 405 (operator 2026-12-19, D-072)
for _rel, _dye, _conc, _laser in (
        ("Au/CY5-100-405", "Cy5", 100.0, 405), ("Au/CY5-100-637", "Cy5", 100.0, 637),
        ("Au/RZ100-406", "RZ", 100.0, 405), ("pttio2/rz100-406", "RZ", 100.0, 405),
        ("cy5 50", "Cy5", 50.0, None), ("Cy5.5-20", "Cy5.5", 20.0, None),
        ("Cy5_001", "Cy5", None, None), ("RZ100-561", "RZ", 100.0, 561)):
    _got = (projects.parse_fluorophore(_rel), projects.parse_concentration(_rel.split("/")[-1]),
            projects.parse_wavelength(_rel))
    check(f"{_rel} -> {_dye} {_conc} {_laser}", _got == (_dye, _conc, _laser))
check("406 记为重拍的 405", projects.resaved_wavelength("Au/RZ100-406") == (406, 405)
      and projects.resaved_wavelength("Au/RZ100-405") is None
      and projects.resaved_wavelength("pbs") is None)
# a PBS control beside its dye's movies is still one dye
_pair = [{"enabled": True, "fluorophore": "RZ", "role": "sample", "concentration_nm": 100.0},
         {"enabled": True, "fluorophore": "无", "role": "control", "concentration_nm": 0.0}]
check("染料样品 + PBS 对照不算两种荧光分子",
      not any("一种荧光分子" in e for e in projects.validate_rows(
          _pair, "single", "with_control", True)[0])
      and projects.enabled_fluorophore(_pair) == "RZ")
check("只有 PBS 时当前荧光分子是 无",
      projects.enabled_fluorophore(_pair[1:]) == "无")
check("10nM001", projects.parse_concentration("10nM001") == 10.0)
check("50 nm", projects.parse_concentration("50 nm") == 50.0)
check("0.1uM", projects.parse_concentration("0.1µM") == 100.0)
check("500 pM", projects.parse_concentration("500pM") == 0.5)
check("1 mM", projects.parse_concentration("1mM") == 1e6)
check("1 M", projects.parse_concentration("1M") == 1e9)
check("PBS control", projects.parse_concentration("PBS_Buffer") == 0.0)
check("unknown concentration", projects.parse_concentration("sample_A") is None)
check("RZ fluorophore beside concentration",
      projects.parse_fluorophore("100nM_RZ") == "RZ")
check("AR fluorophore in parent folder",
      projects.parse_fluorophore(os.path.join("AR", "50nM")) == "AR")
check("arbitrary Cy5 fluorophore",
      projects.parse_fluorophore("Cy5_25nM_001") == "Cy5")
check("generic sample prefix preserves arbitrary fluorophore",
      projects.parse_fluorophore("sample_Cy5_25nM") == "Cy5")
check("arbitrary AlexaFluor647 fluorophore",
      projects.parse_fluorophore(os.path.join("AlexaFluor647", "0.1uM"))
      == "AlexaFluor647")
check("arbitrary multi-token fluorophore",
      projects.parse_fluorophore(os.path.join("Rhodamine_B", "10nM"))
      == "Rhodamine_B")
check("generic acquisition folder is not a fluorophore",
      projects.parse_fluorophore(os.path.join("repeat", "100nM001")) == "")

with tempfile.TemporaryDirectory() as tmp:
    tif = os.path.join(tmp, "frame.tif")
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[65326] = 0.16
    Image.new("I;16", (8, 6)).save(tif, tiffinfo=tags)
    check("NIS pixel calibration", projects.frame_info(tif) == ([6, 8], 160.0))

# what a movie records, read the way a scan reads it (D-043)
with tempfile.TemporaryDirectory() as tmp:
    movie = os.path.join(tmp, "zoom1x")
    os.makedirs(movie)
    for name, calibration in (("t000001.tif", 0.16), ("t000002.tif", 0.16),
                              ("mask.tif", 0.10666666666666667)):
        tags = TiffImagePlugin.ImageFileDirectory_v2()
        tags[65326] = calibration
        Image.new("I;16", (8, 6)).save(os.path.join(movie, name), tiffinfo=tags)
    check("first frame skips mask.tif",
          os.path.basename(projects.first_frame(movie)) == "t000001.tif")
    check("a movie folder's pixel", projects.movie_pixel_nm(movie) == 160.0)
    check("a single movie file's pixel",
          projects.movie_pixel_nm(os.path.join(movie, "t000002.tif")) == 160.0)
    check("no TIFF, no pixel", projects.movie_pixel_nm(tmp) is None)
    check("a missing folder has no pixel",
          projects.movie_pixel_nm(os.path.join(tmp, "gone")) is None)
    check("the scan stores it per dataset",
          [row["pixel_nm"] for row in projects.scan_datasets(tmp)] == [160.0])

# D-052: each movie's exposure, from NIS-Elements' text info (tag 65330)
check("Exposure: 50 ms -> 0.05 s", projects.exposure_from_text(
    "Camera Settings:  Binning: 1x1  Exposure: 50 ms  Multiplier: 300") == 0.05)
check("100 ms and 2 s", projects.exposure_from_text("Exposure: 100 ms") == 0.1
      and projects.exposure_from_text("Exposure: 2 s") == 2.0)
check("no exposure, or two different ones: none",
      projects.exposure_from_text("Readout Speed: 17 MHz") is None
      and projects.exposure_from_text("Exposure: 50 ms; Exposure: 100 ms") is None)
check("the same exposure twice counts once",
      projects.exposure_from_text("Exposure: 50 ms ... Exposure: 50 ms") == 0.05)
with tempfile.TemporaryDirectory() as tmp:
    movie = os.path.join(tmp, "rz100-405")
    os.makedirs(movie)
    for name, text, shift in (("t000001.tif", "Exposure: 100 ms", 1),
                              ("t000002.tif", "Exposure: 100 ms", 0)):
        tags = TiffImagePlugin.ImageFileDirectory_v2()
        # UTF-16 text inside a binary record, at an odd and an even offset
        tags[65330] = b"\x07" * shift + ("TextInfoItem_5 Camera Settings: "
                                          + text).encode("utf-16-le")
        tags.tagtype[65330] = 7
        Image.new("I;16", (8, 6)).save(os.path.join(movie, name), tiffinfo=tags)
    Image.new("I;16", (8, 6)).save(os.path.join(tmp, "plain.tif"))
    check("a frame's exposure at an odd byte offset",
          projects.frame_exposure_s(os.path.join(movie, "t000001.tif")) == 0.1)
    check("and at an even one",
          projects.frame_exposure_s(os.path.join(movie, "t000002.tif")) == 0.1)
    check("a movie folder's exposure", projects.movie_exposure_s(movie) == 0.1)
    check("a TIFF without text info has none",
          projects.frame_exposure_s(os.path.join(tmp, "plain.tif")) is None
          and projects.movie_exposure_s(os.path.join(tmp, "gone")) is None)
    # plain.tif beside a movie folder is that folder's optical image, not a
    # dataset of its own (D-070); a movie without the text records none
    check("the scan stores it per dataset; an image beside a movie folder is not one",
          {row["path"]: row["exp_time"] for row in projects.scan_datasets(tmp)}
          == {"rz100-405": 0.1})
    bare = os.path.join(tmp, "bare")
    os.makedirs(bare)
    for i in (1, 2):
        Image.new("I;16", (8, 6)).save(os.path.join(bare, f"t{i:06d}.tif"))
    check("a movie that records no exposure has none",
          {row["path"]: row["exp_time"] for row in projects.scan_datasets(tmp)}
          == {"bare": None, "rz100-405": 0.1})
_rows = [{"enabled": True, "name": "pbs", "path": "p", "role": "control", "exp_time": 0.05},
         {"enabled": True, "name": "rz", "path": "r", "role": "sample", "exp_time": 0.1},
         {"enabled": True, "name": "old", "path": "o", "role": "sample"},
         {"enabled": False, "name": "off", "path": "f", "role": "sample", "exp_time": 0.2}]
check("rows_to_config: enabled movies' exposures; none recorded, none written",
      projects.rows_to_config(_rows, "multi", "with_control")["dataset_exp_time"]
      == "pbs=0.05;rz=0.1")
check("recorded_exposure rejects what is not a positive number",
      [projects.recorded_exposure({"exp_time": v}) for v in ("x", 0, -1, None, "0.1")]
      == [None, None, None, None, 0.1])

import safi_config as _cfg  # noqa: E402
_base = {"exp_time": 0.05, "dataset_exp_time": ""}
_same = dict(_base, dataset_exp_time="pbs=0.05;rz=0.05")
_mixed = dict(_base, dataset_exp_time="pbs=0.05;rz=0.1")
check("exp_time_for: the movie's own, else the panel's",
      _cfg.exp_time_for("rz", _mixed) == 0.1 and _cfg.exp_time_for("pbs", _mixed) == 0.05
      and _cfg.exp_time_for("other", _mixed) == 0.05)
try:
    _cfg.exp_time_for("rz", dict(_base, dataset_exp_time="rz=0"))
    check("exp_time_for refuses a zero exposure", False)
except ValueError:
    check("exp_time_for refuses a zero exposure", True)
_i = {name: _cfg.step_inputs("step4", dict(_cfg.DEFAULTS, **value))["exp_time"]
      for name, value in (("base", _base), ("same", _same), ("mixed", _mixed))}
check("fingerprint: movies that record the panel's exposure leave it unchanged",
      _i["base"] == _i["same"] == 0.05)
check("fingerprint: a dataset at another exposure joins it by name",
      _i["mixed"] == {"default": 0.05, "datasets": {"rz": "0.1"}})
check("fingerprint digest unchanged for the same exposures, changed for mixed",
      _cfg.fingerprint("step4", {"particle_master": "pm"}, dict(_cfg.DEFAULTS, **_base))
      == _cfg.fingerprint("step4", {"particle_master": "pm"}, dict(_cfg.DEFAULTS, **_same))
      != _cfg.fingerprint("step4", {"particle_master": "pm"}, dict(_cfg.DEFAULTS, **_mixed)))

with tempfile.TemporaryDirectory() as tmp:
    paths = [os.path.join(tmp, "100nmRZ", "100nM"),
             os.path.join(tmp, "repeat", "100nM001"),
             os.path.join(tmp, "PBS"),
             os.path.join(tmp, "output", "50nM"),
             os.path.join(tmp, ".cache", "20nM")]
    for path in paths:
        os.makedirs(path)
        with open(os.path.join(path, "0001.tif"), "wb") as fh:
            fh.write(b"not-a-real-tiff")
    with open(os.path.join(paths[0], "0002.TIFF"), "wb") as fh:
        fh.write(b"not-a-real-tiff")
    rows = projects.scan_datasets(tmp)
    check("scan leaf datasets", len(rows) == 3)
    check("ignore output and hidden", all("output" not in r["path"].lower()
                                           and ".cache" not in r["path"].lower()
                                           for r in rows))
    check("tif and tiff counted", any(r["frames"] == 2 for r in rows))
    check("duplicate names unique", len({r["name"] for r in rows}) == len(rows))
    check("scanned thresholds inherit", all(r["threshold_k"] is None for r in rows))
    nested = next(r for r in rows if r["path"].replace("\\", "/") == "100nmRZ/100nM")
    check("nested acquisition inherits fluorophore", nested["fluorophore"] == "RZ")
    # 2026-10-30: named after the folder itself, not <fluorophore>_<folder>
    check("dataset named after its folder",
          sorted(r["name"] for r in rows) == ["100nM", "100nM001", "PBS"])

with tempfile.TemporaryDirectory() as tmp:
    for rel in ("pd-rz50", os.path.join("Cy5", "100nM"), os.path.join("Cy3", "100nM"),
                os.path.join("a", "x", "AR50"), os.path.join("b", "x", "ar50")):
        os.makedirs(os.path.join(tmp, rel))
        with open(os.path.join(tmp, rel, "0001.tif"), "wb") as fh:
            fh.write(b"not-a-real-tiff")
    names = {r["path"].replace("\\", "/"): r["name"] for r in projects.scan_datasets(tmp)}
    check("pd-rz50 is pd-rz50, not pd_rz50_pd-rz50", names["pd-rz50"] == "pd-rz50")
    check("one folder name in two places: parent folder in front",
          names["Cy5/100nM"] == "Cy5_100nM" and names["Cy3/100nM"] == "Cy3_100nM")
    check("still unique when the parents share a name too (case-blind)",
          names["a/x/AR50"] == "x_AR50" and names["b/x/ar50"] == "x_ar50_2")

base = [
    {"enabled": True, "name": "10nM", "path": "a", "concentration_nm": 10.0,
     "role": "sample", "reference": False, "frames": 100, "shape": [64, 64], "status": "ok"},
    {"enabled": True, "name": "50nM", "path": "b", "concentration_nm": 50.0,
     "role": "sample", "reference": True, "frames": 90, "shape": [64, 64], "status": "ok"},
    {"enabled": True, "name": "PBS", "path": "c", "concentration_nm": 0.0,
     "role": "control", "reference": False, "frames": 100, "shape": [64, 64], "status": "ok"},
]
errors, warnings = projects.validate_rows(base, "multi", "with_control", True)
check("multi with control valid", errors == [])
check("frame mismatch warns", any("帧数" in item for item in warnings))
mixed = [dict(base[0], fluorophore="Cy5"),
         dict(base[1], fluorophore="AlexaFluor647")]
errors, _ = projects.validate_rows(mixed, "multi", "without_control", True)
check("mixed fluorophores blocked in one run",
      any("只能启用一种荧光分子" in item for item in errors))

# D-051：「当前荧光分子」选一种 = 直接改各行「启用」；下拉框显示启用行的分子
dyes = [dict(base[0], fluorophore="Cy5"), dict(base[1], fluorophore="RZ"),
        dict(base[2], fluorophore="cy5", enabled=False)]
check("启用的有两种分子时显示全部", projects.enabled_fluorophore(dyes) == "")
check("选 Cy5 只勾选 Cy5 的行（不分大小写），其他取消启用",
      projects.pick_fluorophore(dyes, "Cy5") == 2
      and [r["enabled"] for r in dyes] == [True, False, True])
check("选后显示 Cy5（表格里的写法）", projects.enabled_fluorophore(dyes) == "Cy5")
check("选全部勾选每一行",
      projects.pick_fluorophore(dyes, "") == 3 and all(r["enabled"] for r in dyes))
check("没有启用的行、或唯一的标签是空白时显示全部",
      projects.enabled_fluorophore([dict(r, enabled=False) for r in dyes]) == ""
      and projects.enabled_fluorophore([dict(base[0], fluorophore=" ")]) == "")


# 1 和 2 阶段读不到荧光分子、浓度、模式、对照、配准参考中的任何一个：
# 它们一次处理一个影片，产物按数据集命名。拿"只能一种荧光分子"拦住一次投影
# 或一次检测，是在要求操作者满足一条这次运行根本不会查的约束。
errors, _ = projects.validate_rows(mixed, "multi", "without_control", True,
                                   composition=False)
check("按数据集运行时不再拦混合荧光分子", not errors)

mixed_sizes = [dict(r) for r in mixed]
mixed_sizes[1]["shape"] = (256, 256)
errors, _ = projects.validate_rows(mixed_sizes, "multi", "without_control",
                                   True, composition=False)
check("按数据集运行时不再拦图像尺寸不一致", not errors)
errors, _ = projects.validate_rows(mixed_sizes, "multi", "without_control",
                                   True)
check("配准类步骤仍然拦图像尺寸不一致",
      any("尺寸" in e for e in errors))

per_dataset = [dict(mixed[0], threshold_k="-3")]
errors, _ = projects.validate_rows(per_dataset, "single", "without_control",
                                   True, composition=False)
check("逐数据集的校验（阈值 k）照常生效",
      any("阈值 k" in e for e in errors))
errors, _ = projects.validate_rows(base[:1], "single", "without_control", True)
check("single without control valid", errors == [])
errors, _ = projects.validate_rows(base[:2], "multi", "without_control", False)
check("multi reference requires confirmation", any("参考" in item for item in errors))
bad_shape = [dict(base[0]), dict(base[1])]
bad_shape[1]["shape"] = [32, 64]
errors, _ = projects.validate_rows(bad_shape, "multi", "without_control", True)
check("shape mismatch blocks", any("尺寸" in item for item in errors))
bad_threshold = [dict(base[0]), dict(base[1])]
bad_threshold[0]["threshold_k"] = 0
errors, _ = projects.validate_rows(bad_threshold, "multi", "without_control", True)
check("non-positive dataset threshold blocks", any("阈值" in item for item in errors))

cfg = projects.rows_to_config(base, "multi", "with_control")
check("config dataset order", cfg["datasets"] == ["10nM", "50nM", "PBS"])
check("config paths", cfg["dataset_paths"] == "10nM=a;50nM=b;PBS=c")
check("config concentrations", cfg["concentrations"] == [10.0, 50.0, 0.0])
check("config dataset thresholds", cfg["dataset_k"] == "")
check("config fluorophores align with datasets",
      cfg["fluorophores"] == ["", "", ""])
check("config signal/control/ref", (cfg["signal"], cfg["control"], cfg["reference_dataset"])
      == ("10nM", "PBS", "50nM"))

legacy = {"src": "X:/exp", "datasets": ["sample", "PBS"],
          "dataset_paths": "sample=nested/sample;PBS=nested/PBS",
          "signal": "sample", "control": "PBS", "reference_dataset": "sample",
          "concentrations": [25, 0]}
restored = projects.rows_from_config(legacy)
check("legacy rows restored", [r["path"] for r in restored]
      == ["nested/sample", "nested/PBS"])
check("legacy roles restored", [r["role"] for r in restored] == ["sample", "control"])
check("legacy thresholds inherit", all(r["threshold_k"] is None for r in restored))

with tempfile.TemporaryDirectory() as tmp:
    recent_path = os.path.join(tmp, "recent.json")
    for i in range(12):
        payload = {"src": os.path.join(tmp, str(i)), "dataset_structure": "multi",
                   "control_state": "without_control", "_dataset_rows": base,
                   "_step_selection": {"step1": i % 2 == 0}}
        projects.save_recent(recent_path, payload)
    recent = projects.load_recent(recent_path)
    check("recent capped at ten", len(recent) == 10)
    check("recent newest first", recent[0]["src"].endswith("11"))
    payload = dict(recent[0]); payload["_reference_confirmed"] = True
    projects.save_recent(recent_path, payload)
    reloaded = projects.load_recent(recent_path)
    check("recent key replaces", len(reloaded) == 10)
    check("recent state roundtrip", reloaded[0]["_reference_confirmed"] is True)
    with open(recent_path, encoding="utf-8") as fh:
        check("recent valid json", isinstance(json.load(fh), list))

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
# ---- per-dataset TS threshold roundtrip (dataset_ts_threshold) ----------
import safi_projects as sp_projects
_rows = sp_projects.rows_from_config({
    "datasets": ["A", "B"], "dataset_paths": "A=A;B=B",
    "concentrations": [10.0, 0.0], "signal": "A", "control": "B",
    "dataset_ts_threshold": "A=3*std(Wave.F1)"})
checks.append(("rows_from_config 读取按样品 TS 公式",
               _rows[0]["ts_threshold"] == "3*std(Wave.F1)"
               and _rows[1]["ts_threshold"] is None))
_back = sp_projects.rows_to_config(_rows, "multi", "with_control")
checks.append(("rows_to_config 写回 dataset_ts_threshold",
               _back["dataset_ts_threshold"] == "A=3*std(Wave.F1)"))
_rows[0]["ts_threshold"] = "ok"
_rows[0]["ts_wavelet_order"] = "4"
_rows[0]["ts_wavelet_scale"] = "2.5"
_back2 = sp_projects.rows_to_config(_rows, "multi", "with_control")
checks.append(("小波阶/尺度写回映射键",
               _back2["dataset_ts_wavelet_order"] == "A=4"
               and _back2["dataset_ts_wavelet_scale"] == "A=2.5"))
_rows[0]["ts_wavelet_order"] = "bad"
try:
    sp_projects.rows_to_config(_rows, "multi", "with_control")
    checks.append(("非法小波阶被拒绝", False))
except ValueError:
    checks.append(("非法小波阶被拒绝", True))
_rows[0]["ts_threshold"] = "bad;formula"

try:
    sp_projects.rows_to_config(_rows, "multi", "with_control")
    checks.append(("公式含分号被拒绝", False))
except ValueError:
    checks.append(("公式含分号被拒绝", True))


# ---- excitation-wavelength parsing --------------------------------------
_wl_cases = [
    ("561nm/Cy5_1nM", 561), ("405-488-561/50nM", 405), ("Alexa647_1nM", None),
    ("Cy5/100nM", None), ("640nM_sample", None), ("pbs2", None),
    ("Exp2024/561/movie", 561), ("488nm", 488), ("647_dye", 647),
]
for _rel, _want in _wl_cases:
    _got = projects.parse_wavelength(_rel)
    check(f"parse_wavelength({_rel!r}) == {_want}", _got == _want)

# ---- RZ50_405 style: dye + concentration + wavelength, any order -------
# the laser-line token is stripped before the compact shorthand runs, so all
# three components come out separately no matter where the wavelength sits
_triple_cases = [
    ("rz50_405", "RZ", 50.0, 405), ("RZ50_405", "RZ", 50.0, 405),
    ("405_rz50", "RZ", 50.0, 405), ("rz_50_405", "RZ", 50.0, 405),
    ("ar100_561", "AR", 100.0, 561), ("rz50", "RZ", 50.0, None),
    ("RZ50_561nm", "RZ", 50.0, 561), ("561nm/rz50", "RZ", 50.0, 561),
    ("Cy5_100nM", "Cy5", 100.0, None),
    ("Alexa647_1nM", "Alexa647", 1.0, None),
]
for _rel, _dye, _conc, _wave in _triple_cases:
    _fd = projects.parse_fluorophore(_rel)
    _fc = projects.parse_concentration(_rel.split("/")[-1])
    _fw = projects.parse_wavelength(_rel)
    check(f"{_rel!r} -> {_dye}/{_conc}nm/{_wave}nm",
          (_fd == _dye if _dye else _fd in ("", None))
          and _fc == _conc and _fw == _wave,
          )
    _fc2 = _fc  # noqa: F841

print(f"\n{len(checks) - bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
