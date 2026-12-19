"""Dataset discovery and saved-project helpers for the SAFI panel."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import Counter

import safi_config


_CONTROL = re.compile(r"(?:^|[^a-z])(pbs|buffer|blank|control)(?:[^a-z]|$)", re.I)
_CONCENTRATION = re.compile(
    r"(\d+(?:\.\d+)?)\s*(p|n|u|m|\N{MICRO SIGN}|\N{GREEK SMALL LETTER MU})?m",
    re.I)
_GENERIC_PREFIX = re.compile(
    r"^(?:sample|data(?:set)?|repeat|replicate|acquisition|movie|field|fov|"
    r"series|condition|run|pos(?:ition)?|view)\w*$", re.I)
_REPLICATE = re.compile(
    r"(?:^|[_\s-])(?:replicate|repeat|rep|run)\s*\d*(?=$|[_\s-])", re.I)
# User-confirmed acquisition shorthand. Do not apply to arbitrary labels:
# Cy5 and AlexaFluor647 contain identity digits, not concentrations.
_COMPACT_CONCENTRATION = re.compile(r"^(AR|RZ)[_\s-]*(\d+(?:\.\d+)?)$", re.I)
# Cy dyes with the concentration after a separator, ``CY5-100`` = Cy5 at
# 100 nM (operator 2026-12-19, D-072). The separator is required -- the 5 of
# Cy5 is the dye's name -- and a number starting 0 (``Cy5_001``) stays an
# acquisition serial.
_CY_CONCENTRATION = re.compile(
    r"^(Cy\d(?:\.5)?)[_\s-]+(0|0\.\d+|[1-9]\d*(?:\.\d+)?)$", re.I)
# A movie of the solution alone -- in PBS, buffer or blank, no dye: its
# fluorophore is 无 (operator 2026-12-19, D-072), not the folder above it.
NO_DYE = "无"
_SOLUTION_ONLY = re.compile(r"(?:^|[^a-z])(pbs|buffer|blank)(?:[^a-z]|$)", re.I)
# A standalone laser-line token anywhere in a part (405, 561nm, 405-488-561).
# Stripping it first is what makes RZ50_405 parse as RZ + 50 + 405, and keeps
# working when the order changes (405_RZ50, RZ_50_405): the wavelength leaves
# the part and the compact shorthand matches what remains. The unit suffix,
# when present, must be the lowercase ``nm``; ``640nM`` stays a concentration.
_LASER_TOKEN = re.compile(
    r"(?:^|[_\s-])(\d{3})(?:nm)?(?=$|[_\s-])")


def _strip_wavelength(part):
    """Drop standalone laser-line tokens; leave every other number alone
    (a serial like ``rep123`` must not look like a stripped wavelength)."""
    def replace(match):
        digits = match.group(1)
        return " " if laser_line(int(digits)) else match.group(0)
    return _LASER_TOKEN.sub(replace, str(part))


def resaved_wavelength(rel):
    """``(token, line)`` when the dataset's name gives its laser as a
    retaken name (406 for 405), else None: the scan log says so (D-072)."""
    parts = [p for p in str(rel).replace("\\", "/").split("/") if p]
    for part in reversed(parts):
        for token in re.split(r"[^0-9A-Za-z]+", part):
            match = re.fullmatch(r"(\d{3})(nm)?", token)
            if match:
                number = int(match.group(1))
                line = laser_line(number)
                if line:
                    return (number, line) if line != number else None
    return None


def laser_line(number):
    """The laser line a 3-digit name token stands for, or None. A line
    itself (405), or one to three above it: the acquisition software saves a
    repeated name one higher, so a retaken 405 movie is called 406
    (operator 2026-12-19, D-072)."""
    for step in range(4):
        if number - step in _LASER_NM:
            return number - step
    return None


def parse_concentration(text):
    """Return a concentration in nM, zero for named controls, or None."""
    value = str(text or "")
    if _CONTROL.search(value.replace("_", " ")):
        return 0.0
    bare = _strip_wavelength(value).strip(" \t_-")
    compact = _COMPACT_CONCENTRATION.fullmatch(bare) or _CY_CONCENTRATION.fullmatch(bare)
    if compact:
        return float(compact.group(2))
    match = _CONCENTRATION.search(value)
    if not match:
        return None
    number = float(match.group(1))
    prefix = (match.group(2) or "").lower()
    return number * {"p": 1e-3, "n": 1.0, "u": 1e3,
                     "µ": 1e3, "μ": 1e3, "m": 1e6,
                     "": 1e9}[prefix]


def parse_fluorophore(text):
    """Infer a reporter label from a leaf name or nested relative path.

    Concentration/control/replicate tokens are removed first, so both
    ``100nM_Cy5`` and ``Cy5/100nM`` resolve to ``Cy5``. The rule is not a dye
    whitelist: any remaining scientific label is accepted.
    """
    raw = str(text or "").replace("\\", "/")
    parts = [part.strip() for part in raw.split("/") if part.strip()]
    if parts and _SOLUTION_ONLY.search(parts[-1].replace("_", " ")):
        return NO_DYE
    for part in reversed(parts):
        part = _strip_wavelength(part).strip(" \t_-")
        compact = _COMPACT_CONCENTRATION.fullmatch(part)
        if compact:
            return compact.group(1).upper()
        cy = _CY_CONCENTRATION.fullmatch(part)
        if cy:
            return "Cy" + cy.group(1)[2:]
        cleaned = _REPLICATE.sub(" ", part)
        cleaned = _CONCENTRATION.sub(" ", cleaned)
        cleaned = _CONTROL.sub(" ", cleaned)
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9.+]*|\d+", cleaned)
        tokens = [token for token in tokens if not _GENERIC_PREFIX.match(token)]
        if _CONTROL.search(part) and all(token.isdigit() for token in tokens):
            continue
        # 001/002 after a concentration are acquisition suffixes; wavelength
        # numbers such as AlexaFluor647 are retained because they do not start 0.
        tokens = [token for token in tokens
                  if not (token.isdigit() and len(token) > 1 and token.startswith("0"))]
        if tokens:
            return "_".join(tokens)
    return ""


def frame_info(path):
    """Return image shape and NIS-Elements pixel calibration in nm, if present."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            value = im.tag_v2.get(65326)
            pixel_nm = float(value) * 1000.0 if value is not None else None
            if pixel_nm is not None and not (1.0 <= pixel_nm <= 10000.0):
                pixel_nm = None
            return [int(im.height), int(im.width)], pixel_nm
    except Exception:
        return None, None


# NIS-Elements' text info (TIFF tag 65330) carries the camera settings as
# text, "Exposure: 50 ms" among them (D-052)
_EXPOSURE = re.compile(r"Exposure:\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|us|µs|μs)(?![A-Za-z])")
_EXPOSURE_UNIT = {"ms": 1e-3, "s": 1.0, "us": 1e-6, "µs": 1e-6, "μs": 1e-6}


def exposure_from_text(text):
    """Seconds from ``Exposure: 50 ms`` in NIS text; None when it names no
    exposure, or several different ones."""
    found = {round(float(value) * _EXPOSURE_UNIT[unit], 12)
             for value, unit in _EXPOSURE.findall(str(text or ""))}
    if len(found) != 1:
        return None
    (seconds,) = found
    return seconds if 1e-6 <= seconds <= 100.0 else None


def frame_exposure_s(path):
    """The exposure (s) NIS-Elements wrote into one frame; None if none."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            raw = im.tag_v2.get(65330)
    except Exception:
        return None
    if isinstance(raw, str):
        return exposure_from_text(raw)
    if not isinstance(raw, (bytes, bytearray)):
        return None
    # UTF-16 text inside a binary record: try both byte alignments
    for shift in (0, 1):
        seconds = exposure_from_text(bytes(raw[shift:]).decode("utf-16-le", errors="ignore"))
        if seconds is not None:
            return seconds
    return None


def movie_exposure_s(path):
    """Exposure (s) a movie folder or file records; None when it records none."""
    try:
        frame = first_frame(path) if os.path.isdir(path) else path
    except OSError:
        return None
    return frame_exposure_s(frame) if frame else None


def first_frame(folder):
    """The TIFF scan_datasets reads a movie folder's shape and pixel from."""
    best = None
    with os.scandir(folder) as entries:
        for entry in entries:
            name = entry.name.lower()
            if (name.endswith((".tif", ".tiff")) and name not in ("mask.tif", "mask.tiff")
                    and entry.is_file() and (best is None or entry.name < best)):
                best = entry.name
    return os.path.join(folder, best) if best else None


def movie_pixel_nm(path):
    """Pixel size (nm) a movie folder or file records; None when it records none."""
    try:
        frame = first_frame(path) if os.path.isdir(path) else path
    except OSError:
        return None
    return frame_info(frame)[1] if frame else None


# Common microscope laser lines. Only these count as an excitation wavelength;
# a random 3-digit number in a folder name is not evidence of anything.
_LASER_NM = frozenset((355, 375, 405, 415, 440, 445, 458, 473, 488, 514,
                       532, 543, 561, 568, 594, 633, 637, 639, 640, 647, 660,
                       671, 685, 730, 785))


def parse_wavelength(rel):
    """The excitation wavelength encoded in the dataset path, in nm.

    Only standalone tokens count: ``561``, ``561nm``, ``405-488-561``.
    Dye names like ``Alexa647`` embed the number inside an identifier and
    must not read as a laser line, and ``640nM`` is a concentration (capital
    M), not 640 nm excitation -- so the unit suffix, when present, has to be
    the lowercase ``nm``. The leaf folder is searched first, then the rest of
    the path; the first laser line found wins (a multi-line folder like
    ``405-561`` reports 405).
    """
    parts = [p for p in str(rel).replace("\\", "/").split("/") if p]
    for part in reversed(parts):
        for token in re.split(r"[^0-9A-Za-z]+", part):
            match = re.fullmatch(r"(\d{3})(nm)?", token)
            if match and laser_line(int(match.group(1))):
                return laser_line(int(match.group(1)))
    return None


def _unique_name(base, used):
    # case-blind: products named AR50 and ar50 would be one file on Windows
    name = base or "dataset"
    if name.casefold() not in used:
        used.add(name.casefold())
        return name
    i = 2
    while f"{name}_{i}".casefold() in used:
        i += 1
    result = f"{name}_{i}"
    used.add(result.casefold())
    return result


#: at most this many TIFFs in a folder with movie folders under it are its
#: optical images, not a movie (D-070); a movie has hundreds or thousands
OM_FILES_MAX = 20


def scan_datasets(root):
    """Recursively find directories that directly contain TIFF frames.

    Each dataset is named after its own folder (operator's request,
    2026-10-30): the fluorophore that used to go in front misread names like
    ``pd-rz50`` and made ``pd_rz50_pd-rz50``. Folders of one name in
    different places get their parent folder's name in front, so
    ``Cy5/100nM`` and ``Cy3/100nM`` stay apart as ``Cy5_100nM`` / ``Cy3_100nM``.
    """
    root = os.path.abspath(os.fspath(root))
    rows, used = [], set()
    if not os.path.isdir(root):
        return rows
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs
                         if not d.startswith(".") and d.lower() != "output")
        tiffs = sorted(f for f in files if f.lower().endswith((".tif", ".tiff"))
                       and f.lower() not in ("mask.tif", "mask.tiff"))
        if tiffs:
            found.append((folder, tiffs))
    # A folder with movie folders under it keeps optical images beside them
    # (om.tif, pbs1.5.tif ...: the movies' masks, safi_store.parent_masks),
    # not a movie of its own: it used to be scanned as a dataset of 1-5
    # "frames" (operator's call 2026-12-19, D-070). One with more than
    # OM_FILES_MAX TIFFs is still a movie, whatever is below it.
    keys = [os.path.normcase(os.path.abspath(folder)) for folder, _tiffs in found]
    found = [(folder, tiffs) for (folder, tiffs), key in zip(found, keys)
             if len(tiffs) > OM_FILES_MAX
             or not any(other.startswith(key.rstrip(os.sep) + os.sep) for other in keys)]
    # case-blind, as Windows folder names are
    shared = Counter(os.path.basename(folder).casefold() for folder, _tiffs in found)
    for folder, tiffs in found:
        rel = os.path.relpath(folder, root)
        leaf = os.path.basename(folder)
        concentration = parse_concentration(leaf)
        fluorophore = parse_fluorophore(rel)
        role = "control" if concentration == 0.0 else "sample"
        parent = os.path.basename(os.path.dirname(rel))
        base = (f"{parent}_{leaf}" if parent and shared[leaf.casefold()] > 1
                else leaf)
        name = _unique_name(base, used)
        first = os.path.join(folder, tiffs[0])
        shape, pixel_nm = frame_info(first)
        rows.append({"enabled": True, "name": name, "path": rel,
                     "concentration_nm": concentration, "fluorophore": fluorophore,
                     "wavelength_nm": parse_wavelength(rel),
                     "role": role,
                     "threshold_k": None, "ts_threshold": None,
                     "ts_wavelet_order": None, "ts_wavelet_scale": None,
                     "reference": False, "frames": len(tiffs), "shape": shape,
                     "pixel_nm": pixel_nm, "exp_time": frame_exposure_s(first),
                     "mask": "",
                     "status": "ok" if shape else "无法读取首帧"})
    # Folder names are case-insensitive on Windows. Canonicalise labels such as
    # ``cy5`` and ``Cy5`` to the first spelling encountered, otherwise one dye
    # would incorrectly appear as two groups in the GUI.
    spelling = {}
    for row in rows:
        label = str(row.get("fluorophore") or "")
        if label:
            row["fluorophore"] = spelling.setdefault(label.casefold(), label)
    return rows


def _dye_key(row):
    return str(row.get("fluorophore") or "").strip().casefold()


def pick_fluorophore(rows, fluorophore=""):
    """The data page's 「当前荧光分子」, picked by hand (D-051): tick 启用 on
    every row of that fluorophore and untick the others; "" (全部) ticks every
    row. Changes the rows in place and returns how many are enabled now.

    启用 stays the only thing a run reads, so each row can still be ticked or
    unticked by hand afterwards; nothing re-applies the pick later.
    """
    wanted = str(fluorophore or "").strip().casefold()
    for row in rows:
        row["enabled"] = not wanted or _dye_key(row) == wanted
    return sum(1 for row in rows if row["enabled"])


def enabled_fluorophore(rows):
    """The one fluorophore all enabled rows carry, spelled as in the table;
    "" (全部) when they carry several, when none is enabled, or when that one
    label is blank. Same grouping as the one-dye rule in ``validate_rows``."""
    labels = {}
    for row in rows:
        if row.get("enabled", True):
            labels.setdefault(_dye_key(row), str(row.get("fluorophore") or ""))
    if len(labels) > 1:
        labels.pop(NO_DYE, None)          # a PBS control beside its dye's movies
    return next(iter(labels.values())) if len(labels) == 1 and "" not in labels else ""


def validate_rows(rows, structure, control_state, reference_confirmed,
                  composition=True, single_dye=None):
    """Return blocking errors and non-blocking warnings for the selected mode.

    ``composition=False`` keeps only the checks that apply to **one dataset at
    a time** and drops the ones about how the enabled datasets form an
    experiment -- one fluorophore, the sample/control counts the mode wants,
    the concentrations, the registration reference, equal image sizes.

    Those belong to the steps that actually read the keys behind them:
    ``step4_kinetics`` (control_state), ``step5_paired`` (control_state,
    reference_dataset), ``step8_concentration`` and ``step6_regional_recon``
    (concentrations, dataset_structure, reference_dataset). Stage 1 and stage 2
    -- survey, detect, drift, filter -- read **none** of them: they process one
    movie at a time and their products carry the dataset name. Blocking a
    projection or a detection run because two dyes were enabled asked the
    operator to satisfy a constraint their run would never consult.

    ``fluorophore`` in particular is read by no analysis step at all. It is a
    grouping label for the table, and the one-dye rule exists because a
    Langmuir fit across concentrations of two different dyes would not be one
    isotherm -- a step 8 concern, not a step 1 one.
    """
    active = [row for row in rows if row.get("enabled", True)]
    samples = [row for row in active if row.get("role") == "sample"]
    controls = [row for row in active if row.get("role") == "control"]
    errors, warnings = [], []
    # a movie of PBS alone (无) carries no dye, so it mixes no second one
    labels = {_dye_key(row) for row in active} - {NO_DYE}
    # The one-dye rule has a narrower owner than the rest of the composition
    # rules: it only matters for a step that pools several datasets into one
    # scientific quantity (a Langmuir fit across concentrations, a multi-column
    # reconstruction). Registration, detection and the projections process one
    # field or one movie at a time and never combine two reporters, so they are
    # not held to it. Defaults to `composition` for callers that do not
    # distinguish the two.
    if single_dye is None:
        single_dye = composition
    if single_dye and len(labels) > 1:
        errors.append("一次运行只能启用一种荧光分子；请在「数据」页「当前荧光分子」选一种"
                      "（只勾选它的数据集），或用「停用所选」停用其他分子的数据集、"
                      "用「编辑所选」统一人工标签")
    need_samples = 2 if structure == "multi" else 1
    if composition and len(samples) < need_samples:
        errors.append(f"该模式至少需要 {need_samples} 个样品数据集")
    if composition and structure == "single" and len(samples) != 1:
        errors.append("单浓度模式只能启用 1 个样品数据集")
    if composition and control_state == "with_control" and len(controls) != 1:
        errors.append("有对照模式必须且只能启用 1 个对照数据集")
    if composition and control_state == "without_control" and controls:
        errors.append("无对照模式不能启用角色为对照的数据集")
    if composition and any(row.get("concentration_nm") is None
                           for row in active):
        errors.append("存在未确认的浓度，请先编辑空白浓度")
    for row in active:
        value = row.get("threshold_k")
        if value is None or str(value).strip() == "":
            continue
        try:
            valid = 0 < float(value) < float("inf")
        except (TypeError, ValueError):
            valid = False
        if not valid:
            errors.append(f"数据集 {row.get('name', '')} 的阈值 k 必须留空或大于 0")
    refs = [row for row in active if row.get("reference")]
    if structure == "single" and len(samples) == 1 and not refs:
        refs = samples
    if composition and len(refs) != 1:
        errors.append("必须且只能选择 1 个配准参考数据集")
    elif composition and structure == "multi" and not reference_confirmed:
        errors.append("请确认多浓度配准参考数据集：在「数据」页选中参考数据集所在行，"
                      "点「设为配准参考」")
    shapes = {tuple(row["shape"]) for row in active if row.get("shape")}
    # equal image sizes matter for same-field registration (step 5); detecting
    # two movies of different sizes one after the other is fine
    if composition and len(shapes) > 1:
        errors.append("数据集图像尺寸不一致，不能进行同视野配准")
    frame_counts = {int(row["frames"]) for row in active if row.get("frames") is not None}
    if len(frame_counts) > 1:
        warnings.append("数据集帧数不一致；允许继续，但动力学时长会分别计算")
    if control_state == "without_control":
        warnings.append("无零浓度对照：结果为绝对动力学，不做配对质控")
    return errors, warnings


def rows_to_config(rows, structure, control_state):
    """Translate enabled table rows to the legacy pipeline configuration."""
    active = [row for row in rows if row.get("enabled", True)]
    samples = [row for row in active if row.get("role") == "sample"]
    controls = [row for row in active if row.get("role") == "control"]
    reference = next((row["name"] for row in active if row.get("reference")), "")
    if not reference and structure == "single" and len(samples) == 1:
        reference = samples[0]["name"]
    overrides = []
    ts_overrides = []
    wave_orders, wave_scales = [], []
    for row in active:
        value = row.get("threshold_k")
        if value is not None and str(value).strip() != "":
            value = float(value)
            if not (0 < value < float("inf")):
                raise ValueError(f"数据集 {row['name']} 的阈值 k 必须大于 0")
            overrides.append(f"{row['name']}={value:g}")
        formula = str(row.get("ts_threshold") or "").strip()
        if formula:
            if ";" in formula or "=" in formula:
                raise ValueError(
                    f"数据集 {row['name']} 的 TS 阈值公式不能包含分号或等号")
            ts_overrides.append(f"{row['name']}={formula}")
        for field, sink, cast, what in (
                ("ts_wavelet_order", wave_orders, int, "小波阶"),
                ("ts_wavelet_scale", wave_scales, float, "小波尺度")):
            raw = str(row.get(field) or "").strip()
            if not raw:
                continue
            try:
                parsed = cast(raw)
            except ValueError as exc:
                raise ValueError(
                    f"数据集 {row['name']} 的按样品{what}必须是数字") from exc
            if field == "ts_wavelet_order" and parsed < 1:
                raise ValueError(f"数据集 {row['name']} 的小波阶必须 ≥ 1")
            if field == "ts_wavelet_scale" and parsed <= 0:
                raise ValueError(f"数据集 {row['name']} 的小波尺度必须 > 0")
            sink.append(f"{row['name']}={parsed:g}")
    return {
        "dataset_structure": structure,
        "control_state": control_state,
        "datasets": [row["name"] for row in active],
        "dataset_paths": ";".join(f'{row["name"]}={row["path"]}' for row in active),
        "concentrations": [row.get("concentration_nm") for row in active],
        "fluorophores": [str(row.get("fluorophore") or "") for row in active],
        "signal": samples[0]["name"] if samples else "",
        "control": controls[0]["name"] if control_state == "with_control" and controls else "",
        "reference_dataset": reference,
        "dataset_k": ";".join(overrides),
        "dataset_ts_threshold": ";".join(ts_overrides),
        "dataset_ts_wavelet_order": ";".join(wave_orders),
        "dataset_ts_wavelet_scale": ";".join(wave_scales),
        # a JSON object, not "name=path": a Windows path may contain ; and =
        "dataset_masks": {row["name"]: str(row["mask"]).strip() for row in active
                          if str(row.get("mask") or "").strip()},
        # what each movie records; one without a record counts at exp_time
        "dataset_exp_time": ";".join(
            f"{row['name']}={seconds:g}" for row in active
            if (seconds := recorded_exposure(row)) is not None),
    }


def recorded_exposure(row):
    """The exposure (s) a table row's movie records, or None (D-052)."""
    try:
        seconds = float(row.get("exp_time"))
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def rows_from_config(cfg):
    """Build editable rows from current or legacy JSON configuration."""
    names = cfg.get("datasets", [])
    if isinstance(names, str):
        names = [item.strip() for item in names.split(",") if item.strip()]
    mapping = {}
    for item in str(cfg.get("dataset_paths", "") or "").split(";"):
        if "=" in item:
            name, path = item.split("=", 1)
            mapping[name.strip()] = path.strip()
    concentrations = list(cfg.get("concentrations", []) or [])
    fluorophores = list(cfg.get("fluorophores", []) or [])
    rows = []
    reference = cfg.get("reference_dataset") or cfg.get("signal")
    thresholds = safi_config.dataset_k_overrides(cfg.get("dataset_k", ""))
    ts_formulas = {}
    for item in str(cfg.get("dataset_ts_threshold", "") or "").split(";"):
        key, sep, value = item.partition("=")
        if sep and key.strip() and value.strip():
            ts_formulas[key.strip()] = value.strip()
    def _map_values(raw):
        out = {}
        for item in str(raw or "").split(";"):
            key, sep, value = item.partition("=")
            if sep and key.strip() and value.strip():
                out[key.strip()] = value.strip()
        return out
    wave_orders = _map_values(cfg.get("dataset_ts_wavelet_order", ""))
    wave_scales = _map_values(cfg.get("dataset_ts_wavelet_scale", ""))
    masks = cfg.get("dataset_masks") or {}
    if isinstance(masks, str):
        masks = json.loads(masks or "{}")
    for i, name in enumerate(names):
        concentration = concentrations[i] if i < len(concentrations) else parse_concentration(name)
        role = "control" if name == cfg.get("control") or concentration == 0.0 else "sample"
        fluorophore = (fluorophores[i] if i < len(fluorophores)
                       else parse_fluorophore(mapping.get(name, name)))
        rows.append({"enabled": True, "name": name, "path": mapping.get(name, name),
                     "concentration_nm": concentration, "role": role,
                     "fluorophore": fluorophore,
                     "reference": name == reference,
                     "threshold_k": thresholds.get(name),
                     "ts_threshold": ts_formulas.get(name),
                     "ts_wavelet_order": wave_orders.get(name),
                     "ts_wavelet_scale": wave_scales.get(name),
                     "mask": str(masks.get(name) or ""),
                     "frames": None, "shape": None, "status": "未扫描"})
    return rows


def _recent_key(payload):
    root = os.path.normcase(os.path.abspath(os.fspath(payload.get("src", "") or ".")))
    return root, payload.get("dataset_structure", "multi"), payload.get("control_state", "with_control")


def load_recent(path):
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, list) else []
    except (OSError, ValueError, TypeError):
        return []


def save_recent(path, payload, limit=10):
    """Atomically insert one complete GUI state at the head of recent items."""
    items = [item for item in load_recent(path) if _recent_key(item) != _recent_key(payload)]
    items.insert(0, payload)
    items = items[:limit]
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".safi_recent_", suffix=".json", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(items, fh, ensure_ascii=False, indent=2, allow_nan=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return items
