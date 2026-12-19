"""Result files: write with provenance, read by name.

    path = save("step3", "events_100nmRZ", {"events_fitted": ev, ...})
    z, meta = load("step3", "events_100nmRZ")

Each product records the configuration that produced it, so a saved result can
always be described after the fact. What it is *not* is verified: a product is
found by its name alone, and a downstream step reads whatever is there whatever
parameters wrote it. Re-running a step overwrites its product.

This used to work the other way. Products were named after a hash of the
configuration, so two runs with different parameters landed in different files
and a consumer opened exactly the one its own parameters implied -- a mismatch
was an error, never a silent fallback. That was removed deliberately, to make
re-running one stage with new parameters cheap. The cost is that nothing now
notices when a product and the configuration reading it disagree, so "change a
parameter, re-run that stage and everything downstream of it" is a rule the
operator has to keep, not one the code enforces.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import zipfile
import re
import tempfile

import numpy as np
import safi_mat

import safi_config as cfg

# bumped when the metadata layout itself changes, not the science
STORE_FORMAT = 1


def _glob_products(pattern):
    matches = glob.glob(pattern)
    if pattern.endswith(".mat"):
        matches += glob.glob(pattern[:-4] + ".npz")
    return matches


def _atomic_savez(path, payload):
    """Write a complete NPZ beside its target, then replace atomically."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".",
                                     suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w+b") as fh:
            safi_mat.save(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def safe_dataset_name(dataset):
    """Return a Windows-safe, collision-resistant folder name."""
    raw = str(dataset).strip()
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw).rstrip(" .") or "dataset"
    if safe == raw:
        return safe
    suffix = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:6]
    return f"{safe}_{suffix}"


def dataset_root(dataset, out=None):
    """Root below which one dataset's results and figures are separated."""
    return out or cfg.out_dir()


def dataset_dir(dataset, out=None):
    """Backward-compatible name for the new dataset root."""
    return dataset_root(dataset, out)


#: Stages 1 and 2 keep their products beside the images they were computed
#: from, which is where MATLAB puts them: ``s1``/``s2``/``s3`` ``cd`` into the
#: movie's own folder, so ``AR100/`` holds ``AR100``'s tif stack *and* its
#: ``XYZ_all_combo.mat``. These are the per-dataset stages -- one movie in, one
#: set of products out -- so the movie's folder is a place they can live.
#:
#: Stages 3 and up stay in the output root because they are not per-dataset:
#: step 5 pairs two datasets, step 8 fits across concentrations, step 9
#: correlates between particles. There is no single image folder those belong
#: in, and picking one of their inputs' folders would hide the others.
IMAGE_FOLDER_STEPS = {"step1", "step3a", "step3b", "step3"}


def image_folder(dataset, cfg_dict=None):
    """The folder holding a dataset's frames.

    A dataset may be a directory of tif files or a single multi-page tif
    (``pbs3.tif`` sits next to the ``pbs3/`` style folders in the same
    experiment), so a file resolves to its parent.

    Returns ``""`` when the dataset does not resolve to something that exists.
    Taking ``dirname`` of a non-existent path would hand back its *parent* --
    a dataset folder that is missing or misspelled would then resolve to the
    experiment root, and a nested one to a sibling's folder, quietly writing
    one dataset's products where another's live.
    """
    # The resolver is looked up on the module, so it can be replaced by one
    # that takes the dataset alone. Fall back to the single-argument form
    # rather than letting the TypeError reach result_dir: there it would be
    # swallowed as "no image folder" and the product would go to the output
    # root -- while a *reader* that happened not to pass cfg_dict resolved the
    # image folder fine and looked for it there. Writer and reader must agree.
    if cfg_dict is None:
        path = dataset_path(dataset)
    else:
        try:
            path = dataset_path(dataset, cfg_dict)
        except TypeError:
            path = dataset_path(dataset)
    if os.path.isdir(path):
        return path
    if os.path.isfile(path):
        return os.path.dirname(path)     # a single multi-page tif
    return ""


#: Steps whose results depend on the analysis ROI. With a ROI in effect they
#: live in a ROI sub-folder (``ROI<n>_<8 hex>``) of where they would otherwise
#: go, so ROI results and whole-field results never overwrite each other
#: (2026-10-10). Products are found by name, not by fingerprint, so the
#: folder is the only thing keeping the two apart. step1 (survey), step2 and
#: step3b (drift) do not depend on the ROI and stay where they are.
ROI_SPLIT_STEPS = {"step3a", "step3", "step4", "step5", "step6", "step6b",
                   "step7", "step8", "step9"}


def roi_variant(dataset, cfg_dict=None):
    """Sub-folder name for one dataset's ROI results; "" = whole field.

    Named by the ROIs actually in effect (own or batch default, after
    Par_frame_select), so the same rectangles give the same folder however
    they were set, and a changed rectangle gives a new one.
    """
    try:
        rois = cfg.analysis_rois_for_dataset(dataset, cfg_dict)
    except (ValueError, KeyError, TypeError):
        return ""
    if not rois:
        return ""
    text = json.dumps(list(rois), sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    if len(rois) == 1:
        # one ROI analysed on its own: named after it, so "ROI-A" and "ROI-B"
        # sit side by side in the image folder
        label = str(rois[0].get("name") or rois[0].get("id") or "1")
        label = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", label).strip("._") or "1"
        return f"ROI-{label}_{digest}"
    return f"ROI{len(rois)}_{digest}"


def batch_variant(cfg_dict=None):
    """The ROI sub-folder for products that span the batch (no single dataset).

    The datasets' common folder when they share one ROI, "" when none uses a
    ROI, and ``ROImix_<8 hex>`` when they differ -- so a cross-dataset result
    is never filed under one member's ROI.
    """
    datasets = [str(d) for d in (_cfgv("datasets", cfg_dict) or [])]
    tags = {d: roi_variant(d, cfg_dict) for d in datasets}
    used = set(tags.values())
    if used <= {""}:
        return ""
    if len(used) == 1:
        return used.pop()
    text = json.dumps(sorted(tags.items()), ensure_ascii=False)
    return "ROImix_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


#: Steps whose numbers keeping only the events near the sample changes
#: (D-058/D-059): 1c and every step after it. 1a is never filtered, so its
#: products stay where they are.
SAMPLE_SPLIT_STEPS = ROI_SPLIT_STEPS - {"step3a"}


def sample_variant(cfg_dict=None):
    """Sub-folder for results kept near the sample; "" unless ``keep``.

    Named by the distance (``near-sample-300nm``), inside the ROI folder when
    there is one, so results with and without the rule never overwrite each
    other -- the way a ROI's never overwrite the whole field's. ``highlight``
    changes Fig.2 only, so it has none. The other settings and the mask are
    written beside the results (near_sample.json).
    """
    if _cfgv("sample_mode", cfg_dict) != "keep":
        return ""
    return f"near-sample-{float(_cfgv('sample_near_nm', cfg_dict)):g}nm"


def _variant(step, dataset, cfg_dict, variant):
    if str(step) not in ROI_SPLIT_STEPS:
        return ""
    if variant is not None:
        return variant
    tag = (roi_variant(dataset, cfg_dict) if dataset is not None
           else batch_variant(cfg_dict))
    near = sample_variant(cfg_dict) if str(step) in SAMPLE_SPLIT_STEPS else ""
    return os.path.join(tag, near) if tag and near else (tag or near)


def result_dir(step, out=None, dataset=None, cfg_dict=None, variant=None):
    """Folder for numeric/scientific products.

    Stages 1 and 2 write into the dataset's own image folder; everything else
    keeps the MATLAB-style flat layout in the output root, where the product
    name already carries its dataset and step wording. With an analysis ROI
    in effect, ROI-dependent steps go one level down into the ROI sub-folder
    (``variant`` overrides which one; "" forces the whole-field folder).
    """
    base = out or cfg.out_dir()
    if dataset is not None and str(step) in IMAGE_FOLDER_STEPS:
        try:
            folder = image_folder(dataset, cfg_dict)
        except (ValueError, KeyError, TypeError):
            folder = ""
        # only a real directory: a dataset name that resolves to a bare
        # filename gives dirname "" , and an unreachable movie gives a path
        # nothing can be written to. Neither is a reason to lose the product,
        # so those fall back to the output root.
        if folder and os.path.isdir(folder):
            base = folder
    tag = _variant(step, dataset, cfg_dict, variant)
    return os.path.join(base, tag) if tag else base


def figure_dir(step, out=None, dataset=None, cfg_dict=None, variant=None):
    """Folder for figures; same rule as ``result_dir``."""
    return result_dir(step, out, dataset, cfg_dict, variant)


def _legacy_dataset_dir(dataset, out=None):
    return os.path.join(out or cfg.out_dir(), safe_dataset_name(dataset))


def _product_folders(step, out, dataset=None, cfg_dict=None, variant=None):
    """Flat output root first, then every historical nested location so
    products written under earlier layouts (per-dataset ``datasets/<ds>``
    folders, ``aggregate`` step folders, the old ``<src>/output`` default)
    stay readable."""
    if _variant(step, dataset, cfg_dict, variant):
        # a ROI result is read from its own folder only: every fallback below
        # holds whole-field products, and reading one of those as the ROI
        # result is exactly the mix-up the folder exists to prevent
        return [result_dir(step, out, dataset, cfg_dict, variant)]
    root = out or cfg.out_dir()
    folders = [root]
    # the image folder is where stages 1 and 2 write now, and it is also where
    # a product written by an earlier layout will *not* be -- so it goes first
    # among the fallbacks, not instead of them
    if dataset is not None and str(step) in IMAGE_FOLDER_STEPS:
        try:
            folder = image_folder(dataset, cfg_dict)
            if folder and os.path.isdir(folder):
                folders.insert(0, folder)
        except (ValueError, KeyError, TypeError, MissingMovie):
            pass
    for base in (root, os.path.join(root, "output")):
        if dataset is not None:
            safe = safe_dataset_name(dataset)
            folders.append(os.path.join(base, "datasets", safe, "results", str(step)))
            folders.append(os.path.join(base, "aggregate", "results", str(step)))
            folders.append(os.path.join(base, safe))
        else:
            folders.append(os.path.join(base, "aggregate", "results", str(step)))
    return list(dict.fromkeys(folders))


def _meta(step, extra_upstream, movie, cfg_dict=None, columns=None,
          schema=1, manual=None, k=None):
    """Provenance recorded alongside a product.

    The configuration is still written down, because a product nobody can
    describe is not a scientific record. What is gone is the *fingerprint*: no
    hash is computed, nothing is named after one, and nothing is verified
    against one. A downstream step now reads whatever product carries the
    matching name, whatever parameters produced it.

    ``k`` is the detection threshold a per-threshold product was made at. It
    replaces ``config.k``, which is otherwise the panel's single k: only the
    fallback for a dataset without its own (``dataset_k``), and not the
    threshold of every product of a threshold set. Recorded as it was, an
    events_rz100-405_th5.5 product carried config.k = 6 (2026-11-05, D-053).
    """
    config = {key: _cfgv(key, cfg_dict) for key in cfg.DEFAULTS}
    if k is not None:
        config["k"] = float(k)
    return {
        "store_format": STORE_FORMAT,
        "artifact_type": step,
        "algo_version": cfg.ALGO_VERSION[step],
        "movie_signature": movie or {},
        "manual_inputs": manual or {},
        # cfg_dict, not the global config: every other field on this record is
        # computed from cfg_dict, and a "full config" that disagrees with them
        # is worse than no record at all -- it reads as provenance while
        # describing a run that never happened
        "config": config,
        "columns": list(columns) if columns is not None else None,
        "schema_version": schema,
        **cfg.run_metadata(),
    }


def filename(step, stem, extra_upstream=None, cfg_dict=None, out=None,
             movie=None, manual=None, dataset=None, variant=None):
    """Where this step's product for ``stem`` lives.

    The name is the stem alone. It used to carry six hex digits of the
    configuration fingerprint, which is what made a product findable only by
    the exact parameters that wrote it; products written before that changed
    are no longer reachable under this scheme and have to be produced again.
    """
    # cfg_dict reaches result_dir: stages 1 and 2 resolve their folder from
    # the dataset's movie path, and a caller working against a config other
    # than the live one (a test, a second experiment in one process) would
    # otherwise have that lookup answered by the wrong ``src``
    folder = result_dir(step, out, dataset, cfg_dict, variant)
    return os.path.join(folder, f"{stem}.mat")


def artifact_stamp(path):
    """Name + byte size -- what one product records about another it consumed.

    Fingerprints are gone, so this is the honest provenance left: which file
    was read and how big it was when it was read. Same format as the regional
    closure stamps, so logs read one way.
    """
    return f"{os.path.basename(path)}:{os.path.getsize(path)}"


def save(step, stem, arrays, extra_upstream=None, movie=None, cfg_dict=None,
         out=None, columns=None, schema=1, manual=None, dataset=None,
         variant=None, k=None):
    """Write ``arrays`` plus full provenance. Returns the path.

    ``k``: the threshold a per-threshold product was made at, recorded as its
    ``config.k`` (see _meta).
    """
    path = filename(step, stem, extra_upstream, cfg_dict, out, movie, manual,
                    dataset, variant)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    m = _meta(step, extra_upstream, movie, cfg_dict, columns, schema, manual, k)
    payload = dict(arrays)
    payload["_meta_json"] = np.array(
        json.dumps(m, ensure_ascii=False, default=str))
    _atomic_savez(path, payload)
    return path


class MissingProduct(FileNotFoundError):
    """Raised with a diff against whatever products do exist."""


class InvalidProduct(MissingProduct):
    """An exact product has the right name but unreadable required contents."""


class MissingMovie(FileNotFoundError):
    """The input movie a fingerprint is computed from is not reachable."""


def _read_meta(path):
    try:
        with safi_mat.load(path) as z:
            if "_meta_json" not in z:
                return None
            meta = json.loads(str(z["_meta_json"]))
            if not isinstance(meta, dict):
                return None
            # artifact_hash / step_inputs / upstream_hashes are gone: products
            # are no longer named or verified by a configuration fingerprint.
            # What a product must still carry is enough to say what it is and
            # what produced it.
            required = ("artifact_type", "algo_version", "config",
                        "movie_signature", "manual_inputs")
            if any(name not in meta for name in required):
                return None
            for name in ("config", "movie_signature", "manual_inputs"):
                if not isinstance(meta[name], dict):
                    return None
            return meta
    except Exception:
        return None


def _fmt_value(value):
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)


_UNKNOWN = "<损坏/未知>"


def _mapping(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
    return None


def _roi_count(value):
    if not isinstance(value, (list, tuple)):
        return _UNKNOWN
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return _UNKNOWN
        try:
            if not np.isfinite([float(part) for part in point]).all():
                return _UNKNOWN
        except (TypeError, ValueError):
            return _UNKNOWN
    return len(value)


def _marker_count(value):
    if not isinstance(value, str):
        return _UNKNOWN
    parts = [part for part in value.replace(";", ",").split(",")
             if part.strip()]
    if not parts:
        return "auto"
    try:
        valid = len(parts) % 2 == 0 and np.isfinite(
            [float(part) for part in parts]).all()
    except ValueError:
        valid = False
    return len(parts) // 2 if valid else _UNKNOWN


def _roi_number(value, *, size=False):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _UNKNOWN
    if not np.isfinite(number) or number <= 0:
        return _UNKNOWN
    if size and (number < 16 or not number.is_integer() or int(number) % 2):
        return _UNKNOWN
    return _fmt_value(number)


def product_structure_reasons(path, step, cfg_dict=None):
    """Check required NPZ members without expanding its potentially large arrays."""
    required = {"step1": ("mean",), "step3": ("events", "density"),
                "step3a": ("events_fitted", "bkstats", "start", "stop",
                           "frames", "drift_applied"),
                "step3b": ("drift", "start", "stop"),
                "step5": ("registration_json", "centres")}.get(step, ())
    try:
        if str(path).lower().endswith(".mat"):
            with safi_mat.load(path) as archive:
                members = set(archive.files)
            bad_crc = None
        else:
            with zipfile.ZipFile(path) as archive:
                members = {name[:-4] if name.endswith(".npy") else name
                           for name in archive.namelist()}
                bad_crc = archive.testzip()
    except (OSError, ValueError, zipfile.BadZipFile):
        return ["NPZ 容器不可读"]
    if bad_crc:
        return [f"ZIP CRC 校验失败: {bad_crc}"]
    missing = [name for name in required if name not in members]
    if missing:
        return ["缺少必要 NPZ 成员: " + ", ".join(missing)]
    if step == "step1":
        try:
            with safi_mat.load(path) as archive:
                np.asarray(archive["mean"])
            return []
        except (KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile):
            return ["投影成员不可读或内容无效"]
    if step != "step5":
        return []
    try:
        with safi_mat.load(path) as archive:
            np.asarray(archive["centres"])
            registration = json.loads(str(archive["registration_json"]))
        if not isinstance(registration, dict):
            return ["配准内容无效"]
        expected = list((cfg_dict or {}).get("datasets") or [])
        missing = [dataset for dataset in expected if dataset not in registration]
        reasons = (["配准缺少数据集: " + ", ".join(missing)] if missing else [])
        for dataset in expected:
            if dataset not in registration:
                continue
            shift = np.asarray(registration[dataset], float).reshape(-1)
            if len(shift) < 2 or not np.isfinite(shift[:2]).all():
                reasons.append("配准无效: " + dataset)
        return reasons
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError,
            zipfile.BadZipFile):
        return ["配准成员不可读或内容无效"]


def regional_needs_step5(cfg_dict):
    """Whether this regional comparison needs a stored inter-dataset shift."""
    datasets = list(_cfgv("datasets", cfg_dict) or [])
    return (len(datasets) > 1 and (_cfgv("dataset_structure", cfg_dict) == "multi"
                                   or _cfgv("control_state", cfg_dict) == "with_control"))


def regional_needs_step1(cfg_dict):
    # Step 5 now registers drift-stabilised Step-3 projections directly.
    return False


def legacy_path(stem, out=None):
    """The pre-fingerprint fixed name for this product, if one is lying there.

    Every step wrote ``<stem>.mat`` before the fingerprint layer was wired in.
    Those files have no ``_meta``, so there is no way to know which parameters
    produced them. They are neither read nor overwritten -- but they must be
    named in the report, or "no product found" reads as a lie to anyone looking
    at a directory that visibly contains one.
    """
    for suffix in (".mat", ".npz"):
        p = os.path.join(out or cfg.out_dir(), stem + suffix)
        if os.path.isfile(p):
            return p
    return None


#: Product keys keep the old script numbers; messages name the run page's
#: steps, or "请先运行 step5" sends the operator to the statistics stage (D-049)
STEP_LABELS = {"step3a": "1a（检测与拟合）", "step3b": "1b（漂移校正）",
               "step3": "1c（筛选与出图）", "step1": "2（概览投影）",
               "step5": "3（配准与固定颗粒）", "step4": "4（动力学）",
               "step8": "5a（浓度拟合）", "step9": "5b（交叉相关）",
               "step7": "5c（自相关）", "step6": "支线 A / B（人工核验）",
               "step2": "阈值扫描（step2_threshold.py）"}


def step_label(step):
    """The run page's name for product key ``step``."""
    return STEP_LABELS.get(str(step), str(step))


def load(step, stem, extra_upstream=None, cfg_dict=None, out=None, movie=None,
         manual=None, dataset=None, validate_structure=False, variant=None):
    """Open this step's product for ``stem``. Returns (npz, meta).

    The product is found by name and used as-is. Nothing checks which
    parameters produced it, so a step may be re-run with different settings
    and its consumers will read whatever is there -- that freedom is the point,
    and the cost is that a mismatch between a product and the configuration
    reading it is no longer detected.
    """
    path = filename(step, stem, extra_upstream, cfg_dict, out, movie, manual,
                    dataset, variant)
    if not os.path.isfile(path):
        basename = os.path.basename(path)
        candidates = [os.path.join(folder, name)
                      for folder in _product_folders(step, out or cfg.out_dir(),
                                                    dataset, cfg_dict, variant)
                      for name in (basename, os.path.splitext(basename)[0] + ".npz")]
        path = next((candidate for candidate in candidates if os.path.isfile(candidate)), path)
    if not os.path.isfile(path):
        raise MissingProduct(
            f"找不到步骤 {step_label(step)} 的产物 {stem}\n"
            f"  期望位置：{filename(step, stem, extra_upstream, cfg_dict, out, movie, manual, dataset, variant)}\n"
            f"  请先运行步骤 {step_label(step)}。"
            "（产物不再按参数指纹命名，旧的带指纹后缀的产物需要重跑）")
    meta = _read_meta(path)
    if meta is None:
        raise InvalidProduct(
            f"{os.path.basename(path)} 产物元数据不可读或缺失，请重跑步骤 {step_label(step)}")
    reasons = product_structure_reasons(path, step, cfg_dict) if validate_structure else []
    if reasons:
        raise InvalidProduct(
            f"{os.path.basename(path)} 产物结构或内容不可读: {'；'.join(reasons)}")
    meta = dict(meta)
    # not persisted: callers record where the product they consumed came from
    meta["_path"] = path
    return safi_mat.load(path), meta


# ------------------------------------------------------------ particle master
#
# The frozen particle table is edited by hand, so its identity cannot come from
# the configuration -- two different edits would produce the same hash and one
# would overwrite the other. It comes from the content instead.

MASTER_SCHEMA = 1

# what an edit did to a particle, kept so a reviewer can see which positions
# were touched by hand rather than produced by the automatic pick
EDIT_AUTO, EDIT_MOVED, EDIT_ADDED, EDIT_EXCLUDED = "auto", "moved", "added", "excluded"


def particle_master_hash(centres, ids, included, source_hash, registration=None):
    """Content hash of a frozen particle table.

    Covers the coordinates, the ids, the inclusion state, the draft it came
    from, and the per-dataset registration -- everything that changes which
    events end up attributed to which particle. Coordinates are rounded to
    1/1000 px and rows sorted by id, so re-saving the same table in a different
    order or with float noise in the last bit is not a different table.

    The configuration cannot supply this: two different hand edits produce the
    same configuration, and without a content hash one would silently overwrite
    the other.
    """
    c = np.asarray(centres, float).reshape(-1, 2)
    i = np.asarray(ids).reshape(-1).astype(int)
    inc = np.asarray(included).reshape(-1).astype(bool)
    order = np.argsort(i, kind="stable")
    reg = {}
    for name, v in sorted((registration or {}).items()):
        reg[name] = [round(float(x), 4) for x in
                     (v if isinstance(v, (list, tuple, np.ndarray)) else [v])]
    payload = {
        "schema": MASTER_SCHEMA,
        "source": str(source_hash),
        "ids": [int(v) for v in i[order]],
        "centres": [[round(float(a), 3), round(float(b), 3)]
                    for a, b in c[order]],
        "included": [bool(v) for v in inc[order]],
        "registration": reg,
    }
    return hashlib.sha256(
        cfg.canonical_json(payload).encode("utf-8")).hexdigest()


def save_particle_master(centres, ids, included, source_hash, registration=None,
                         edit_status=None, pixel_nm=None, out=None):
    """Freeze a particle table. Returns (path, content_hash)."""
    centres = np.asarray(centres, float).reshape(-1, 2)
    ids = np.asarray(ids, int).reshape(-1)
    included = np.asarray(included, bool).reshape(-1)
    if not (len(centres) == len(ids) == len(included)):
        raise ValueError("颗粒主表的坐标、编号、包含状态长度必须一致")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("颗粒编号必须唯一")
    if edit_status is None:
        edit_status = np.array([EDIT_AUTO] * len(ids))
    px = float(pixel_nm if pixel_nm is not None else cfg.get("pixel_nm"))

    h = particle_master_hash(centres, ids, included, source_hash, registration)
    out = result_dir("step5", out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"particle_master_{cfg.short(h)}.mat")
    _atomic_savez(path, {
        "particle_id": ids,
        "reference_row_px": centres[:, 0], "reference_col_px": centres[:, 1],
        # (row, col) -> (x, y): x runs along columns
        "x_nm": centres[:, 1] * px, "y_nm": centres[:, 0] * px,
        "included": included,
        "edit_status": np.asarray(edit_status, dtype="U12"),
        "source_draft_hash": np.array(str(source_hash)),
        "registration_json": np.array(
            json.dumps(registration or {}, ensure_ascii=False, default=str)),
        "pixel_nm": np.array(px),
        "schema_version": np.array(MASTER_SCHEMA),
        "artifact_hash": np.array(h)})
    return path, h


def load_particle_master(path):
    """Read a frozen table and re-verify its content hash.

    The hash in the filename only guards against overwriting; recomputing it
    here is what catches a table edited in place by some other tool, or a file
    copied over another under a borrowed name.
    """
    with safi_mat.load(path) as z:
        ids = z["particle_id"]
        centres = np.column_stack([z["reference_row_px"], z["reference_col_px"]])
        included = z["included"].astype(bool)
        stored = str(z["artifact_hash"])
        source = str(z["source_draft_hash"])
        reg = json.loads(str(z["registration_json"]))
        edit = z["edit_status"] if "edit_status" in z else None
        px = float(z["pixel_nm"]) if "pixel_nm" in z else float(cfg.get("pixel_nm"))
    got = particle_master_hash(centres, ids, included, source, reg)
    if got != stored:
        raise ValueError(
            f"颗粒主表内容与其哈希不符: {os.path.basename(path)}\n"
            f"  文件内记录 {cfg.short(stored)}，实际内容算出 {cfg.short(got)}\n"
            f"  说明这个文件被其他工具改动过或被冒名覆盖，请重新冻结")
    if cfg.short(got) not in os.path.basename(path):
        raise ValueError(
            f"颗粒主表文件名与内容哈希不符: {os.path.basename(path)}\n"
            f"  内容算出 {cfg.short(got)} —— 文件可能被改名")
    return {"centres": centres, "ids": ids, "included": included,
            "edit_status": edit, "registration": reg, "pixel_nm": px,
            "hash": got, "source": source}


def save_particle_draft(centres, source_step5_hash, registration=None,
                        out=None, cfg_dict=None):
    """The automatic pick, before any hand editing."""
    centres = np.asarray(centres, float).reshape(-1, 2)
    out = result_dir("step5", out)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out,
                        f"particle_draft_{cfg.short(source_step5_hash)}.mat")
    _atomic_savez(path, {
        "centres": centres, "ids": np.arange(len(centres)),
        "registration_json": np.array(
            json.dumps(registration or {}, ensure_ascii=False, default=str)),
        "step5_hash": np.array(str(source_step5_hash))})
    return path


def load_particle_draft(path):
    with safi_mat.load(path) as z:
        return {"centres": z["centres"], "ids": z["ids"],
                "registration": json.loads(str(z["registration_json"])),
                "hash": str(z["step5_hash"])}


# --------------------------------------------------------- pipeline glue
#
# Everything above is generic: hand it a step, a stem and a configuration and
# it writes or resolves a file. What follows answers the questions every step
# script must answer *before* it can call save/load -- which movie is this
# dataset, which particle table am I using, what else did this product depend
# on -- and answers each in exactly one place. Two steps that disagree about
# any of them would compute two different fingerprints for the same run, and
# the whole mechanism would report a difference that is not there.


def _cfgv(key, cfg_dict=None):
    """Config value, preferring an explicit dict (the panel's collected one)."""
    if cfg_dict is not None and key in cfg_dict:
        return cfg_dict[key]
    return cfg.get(key)


def dataset_path(dataset, cfg_dict=None):
    """Where a dataset lives. An absolute name is taken as given."""
    if os.path.isabs(dataset):
        return dataset
    root = str(_cfgv("src", cfg_dict))
    mapped = {}
    for item in str(_cfgv("dataset_paths", cfg_dict) or "").split(";"):
        item = item.strip()
        if not item:
            continue
        name, sep, path = item.partition("=")
        name, path = name.strip(), path.strip()
        if not sep or not name or not path:
            raise ValueError(
                f"数据路径映射格式错误: {item!r}（应为 名称=路径，多项用分号）")
        if name in mapped:
            raise ValueError(f"数据路径映射重复: {name}")
        mapped[name] = path
    path = mapped.get(dataset, dataset)
    return path if os.path.isabs(path) else os.path.join(root, path)


#: The names MATLAB s3 and the MATLAB panel look for, in their order. The two
#: tiff names are never read as frames (safi_io._NON_FRAME_TIFS).
MASK_NAMES = ("mask.tif", "mask.tiff", "mask.png")

# The optical (bright-field) images an experiment keeps beside its movie
# folders, as the operator does: one ``om.tif`` / ``mask.tif`` (or ``pbs.tif``
# and ``pbs1.5.tif``, one per zoom) in the experiment folder is the mask of
# the movies under it (operator's call 2026-12-19, D-070). A movie folder's
# own mask comes first; these are the fallback.
OM_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
#: a mask exported with its display settings (D-048): "<name>_b0.94_c4.64.png"
_EXPORTED_MASK = re.compile(r"_b[0-9.]+_c[0-9.]+$", re.IGNORECASE)
_IMAGE_INFO = {}


def image_info(path):
    """``(shape, pixel_nm)`` of an image file (pixel from NIS-Elements' tag
    65326 when it records one), cached by size and time; ``(None, None)``
    when it cannot be read."""
    try:
        stat = os.stat(path)
    except OSError:
        return None, None
    key = (os.path.normcase(os.path.abspath(path)), stat.st_size, stat.st_mtime_ns)
    if key not in _IMAGE_INFO:
        from PIL import Image
        info = (None, None)
        try:
            # through a stream: Image.open(path) keeps a TIFF mapped on Windows
            with open(path, "rb") as stream, Image.open(stream) as image:
                shape = (int(image.height), int(image.width))
                pixel = None
                tags = getattr(image, "tag_v2", None)
                value = tags.get(65326) if tags is not None else None
                if value is not None:
                    pixel = float(value) * 1000.0
                    if not 1.0 <= pixel <= 10000.0:
                        pixel = None
                info = (shape, pixel)
        except Exception:                                # noqa: BLE001
            pass
        _IMAGE_INFO[key] = info
    return _IMAGE_INFO[key]


_MOVIE_FRAME = {}


def _movie_frame(folder):
    """The first frame of a movie folder (what a scan reads its size from).
    Listing a folder of 35 000 frames takes tens of milliseconds and the
    panel asks for each dataset several times while it starts, so the answer
    is kept until the folder changes (D-071); it is the same frame as before."""
    try:
        key = (os.path.normcase(os.path.abspath(folder)), os.stat(folder).st_mtime_ns)
    except OSError:
        return None
    if key in _MOVIE_FRAME:
        return _MOVIE_FRAME[key]
    best = None
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                name = entry.name.lower()
                if (name.endswith((".tif", ".tiff")) and name not in MASK_NAMES
                        and entry.is_file() and (best is None or entry.name < best)):
                    best = entry.name
    except OSError:
        return None
    _MOVIE_FRAME[key] = found = os.path.join(folder, best) if best else None
    return found


def _om_rank(path, movie_name):
    """Sort key of a candidate: raw before exported, ``mask`` / ``om`` before
    ``mask1`` / ``om2`` before any other name, TIFF before PNG / JPEG, one
    sharing a word with the movie folder before one that does not."""
    stem, ext = os.path.splitext(os.path.basename(path))
    low = stem.lower()
    exported = bool(_EXPORTED_MASK.search(stem))
    plain = _EXPORTED_MASK.sub("", low)
    name_rank = (0 if plain in ("mask", "om") else
                 1 if re.fullmatch(r"(mask|om)[-_ ]?[0-9]+", plain) else 2)
    ext_rank = 0 if ext.lower() in (".tif", ".tiff") else 1
    words = set(re.split(r"[^a-z0-9]+", str(movie_name).lower())) - {""}
    shared = 0 if words & (set(re.split(r"[^a-z0-9]+", plain)) - {""}) else 1
    return (exported, name_rank, ext_rank, shared, low)


def parent_masks(dataset, cfg_dict=None):
    """The optical images above ``dataset``'s movie folder that can be its
    Fig.2 mask, best first: those in the nearest folder up to the experiment
    root (``src``) that has any of the movie's size -- and of its pixel size
    when both record one. Empty for a movie that is the root itself."""
    folder = os.path.abspath(_movie_path(dataset, cfg_dict))
    if not os.path.isdir(folder):
        return []
    root = str(_cfgv("src", cfg_dict) or "").strip()
    root = os.path.normcase(os.path.abspath(root)) if root else ""
    frame = _movie_frame(folder)
    shape, pixel = image_info(frame) if frame else (None, None)
    if shape is None:
        return []
    here = folder
    while True:
        parent = os.path.dirname(here)
        if parent == here or (root and not (os.path.normcase(parent) + os.sep).startswith(
                root.rstrip(os.sep) + os.sep) and os.path.normcase(parent) != root):
            return []
        try:
            names = sorted(n for n in os.listdir(parent)
                           if n.lower().endswith(OM_EXTENSIONS)
                           and os.path.isfile(os.path.join(parent, n)))
        except OSError:
            names = []
        fits = []
        for name in names:
            path = os.path.join(parent, name)
            size, recorded = image_info(path)
            if size != tuple(shape):
                continue
            if pixel and recorded and abs(recorded - pixel) > 0.01 * pixel:
                continue                    # taken at another zoom
            fits.append(path)
        if fits:
            return sorted(fits, key=lambda p: _om_rank(p, os.path.basename(folder)))
        if not root or os.path.normcase(parent) == root:
            return []
        here = parent


def _movie_path(dataset, cfg_dict=None):
    """dataset_path, also through a stand-in taking the dataset alone, as
    image_folder allows."""
    if cfg_dict is None:
        return dataset_path(dataset)
    try:
        return dataset_path(dataset, cfg_dict)
    except TypeError:
        return dataset_path(dataset)


def reference_image(dataset, cfg_dict=None):
    """Fig.2's optical reference image for ``dataset``: ``(path, how)``.

    ``how`` is "global" for the one image chosen for every dataset
    (``global_mask``, D-044), which comes first; "manual" for an image chosen
    for this dataset on the data page (``dataset_masks``); "auto" for
    mask.tif / mask.tiff / mask.png in the movie folder; "parent" for an
    optical image in the folder above it, up to the experiment root, of the
    movie's size and zoom (``parent_masks``, D-070); and "" for none.
    Nothing is generated: until 2026-10-25 2c averaged the first 100 frames
    into a mask.tif; now it refuses and says why (operator's request).
    """
    path, how, _others = reference_image_detail(dataset, cfg_dict)
    return path, how


def reference_image_detail(dataset, cfg_dict=None):
    """``reference_image`` plus, for "parent", the other optical images that
    fit as well: ``(path, how, others)``, in one look at the folders (the data
    page asks for every dataset while the panel starts, D-071)."""
    common = str(_cfgv("global_mask", cfg_dict) or "").strip()
    if common:
        return common, "global", []
    masks = _cfgv("dataset_masks", cfg_dict) or {}
    if isinstance(masks, str):
        masks = json.loads(masks or "{}")
    chosen = str(masks.get(dataset) or "").strip()
    if chosen:
        return chosen, "manual", []
    folder = _movie_path(dataset, cfg_dict)
    if os.path.isdir(folder):
        for name in MASK_NAMES:
            candidate = os.path.join(folder, name)
            if os.path.isfile(candidate):
                return candidate, "auto", []
        above = parent_masks(dataset, cfg_dict)
        if above:
            return above[0], "parent", above[1:]
    return "", "", []


def reference_image_problem(dataset, cfg_dict=None, shape=None, found=None):
    """Why ``dataset``'s Fig.2 cannot be drawn, or "" when it can.

    ``shape`` is the movie's frame size (rows, cols) when known: an image of
    another size would put every event in the wrong place. ``found`` is
    ``reference_image``'s answer when the caller has it already.
    """
    path, how = (found[0], found[1]) if found is not None else reference_image(dataset, cfg_dict)
    if not how:
        return (f"{dataset}：没有光学参考图（mask）——影片文件夹里没有 "
                f"{' / '.join(MASK_NAMES)}，也没有在数据页手动选择")
    if not os.path.isfile(path):
        which = "全局 mask " if how == "global" else "手动选择的光学参考图"
        return f"{dataset}：{which}不存在：{path}"
    folder = _movie_path(dataset, cfg_dict)
    name = os.path.basename(path).lower()
    # any other tif in the movie folder is read as one more frame of the movie
    if (how in ("manual", "global") and os.path.isdir(folder)
            and os.path.normcase(os.path.dirname(os.path.abspath(path)))
            == os.path.normcase(os.path.abspath(folder))
            and name.endswith((".tif", ".tiff")) and name not in MASK_NAMES):
        return (f"{dataset}：所选光学参考图在影片文件夹里又不叫 mask.tif，会被当成"
                f"影片的一帧读入；请改名为 mask.tif 或移到文件夹外：{path}")
    if shape:
        from PIL import Image
        try:
            # through a stream: Image.open(path) memory-maps an uncompressed
            # TIFF and keeps it locked on Windows after the with block
            with open(path, "rb") as stream, Image.open(stream) as image:
                size = (int(image.height), int(image.width))
        except OSError as exc:
            return f"{dataset}：光学参考图打不开：{path}（{exc}）"
        if size != tuple(int(n) for n in shape[:2]):
            return (f"{dataset}：光学参考图 {size[0]}×{size[1]} 与影片 "
                    f"{shape[0]}×{shape[1]} 尺寸不同，图 2 对不准：{path}")
    return ""


_movie_cache = {}


def movie_id(dataset, cfg_dict=None):
    """Content proxy for a dataset's movie, computed once per process.

    Every fingerprint on the chain needs it and it costs two SHA-256 reads;
    step 4 alone would otherwise pay for the same movie three times.
    """
    path = dataset_path(dataset, cfg_dict)
    key = os.path.abspath(path)
    if key in _movie_cache:
        return _movie_cache[key]
    if not (os.path.isdir(path) or os.path.isfile(path)):
        raise MissingMovie(
            f"找不到影片: {path}\n"
            f"  各步骤要读影片本身（产物里也记着影片首尾帧的内容哈希）。\n"
            f"  把数据挂回来，或在数据页把「实验根目录」改成它现在的位置后重新扫描。")
    ident = cfg.movie_identity(path)
    if not ident.get("n_frames"):
        raise MissingMovie(
            f"影片里一帧也没有: {path}\n"
            f"  文件夹里没有 .tif，或 .npy 是空的。")
    _movie_cache[key] = ident
    return ident


def step5_manual(cfg_dict=None):
    """Step 5's inputs that are neither its configuration nor a declared upstream.

    ``fingerprint`` takes one primary movie, but the fixed particle table spans
    every concentration. Leaving any one out would let a replaced movie reuse
    the same registration. All extra movies therefore go through ``manual``
    rather than through ``UPSTREAM`` because changing that graph would change
    what every other step's fingerprint means.
    """
    datasets = list(_cfgv("datasets", cfg_dict) or [])
    man = {}
    for ds in datasets:
        movie = movie_id(ds, cfg_dict)
        man[f"movie_{ds}"] = cfg.content_proxy(movie)
        man[f"events_{ds}"] = cfg.fingerprint("step3", cfg=cfg_dict,
                                                movie=movie)
    return man


def particle_table(cfg_dict=None, out=None, log=print):
    """The particle table step 4 assigns bursts to, and its content hash.

    Three sources, in the order the design intends:

      1. ``particle_master`` in the config -- a table frozen by hand. Its
         identity is the content hash inside its own file.
      2. step 5's paired comparison -- the automatic pick plus the measured
         registration, shared by both movies. Identity is a content hash of
         that same table, computed here.
      3. neither -- each dataset picks its own centres off its own density
         map. Identity is empty, because the table is then a pure function of
         the configuration and of step 3, both already in the fingerprint.

    The hash goes into ``extra_upstream["particle_master"]``, the edge
    ``UPSTREAM["step4"]`` already declares. Case 2 used to be an *undeclared*
    edge: step 4 picked up ``paired_comparison.mat`` if it happened to be
    there, so one configuration produced two different results depending on
    whether step 5 had been run -- under one filename.

    A step-5 product that exists but does not match is an error, never a
    silent fall back to case 3: the operator did run step 5, and quietly
    ignoring it would change the science without saying so.
    """
    out = out or cfg.out_dir()
    master = str(_cfgv("particle_master", cfg_dict) or "").strip()
    if master:
        if not os.path.isfile(master):
            raise MissingProduct(
                f"配置里指定的颗粒主表不存在: {master}\n"
                f"  在面板「颗粒与配准」页重新「选择…」一张，或把这一栏清空 —— "
                f"清空后步骤 4 会退回步骤 3（配准与固定颗粒）的共用颗粒。")
        try:
            # a table edited in place or renamed to borrow another's hash is a
            # refusal, not a traceback: the message already says what to do
            m = load_particle_master(master)
        except ValueError as e:
            raise MissingProduct(f"颗粒主表无法使用:\n{e}") from e
        keep = m["included"].astype(bool)
        log(f"颗粒主表 {os.path.basename(master)}: "
            f"{int(keep.sum())}/{len(keep)} 个纳入，指纹 {cfg.short(m['hash'])}")
        return {"centres": np.asarray(m["centres"], float)[keep],
                "ids": np.asarray(m["ids"], int)[keep],
                "registration": m["registration"], "hash": m["hash"],
                "draft": m["source"], "source": "master"}

    stem = "paired_comparison"
    # looked up the way load() finds it: the old check globbed the
    # fingerprinted names in the output root only, so a step-3 product in a
    # ROI-<名称> folder was missed and step 4 picked its own particles (D-049)
    path = filename("step5", stem, cfg_dict=cfg_dict, out=out)
    present = os.path.isfile(path) or any(
        os.path.isfile(os.path.join(folder, name))
        for folder in _product_folders("step5", out, None, cfg_dict)
        for name in (os.path.basename(path), f"{stem}.npz"))
    if not present:
        log("没有冻结主表，也没有步骤 3（配准与固定颗粒）的结果 —— "
            "每个数据集各自从密度图挑点。")
        log("  ★ 两片的密度差很大时这会把逐颗粒速率拉平，"
            "先跑步骤 3 或冻结一张主表更可信。")
        return {"centres": None, "ids": None, "registration": {}, "hash": "",
                "draft": "", "source": "self"}

    reference = (_cfgv("reference_dataset", cfg_dict)
                 or _cfgv("signal", cfg_dict)
                 or (_cfgv("datasets", cfg_dict) or [""])[0])
    z, meta = load("step5", stem, cfg_dict=cfg_dict, out=out,
                   movie=movie_id(reference, cfg_dict),
                   manual=step5_manual(cfg_dict))
    with z:
        centres = np.asarray(z["centres"], float)
        if "registration_json" in z:
            reg = json.loads(str(z["registration_json"]))
        else:                       # legacy two-movie product
            shift = [float(v) for v in np.asarray(z["shift"]).ravel()]
            corr = float(z["registration_corr"]) if "registration_corr" in z \
                else float("nan")
            sig = _cfgv("signal", cfg_dict)
            reg = {str(sig): [0.0, 0.0, 1.0],
                   str(_cfgv("control", cfg_dict)): shift[:2] + [corr]}
    ids = np.arange(len(centres))
    h = particle_master_hash(centres, ids, np.ones(len(centres), bool),
                             artifact_stamp(meta["_path"]), reg)
    log(f"共用颗粒来自步骤 3（配准与固定颗粒）: {len(centres)} 个，{len(reg)} 个浓度已配准，"
        f"内容哈希 {cfg.short(h)}")
    log("  （未冻结主表。面板「颗粒与配准」页的「编辑…」可以人工增删后冻结，"
        "冻结后步骤 4 改用主表。）")
    return {"centres": centres, "ids": ids, "registration": reg, "hash": h,
            "draft": artifact_stamp(meta["_path"]), "source": "step5"}


def report(exc, log=print):
    """Print an unusable-upstream report the way every step should.

    The point of the box is that this is not a crash: the pipeline refused to
    use data it cannot vouch for, and the lines inside say which step to run.
    """
    log("")
    log("─" * 68)
    # products are found by name and not checked against the parameters, so
    # this box is about a missing or unreadable upstream product (D-049)
    log("上游产物缺失或不可读 —— 先运行下面提到的步骤")
    log(str(exc))
    log("─" * 68)


def warn_legacy(out=None, log=print):
    """Name unidentifiable files once, at the top of a run."""
    out = out or cfg.out_dir()
    old = []
    for p in sorted(_glob_products(os.path.join(out, "*.mat"))):
        if os.path.basename(p).startswith(("particle_master_",
                                           "particle_draft_")):
            continue          # content-addressed, they carry their own hash
        if _read_meta(p) is None:
            old.append(p)
    if not old:
        return old
    names = ", ".join(os.path.basename(p) for p in old[:5])
    log(f"⚠ 输出目录里有 {len(old)} 个没有 SAFI 元数据的 .mat："
        f"{names}" + (" …" if len(old) > 5 else ""))
    log("   SAFI 不读它们；与某步产物同名时重跑会覆盖。可能是 MATLAB 等程序的文件，"
        "删除前请确认。")
    return old
