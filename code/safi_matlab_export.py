"""MATLAB v5 sidecars for Step 3, using the group's 22-column event layout.

The bridge reuses the Python burst linker and first-event filter semantics. It
does not assert bitwise agreement with MATLAB's greedy collision handling.
``SAFI_bridge_info.mat`` records this distinction and the one-based conversion.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
from scipy.io import savemat

import safi_detect as sd
import safi_mat
import safi_mat73
import safi_traj as st


MATLAB_COLUMNS = (
    "x_px_1based", "y_px_1based", "x_nm_1based", "y_nm_1based", "z_nm",
    "sigma_x_px", "sigma_y_px", "sigma_x_nm", "sigma_y_nm", "ellipticity",
    "psf_width_minus_height_px", "analysis_frame_1based", "amplitude_counts",
    "background_counts", "intensity_counts", "background_noise_counts",
    "event_number", "residence_time_s", "peak_x_px_1based",
    "peak_y_px_1based", "error_x_nm", "error_y_nm",
)


def _mat_rows(events, start, pixel_nm):
    """Convert zero-based Python detections into iQ_ProtnCount's columns."""
    e = np.asarray(events, float).reshape(-1, len(sd.COLUMNS))
    out = np.zeros((len(e), 22), dtype=np.float64)
    if not len(e):
        return out
    c = sd.COL
    out[:, 0] = e[:, c["col"]] + 1
    out[:, 1] = e[:, c["row"]] + 1
    out[:, 2:4] = out[:, 0:2] * float(pixel_nm)
    out[:, 5] = e[:, c["sigma_x_px"]]
    out[:, 6] = e[:, c["sigma_y_px"]]
    out[:, 7] = e[:, c["sigma_x_nm"]]
    out[:, 8] = e[:, c["sigma_y_nm"]]
    out[:, 9] = e[:, c["ellipticity"]]
    out[:, 10] = out[:, 5] - out[:, 6]
    out[:, 11] = e[:, c["frame"]] - int(start) + 1
    out[:, 12] = e[:, c["amp"]]
    out[:, 13] = e[:, c["offset"]]
    out[:, 14] = e[:, c["intensity"]]
    out[:, 15] = e[:, c["std_b"]]
    out[:, 18] = e[:, c["peak_col"]] + 1
    out[:, 19] = e[:, c["peak_row"]] + 1
    out[:, 20] = e[:, c["err_x_nm"]]
    out[:, 21] = e[:, c["err_y_nm"]]
    return out


def _first_indices(events, bursts):
    """Find each linker's first detection without duplicating its match rule."""
    c = sd.COL
    lookup = {}
    for index, event in enumerate(events):
        key = (int(event[c["frame"]]), float(event[c["x_nm"]]),
               float(event[c["y_nm"]]))
        lookup.setdefault(key, []).append(index)
    first = []
    for frame, x, y in zip(bursts["frame_start"], bursts["x_nm"], bursts["y_nm"]):
        key = (int(frame), float(x), float(y))
        try:
            first.append(lookup[key].pop(0))
        except (KeyError, IndexError) as exc:
            raise ValueError("burst first event is missing from the fitted table") from exc
    return np.asarray(first, int)


def _has_twins(events):
    """Whether two detections share a frame and an exactly equal (x, y).

    _first_indices can tell such twins apart only by their order, so a burst
    may be handed its twin's index; a fresh linking still reads the pass flag
    of the burst's own first detection, a reused one would read the twin's.
    """
    c = sd.COL
    key = events[:, [c["frame"], c["x_nm"], c["y_nm"]]]
    ordered = key[np.lexsort((key[:, 2], key[:, 1], key[:, 0]))]
    return bool(np.any(np.all(ordered[1:] == ordered[:-1], axis=1)))


def flt_new_selection(events, passed, delta_nm, sm_flt, exp_time, linking=None):
    """Which detections make up s3's flt_new, and their residence times.

    flt_new is XYZ_count -- one row per burst, its first detection -- kept
    when that first detection passed the filters, then without fig_show's
    "diffuse" rows: wider than ``sm_flt`` on either axis and dimmer than the
    mean single-molecule intensity. Returns a dict with ``index`` (into
    ``events``), ``dwell`` (s, per kept burst) and the ``bursts``/``first``
    linking, which :func:`export` reuses rather than linking again.

    ``linking`` is an earlier result for the same ``events`` and
    ``delta_nm``. Which detections chain together depends on their positions
    alone; the filter only decides whether each burst's first detection
    passed. So another filter mask -- the next sgm_flt row, or the 2c
    preview's next edit -- reuses it (rz50: 12 s saved per pass). Its
    ``n_pass`` is dropped: counting the passed detections of each chain needs
    the chain's members, which the linking does not keep.

    A linking over events with twins (see _has_twins) is marked not
    ``reusable`` and the next call links afresh, so a reused linking always
    gives what linking afresh would. rz50's 1.5 M detections have none.
    """
    c = sd.COL
    events = np.asarray(events, float).reshape(-1, len(sd.COLUMNS))
    passed = np.asarray(passed, bool).reshape(-1)
    if not len(events):
        empty = np.zeros(0, int)
        return {"index": empty, "dwell": np.zeros(0), "bursts": None,
                "first": empty, "reusable": False}
    if (linking is not None and linking.get("bursts") is not None
            and linking.get("reusable")):
        first = linking["first"]
        bursts = {key: value for key, value in linking["bursts"].items()
                  if key != "n_pass"}
        bursts["first_pass"] = passed[first]
        reusable = True
    else:
        bursts = st.link_bursts(events[:, c["frame"]], events[:, c["x_nm"]],
                                events[:, c["y_nm"]], events[:, c["intensity"]],
                                delta_nm=delta_nm, passed=passed)
        first = _first_indices(events, bursts)
        reusable = not _has_twins(events)
    kept = np.asarray(bursts["first_pass"], bool)
    index = first[kept]
    dwell = np.asarray(bursts["n_frames"], float)[kept] * float(exp_time)
    sx, sy = events[index, c["sigma_x_nm"]], events[index, c["sigma_y_nm"]]
    it = events[index, c["intensity"]]
    narrow = (sx < sm_flt) & (sy < sm_flt)
    mean_sm = float(it[narrow].mean()) if narrow.any() else np.nan
    diffuse = ((sx > sm_flt) | (sy > sm_flt)) & (it < mean_sm)
    return {"index": index[~diffuse], "dwell": dwell[~diffuse],
            "bursts": bursts, "first": first, "reusable": reusable}


def _cell(matrix):
    cell = np.empty((1, 1), dtype=object)
    cell[0, 0] = matrix
    return cell


def _merge_combo(path, variable, matrix, th_index, th_num, width, reset=False):
    """Put ``matrix`` in threshold column ``th_index`` of a seg x th cell.

    ``s3_v9_filter.m`` reads every combo as ``cell2mat(X(:, th_idx))`` while
    looping over its own ``th_all``, so a 1x1 cell is only a complete input
    for a single-threshold run: point s3 at one with ``th_all = [7 8]`` and
    the second iteration gets an empty matrix and saves a ``flt_new_th8``
    computed from nothing.

    Python runs one threshold per product, so the columns are filled one call
    at a time and this reads back what the previous thresholds wrote. The row
    (segment) dimension stays 1: a Python run analyses one contiguous frame
    window, where MATLAB's ``seg_idx`` loop splits the movie into
    ``mv_seg_num``-frame chunks and offsets column 12 per chunk. One row is
    the truthful shape for that, and ``cell2mat`` over a single row is what s3
    does anyway.

    A cell whose width no longer matches ``th_num`` is rebuilt rather than
    reshaped: it belongs to a previous run with a different threshold set, and
    keeping its columns would mix two runs' events under one name.

    ``reset`` starts a fresh cell even when the file exists. The first
    threshold of a run passes it so that the products now written into the
    movie's own folder replace whatever was there -- including a real MATLAB
    ``XYZ_all_combo.mat``, whose cell is ``seg x th`` and would otherwise be
    partially kept and silently mixed with this run's events.
    """
    cell = None
    if os.path.isfile(path) and not reset:
        try:
            stored = np.atleast_2d(safi_mat.load_matlab(path, [variable])[variable])
            if stored.dtype == object and stored.shape == (1, th_num):
                cell = stored
        except (KeyError, ValueError, OSError):
            cell = None
    if cell is None:
        cell = np.empty((1, th_num), dtype=object)
        for column in range(th_num):
            cell[0, column] = np.zeros((0, width))
    cell[0, int(th_index)] = matrix
    return cell


def _mat5_bytes(value):
    """About what ``value`` takes in a v5 file: its data plus a header per array."""
    if isinstance(value, dict):
        return sum(_mat5_bytes(item) + 128 for item in value.values())
    array = np.asarray(value)
    if array.dtype.hasobject:
        return sum(_mat5_bytes(item) + 128 for item in array.ravel()) + 128
    return array.nbytes + 128


def _publish(path, mapping):
    """Atomically write ``mapping`` to ``path`` as one MAT file.

    MATLAB v5 as always; v7.3 (HDF5, safi_mat73) when a variable would reach
    the 2 GB a v5 variable cannot -- MATLAB's ``load`` reads either (D-038).
    """
    fd, temporary = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".",
                                     suffix=".mat", dir=os.path.dirname(path))
    try:
        if any(_mat5_bytes(value) >= safi_mat.PART_BYTES for value in mapping.values()):
            os.close(fd)
            safi_mat73.write(temporary, mapping)
            with open(temporary, "r+b") as stream:
                os.fsync(stream.fileno())
            print(f"    {os.path.basename(path)}：变量超过 2 GB，存为 MAT v7.3（MATLAB load 照常读取）",
                  flush=True)
        else:
            with os.fdopen(fd, "w+b") as stream:
                savemat(stream, dict(mapping), appendmat=False,
                        do_compression=safi_mat.COMPRESS, oned_as="row")
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return path


def _save_vars(path, mapping):
    """Atomically publish one MAT file holding several variables."""
    return _publish(path, mapping)


def _save(path, variable, value):
    """Atomically publish one MAT file, preserving previous versions."""
    _publish(path, {variable: value})


def _write_conversion_record(folder, *, pixel_nm, rows, delta_nm, exp_time):
    """Say, next to the exported tables, what each column was computed under.

    The MATLAB-compatible export and the TS-native CSV hold different physical
    quantities on purpose, so a table on its own is not enough to interpret:
    this records the camera calibration, the unit and origin conversions, the
    definition behind each column, and which columns are explicitly missing.
    A column that is NaN because the fit window was not retained has to be
    distinguishable from one that was measured as zero.
    """
    import json
    from safi_thunderstorm import representation as rep
    columns = np.asarray(rows, float)
    missing = []
    for index, name in ((14, "XYZ_all[15] Int"), (15, "XYZ_all[16] std_b"),
                        (20, "XYZ_all[21] Err_x"), (21, "XYZ_all[22] Err_y")):
        if len(columns) and np.isnan(columns[:, index]).all():
            missing.append({"field": name,
                            "reason": "事件来自没有保留拟合窗口的路径"
                                      "（如从 CSV 导入），无法按 MATLAB 定义重算"})
    record = rep.conversion_record(
        pixel_nm=pixel_nm, pixel_nm_source="实验有效像元（safi_config.pixel_nm）",
        missing=missing,
        extra={"delta_nm": float(delta_nm), "exp_time_s": float(exp_time),
               "coordinates": "MATLAB 表为 1-based、整数=像素中心；"
                              "TS CSV 为 0-based、半整数=像素中心",
               "rows": int(len(columns))})
    path = os.path.join(folder, "SAFI_conversion.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    return path


def export_fitted(source_path, events, bkstats, *, start, pixel_nm,
                  delta_nm=100.0, exp_time=0.05, th_index=0, th_num=1):
    """2a's MATLAB inputs: all four files ``s3_v9_filter.m`` loads.

    s3 loads XYZ_all_combo, XYZ_count_combo, XYZ_repeat_combo and
    BKinfo_combo unconditionally, so writing only two of them left
    "Python detects, MATLAB s3 filters" broken -- s3 stopped on the first
    missing file.

    The count/repeat split is done here rather than deferred because that is
    where MATLAB does it: ``iQ_ProtnCount_v9`` links repeats inside detection
    using ``Delta``, so a 2a product that omitted the split would not be the
    same stage of the pipeline. Writing an empty repeat table instead would
    have been worse than a missing file: it asserts "no event repeated", which
    is a scientific claim and not one the data supports.

    The linking rule is Python's ``safi_traj.link_bursts`` with the same
    ``delta_nm``, which is what the later ``export`` already uses -- the two
    exports therefore agree with each other, and the provenance note in
    ``export`` about this not being MATLAB's greedy collision handling applies
    equally here.

    The four files are written **into the movie's own folder**, under
    MATLAB's own names, which is what ``s1`` does: it ``cd``s to the movie
    directory and saves ``XYZ_all_combo`` there. A ``_MATLAB`` sub-folder was
    the safe layout and is no longer used, by explicit instruction: an
    existing MATLAB result of the same name **is overwritten**. Each
    overwrite is logged, because these files are not reproducible from this
    pipeline -- only MATLAB writes MATLAB's.

    ``th_index`` / ``th_num`` place this threshold in MATLAB's
    ``segment x threshold`` cell, so a multi-threshold run fills one column
    per call in the same four files rather than writing a folder per
    threshold. Returns the folder written to.
    """
    folder = os.path.dirname(os.path.abspath(source_path))
    os.makedirs(folder, exist_ok=True)
    rows = _mat_rows(events, start, pixel_nm)
    bk = np.asarray(bkstats, float).reshape(-1, 7)[:, [5, 6, 4, 2]]
    c = sd.COL
    events = np.asarray(events, float).reshape(-1, len(sd.COLUMNS))
    if len(events):
        bursts = st.link_bursts(events[:, c["frame"]], events[:, c["x_nm"]],
                                events[:, c["y_nm"]], events[:, c["intensity"]],
                                delta_nm=delta_nm)
        first = _first_indices(events, bursts)
        first_mask = np.zeros(len(events), bool)
        first_mask[first] = True
        count = rows[first].copy()
        count[:, 17] = bursts["n_frames"] * float(exp_time)   # residence time
        repeat = rows[~first_mask]
    else:
        count = rows[:0].copy()
        repeat = rows[:0].copy()
    _write_conversion_record(folder, pixel_nm=pixel_nm, rows=rows,
                             delta_nm=delta_nm, exp_time=exp_time)
    matrices = (("XYZ_all_combo", rows), ("XYZ_count_combo", count),
                ("XYZ_repeat_combo", repeat), ("BKinfo_combo", bk))
    for variable, value in matrices:
        path = os.path.join(folder, variable + ".mat")
        # only the first threshold of a run replaces what was there; the rest
        # fill their own column of the file this run just wrote
        replacing = os.path.isfile(path) and int(th_index) == 0
        _save(path, variable,
              _merge_combo(path, variable, value, th_index, int(th_num),
                           value.shape[1], reset=int(th_index) == 0))
        if replacing:
            print(f"    覆盖 {os.path.join(os.path.basename(folder), variable)}"
                  f".mat（原文件已被本次运行替换）", flush=True)
    return folder


def drift_table_matlab(drift, *, start, stop, drift_lo, pixel_nm):
    """Step 2b's drift table as s2_dft.m's ``DFT_dr_ave_all``.

    ``main/dft_corr_all.m`` is unambiguous about how s3 consumes it::

        j = XYZ_count(i, 12);                 % 1-based ANALYSIS frame
        dft_corr = DFT_dr_ave_all(j, :);
        XYZ_count(i, 1:5) = XYZ_count(i, 1:5) - dft_corr(1:5);

    so row *j* is analysis frame *j* and the five columns line up with
    XYZ's first five: ``[x_px, y_px, x_nm, y_nm, z]``. MATLAB subtracts,
    and safi_drift.apply_to_events subtracts too, so the sign carries over
    directly -- no negation.

    Python's table is ``drift[i] = (row, col)`` in pixels for movie frame
    ``drift_lo + i``, and analysis frame *j* is movie frame
    ``start + j - 1``. row is y and col is x, which is the one place the two
    conventions differ.

    Returns a ``(stop - start) x 5`` array, one row per analysed frame, so
    every frame number an exported event can carry has a row to land on.
    """
    drift = np.asarray(drift, float).reshape(-1, 2)
    n = int(stop) - int(start)
    if n <= 0:
        return np.zeros((0, 5))
    out = np.zeros((n, 5))
    if len(drift) == 0:
        return out
    # movie frame for each analysis frame, then into the table's own indexing
    idx = np.clip(np.arange(n) + int(start) - int(drift_lo),
                  0, len(drift) - 1)
    d_row, d_col = drift[idx, 0], drift[idx, 1]
    out[:, 0] = d_col                      # x, pixels
    out[:, 1] = d_row                      # y, pixels
    out[:, 2] = d_col * float(pixel_nm)    # x, nm
    out[:, 3] = d_row * float(pixel_nm)    # y, nm
    out[:, 4] = 0.0                        # z: 2D data
    return out


def export_drift(folder, drift, *, start, stop, drift_lo, pixel_nm):
    """Write ``DFT_dr_ave_all.mat`` next to the other s3 inputs.

    s3 loads it by bare name (``load('DFT_dr_ave_all')``) when its
    ``drift_corr(3)`` flag is set, so the filename and the variable name both
    have to be exactly this.
    """
    table = drift_table_matlab(drift, start=start, stop=stop,
                               drift_lo=drift_lo, pixel_nm=pixel_nm)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "DFT_dr_ave_all.mat")
    _save(path, "DFT_dr_ave_all", table)
    return path


# --------------------------------------------- picked particles, both ways
# The group's particle-kinetics chain lives in matlab_ref/"K and pick
# particles": s1_Pick_par picks by hand off a 2D histogram of flt_new_SM and
# saves ``pick_par``; s2_Pick_par_auto collects one per folder into
# ``Pick_par``; s3_Pick_par_events assigns events to particles; s4_K_fit fits
# the kinetics. Both sides do kinetics here, so both directions matter.
#
# pick_par carries XYZ_all's 16-column layout (the comment at
# s1_Pick_par.m:38), but s3_Pick_par_events reads only columns 3 and 4 --
# the centre in nm, in the same frame as flt_new_SM's columns 3/4.
PICK_PAR_COLUMNS = 16


def pick_par_matlab(centres, pixel_nm):
    """Python particle centres -> one ``pick_par`` matrix.

    ``centres`` is SAFI's stored form: (row, col) in zero-based pixels, the
    order step4_kinetics reverses when it needs (x, y). MATLAB is 1-based and
    x-first, and its nm columns are px_1based * pixel size -- the same
    arithmetic _mat_rows uses for flt_new_SM, so a centre exported here lands
    in the same coordinate frame as the events it will be matched against.
    """
    centres = np.asarray(centres, float).reshape(-1, 2)
    out = np.zeros((len(centres), PICK_PAR_COLUMNS))
    if not len(centres):
        return out
    x_px = centres[:, 1] + 1.0            # col -> x, 1-based
    y_px = centres[:, 0] + 1.0            # row -> y, 1-based
    out[:, 0] = x_px
    out[:, 1] = y_px
    out[:, 2] = x_px * float(pixel_nm)
    out[:, 3] = y_px * float(pixel_nm)
    return out


def export_pick_par(folder, centres, *, pixel_nm):
    """Write ``Pick_par.mat`` carrying **both** ``Pick_par`` and ``pick_par``.

    s2_Pick_par_auto saves ``Pick_par`` as ``cell(folder_num, 1)``, one
    pick_par per acquisition folder; one dataset's export is that cell with a
    single entry. s1/s2 read the lower-case matrix and s3 reads the
    upper-case cell, so both names are needed.

    They go in one file rather than two because Windows filenames are
    case-insensitive: writing ``pick_par.mat`` and ``Pick_par.mat`` into one
    folder leaves only the second, and then ``load('pick_par.mat')`` brings in
    the *cell* and a script reading ``pick_par(k,3)`` fails on an undefined
    variable. s2_Pick_par_auto.m:42 and :62 do exactly that to their own
    output folder, so the original chain has the same collision on Windows.
    One file with both variables means either ``load`` spelling works.
    """
    os.makedirs(folder, exist_ok=True)
    matrix = pick_par_matlab(centres, pixel_nm)
    cell = np.empty((1, 1), dtype=object)
    cell[0, 0] = matrix
    path = os.path.join(folder, "Pick_par.mat")
    _save_vars(path, {"Pick_par": cell, "pick_par": matrix})
    return [path]


def import_pick_par(path, *, pixel_nm):
    """MATLAB ``pick_par``/``Pick_par`` -> Python centres, (row, col) px.

    Accepts either spelling and either shape: a plain matrix, or the cell of
    matrices s2_Pick_par_auto writes. Reads columns 3/4 (the nm centre), which
    are the only two columns s3_Pick_par_events itself uses.
    """
    raw = safi_mat.load_matlab(path, squeeze_me=False)
    blocks = []
    for key in ("Pick_par", "pick_par"):
        if key not in raw:
            continue
        value = raw[key]
        if value.dtype == object:          # cell(folder, 1)
            for item in value.ravel():
                block = np.asarray(item, float)
                if block.size:
                    blocks.append(block.reshape(-1, block.shape[-1]))
        else:
            block = np.asarray(value, float)
            if block.size:
                blocks.append(block.reshape(-1, block.shape[-1]))
        break
    if not blocks:
        raise ValueError(
            f"{os.path.basename(path)}: 没有 Pick_par 或 pick_par 变量")
    rows = np.vstack(blocks)
    if rows.shape[1] < 4:
        raise ValueError(
            f"pick_par 只有 {rows.shape[1]} 列，至少需要 4 列（第 3/4 列是中心 nm）")
    x_px = rows[:, 2] / float(pixel_nm) - 1.0
    y_px = rows[:, 3] / float(pixel_nm) - 1.0
    return np.column_stack([y_px, x_px])          # back to (row, col)


def bursts_to_pick_par_rows(bursts, owner, n_particles, *, start, exp_time):
    """Per-particle 22-column blocks from Python's burst table.

    ``bursts`` is step 4's ``[frame_start, n_frames, x_nm, y_nm, intensity]``
    and ``owner`` the particle index per burst (-1 for unassigned).

    ``autocorr_tau_off.m`` reads exactly two columns of each block::

        off = (info(i+1,12) - info(i,12) - info(i+1,17)) * exp_time

    -- column 12, the 1-based analysis frame, and column 17, the event's own
    length in frames. Those two are filled from the burst table, along with
    the columns that have a real counterpart (3/4 the nm position, 15 the
    intensity, 18 the residence time). The rest stay zero: a burst is not a
    single fitted localisation, so inventing sigma or a background for it
    would be fabricating numbers the autocorrelation never asks for.
    """
    bursts = np.asarray(bursts, float).reshape(-1, 5)
    owner = np.asarray(owner, int).ravel()
    blocks = []
    for particle in range(int(n_particles)):
        rows = bursts[owner == particle]
        block = np.zeros((len(rows), len(MATLAB_COLUMNS)))
        if len(rows):
            order = np.argsort(rows[:, 0])      # chronological, as MATLAB's are
            rows = rows[order]
            block[:, 2] = rows[:, 2]                     # x nm
            block[:, 3] = rows[:, 3]                     # y nm
            block[:, 11] = rows[:, 0] - int(start) + 1   # analysis frame
            block[:, 14] = rows[:, 4]                    # intensity
            block[:, 16] = rows[:, 1]                    # event length, frames
            block[:, 17] = rows[:, 1] * float(exp_time)  # residence time, s
        blocks.append(block)
    return blocks


def export_pick_par_events(folder, per_particle, *, thresholds=None):
    """Write ``Pick_par_event.mat`` **and** ``Pick_par_events.mat``.

    ``per_particle`` is a list over thresholds of lists over particles, each
    entry the flt_new_SM rows belonging to that particle.

    Two names because the group's own chain disagrees with itself:
    s3_Pick_par_events.m:66 saves ``Pick_par_event`` (singular) while
    Autocorr_on_off_time.m:7 loads ``Pick_par_events`` (plural), so the
    original pair cannot run back to back without a manual rename. The shape
    written here is the one the *consumer* indexes --
    ``Pick_par_events(conc, th){particle, 1}``, i.e. a conc x th cell of
    (particle x 1) cells -- because s3's own
    ``cell(conc,1)`` of (particle x th) does not match what Autocorr reads
    either. Both discrepancies are in the MATLAB sources, not here; writing
    the consumer's shape under both names is what makes the chain run.
    """
    os.makedirs(folder, exist_ok=True)
    per_threshold = [list(group) for group in per_particle]
    n_th = len(per_threshold)
    outer = np.empty((1, max(n_th, 1)), dtype=object)
    for j in range(max(n_th, 1)):
        rows = per_threshold[j] if j < n_th else []
        inner = np.empty((len(rows), 1), dtype=object)
        for k, block in enumerate(rows):
            inner[k, 0] = np.asarray(block, float).reshape(
                -1, np.asarray(block).shape[-1] if np.size(block) else 22)
        outer[0, j] = inner
    paths = []
    for variable in ("Pick_par_event", "Pick_par_events"):
        path = os.path.join(folder, variable + ".mat")
        _save(path, variable, outer)
        paths.append(path)
    return paths


def export_particle_durations_csv(path, durations):
    """One column per particle, for Cross-correlation's ``readmatrix``.

    ``analyze_interparticle_cooperativity.m`` asks for a CSV/XLSX whose
    columns are particles and whose rows are successive event durations, then
    drops the NaNs per column -- so unequal lengths are padded with NaN, which
    is exactly what it expects to trim.
    """
    columns = [np.asarray(d, float).ravel() for d in durations]
    height = max((len(c) for c in columns), default=0)
    table = np.full((height, len(columns)), np.nan)
    for j, column in enumerate(columns):
        table[:len(column), j] = column
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    header = ",".join(f"particle_{j + 1}" for j in range(len(columns)))
    np.savetxt(path, table, delimiter=",", header=header, comments="",
               fmt="%.10g")
    return path


def export_background(folder, source, *, start, stop, pixel_nm, mode,
                      bkg_mode, before, after, ref_n):
    """Sample diagnostic images at frame 1 and every 500th analysis frame.

    Stream background sums in small blocks; do not rerun detection or fitting.
    MATLAB's temporal samples exclude frame 1, self-background samples include it.
    """
    import safi_io as sio
    src = sio.open_source(source)
    indices = np.unique(np.r_[start, np.arange(start + 499, stop, 500)]).astype(int)
    temporal, spatial = [], []
    ref = None
    if bkg_mode in ('first', 'last'):
        ref = sio.static_background(src, *sio.reference_range(len(src), bkg_mode, ref_n), chunk=16)
    for index in indices:
        frame = src.read_range(index, index + 1)[0]
        if bkg_mode == 'insitu':
            total = np.zeros(frame.shape, dtype=np.float64)
            lo, hi = index - before, index + after + 1
            if lo < 0 or hi > len(src) or before + after <= 0:
                raise ValueError('Background diagnostic sample lacks its full temporal window')
            for a in range(lo, hi, 16):
                total += src.read_range(a, min(a + 16, hi)).sum(axis=0, dtype=np.float64)
            corrected = np.empty_like(frame)
            np.subtract(frame, (total - frame) / (before + after), out=corrected, casting='unsafe')
        else:
            corrected = frame if ref is None else frame - ref
        if index != start:
            temporal.append(corrected)
        spatial.append(sd.bandpass(corrected, pixel_nm, mode)[1])
    for name, samples in (('bkg_sub_frame', temporal), ('self_bkg_sub_frame', spatial)):
        cells = np.empty((len(samples), 1), dtype=object)
        for i, sample in enumerate(samples):
            cells[i, 0] = sample
        _save(os.path.join(folder, name + '.mat'), name, cells)
    _save(os.path.join(folder, 'background_sample_info.mat'), 'background_sample_info', {
        'self_frame_zero_based': indices,
        'temporal_frame_zero_based': indices[indices != start],
        'units': 'camera counts', 'source': os.path.abspath(source),
        'note': 'One continuous Python analysis range; samples do not reset at worker chunk boundaries.'})


def export(source_path, events, passed, bkstats, *, start, pixel_nm, exp_time,
           delta_nm, k, sigma_min=100.0, sm_flt=400.0, linking=None):
    """Write the Step 3 tables and MATLAB s3's four input ``*_combo`` files.

    The four combo variables are 1x1 MATLAB cells, one full analysed frame
    range and one threshold per export folder. The filename fingerprint comes
    from the source artifact, so different parameter versions never collide.

    ``linking`` is :func:`flt_new_selection`'s result for the same events and
    filter mask; passing it saves linking the bursts a second time.
    """
    source = os.path.abspath(source_path)
    folder = os.path.splitext(source)[0] + "_MATLAB"
    os.makedirs(folder, exist_ok=True)
    events = np.asarray(events, float).reshape(-1, len(sd.COLUMNS))
    passed = np.asarray(passed, bool).reshape(-1)
    if len(events) != len(passed):
        raise ValueError("filter_pass length does not match events_fitted")
    all_rows = _mat_rows(events, start, pixel_nm)
    c = sd.COL
    if linking is not None and linking.get("bursts") is not None:
        bursts, first = linking["bursts"], linking["first"]
    else:
        bursts = st.link_bursts(events[:, c["frame"]], events[:, c["x_nm"]],
                                events[:, c["y_nm"]], events[:, c["intensity"]],
                                delta_nm=delta_nm, passed=passed)
        first = _first_indices(events, bursts)
    first_mask = np.zeros(len(events), bool)
    first_mask[first] = True
    count = all_rows[first].copy()
    count[:, 17] = bursts["n_frames"] * float(exp_time)
    repeat = all_rows[~first_mask]
    filtered = count[bursts["first_pass"]].copy()
    sm = filtered[(filtered[:, 7] < sm_flt) & (filtered[:, 8] < sm_flt)]
    mean_sm = float(sm[:, 14].mean()) if len(sm) else np.nan
    is_diffuse = (((filtered[:, 7] > sm_flt) | (filtered[:, 8] > sm_flt))
                  & (filtered[:, 14] < mean_sm))
    diffuse = filtered[is_diffuse]
    # fig_show_v7_4 drops the diffuse rows from flt_new itself
    # (flt_new = flt_new(~sgm_f_diff,:)); this kept them until 2026-10-17
    filtered = filtered[~is_diffuse]
    # MATLAB fig_show_v7_4 sets column 17 only on flt_new, after taking the
    # flt_new_SM and flt_new_diff diagnostic copies. Keep that order here.
    narrow = ((filtered[:, 7] < sm_flt) & (filtered[:, 8] < sm_flt))
    filtered[narrow, 16] = 1
    # MATLAB's round sends halves away from zero; np.rint sends them to even,
    # which counted a 2.5x-bright event as 2 molecules where s3 counts 3
    filtered[~narrow, 16] = (np.floor(filtered[~narrow, 14] / mean_sm + 0.5)
                              if np.isfinite(mean_sm) and mean_sm > 0 else 1)

    bk = np.asarray(bkstats, float).reshape(-1, 7)
    # MATLAB BKinfo has [mean, std, threshold, fitted_count]. Python's
    # segmented mean/std/threshold are spatial averages, recorded as such.
    bkinfo = bk[:, [5, 6, 4, 2]]
    threshold = f"{float(k):g}"
    sigma = f"{float(sigma_min):g}"
    payloads = (
        ("XYZ_all_combo.mat", "XYZ_all_combo", _cell(all_rows)),
        ("XYZ_count_combo.mat", "XYZ_count_combo", _cell(count)),
        ("XYZ_repeat_combo.mat", "XYZ_repeat_combo", _cell(repeat)),
        ("BKinfo_combo.mat", "BKinfo_combo", _cell(bkinfo)),
        (f"XYZ_all_sgm{sigma}_th{threshold}.mat", "XYZ_all", all_rows),
        (f"XYZ_count_sgm{sigma}_th{threshold}.mat", "XYZ_count", count),
        (f"XYZ_repeat_sgm{sigma}_th{threshold}.mat", "XYZ_repeat", repeat),
        (f"flt_new_sgm{sigma}_th{threshold}.mat", "flt_new", filtered),
        (f"flt_new_SM_sgm{sigma}_th{threshold}.mat", "flt_new_SM", sm),
        (f"flt_new_diff_sgm{sigma}_th{threshold}.mat", "flt_new_diff", diffuse),
        (f"BKinfo_th{threshold}.mat", "BKinfo", bkinfo),
        (f"BKinfo_bkg_Part1_th{threshold}.mat", "BKinfo_bkg_Part1",
         bkinfo.mean(axis=0) if len(bkinfo) else np.zeros(4)),
    )
    paths = []
    for name, variable, value in payloads:
        path = os.path.join(folder, name)
        _save(path, variable, value)
        paths.append(path)
    bridge_info = {
        "source_file": source,
        "schema_version": 1,
        "source_frame_start_zero_based": int(start),
        "pixel_nm": float(pixel_nm),
        "exposure_s": float(exp_time),
        "delta_nm": float(delta_nm),
        "columns": _cell(np.asarray(MATLAB_COLUMNS, dtype=object)),
        "note": ("MATLAB 1-based coordinates and analysis-frame numbers. "
                 "XYZ_count/XYZ_repeat use Python safi_traj.link_bursts; "
                 "ambiguous collision matching may differ from MATLAB. "
                 "BKinfo segmented statistics are spatial averages. "
                 "flt_new retains bursts whose first event passed Python filters."),
    }
    path = os.path.join(folder, "SAFI_bridge_info.mat")
    _save(path, "SAFI_bridge_info", bridge_info)
    paths.append(path)
    return paths
