"""Step 2b as its own stage: measure once, store, apply exactly once at 2c."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402
import safi_mat  # noqa: E402
import safi_drift  # noqa: E402
import step3_events  # noqa: E402
import safi_figures  # noqa: E402


def check(label, condition, detail=""):
    if not condition:
        raise AssertionError(f"{label}" + (f": {detail}" if detail else ""))
    print("  ok  " + label)


BASE_SETTINGS = dict(cfg.DEFAULTS)
BASE_SETTINGS.update(
    datasets=["A"], dataset_paths="A=A", signal="A", control="",
    use_drift=True, bkg_mode="none", use_recon=False, show_figs=False,
    log_frames=False, workers=1, start=0, stop=-1, k=7.0,
)
C = step3_events.C
# frames 0..3; coordinates chosen so a drift subtraction is visible
EVENTS = np.zeros((4, len(step3_events.sd.COLUMNS)))
for i in range(4):
    EVENTS[i, C["frame"]] = i
    EVENTS[i, C["row"]] = 100.0 + i
    EVENTS[i, C["col"]] = 200.0 - i
    EVENTS[i, C["y_nm"]] = (100.0 + i) * 106.4
    EVENTS[i, C["x_nm"]] = (200.0 - i) * 106.4
DRIFT = np.column_stack([np.arange(8) * 0.5, np.arange(8) * 0.25])
DETAIL = {"roi_centres": [[48, 48], [48, 144], [144, 48]],
          "roi_valid": [True, True, True], "max_disagreement_px": 0.05}


def expected_corrected():
    # the run converts with the configured pixel, the default here (160 since D-050)
    return safi_drift.apply_to_events(EVENTS.copy(), DRIFT, 0, C,
                                      float(cfg.DEFAULTS["pixel_nm"]))


def fake_info():
    return {
        "start": 0, "stop": 4, "frames": 4, "seconds": 0.01,
        "raw_candidates": 4, "bkstats": np.zeros((0, 7)),
    }


def fake_run_multi(_dataset, thresholds, *_args, **_kwargs):
    return {float(k): (EVENTS.copy(), fake_info()) for k in thresholds}


def fake_measure(*_args, **_kwargs):
    return DRIFT.copy(), None, dict(DETAIL)


def reject_measure(*_args, **_kwargs):
    raise safi_drift.DriftConsensusError("curves disagree", dict(DETAIL))


class Harness:
    """Patch step3_events' collaborators for one staged run in one tmp dir."""

    def __init__(self, tmp, settings):
        self.tmp = tmp
        self.settings = settings
        self.originals = {
            "globals": (step3_events.OUT, step3_events.START,
                        step3_events.STOP, step3_events.DATASETS),
            "get": step3_events.cfg.get,
            "k": step3_events.cfg.k_for_dataset,
            "fingerprint": step3_events.cfg.detection_fingerprint,
            "warn": step3_events.store.warn_legacy,
            "movie": step3_events.store.movie_id,
            "dataset_path": step3_events.store.dataset_path,
            "save": step3_events.store.save,
            "load": step3_events.store.load,
            "figure_dir": step3_events.store.figure_dir,
            "preflight": step3_events.safi_drift.preflight_marker_config,
            "measure": step3_events.safi_drift.measure,
            "plot": step3_events.safi_drift.plot_drift,
            "run_multi": step3_events.safi_run.run_multi,
            "filter": step3_events.sd.apply_filter,
            "figure": safi_figures.save_figure,
            "exp_fit": step3_events.safi_matlab_export.export_fitted,
            "exp_bkg": step3_events.safi_matlab_export.export_background,
            "exp": step3_events.safi_matlab_export.export,
            "ref_figs": step3_events.matlab_reference_figures,
        }

    def __enter__(self):
        o = self.originals
        st = self.settings

        def get_setting(key, *args):
            return st[key] if key in st else o["get"](key, *args)

        def save_product(step, stem, arrays, **kwargs):
            return o["save"](step, stem, arrays, out=self.tmp,
                             cfg_dict=st, **kwargs)

        def load_product(step, stem, **kwargs):
            kwargs.pop("out", None)
            return o["load"](step, stem, cfg_dict=st, out=self.tmp, **kwargs)

        step3_events.OUT, step3_events.START = self.tmp, int(st["start"])
        step3_events.STOP, step3_events.DATASETS = int(st["stop"]), list(st["datasets"])
        step3_events.cfg.get = get_setting
        step3_events.cfg.k_for_dataset = lambda _dataset, _cfg=None: float(st["k"])
        step3_events.cfg.detection_fingerprint = lambda _movie: "detector-key"
        step3_events.store.warn_legacy = lambda _out: None
        step3_events.store.movie_id = lambda _dataset: {
            "kind": "tiff", "n_frames": 8, "first_sha": "a", "last_sha": "b",
            "shape": [256, 256], "dtype": "uint16",
        }
        # a real folder, because 2c checks for mask.tif before loading anything
        from PIL import Image
        self.folder = os.path.join(self.tmp, "movie")
        os.makedirs(self.folder, exist_ok=True)
        Image.new("L", (8, 8), color=80).save(os.path.join(self.folder, "mask.tif"))
        step3_events.store.dataset_path = lambda _dataset: self.folder
        step3_events.store.save = save_product
        step3_events.store.load = load_product
        step3_events.store.figure_dir = lambda _step, _out, dataset: os.path.join(
            self.tmp, "figures", dataset)
        step3_events.safi_drift.preflight_marker_config = lambda *_a: None
        step3_events.safi_drift.measure = self.measure_impl or fake_measure
        step3_events.safi_drift.plot_drift = lambda *_a, **_k: None
        step3_events.safi_run.run_multi = (
            self.run_impl or fake_run_multi)
        step3_events.sd.apply_filter = lambda values, flt=None, reasons=False: (
            np.ones(len(values), bool), np.zeros(len(values), np.uint16))
        # the MATLAB sidecars re-read the raw movie, which this scenario fakes
        step3_events.safi_matlab_export.export_fitted = (
            lambda *_a, **_k: os.path.join(self.tmp, "fake_matlab"))
        step3_events.safi_matlab_export.export_background = (
            lambda *_a, **_k: None)
        step3_events.safi_matlab_export.export = (
            lambda *_a, **_k: [os.path.join(self.tmp, "fake.mat")])
        # the MATLAB-reference figure re-reads flt_new exports this scenario fakes
        step3_events.matlab_reference_figures = lambda *_a, **_k: None
        safi_figures.save_figure = lambda *_a, **_k: {"png": "x.png"}
        return self

    def __exit__(self, *_exc):
        o = self.originals
        (step3_events.OUT, step3_events.START, step3_events.STOP,
         step3_events.DATASETS) = o["globals"]
        step3_events.cfg.get = o["get"]
        step3_events.cfg.k_for_dataset = o["k"]
        step3_events.cfg.detection_fingerprint = o["fingerprint"]
        step3_events.store.warn_legacy = o["warn"]
        step3_events.store.movie_id = o["movie"]
        step3_events.store.dataset_path = o["dataset_path"]
        step3_events.store.save = o["save"]
        step3_events.store.load = o["load"]
        step3_events.store.figure_dir = o["figure_dir"]
        step3_events.safi_drift.preflight_marker_config = o["preflight"]
        step3_events.safi_drift.measure = o["measure"]
        step3_events.safi_drift.plot_drift = o["plot"]
        step3_events.safi_run.run_multi = o["run_multi"]
        step3_events.sd.apply_filter = o["filter"]
        step3_events.safi_matlab_export.export_fitted = o["exp_fit"]
        step3_events.safi_matlab_export.export_background = o["exp_bkg"]
        step3_events.safi_matlab_export.export = o["exp"]
        step3_events.matlab_reference_figures = o["ref_figs"]
        safi_figures.save_figure = o["figure"]

    measure_impl = None
    run_impl = None

    def run(self, stage):
        buffer = io.StringIO()
        try:
            with redirect_stdout(buffer):
                status = step3_events.main(stage)
        except Exception as exc:  # noqa: BLE001 - the checks assert on it
            status = exc
        return status

    def products(self):
        out = {}
        for root, _dirs, files in os.walk(self.tmp):
            for name in files:
                if name.endswith(".mat"):
                    with safi_mat.load(os.path.join(root, name)) as archive:
                        out[name] = {key: np.asarray(archive[key]).copy()
                                     for key in archive.files}
        return out


def staged(tmp, stage, settings=None, measure_impl=None, run_impl=None):
    harness = Harness(tmp, dict(BASE_SETTINGS, **(settings or {})))
    harness.measure_impl = measure_impl
    harness.run_impl = run_impl
    with harness:
        status = harness.run(stage)
    return status, harness.products()


print("2a 检测：原始定位、drift_applied 标记")
with tempfile.TemporaryDirectory() as tmp:
    status, products = staged(tmp, "detect", settings={"use_drift": True})
    check("detect exits 0", status in (0, None), repr(status))
    fitted = products["fitted_A_th7.mat"]
    check("2a saves raw localisations",
          "drift" not in fitted and "drift_applied" in fitted)
    check("2a marks drift as not applied",
          not bool(fitted["drift_applied"]))
    check("2a coordinates are uncorrected",
          np.array_equal(fitted["events_fitted"], EVENTS))
    check("detect writes no drift table and no filtered product",
          "drift_A.mat" not in products and "events_A_th7.mat" not in products)

print("2b 漂移：单独测量并存表")
with tempfile.TemporaryDirectory() as tmp:
    status, products = staged(tmp, "drift", settings={"use_drift": False})
    # D-049: it used to refuse (exit 2), which stopped a 「全选」 run before 1c
    check("1b skips cleanly with drift disabled and writes no table",
          status in (0, None) and "drift_A.mat" not in products, repr(status))

with tempfile.TemporaryDirectory() as tmp:
    status, products = staged(tmp, "drift")
    check("drift exits 0", status in (0, None), repr(status))
    table = products["drift_A.mat"]
    check("2b stores the drift table with its frame span",
          np.array_equal(table["drift"], DRIFT)
          and int(table["start"]) == 0 and int(table["stop"]) == 8)
    check("2b stores the diagnostic with ok status",
          str(products["drift_diagnostic_A.mat"]["status"]) == "ok")
    check("2b writes no events and no filtered product",
          "fitted_A_th7.mat" not in products
          and "events_A_th7.mat" not in products)

with tempfile.TemporaryDirectory() as tmp:
    status, products = staged(tmp, "drift", measure_impl=reject_measure)
    check("rejected consensus exits 2 with a diagnostic",
          status == 2
          and str(products["drift_diagnostic_A.mat"]["status"]) == "rejected"
          and "drift_A.mat" not in products)

print("2c 筛选：载入 2a + 2b，恰好施加一次")
with tempfile.TemporaryDirectory() as tmp:
    staged(tmp, "detect")
    status, _products = staged(tmp, "filter")
    check("filter demands the 1b drift table when drift is on",
          isinstance(status, OSError) and "1b（漂移校正）" in str(status),
          repr(status))

with tempfile.TemporaryDirectory() as tmp:
    staged(tmp, "detect")
    staged(tmp, "drift")
    status, products = staged(tmp, "filter")
    check("filter exits 0", status in (0, None), repr(status))
    events = products["events_A_th7.mat"]
    check("2c applies the drift exactly once",
          np.allclose(events["events"], expected_corrected()))
    check("2c records that drift was applied",
          bool(events["drift_applied"])
          and np.array_equal(events["drift"], DRIFT))
    check("2c keeps 2a's raw table untouched",
          np.array_equal(
              products["fitted_A_th7.mat"]["events_fitted"], EVENTS))
    # D-050: MATLAB s3 subtracts DFT_dr_ave_all from the XYZ_*_combo beside
    # it; the _MATLAB folder's tables are already corrected
    dft = [os.path.relpath(os.path.join(root, name), tmp)
           for root, _dirs, files in os.walk(tmp)
           for name in files if name == "DFT_dr_ave_all.mat"]
    check("1c writes DFT_dr_ave_all beside 1a's raw combos, not in the corrected _MATLAB folder",
          bool(dft) and not any(os.path.dirname(p).endswith("_MATLAB") for p in dft),
          str(dft))

with tempfile.TemporaryDirectory() as tmp:
    staged(tmp, "detect")
    status, products = staged(tmp, "filter", settings={"use_drift": False})
    events = products["events_A_th7.mat"]
    check("2c without drift leaves coordinates alone",
          status in (0, None) and np.array_equal(events["events"], EVENTS)
          and not bool(events["drift_applied"])
          and events["drift"].size == 0)

print("旧版 2a 产物与过窄漂移表必须被拒绝")
with tempfile.TemporaryDirectory() as tmp:
    settings = dict(BASE_SETTINGS)
    harness = Harness(tmp, settings)
    with harness:
        # hand-craft a pre-decoupling product: drift already inline, no flag
        harness.originals["save"](
            "step3a", "fitted_A_th7",
            {"events_fitted": EVENTS, "columns": np.array(
                step3_events.sd.COLUMNS),
             "bkstats": np.zeros((0, 7)), "k": 7.0,
             "start": 0, "stop": 4, "frames": 4, "raw_candidates": 4,
             "drift": DRIFT[:4]},
            out=tmp, cfg_dict=settings, dataset="A")
        status = harness.run("filter")
    check("old inline-drift 2a product is refused",
          isinstance(status, ValueError) and "重跑 1a" in str(status),
          repr(status))

with tempfile.TemporaryDirectory() as tmp:
    staged(tmp, "detect")
    settings = dict(BASE_SETTINGS)
    harness = Harness(tmp, settings)
    with harness:
        harness.originals["save"](
            "step3b", "drift_A",
            {"drift": DRIFT[:4], "start": 2, "stop": 6,
             "method": np.array("xcorr"),
             "markers": np.empty((0, 2)),
             "drift_roi_centres_px": np.empty((0, 2)),
             "drift_roi_valid": np.empty((0,), bool),
             "drift_max_disagreement_px": np.array(np.nan)},
            out=tmp, cfg_dict=settings, dataset="A")
        status = harness.run("filter")
    check("drift table narrower than 2a is refused",
          isinstance(status, ValueError) and "重跑 1b" in str(status),
          repr(status))

print("多阈值单遍：2a 一遍出全套，2c 按名发现")
def distinct_run(_dataset, thresholds, *_args, **_kwargs):
    out = {}
    for t in thresholds:
        ev = EVENTS.copy()
        ev[:, C["row"]] += float(t)
        out[float(t)] = (ev, fake_info())
    return out

with tempfile.TemporaryDirectory() as tmp:
    status, products = staged(tmp, "detect",
                              settings={"detect_thresholds": [6.0, 7.0]},
                              run_impl=distinct_run)
    check("2a writes one fitted product per threshold in one pass",
          status in (0, None)
          and "fitted_A_th6.mat" in products and "fitted_A_th7.mat" in products)
    staged(tmp, "drift")
    status, products = staged(tmp, "filter")
    check("2c discovers and filters every saved threshold",
          status in (0, None)
          and "events_A_th6.mat" in products and "events_A_th7.mat" in products)
    ev6 = EVENTS.copy()
    ev6[:, C["row"]] += 6.0
    expected6 = safi_drift.apply_to_events(ev6, DRIFT, 0, C, 106.4)
    check("each threshold keeps its own events",
          np.allclose(products["events_A_th6.mat"]["events_fitted"][:, C["row"]],
                      expected6[:, C["row"]]))

    # D-053: the provenance names the threshold the product was made at, not
    # the panel's working k (7 here) -- a th5.5 product used to say config.k = 6
    def recorded_k(product):
        return float(json.loads(str(product["_meta_json"]))["config"]["k"])

    check("every 1a / 1c product records its own threshold as config.k",
          all(recorded_k(products[f"{stem}_A_th{t}.mat"]) == float(t)
              == float(products[f"{stem}_A_th{t}.mat"]["k"])
              for stem in ("fitted", "events") for t in (6, 7)),
          {name: recorded_k(p) for name, p in products.items()
           if "_meta_json" in p})
    # 1a ran with the threshold set; only k is replaced in its record
    check("the rest of the recorded configuration is the run's",
          json.loads(str(products["fitted_A_th6.mat"]["_meta_json"]))
          ["config"]["detect_thresholds"] == [6.0, 7.0])

with tempfile.TemporaryDirectory() as tmp:
    status, products = staged(tmp, "detect",
                              settings={"detect_thresholds": [6.0]},
                              run_impl=distinct_run)
    check("working k is always part of the single-pass set",
          status in (0, None)
          and "fitted_A_th6.mat" in products and "fitted_A_th7.mat" in products)

print("full 与分步等价")
with tempfile.TemporaryDirectory() as tmp_full, tempfile.TemporaryDirectory() as tmp_staged:
    status_full, products_full = staged(tmp_full, "full")
    staged(tmp_staged, "detect")
    staged(tmp_staged, "drift")
    status_staged, products_staged = staged(tmp_staged, "filter")
    check("both flows exit 0",
          status_full in (0, None) and status_staged in (0, None))
    check("full also leaves the 2b drift table",
          np.array_equal(products_full["drift_A.mat"]["drift"], DRIFT))
    check("full and staged events agree byte-for-byte",
          np.array_equal(products_full["events_A_th7.mat"]["events"],
                         products_staged["events_A_th7.mat"]["events"])
          and np.array_equal(
              products_full["events_A_th7.mat"]["events_fitted"],
              products_staged["events_A_th7.mat"]["events_fitted"]))

print("\nall drift-step checks passed")
