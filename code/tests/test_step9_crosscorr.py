"""Step 9 reads compatible step-4 bursts and saves honest cross-correlation data."""
import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import step9_crosscorr as s9  # noqa: E402


def check(name, condition):
    print("  " + ("ok  " if condition else "FAIL") + name)
    return bool(condition)


bursts = np.array([
    [0, 1, 0., 0., 1.], [10, 1, 0., 0., 1.], [30, 1, 0., 0., 1.], [60, 1, 0., 0., 1.],
    [4, 1, 100., 0., 1.], [14, 1, 100., 0., 1.], [34, 1, 100., 0., 1.], [64, 1, 100., 0., 1.],
    [8, 1, 50., 0., 1.], [18, 1, 50., 0., 1.], [38, 1, 50., 0., 1.], [68, 1, 50., 0., 1.],
])
product = {"bursts": bursts, "centres": np.array([[0., 0.], [0., 1.], [0., .5]]),
           "particle_ids": np.array([7, 9, 11]), "duration": 2.0}
table = {"centres": np.array([[0., 0.], [0., 1.], [0., .5]]), "ids": np.array([7, 9, 11]),
         "hash": "master-hash"}
result = s9.analyse_step4(product, table, exp_time=0.1, pixel_nm=100.,
                          time_bin_s=1., max_dt_s=4., distance_bin_um=.2,
                          shuffles=8, bootstrap=12, seed=3, min_events=3)
again = s9.analyse_step4(product, table, exp_time=0.1, pixel_nm=100.,
                         time_bin_s=1., max_dt_s=4., distance_bin_um=.2,
                         shuffles=8, bootstrap=12, seed=3, min_events=3)

checks = [
    check("converts accepted step-4 bursts to particle waiting sequences",
          result["ok"] and result["particle_ids"].tolist() == [7, 9, 11]
          and result["event_count_per_particle"].tolist() == [3, 3, 3]),
    check("uses frozen master reference coordinates in micrometres",
          np.allclose(result["coordinates_um"], [[0., 0.], [.1, 0.], [.05, 0.]])),
    check("analysis is deterministic for the saved seed",
          np.array_equal(result["temporal_null"], again["temporal_null"], equal_nan=True)
          and result["rng_seed"] == 3),
    check("payload retains raw/bin counts and statistical metadata",
          {"status", "reason", "additional_frames", "temporal_count",
           "temporal_usable_pair_count", "temporal_event_pair_count",
           "distance_usable_pair_count", "distance_event_pair_count",
           "shuffle_count", "bootstrap_count"}
          <= set(s9.payload(result))),
]

two = s9.analyse_step4({**product, "bursts": bursts[:8],
                        "centres": product["centres"][:2], "particle_ids": product["particle_ids"][:2]},
                       {**table, "centres": table["centres"][:2], "ids": table["ids"][:2]},
                       exp_time=.1, pixel_nm=100., min_events=3)
checks.append(check("one unordered particle pair is structured insufficient with explicit zero counts",
                    not two["ok"] and two["status"] == "insufficient_data"
                    and "颗粒对" in two["reason"]
                    and np.isnan(two["additional_frames"])
                    and np.isnan(s9.payload(two)["additional_frames"])
                    and {"temporal_usable_pair_count", "temporal_event_pair_count",
                         "distance_usable_pair_count", "distance_event_pair_count"}
                    <= set(s9.payload(two))))

loaded = {}
old_k, old_load, old_movie = s9.cfg.k_for_dataset, s9.store.load, s9.store.movie_id
try:
    s9.cfg.k_for_dataset = lambda dataset: 6.5
    s9.store.movie_id = lambda dataset: {"dataset": dataset}
    s9.store.load = lambda step, stem, **kwargs: (loaded.update(
        step=step, stem=stem, kwargs=kwargs) or (None, {"artifact_hash": "step4-hash"}))
    s9.load_step4("sample", table)
finally:
    s9.cfg.k_for_dataset, s9.store.load, s9.store.movie_id = old_k, old_load, old_movie
checks.append(check("loads only the matching fingerprinted step-4 product",
                    loaded["step"] == "step4" and loaded["stem"] == "bursts_sample_th6.5"
                    and loaded["kwargs"]["extra_upstream"] == {"particle_master": "master-hash"}
                    and loaded["kwargs"]["dataset"] == "sample"))

old_out, old_get = s9.cfg.out_dir, s9.cfg.get
old_table, old_warn = s9.store.particle_table, s9.store.warn_legacy
try:
    with tempfile.TemporaryDirectory() as folder:
        s9.cfg.out_dir = lambda: folder
        s9.cfg.get = lambda key: [] if key == "datasets" else old_get(key)
        s9.store.particle_table = lambda: {
            "centres": np.array([[0., 0.]]), "hash": "draft-hash", "source": "step5"}
        s9.store.warn_legacy = lambda out: None
        draft_status = s9.main()
finally:
    s9.cfg.out_dir, s9.cfg.get = old_out, old_get
    s9.store.particle_table, s9.store.warn_legacy = old_table, old_warn
checks.append(check("refuses an automatic Step 5 draft until the operator freezes a master",
                    draft_status == 2))

bad = len(checks) - sum(checks)
print(f"\n{len(checks)-bad}/{len(checks)} Step 9 checks passed")
raise SystemExit(1 if bad else 0)
