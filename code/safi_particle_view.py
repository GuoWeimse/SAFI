"""One particle across the datasets of a run (D-063, review 6.2; D-064).

Step 4 saves, per dataset, its bursts ([frame_start, n_frames, x_nm, y_nm,
intensity]), the particle centres in that dataset's pixels, the particles'
ids, how many bursts each got and its rate, and -- since D-064 -- which
particle master the ids belong to.

Two ways to look (second review, Bug 04):

* the **formal result** (default): counts and rates are step 4's own saved
  numbers. Which burst belongs to which particle (for positions, times and
  waiting times) is worked out again with the particle radius, pixel size
  and exposure *step 4 ran with* -- read from the product's own record, not
  from the panel -- and checked against the saved counts;
* **exploration**: a radius of the operator's choosing, everything
  recomputed, and said to be a preview, not step 4's result.

One id is followed across datasets only when their products name the same
particle master. Products from before D-064 name none ("未核验"); products
whose particles were picked per dataset have ids that mean nothing outside
their own dataset.

Reads products only; no Qt.
"""
from __future__ import annotations

import numpy as np

import safi_config as scfg
import safi_store
import safi_traj as st

FORMAL, EXPLORE = "formal", "explore"


def load_dataset(ds, cfg, out):
    """Step 4's product of ``ds`` with what following a particle needs.
    Raises safi_store.MissingProduct (or MissingMovie) when step 4 has not
    run for it."""
    k = scfg.k_for_dataset(ds, cfg)
    movie = safi_store.movie_id(ds, cfg)
    product, meta = safi_store.load("step4", f"bursts_{ds}_th{k:g}", cfg_dict=cfg,
                                    out=out, movie=movie, dataset=ds)
    with product:
        data = {key: np.asarray(product[key]) for key in
                ("bursts", "centres", "particle_ids", "burst_count_all", "burst_rate_all")}
        duration = float(np.asarray(product["duration"]).ravel()[0])
        master = (str(np.asarray(product["particle_master_hash"]).ravel()[0])
                  if "particle_master_hash" in product else None)
        source = (str(np.asarray(product["particle_source"]).ravel()[0])
                  if "particle_source" in product else "")
        # for the results page's summary (D-067): read, never recomputed
        rated = _rows(product["per_particle"]) if "per_particle" in product else None
        enrichment = (_plain_dict(product["enrichment"]) if "enrichment" in product else None)
    density = None
    try:
        events, _ = safi_store.load("step3", f"events_{ds}_th{k:g}", cfg_dict=cfg,
                                    out=out, movie=movie, dataset=ds)
        with events:
            density = np.asarray(events["density"], float)
    except Exception:                                  # noqa: BLE001
        pass
    recorded = dict(meta.get("config") or {})
    # the parameters step 4 ran with; the panel's only if the record lacks them
    used = {}
    for key in ("pixel_nm", "particle_nm"):
        used[key] = (float(recorded[key]), "步骤 4 记录") if key in recorded else (
            float(cfg[key]), "面板（产物没有记录）")
    exp_time = (scfg.exp_time_for(ds, recorded), "步骤 4 记录") if recorded else (
        scfg.exp_time_for(ds, cfg), "面板（产物没有记录）")
    out_data = prepare(ds, data, duration, density, used["pixel_nm"][0],
                       used["particle_nm"][0], exp_time[0], k)
    out_data.update(master=master, particle_source=source, product=meta.get("_path", ""),
                    params={"pixel_nm": used["pixel_nm"], "particle_nm": used["particle_nm"],
                            "exp_time": exp_time},
                    rated=rated, enrichment=enrichment, **_stamp(meta.get("_path", "")))
    return out_data


def _rows(value):
    """Rows of a saved 2-D table (0 when empty)."""
    array = np.asarray(value)
    return int(array.shape[0]) if array.ndim == 2 and array.size else 0


def _plain_dict(value):
    """A dict saved as a 0-d object array (safi_mat keeps it as JSON)."""
    try:
        item = value.item() if np.ndim(value) == 0 else None
    except (AttributeError, ValueError):
        return None
    return item if isinstance(item, dict) else None


def _stamp(path):
    """Which file was read: the stamp downstream steps record of it
    (safi_store.artifact_stamp) and when it was written."""
    import os
    try:
        return {"stamp": safi_store.artifact_stamp(path), "mtime": os.path.getmtime(path)}
    except (OSError, TypeError, ValueError):
        return {"stamp": "", "mtime": None}


def load_fit(cfg, out, datasets):
    """浓度拟合（5a）'s product, if any, and whether it was computed from
    exactly these step 4 products: 5a records the stamp of every step 4
    product it read (``manual_inputs.step4_products``). Returns None when
    there is none; never raises."""
    import json
    reference = str(cfg.get("reference_dataset") or cfg.get("signal") or
                    ((cfg.get("datasets") or [""])[0]))
    try:
        movie = safi_store.movie_id(reference, cfg)
        product, meta = safi_store.load("step8", "concentration_fit", cfg_dict=cfg, out=out,
                                        movie=movie)
    except Exception:                                  # noqa: BLE001
        return None
    try:
        with product:
            ids = np.asarray(product["particle_ids"], int).ravel()
            fits = json.loads(str(np.asarray(product["fits_json"]).ravel()[0]))
            conc = np.asarray(product["concentrations_nm"], float).ravel()
            weighting = (str(np.asarray(product["weighting"]).ravel()[0])
                         if "weighting" in product else "")
    except Exception:                                  # noqa: BLE001
        return None
    used = dict((meta.get("manual_inputs") or {}).get("step4_products") or {})
    now = {d["dataset"]: d.get("stamp", "") for d in datasets}
    current = bool(used) and all(now.get(name) == stamp for name, stamp in used.items()) \
        and set(used) == set(now)
    return {"ids": ids, "fits": fits, "concentrations": conc, "weighting": weighting,
            "used": used, "current": current, **_stamp(meta.get("_path", ""))}


def fit_for(fit, pid):
    """The saved Langmuir fit of particle ``pid``, or None."""
    if not fit:
        return None
    where = np.flatnonzero(np.asarray(fit["ids"]) == int(pid))
    if not len(where) or int(where[0]) >= len(fit["fits"]):
        return None
    one = fit["fits"][int(where[0])]
    return one if isinstance(one, dict) and one.get("ok") else None


def langmuir(conc, one):
    """v0 + k K c / (1 + K c) + baseline, as langmuir_fit.model draws it."""
    c = np.asarray(conc, float)
    K = float(one["K"])
    return float(one["v0"]) + float(one["k"]) * K * c / (1.0 + K * c) + float(one.get("baseline", 0.0))


def prepare(ds, data, duration, density, pixel_nm, radius_nm, exp_time, k=None):
    """Bursts given to particles by step 4's rule at ``radius_nm``, and the
    check of that against the saved counts."""
    bursts = np.asarray(data["bursts"], float).reshape(-1, 5)
    centres = np.asarray(data["centres"], float).reshape(-1, 2)
    owner = assign(bursts, centres, pixel_nm, radius_nm)
    saved_counts = np.asarray(data.get("burst_count_all", []), float).ravel()
    saved_rates = np.asarray(data.get("burst_rate_all", []), float).ravel()
    recount = (np.bincount(owner[owner >= 0], minlength=len(centres))
               if len(centres) else np.zeros(0, int))
    mismatch = (int(np.sum(recount != saved_counts[:len(recount)]))
                if len(saved_counts) == len(recount) else None)
    return {"dataset": ds, "k": k, "bursts": bursts, "centres": centres,
            "ids": np.asarray(data["particle_ids"], int).ravel(),
            "owner": owner, "duration": float(duration), "density": density,
            "pixel_nm": float(pixel_nm), "radius_nm": float(radius_nm),
            "exp_time": float(exp_time), "saved_counts": saved_counts,
            "saved_rates": saved_rates, "mismatch": mismatch,
            "master": data.get("master"), "mode": FORMAL}


def assign(bursts, centres, pixel_nm, radius_nm):
    centres_nm = np.asarray(centres, float).reshape(-1, 2)[:, ::-1] * pixel_nm
    if len(bursts) and len(centres_nm):
        return np.asarray(st.assign_to_particles(bursts[:, 2], bursts[:, 3],
                                                 centres_nm, radius_nm), int)
    return np.full(len(bursts), -1, int)


def explore(data, radius_nm):
    """A copy of ``data`` with bursts given out at another radius: a preview,
    marked as such, never step 4's result."""
    out = dict(data)
    out["owner"] = assign(data["bursts"], data["centres"], data["pixel_nm"], radius_nm)
    out["radius_nm"] = float(radius_nm)
    out["mode"] = EXPLORE
    return out


def particle(data, pid):
    """Particle ``pid`` in one dataset: None if the dataset does not have it.
    In the formal mode ``n`` and ``rate`` are step 4's saved numbers."""
    where = np.flatnonzero(data["ids"] == int(pid))
    if not len(where):
        return None
    i = int(where[0])
    mine = data["bursts"][data["owner"] == i]
    mine = mine[np.argsort(mine[:, 0], kind="stable")]
    tau_on, tau_off, _s2s = (st.burst_intervals(mine[:, 0], mine[:, 1], data["exp_time"])
                             if len(mine) else (np.empty(0), np.empty(0), np.empty(0)))
    formal = data.get("mode", FORMAL) == FORMAL and len(data.get("saved_counts", [])) > i
    if formal:
        n = int(data["saved_counts"][i])
        rate = float(data["saved_rates"][i]) if len(data.get("saved_rates", [])) > i else None
    else:
        n = int(len(mine))
        rate = st.burst_rate(n, data["duration"]) if data["duration"] else None
    return {"index": i, "centre": data["centres"][i].tolist(), "bursts": mine,
            "n": n, "rate": rate, "shown": int(len(mine)), "formal": formal,
            "start_s": mine[:, 0] * data["exp_time"], "tau_on": np.asarray(tau_on),
            "tau_off": np.asarray(tau_off)}


def link_status(datasets):
    """Whether one id is one particle in every dataset: (state, words).
    state: "verified" (same master named), "unverified" (products from
    before D-064), "different" (different masters), "per-dataset"
    (particles picked in each dataset), "single" (one dataset)."""
    if len(datasets) < 2:
        return "single", "只有一个数据集"
    masters = [d.get("master") for d in datasets]
    if any(m == "" for m in masters):
        return "per-dataset", ("有数据集的颗粒是各自挑的（没有共用主表），同一编号在不同数据集不是同一个颗粒，"
                               "不做跨数据集对应")
    if any(m is None for m in masters):
        return "unverified", ("这些步骤 4 结果没有记下颗粒主表（D-064 之前的产物），无法核验同一编号是否同一颗粒；"
                              "重跑步骤 4 后可核验")
    if len(set(masters)) > 1:
        return "different", "各数据集用的颗粒主表不同，同一编号不是同一个颗粒，不做跨数据集对应"
    return "verified", "各数据集用同一张颗粒主表，同一编号是同一个颗粒"


def table(datasets):
    """One row per particle id seen in any dataset: [id, n per dataset...,
    rate per dataset...]. ``datasets`` in the order the columns go."""
    ids = sorted({int(i) for d in datasets for i in d["ids"]})
    rows = []
    for pid in ids:
        counts, rates = [], []
        for d in datasets:
            one = particle(d, pid)
            counts.append(None if one is None else one["n"])
            rates.append(None if one is None else one["rate"])
        rows.append([pid, *counts, *rates])
    return rows


def nearest(data, row, col, limit_px=None):
    """The id of the particle nearest (row, col) in this dataset's pixels."""
    if not len(data["centres"]):
        return None
    d = np.hypot(data["centres"][:, 0] - row, data["centres"][:, 1] - col)
    i = int(np.argmin(d))
    if limit_px is not None and d[i] > limit_px:
        return None
    return int(data["ids"][i])
