"""Cut (frames, 13, 13) pixel patches around detections, and around nothing.

Two populations, and the second one is the important one:

``events``
    a patch centred on every detection that passed the filter, in both movies.
    Label 1 = substrate movie, 0 = control. The control has no substrate, so
    every detection in it is a false positive by construction -- that is the
    free negative class this whole study rests on.

``background``
    patches at random positions and frames that contain no detection at all.
    A real-event classifier must score ~0.5 on these: there is nothing in them
    to classify. Whatever it scores above 0.5 is it recognising *which movie
    this is*, and that shortcut is equally available on the event patches. This
    is the floor to subtract before believing any event-patch number.

Extraction is the slow part (~50 s per movie), so results are cached; delete
the .npz or pass --force to redo it.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import safi_console                                          # noqa: E402
import safi_config as cfg                                    # noqa: E402
import safi_detect as sd                                     # noqa: E402
import safi_io as sio                                        # noqa: E402
import safi_store as store                                   # noqa: E402

safi_console.setup()

C = sd.COL
HALF = 6                    # 13x13, matching the pipeline's mask_sz
CTX = 1                     # +-1 frame; the single most valuable input choice
FEATURES = ("sigma_x_nm", "sigma_y_nm", "err_x_nm", "err_y_nm", "intensity",
            "ellipticity", "r2", "ring_ratio")
CACHE = os.path.join(HERE, "patches.npz")
CACHE_SCHEMA = 2


def load_events(tag, k=7.0, out=None):
    """The step-3 catalogue for one dataset, fingerprinted if there is one.

    Falls back to the legacy fixed-name product with a loud warning rather than
    silently, because the two can differ: a legacy file carries no record of the
    parameters it was computed with, so a number derived from it is not
    reproducible without knowing which file was on disk that day.
    """
    out = out or store.cfg.out_dir() if hasattr(store, "cfg") else out
    out = out or cfg.out_dir()
    stem = f"events_{tag}_th{k:g}"
    try:
        movie = store.movie_id(tag)
        z, meta = store.load("step3", stem, out=out, movie=movie, dataset=tag)
        path = store.filename("step3", stem, out=out, movie=movie, dataset=tag)
        return z, os.path.basename(path), True
    except store.MissingProduct:
        hits = sorted(glob.glob(os.path.join(out, f"{stem}.npz")))
        if not hits:
            raise FileNotFoundError(
                f"找不到 {stem} 的产物（既没有带指纹的，也没有旧版固定名的）。"
                f"先跑 step3_events.py")
        print(f"  ⚠ 用的是旧版无指纹产物 {os.path.basename(hits[0])}——"
              f"它没有记录自己是用哪套参数算的，据此得到的数字"
              f"只在这个文件还在磁盘上时可复现")
        return np.load(hits[0], allow_pickle=True), \
            os.path.basename(hits[0]), False


def _cut(src, frames, rows, cols):
    """Patches at (frame, row, col), read in blocks so the movie streams once."""
    n = len(src)
    P = np.empty((len(frames), 2 * CTX + 1, 2 * HALF + 1, 2 * HALF + 1),
                 np.float32)
    i, CH = 0, 200
    lo, hi = int(frames.min()), int(frames.max()) + 1
    for a in range(lo, hi, CH):
        b = min(a + CH, hi)
        base = max(a - CTX, 0)
        block = src.read_range(base, min(b + CTX, n))
        while i < len(frames) and frames[i] < b:
            f = frames[i] - base
            P[i] = block[f - CTX:f + CTX + 1,
                         rows[i] - HALF:rows[i] + HALF + 1,
                         cols[i] - HALF:cols[i] + HALF + 1]
            i += 1
    return P[:i], i


def event_patches(tag, k=7.0):
    """Patches and hand-crafted features for every filter-passing detection."""
    z, name, fresh = load_events(tag, k)
    with z:
        ev, keep = z["events_fitted"], z["filter_pass"].astype(bool)
    g = ev[keep]
    src = sio.open_source(store.dataset_path(tag))
    n = len(src)

    fr = g[:, C["frame"]].astype(int)
    rr = np.round(g[:, C["peak_row"]]).astype(int)
    cc = np.round(g[:, C["peak_col"]]).astype(int)
    h, w = src.spec.shape
    ok = ((rr >= HALF) & (rr < h - HALF) & (cc >= HALF) & (cc < w - HALF)
          & (fr >= CTX) & (fr < n - CTX))
    g, fr, rr, cc = g[ok], fr[ok], rr[ok], cc[ok]
    o = np.argsort(fr)
    g, fr, rr, cc = g[o], fr[o], rr[o], cc[o]

    P, got = _cut(src, fr, rr, cc)
    X = np.column_stack([g[:, C[f]] for f in FEATURES])[:got]
    print(f"  {tag:12s} {got} 个事件 patch   来源 {name}")
    return P, X, fr[:got]


def _blank_at(frame, row, col, events_by_frame):
    """True when a temporal patch contains no fitted detection centre."""
    for f in range(int(frame) - CTX, int(frame) + CTX + 1):
        points = events_by_frame.get(f)
        if points is not None and len(points):
            if np.any(np.max(np.abs(points - (row, col)), axis=1) <= HALF):
                return False
    return True


def background_patches(tag, n_want=2000, k=7.0, seed=0):
    """Patches guaranteed to contain no detection, for the batch-effect floor."""
    z, _, _ = load_events(tag, k)
    with z:
        ev = z["events_fitted"]
        lo, hi = int(z["start"]), int(z["stop"])
    src = sio.open_source(store.dataset_path(tag))
    h, w = src.spec.shape
    rng = np.random.default_rng(seed)

    by_frame = {}
    for f in np.unique(ev[:, C["frame"]].astype(int)):
        m = ev[:, C["frame"]].astype(int) == f
        by_frame[int(f)] = np.column_stack([
            np.round(ev[m, C["peak_row"]]).astype(int),
            np.round(ev[m, C["peak_col"]]).astype(int)])
    fr = rng.integers(lo + CTX, hi - CTX, n_want * 3)
    rr = rng.integers(HALF + 2, h - HALF - 2, n_want * 3)
    cc = rng.integers(HALF + 2, w - HALF - 2, n_want * 3)
    keep = [i for i in range(len(fr))
            if _blank_at(fr[i], rr[i], cc[i], by_frame)][:n_want]
    fr, rr, cc = fr[keep], rr[keep], cc[keep]
    o = np.argsort(fr)
    fr, rr, cc = fr[o], rr[o], cc[o]
    P, got = _cut(src, fr, rr, cc)
    print(f"  {tag:12s} {got} 个空白 patch")
    return P, fr[:got]


def build(signal="100nmRZ", control="PBS_Buffer", k=7.0, n_bg=2000,
          force=False, cache=CACHE):
    """Everything the benchmark needs, cached to one npz."""
    cache_meta = cfg.canonical_json({
        "schema": CACHE_SCHEMA, "signal": signal, "control": control,
        "k": float(k), "n_bg": int(n_bg), "half": HALF, "ctx": CTX,
        "features": FEATURES,
        "signal_movie": cfg.content_proxy(store.movie_id(signal)),
        "control_movie": cfg.content_proxy(store.movie_id(control)),
        "signal_step3": cfg.fingerprint("step3", movie=store.movie_id(signal)),
        "control_step3": cfg.fingerprint("step3", movie=store.movie_id(control)),
    })
    if os.path.isfile(cache) and not force:
        with np.load(cache, allow_pickle=False) as d:
            if "_cache_json" in d and str(d["_cache_json"]) == cache_meta:
                print(f"  用缓存 {os.path.basename(cache)}"
                      f"（{len(d['y'])} 事件 / {len(d['y_bg'])} 背景）")
                return {k_: d[k_] for k_ in d.files if k_ != "_cache_json"}
        print(f"  缓存身份不匹配，重新提取 {os.path.basename(cache)}")

    print("提取事件 patch …", flush=True)
    Ps, Xs, Fs = event_patches(signal, k)
    Pc, Xc, Fc = event_patches(control, k)
    print("提取背景 patch …", flush=True)
    Bs, BFs = background_patches(signal, n_bg, k)
    Bc, BFc = background_patches(control, n_bg, k)

    P = np.concatenate([Ps, Pc])
    X = np.vstack([Xs, Xc])
    y = np.r_[np.ones(len(Ps)), np.zeros(len(Pc))]
    F = np.r_[Fs, Fc]
    good = np.isfinite(X).all(1)
    out = {"P": P[good], "X": X[good], "y": y[good], "F": F[good],
           "P_bg": np.concatenate([Bs, Bc]),
           "y_bg": np.r_[np.ones(len(Bs)), np.zeros(len(Bc))],
           "F_bg": np.r_[BFs, BFc],
           "features": np.array(FEATURES),
           "_cache_json": np.array(cache_meta)}
    np.savez_compressed(cache, **out)
    print(f"  写出 {os.path.basename(cache)}")
    return out


def main():
    ap = argparse.ArgumentParser(description="提取用于分类实验的像素 patch")
    ap.add_argument("--signal", default="100nmRZ")
    ap.add_argument("--control", default="PBS_Buffer")
    ap.add_argument("--k", type=float, default=7.0)
    ap.add_argument("--n-bg", type=int, default=2000)
    ap.add_argument("--force", action="store_true", help="忽略缓存重新提取")
    a = ap.parse_args()
    d = build(a.signal, a.control, a.k, a.n_bg, a.force)
    print(f"\n  事件 {len(d['y'])}（样品 {int(d['y'].sum())}，"
          f"对照 {int((1 - d['y']).sum())}）   patch {d['P'].shape[1:]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
