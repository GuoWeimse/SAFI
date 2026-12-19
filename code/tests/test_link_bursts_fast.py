"""link_bursts gives what the per-frame-scan version gave, on every awkward case.

2026-10-22: link_bursts stopped rescanning all detections for every frame and
skips the greedy pass for chains with nothing within delta (rz50, 1.5 M
detections: 230 s -> 12 s). The reference below is the previous body,
verbatim; every output array must match it exactly -- burst order, counts,
first-pass flags, intensity sums.
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_traj as st  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print(f"  ok  {label}")


def reference(frames, x_nm, y_nm, intensity=None, delta_nm=100.0, passed=None):
    """link_bursts before 2026-10-22, unchanged."""
    frames = np.asarray(frames)
    n = len(frames)
    if n == 0:
        return st.link_bursts([], [], [])
    frames = frames.astype(np.int64)
    x = np.asarray(x_nm, float)
    y = np.asarray(y_nm, float)
    inten = (np.zeros(n) if intensity is None else np.asarray(intensity, float))
    ok = (np.ones(n, bool) if passed is None else np.asarray(passed, bool))
    order = np.lexsort((y, x, frames))
    frames, x, y, inten, ok = (frames[order], x[order], y[order],
                               inten[order], ok[order])
    bursts = []
    open_chains = []
    for f in np.unique(frames):
        sel = np.flatnonzero(frames == f)
        xs, ys = x[sel], y[sel]
        used = np.zeros(len(sel), bool)
        still_open, closed = [], []
        for ch in open_chains:
            if ch[0] != f - 1:
                closed.append(ch)
                continue
            d = np.maximum(np.abs(xs - ch[2]), np.abs(ys - ch[3]))
            d[used] = np.inf
            j = int(np.argmin(d)) if len(d) else -1
            if j >= 0 and d[j] < delta_nm:
                used[j] = True
                ch[0], ch[1] = f, ch[1] + 1
                ch[4] += inten[sel[j]]
                ch[6] += int(ok[sel[j]])
                still_open.append(ch)
            else:
                closed.append(ch)
        bursts.extend(closed)
        for j in np.flatnonzero(~used):
            k = sel[j]
            still_open.append([f, 1, xs[j], ys[j], inten[k], f,
                               int(ok[k]), bool(ok[k])])
        open_chains = still_open
    bursts.extend(open_chains)
    b = sorted(bursts, key=lambda c: (c[5], c[2], c[3]))
    return {
        "frame_start": np.array([c[5] for c in b], int),
        "n_frames": np.array([c[1] for c in b], int),
        "x_nm": np.array([c[2] for c in b], float),
        "y_nm": np.array([c[3] for c in b], float),
        "intensity_sum": np.array([c[4] for c in b], float),
        "first_pass": np.array([c[7] for c in b], bool),
        "n_pass": np.array([c[6] for c in b], int),
    }


def same(a, b):
    return set(a) == set(b) and all(
        a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a)


def both(*args, **kwargs):
    return st.link_bursts(*args, **kwargs), reference(*args, **kwargs)


def main():
    # hand-made cases
    cases = {
        "空输入": ([], [], []),
        "单个点": ([5], [10.0], [20.0]),
        "断帧把链断开": ([1, 2, 4, 5], [0, 10, 20, 30], [0, 0, 0, 0]),
        "恰好等于 Δ 不连": ([1, 2], [0.0, 100.0], [0.0, 0.0]),
        "两条链抢同一个点": ([1, 1, 2], [0.0, 60.0, 30.0], [0.0, 0.0, 0.0]),
        "按首点位置匹配（漂移的分子断链）": ([1, 2, 3, 4], [0, 60, 120, 180], [0, 0, 0, 0]),
        "同帧完全重复的点": ([3, 3, 4, 4], [5.0, 5.0, 5.0, 5.0], [7.0, 7.0, 7.0, 7.0]),
        "逐轴而非欧氏距离": ([1, 2], [0.0, 99.0], [0.0, 99.0]),
    }
    for label, (fr, xs, ys) in cases.items():
        inten = np.arange(1, len(fr) + 1, dtype=float)
        passed = (np.arange(len(fr)) % 2 == 0)
        new, ref = both(fr, xs, ys, inten if len(fr) else None, 100.0,
                        passed if len(fr) else None)
        check(label, same(new, ref), f"{new} vs {ref}")

    # random movies: dense and sparse, with ties on the 1 nm grid and frame gaps
    rng = np.random.default_rng(20261022)
    mismatches = 0
    for trial in range(2000):
        n = int(rng.integers(1, 120))
        frames = np.sort(rng.integers(0, int(rng.integers(2, 40)), n))
        scale = float(rng.choice([150.0, 400.0, 2000.0]))
        xs = np.round(rng.uniform(0, scale, n))
        ys = np.round(rng.uniform(0, scale, n))
        if trial % 7 == 0:                      # exact duplicates
            dup = rng.integers(0, n, max(1, n // 5))
            frames = np.append(frames, frames[dup])
            xs, ys = np.append(xs, xs[dup]), np.append(ys, ys[dup])
        perm = rng.permutation(len(frames))     # caller's order must not matter
        frames, xs, ys = frames[perm], xs[perm], ys[perm]
        inten = rng.uniform(100, 5000, len(frames))
        passed = rng.random(len(frames)) < 0.6
        delta = float(rng.choice([50.0, 100.0, 137.5]))
        new, ref = both(frames, xs, ys, inten, delta, passed)
        mismatches += not same(new, ref)
    check("2000 组随机数据（含重复点、断帧、不同 Δ）逐项相同", mismatches == 0,
          f"{mismatches} mismatches")

    # flt_new reusing another mask's linking: the next sgm_flt row, or the 2c
    # preview's next edit. Same flt_new as linking afresh with the new mask.
    import safi_detect as sd
    import safi_matlab_export as me
    c = sd.COL
    mismatches = reusable = 0
    for trial in range(300):
        n = int(rng.integers(1, 150))
        ev = np.zeros((n, len(sd.COLUMNS)))
        ev[:, c["frame"]] = np.sort(rng.integers(0, int(rng.integers(2, 30)), n))
        ev[:, c["x_nm"]] = np.round(rng.uniform(0, 600, n))
        ev[:, c["y_nm"]] = np.round(rng.uniform(0, 600, n))
        ev[:, c["intensity"]] = rng.uniform(100, 5000, n)
        ev[:, c["sigma_x_nm"]] = rng.uniform(50, 700, n)
        ev[:, c["sigma_y_nm"]] = rng.uniform(50, 700, n)
        first_mask, mask = rng.random(n) < 0.7, rng.random(n) < 0.4
        earlier = me.flt_new_selection(ev, first_mask, 100.0, 400.0, 0.05)
        reusable += earlier["reusable"]
        fresh = me.flt_new_selection(ev, mask, 100.0, 400.0, 0.05)
        reused = me.flt_new_selection(ev, mask, 100.0, 400.0, 0.05,
                                      linking=earlier)
        mismatches += not (
            all(np.array_equal(fresh[k], reused[k])
                for k in ("index", "dwell", "first"))
            and set(reused["bursts"]) == set(fresh["bursts"]) - {"n_pass"}
            and all(np.array_equal(fresh["bursts"][k], reused["bursts"][k])
                    for k in reused["bursts"]))
    check("复用另一遍的连接，flt_new 与重新连接逐项相同（n_pass 不带）",
          mismatches == 0, f"{mismatches} mismatches")
    check("随机数据里大多数确实走了复用（不是全部退回重新连接）",
          reusable > 200, f"{reusable}/300")

    # Twins: two detections of frame 0 at exactly the same (x, y), filtered
    # differently. The twin that starts the longer chain closes last, so the
    # sorted bursts list the other first, and the index lookup hands each
    # burst its twin's index. Reusing a linking would then read the twin's
    # pass flag; it must be refused and the call link afresh.
    ev = np.zeros((3, len(sd.COLUMNS)))
    ev[:, c["frame"]] = [0, 0, 1]
    ev[:, c["x_nm"]] = [100.0, 100.0, 110.0]
    ev[:, c["y_nm"]] = 100.0
    ev[:, c["intensity"]] = [1000.0, 2000.0, 1500.0]
    ev[:, c["sigma_x_nm"]] = ev[:, c["sigma_y_nm"]] = [150.0, 160.0, 150.0]
    everything, mask = np.ones(3, bool), np.array([True, False, True])
    earlier = me.flt_new_selection(ev, everything, 100.0, 400.0, 0.05)
    fresh = me.flt_new_selection(ev, mask, 100.0, 400.0, 0.05)
    guarded = me.flt_new_selection(ev, mask, 100.0, 400.0, 0.05, linking=earlier)
    forced = me.flt_new_selection(ev, mask, 100.0, 400.0, 0.05,
                                  linking=dict(earlier, reusable=True))
    check("同帧 x、y 逐位相同的定位：连接标为不可复用", earlier["reusable"] is False)
    check("有这种重复点时复用请求退回重新连接，结果与重新连接逐项相同",
          all(np.array_equal(fresh[k], guarded[k]) for k in ("index", "dwell", "first"))
          and all(np.array_equal(fresh["bursts"][k], guarded["bursts"][k])
                  for k in fresh["bursts"]))
    check("（对照）强行复用确实会不同——这个例子真的触发了重复点问题",
          not np.array_equal(fresh["index"], forced["index"]),
          f"{fresh['index']} vs {forced['index']}")
    empty = me.flt_new_selection(np.zeros((0, len(sd.COLUMNS))), np.zeros(0, bool),
                                 100.0, 400.0, 0.05, linking=earlier)
    check("空事件表复用连接时仍返回空 flt_new", len(empty["index"]) == 0)

    print(f"\nburst 连接提速: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
