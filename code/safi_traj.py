"""Per-particle fluorescence trajectories and the on/off kinetics built on them.

Follows FL_traj.m: a flat box sum over a mask_sz window centred on each particle,
with the same in-situ temporal background as the detection stage.

The trick that makes this cheap: the background of frame *i* is a plain mean of
the surrounding frames, and summing over a box commutes with averaging over
frames. So one pass extracts a box sum per particle per frame, and the rolling
background is then arithmetic on those 1-D traces -- the movie is read once and
never held in memory.
"""

from __future__ import annotations

import numpy as np

import safi_io as sio


def pick_particles(density: np.ndarray, min_count: int, min_sep: int = 5,
                   max_particles: int = 400, smooth: float = 1.0):
    """Local maxima of an event-density map, as candidate catalytic particles."""
    from scipy import ndimage

    d = ndimage.gaussian_filter(density.astype(float), smooth) if smooth else density
    peak = ndimage.maximum_filter(d, size=2 * min_sep + 1, mode="nearest")
    hot = (d >= peak) & (density >= min_count)

    edge = 8
    hot[:edge, :] = hot[-edge:, :] = False
    hot[:, :edge] = hot[:, -edge:] = False

    rr, cc = np.nonzero(hot)
    if rr.size == 0:
        return np.empty((0, 2), int)
    order = np.argsort(d[rr, cc])[::-1][:max_particles]
    return np.stack([rr[order], cc[order]], axis=1)


def _moving_block_sums(block, centres, offsets, mask_sz):
    """Box sums at ``centres + offsets[frame]`` with bilinear sub-pixel weights."""
    block = np.asarray(block)
    centres = np.asarray(centres, float).reshape(-1, 2)
    offsets = np.asarray(offsets, float).reshape(-1, 2)
    pos = centres[None, :, :] + offsets[:, None, :]
    base = np.floor(pos).astype(np.int64)
    frac = pos - base
    eps = 1e-12
    near_one = frac > 1.0 - eps
    base += near_one
    frac[near_one | (frac < eps)] = 0.0

    half = mask_sz // 2
    height, width = block.shape[1:]
    need_row = base[:, :, 0] + half + (frac[:, :, 0] > 0)
    need_col = base[:, :, 1] + half + (frac[:, :, 1] > 0)
    if (np.any(base[:, :, 0] - half < 0)
            or np.any(base[:, :, 1] - half < 0)
            or np.any(need_row >= height) or np.any(need_col >= width)):
        raise ValueError(
            "moving box leaves the image; remove edge particles or reduce mask_sz")

    # One (mask+1)^2 patch contains all four adjacent integer-centred boxes.
    # This avoids shifting a whole image and avoids four independent reads.
    delta = np.arange(-half, half + 2)
    rr = base[:, :, 0, None] + delta
    cc = base[:, :, 1, None] + delta
    # The unused +1 edge is allowed to touch the boundary when its fractional
    # weight is zero; clipping it cannot affect the weighted result.
    rr = np.clip(rr, 0, height - 1)
    cc = np.clip(cc, 0, width - 1)
    patch = block[np.arange(len(block))[:, None, None, None],
                  rr[:, :, :, None], cc[:, :, None, :]]

    fr, fc = frac[:, :, 0], frac[:, :, 1]
    s00 = patch[:, :, :-1, :-1].sum(axis=(2, 3), dtype=np.float64)
    out = (1.0 - fr) * (1.0 - fc) * s00
    if np.any(fr):
        s10 = patch[:, :, 1:, :-1].sum(axis=(2, 3), dtype=np.float64)
        out += fr * (1.0 - fc) * s10
    if np.any(fc):
        s01 = patch[:, :, :-1, 1:].sum(axis=(2, 3), dtype=np.float64)
        out += (1.0 - fr) * fc * s01
    if np.any(fr * fc):
        s11 = patch[:, :, 1:, 1:].sum(axis=(2, 3), dtype=np.float64)
        out += fr * fc * s11
    return out


def moving_boxes_fit(centres, offsets, shape, mask_sz):
    """Per-centre mask: every drifted, bilinear box stays inside ``shape``."""
    centres = np.asarray(centres, float).reshape(-1, 2)
    offsets = np.asarray(offsets, float).reshape(-1, 2)
    if not len(offsets) or not np.all(np.isfinite(offsets)):
        raise ValueError("offset drift must be a non-empty finite (frames, 2) array")
    half = mask_sz // 2
    low = centres + offsets.min(axis=0)
    high = centres + offsets.max(axis=0)
    return ((np.floor(low[:, 0]).astype(int) - half >= 0)
            & (np.floor(low[:, 1]).astype(int) - half >= 0)
            & (np.ceil(high[:, 0]).astype(int) + half < int(shape[0]))
            & (np.ceil(high[:, 1]).astype(int) + half < int(shape[1])))


def box_sums(paths, spec, centres, mask_sz: int = 13, progress=None,
             lo: int = 0, hi: int = None, chunk: int = 200, offsets=None):
    """Box sum around each centre, for every frame. Returns (n_frames, n_centres).

    ``paths`` may be a list of TIFF paths or a source (folder or .npy). The
    source form takes ``lo``/``hi`` instead of a pre-sliced list, because a
    repacked movie has no per-frame paths to slice. With no ``offsets``,
    registered centres are rounded once to preserve the legacy fixed-box result.
    With one row/column offset per frame, the raw-frame centre is
    ``corrected_centre + offset`` and fractional positions use bilinear weights
    over the four adjacent integer-centred box sums.
    """
    centres_float = np.asarray(centres, float).reshape(-1, 2)
    centres = np.floor(centres_float + 0.5).astype(int)
    half = mask_sz // 2
    slices = [(slice(r - half, r + half + 1), slice(c - half, c + half + 1))
              for r, c in centres]
    if not isinstance(paths, (list, tuple)):
        src = paths
        hi = len(src) if hi is None else min(hi, len(src))
        lo = max(0, lo)
        out = np.empty((max(hi - lo, 0), len(centres)), np.float64)
        moving = None if offsets is None else np.asarray(offsets, float).reshape(-1, 2)
        if moving is not None and len(moving) != len(out):
            raise ValueError(
                f"offset length {len(moving)} does not match frame count {len(out)}")
        if moving is not None and not np.all(
                moving_boxes_fit(centres_float, moving, src.spec.shape, mask_sz)):
            raise ValueError(
                "moving box leaves the image; remove edge particles or reduce mask_sz")
        for a in range(lo, hi, chunk):
            block = src.read_range(a, min(a + chunk, hi))
            dst = slice(a - lo, a - lo + len(block))
            if moving is None:
                for j, (rs, cs) in enumerate(slices):
                    out[dst, j] = block[:, rs, cs].sum(axis=(1, 2))
            else:
                out[dst] = _moving_block_sums(
                    block, centres_float, moving[dst], mask_sz)
            if progress and (a - lo) % progress < chunk:
                print(f"    frame {a - lo}/{hi - lo}", flush=True)
        return out

    out = np.empty((len(paths), len(centres)), np.float64)
    moving = None if offsets is None else np.asarray(offsets, float).reshape(-1, 2)
    if moving is not None and len(moving) != len(out):
        raise ValueError(
            f"offset length {len(moving)} does not match frame count {len(out)}")
    for i, p in enumerate(paths):
        f = sio.read_frame(p, spec)
        if moving is None:
            for j, (rs, cs) in enumerate(slices):
                out[i, j] = f[rs, cs].sum()
        else:
            out[i] = _moving_block_sums(
                f[None, :, :], centres_float, moving[i:i + 1], mask_sz)[0]
        if progress and i % progress == 0:
            print(f"    frame {i}/{len(paths)}", flush=True)
    return out


def insitu_correct_traces(traces: np.ndarray, before: int = 100, after: int = 100):
    """Subtract the local temporal mean from each trace, excluding the frame itself.

    Returns the corrected traces and the index of the first frame kept.
    """
    n = len(traces)
    if n <= before + after:
        raise ValueError(f"need more than {before + after} frames, got {n}")
    cum = np.concatenate([np.zeros((1, traces.shape[1])),
                          np.cumsum(traces, axis=0)], axis=0)
    idx = np.arange(before, n - after)
    win = cum[idx + after + 1] - cum[idx - before]
    bkg = (win - traces[idx]) / (before + after)
    return traces[idx] - bkg, before


def digitise(trace: np.ndarray, threshold: float, min_on: int = 1):
    """Split a trace into on/off runs at a fixed threshold.

    Returns (on_durations, off_durations, state) in frames. Runs touching either
    end of the trace are dropped -- they are truncated by the recording, not by
    the molecule, and would bias the mean low.
    """
    state = trace > threshold
    if state.all() or (~state).all():
        return np.empty(0, int), np.empty(0, int), state

    if min_on > 1:
        # Remove short interior on-runs in the state itself, then derive runs
        # once from the corrected state.  Mutating the run list while walking
        # it used to lose a neighbouring off-run and returned a stale state.
        edges = np.flatnonzero(np.diff(state.astype(np.int8))) + 1
        starts = np.concatenate([[0], edges])
        stops = np.concatenate([edges, [len(state)]])
        for i, (s, e) in enumerate(zip(starts, stops)):
            if state[s] and (e - s) < min_on and 0 < i < len(starts) - 1:
                state[s:e] = False

    edges = np.flatnonzero(np.diff(state.astype(np.int8))) + 1
    starts = np.concatenate([[0], edges])
    stops = np.concatenate([edges, [len(state)]])
    runs = [(s, e, state[s]) for s, e in zip(starts, stops)]

    interior = runs[1:-1]
    on = np.array([e - s for s, e, v in interior if v], int)
    off = np.array([e - s for s, e, v in interior if not v], int)
    return on, off, state


# --------------------------------------------------------------------- bursts
#
# Migrated out of step4_kinetics.py: these are the load-bearing kinetics
# functions and they had no test coverage there. They take plain arrays rather
# than the event matrix plus a column map, so a test can state a case in three
# lines instead of building a 21-column array.

BURST_FIELDS = ("frame_start", "n_frames", "x_nm", "y_nm", "intensity_sum",
                "first_pass", "n_pass")


def link_bursts(frames, x_nm, y_nm, intensity=None, delta_nm=100.0,
                passed=None):
    """Chain detections in consecutive frames into bursts.

    Two detections belong to the same burst when they are in adjacent frames and
    within ``delta_nm`` **per axis** -- ``max(|dx|, |dy|) < delta_nm``, strictly
    less. That is Chebyshev distance, not Euclidean: it reproduces resid_time.m's
    ``abs(dx) < Delta(1) && abs(dy) < Delta(2)``, and the two differ by up to
    sqrt(2) along a diagonal. (Particle assignment, further down, is Euclidean --
    that one follows s3_Pick_par_events.m's circular region.)

    A chain is matched against the position of its **first** detection, not its
    running position, which is again what resid_time.m does. A molecule that
    creeps across many frames can therefore break its chain even though every
    single step is small; the MATLAB has a commented-out attempt to relax that.

    ``passed`` is the per-detection filter mask. Linking runs over *every*
    fitted detection, and the mask only decides afterwards which bursts count.
    Filtering first would split one burst into two whenever a middle frame fails
    a shape cut -- measured on 1200 frames, that invented 145 spurious bursts
    and cut the >=2-frame fraction from 17.5% to 5.8%.

    Returns a dict of arrays, one entry per burst, keyed by BURST_FIELDS.
    """
    frames = np.asarray(frames)
    n = len(frames)
    if n == 0:
        return {f: np.empty(0, int if f in ("frame_start", "n_frames", "n_pass")
                            else bool if f == "first_pass" else float)
                for f in BURST_FIELDS}

    frames = frames.astype(np.int64)
    x = np.asarray(x_nm, float)
    y = np.asarray(y_nm, float)
    inten = (np.zeros(n) if intensity is None else np.asarray(intensity, float))
    ok = (np.ones(n, bool) if passed is None else np.asarray(passed, bool))

    # sort by (frame, x, y) so the greedy match below cannot depend on the order
    # the caller happened to supply -- with argsort on frame alone, two equally
    # distant candidates are resolved by input order
    order = np.lexsort((y, x, frames))
    frames, x, y, inten, ok = (frames[order], x[order], y[order],
                               inten[order], ok[order])

    bursts = []
    # open chain: [last_frame, n, x0, y0, intensity_sum, first_frame, n_pass,
    #              first_pass]
    open_chains = []
    # Sorted by frame, each frame is one contiguous run [lo, hi): finding it
    # with frames == f rescanned all n detections for every frame, and the
    # chains with no detection within delta -- nearly all of them on noise --
    # each paid for a full distance pass. One distance matrix per frame, and
    # the greedy pass below only for chains that have a candidate, gives the
    # identical result: same order, same arithmetic (rz50, 1.5 M detections,
    # 230 s -> 12 s).
    frame_values, starts = np.unique(frames, return_index=True)
    ends = np.append(starts[1:], n)
    for f, lo, hi in zip(frame_values.tolist(), starts.tolist(), ends.tolist()):
        xs, ys = x[lo:hi], y[lo:hi]
        used = np.zeros(hi - lo, bool)
        still_open, closed = [], []
        live = [ch for ch in open_chains if ch[0] == f - 1]
        if live:
            dist = np.maximum(
                np.abs(xs[None, :] - np.array([ch[2] for ch in live])[:, None]),
                np.abs(ys[None, :] - np.array([ch[3] for ch in live])[:, None]))
            near = (dist < delta_nm).any(axis=1).tolist()
        row = 0

        for ch in open_chains:
            if ch[0] != f - 1:                 # a gap always breaks the chain
                closed.append(ch)
                continue
            r, row = row, row + 1
            if not near[r]:                    # nothing within delta at all
                closed.append(ch)
                continue
            d = dist[r].copy()
            d[used] = np.inf                   # one detection joins one chain
            j = int(np.argmin(d))
            if d[j] < delta_nm:                # strictly less, as in MATLAB
                used[j] = True
                ch[0], ch[1] = f, ch[1] + 1
                ch[4] += inten[lo + j]
                ch[6] += int(ok[lo + j])
                still_open.append(ch)
            else:
                closed.append(ch)

        bursts.extend(closed)
        for j in np.flatnonzero(~used).tolist():
            k = lo + j
            still_open.append([f, 1, xs[j], ys[j], inten[k], f,
                               int(ok[k]), bool(ok[k])])
        open_chains = still_open
    bursts.extend(open_chains)

    if not bursts:
        return link_bursts([], [], [])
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


def assign_to_particles(x_nm, y_nm, centres_nm, radius_nm):
    """Index of the nearest particle centre within ``radius_nm``, else -1.

    Euclidean and inclusive of the boundary, following s3_Pick_par_events.m,
    which selects events inside a circle of ``par_radius``. Note this is a
    different metric from the per-axis rule used to link bursts -- both are
    faithful to their respective originals.
    """
    x, y = np.asarray(x_nm, float), np.asarray(y_nm, float)
    centres = np.asarray(centres_nm, float).reshape(-1, 2)
    if len(x) == 0 or len(centres) == 0:
        return np.full(len(x), -1, int)
    d = np.hypot(x[:, None] - centres[None, :, 0],
                 y[:, None] - centres[None, :, 1])
    near = np.argmin(d, axis=1)
    return np.where(d[np.arange(len(x)), near] <= radius_nm, near, -1)


def random_centres(n, shape, min_sep_px, rng, edge=8):
    """``n`` centres placed uniformly in the field, honouring ``min_sep_px``.

    The null model for spatial_enrichment(). It must be constrained exactly the
    way the real particle picker is constrained, or the comparison is rigged:
    pick_particles() refuses the outer ``edge`` rows/columns and enforces a
    minimum separation, so the random draw does too. Drop either constraint and
    the "random" points can sit where a real particle never could, which lowers
    the random hit rate and inflates the enrichment for free.

    Rejection sampling, capped: with the real numbers (a few hundred centres,
    512x512, min_sep 6) it converges immediately. If the field is too crowded to
    place them all, this returns what it managed and the caller must notice --
    silently returning fewer points would quietly change the null's density.
    """
    rows, cols = shape
    lo_r, hi_r = edge, rows - edge
    lo_c, hi_c = edge, cols - edge
    if hi_r <= lo_r or hi_c <= lo_c:
        return np.empty((0, 2), float)
    out = np.empty((n, 2), float)
    got = 0
    for _ in range(200 * max(n, 1)):
        if got >= n:
            break
        p = np.array([rng.uniform(lo_r, hi_r), rng.uniform(lo_c, hi_c)])
        if got and min_sep_px > 0:
            # Same per-axis rule as pick_particles' square maximum filter.
            if np.max(np.abs(out[:got] - p), axis=1).min() < min_sep_px:
                continue
        out[got] = p
        got += 1
    return out[:got]


def spatial_enrichment(x_nm, y_nm, centres_nm, radius_nm, shape, pixel_nm,
                       min_sep_px=6, edge=8, n_draws=200, seed=0, draws=None):
    """How much more often events land near a real particle than near a random one.

    Returns the observed hit fraction, the null distribution of that fraction
    over ``n_draws`` random placements, and their ratio.

    This is the judgement that separates "the control is weak catalysis" from
    "the control is non-specific false signal": a rate says how many events
    there were, this says whether they cared where the particles are.

    Two things it deliberately does *not* do:

    * **It does not randomise the events.** The events stay put and the centres
      move. The question is whether these particular centres are special, and
      moving the events instead would also destroy their own clustering, which
      is not what is being tested.
    * **It does not report a single draw.** One random placement is one sample
      of a noisy statistic; the spread across draws is what says whether an
      enrichment of 3x is meaningful. The 5th-95th percentile is returned.

    ``draws`` supplies the random placements instead of generating them --
    an (n_draws, n_centres, 2) array of centres in pixels. That exists so the
    MATLAB implementation can be compared to this one **exactly**: the two
    languages' generators produce different streams from the same seed, so
    without shared draws only a statistical comparison is possible, and a
    statistical comparison cannot tell a real divergence from sampling noise.
    """
    x, y = np.asarray(x_nm, float), np.asarray(y_nm, float)
    centres = np.asarray(centres_nm, float).reshape(-1, 2)
    n = len(centres)
    if len(x) == 0 or n == 0:
        return {"ok": False, "reason": "没有事件或没有颗粒", "n_events": len(x),
                "n_centres": n}

    observed = float((assign_to_particles(x, y, centres, radius_nm) >= 0).mean())

    rng = np.random.default_rng(seed)
    given = None if draws is None else np.asarray(draws, float)
    total = int(n_draws) if given is None else len(given)
    null = []
    short = 0
    for d in range(total):
        rc = (given[d] if given is not None
              else random_centres(n, shape, min_sep_px, rng, edge))
        if len(rc) < n:
            short += 1
        if len(rc) == 0:
            continue
        # (row, col) in pixels -> (x, y) in nm, the same convention step 4 uses
        rc_nm = rc[:, ::-1] * float(pixel_nm)
        null.append(float((assign_to_particles(x, y, rc_nm, radius_nm) >= 0).mean()))
    if not null:
        return {"ok": False, "reason": "随机对照无法布点", "n_events": len(x),
                "n_centres": n}

    null = np.asarray(null, float)
    med = float(np.median(null))
    randomization_p = float((1 + np.count_nonzero(null >= observed)) /
                            (len(null) + 1))
    return {
        "ok": True,
        "n_events": int(len(x)),
        "n_centres": int(n),
        "observed": observed,
        "null_median": med,
        "null_lo": float(np.percentile(null, 5)),
        "null_hi": float(np.percentile(null, 95)),
        "n_draws": int(len(null)),
        "draws_short": int(short),
        "randomization_p": randomization_p,
        # inf when the null never scores a hit -- a real outcome with a sparse
        # field, not something to paper over with a small epsilon
        "enrichment": (observed / med) if med > 0 else float("inf"),
        "enrichment_lo": (observed / float(np.percentile(null, 95)))
        if np.percentile(null, 95) > 0 else float("inf"),
        "enrichment_hi": (observed / float(np.percentile(null, 5)))
        if np.percentile(null, 5) > 0 else float("inf"),
    }


def burst_intervals(frame_start, n_frames, exp_time):
    """(tau_on, tau_off, start_to_start) in seconds for one particle's bursts.

    tau_off is measured from the end of one burst to the start of the next --
    ``next_start - (this_start + this_n)``. autocorr_tau_off.m subtracts the
    *next* burst's length instead, which is only equivalent if its frame column
    holds each burst's last frame; worth checking against their data.
    """
    fs = np.asarray(frame_start, np.int64)
    n = np.asarray(n_frames, np.int64)
    order = np.argsort(fs, kind="stable")
    fs, n = fs[order], n[order]
    tau_on = n * float(exp_time)
    if len(fs) < 2:
        return tau_on, np.empty(0), np.empty(0)
    tau_off = (fs[1:] - (fs[:-1] + n[:-1])) * float(exp_time)
    s2s = (fs[1:] - fs[:-1]) * float(exp_time)
    return tau_on, tau_off, s2s


def _pearson(x, y):
    """Pearson r, refusing an apparent correlation from fewer than 3 pairs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _pair_bootstrap(groups, statistic, n_boot, rng):
    """Bootstrap whole particle-pair groups, never their dependent events."""
    if not groups or n_boot <= 0:
        return np.empty(0)
    keys = tuple(groups)
    out = np.empty(int(n_boot))
    for i in range(len(out)):
        sample = [groups[keys[j]] for j in rng.integers(len(keys), size=len(keys))]
        out[i] = statistic(sample)
    return out


def interparticle_crosscorr(series, coordinates, time_bin_s=5.0,
                            max_dt_s=45.0, distance_bin=1.0,
                            shuffles=200, bootstrap=1000, seed=0,
                            min_events=20, frame_period_s=1.0):
    """Cross-correlate waiting times of distinct particles without pooling them.

    ``series`` holds each particle's real burst starts and the waits attached to
    every non-final burst.  A source burst is matched to the first later target
    burst that also has a following wait.  The temporal estimator pools those
    pairs only within a delay bin; the spatial estimator first obtains one value
    per *unordered* particle pair, then averages pair values in distance bins.
    """
    numeric = {"time_bin_s": time_bin_s, "max_dt_s": max_dt_s,
               "distance_bin": distance_bin, "frame_period_s": frame_period_s}
    if any(not np.isfinite(float(value)) or float(value) <= 0
           for value in numeric.values()):
        raise ValueError("correlation bin widths, delay, and frame period must be finite and positive")
    counts = {"min_events": min_events, "shuffles": shuffles, "bootstrap": bootstrap}
    if any(not np.isfinite(float(value)) or float(value) < 1
           or float(value) != int(float(value)) for value in counts.values()):
        raise ValueError("minimum events, shuffles, and bootstrap counts must be positive integers")
    min_events, shuffles, bootstrap = (int(min_events), int(shuffles), int(bootstrap))
    if (not np.isfinite(float(seed)) or float(seed) < 0
            or float(seed) != int(float(seed))):
        raise ValueError("random seed must be a non-negative integer")
    seed = int(seed)
    coords = np.asarray(coordinates, float).reshape(-1, 2)
    if not np.all(np.isfinite(coords)):
        raise ValueError("particle coordinates must be finite")
    clean = []
    for item in series:
        starts = np.asarray(item.get("starts", ()), float).ravel()
        waits = np.asarray(item.get("waits", ()), float).ravel()
        n = min(len(waits), max(len(starts) - 1, 0))
        starts, waits = starts[:n], waits[:n]
        keep = np.isfinite(starts) & np.isfinite(waits) & (waits >= 0)
        clean.append({"particle": int(item.get("particle", len(clean))),
                      "starts": starts[keep], "waits": waits[keep]})
    if len(clean) != len(coords):
        raise ValueError("one coordinate row is required for every particle series")
    sizes = np.array([len(item["waits"]) for item in clean], int)
    temporal_edges = np.arange(0., max_dt_s + time_bin_s, time_bin_s)
    if temporal_edges[-1] < max_dt_s:
        temporal_edges = np.append(temporal_edges, max_dt_s)
    n_time = len(temporal_edges) - 1
    all_distances = [float(np.hypot(*(coords[i] - coords[j])))
                     for i in range(len(coords)) for j in range(i + 1, len(coords))]
    max_distance = max(all_distances, default=0.)
    distance_edges = np.arange(0., max_distance + distance_bin, distance_bin)
    if len(distance_edges) < 2 or distance_edges[-1] <= max_distance:
        distance_edges = np.append(distance_edges, max_distance + distance_bin)
    n_distance = len(distance_edges) - 1
    if len(clean) < 3:
        return {"ok": False,
                "reason": ("只有两个或更少物理颗粒；至少三颗粒才能提供两个独立无序颗粒对"
                           "用于 pair bootstrap，增加帧数不能修复这个设计限制"),
                "n_particles": int(len(clean)),
                "n_eligible_particles": int(np.count_nonzero(sizes >= min_events)),
                "event_count_per_particle": sizes, "additional_frames": float("nan"),
                "rng_seed": seed, "shuffle_count": shuffles, "bootstrap_count": bootstrap,
                "temporal_edges": temporal_edges,
                "temporal_usable_pair_count": np.zeros(n_time, int),
                "temporal_event_pair_count": np.zeros(n_time, int),
                "distance_edges": distance_edges,
                "distance_usable_pair_count": np.zeros(n_distance, int),
                "distance_event_pair_count": np.zeros(n_distance, int)}
    eligible = np.flatnonzero(sizes >= min_events)
    cadence = [np.median(np.diff(item["starts"])) for item in clean
               if len(item["starts"]) > 1 and np.all(np.diff(item["starts"]) > 0)]
    ranked = np.argsort(sizes)[::-1]
    needed_particle_count = min(3, len(clean))
    candidates = ranked[:needed_particle_count]
    deficits = [max(min_events - int(sizes[index]), 0) for index in candidates]
    # Every particle is observed simultaneously: wait for the slowest of the
    # best sequences needed to reach three independent particles, not the
    # shortest already-eligible sequence.
    extra_events = max(deficits, default=0)
    extra_s = extra_events * (float(np.median(cadence)) if cadence else float(time_bin_s))
    base = {"ok": False, "reason": "", "n_particles": int(len(clean)),
            "n_eligible_particles": int(len(eligible)),
            "event_count_per_particle": sizes,
            "additional_frames": int(np.ceil(extra_s / frame_period_s)),
            "rng_seed": int(seed), "shuffle_count": shuffles,
            "bootstrap_count": bootstrap,
            "temporal_edges": temporal_edges,
            "temporal_usable_pair_count": np.zeros(n_time, int),
            "temporal_event_pair_count": np.zeros(n_time, int),
            "distance_edges": distance_edges,
            "distance_usable_pair_count": np.zeros(n_distance, int),
            "distance_event_pair_count": np.zeros(n_distance, int)}
    if len(eligible) < 2:
        base["reason"] = (f"只有 {len(eligible)} 个颗粒有至少 {min_events} 个等待时间；"
                          "无法组成任何颗粒对")
        return base
    records = []
    for src in eligible:
        for dst in eligible:
            if src == dst:
                continue
            a, b = clean[src], clean[dst]
            target = np.searchsorted(b["starts"], a["starts"], side="right")
            valid = target < len(b["starts"])
            source_index = np.flatnonzero(valid)
            target_index = target[valid]
            dt = b["starts"][target_index] - a["starts"][source_index]
            valid = (dt > 0) & (dt <= max_dt_s)
            for si, ti, delay in zip(source_index[valid], target_index[valid], dt[valid]):
                records.append((int(src), int(dst), int(si), int(ti), float(delay)))
    if not records:
        base["reason"] = ("没有两个颗粒之间落在设定延迟窗口内的 burst 配对；"
                          "无法仅按帧数估计何时会获得时间窗支持")
        base["additional_frames"] = float("nan")
        return base

    time_groups = [{} for _ in range(n_time)]
    pair_groups = {}
    for src, dst, si, ti, dt in records:
        bi = min(int(dt / time_bin_s), n_time - 1)
        pair = tuple(sorted((src, dst)))
        time_groups[bi].setdefault(pair, []).append((src, dst, si, ti))
        pair_groups.setdefault(pair, []).append((src, dst, si, ti))

    def event_corr(groups, waits):
        values = [entry for group in groups for entry in group]
        return _pearson([waits[s][i] for s, _, i, _ in values],
                        [waits[d][j] for _, d, _, j in values])

    waits = [item["waits"] for item in clean]
    temporal_count = np.array([sum(len(v) for v in group.values())
                               for group in time_groups], int)
    temporal_pair_count = np.array([len(group) for group in time_groups], int)
    temporal_corr = np.array([event_corr(list(group.values()), waits)
                              for group in time_groups])

    distances = {pair: float(np.hypot(*(coords[pair[0]] - coords[pair[1]])))
                 for pair in pair_groups}
    pair_keys = sorted(pair_groups)
    pair_corr = np.array([event_corr([pair_groups[key]], waits) for key in pair_keys])
    pair_distance = np.array([distances[key] for key in pair_keys])
    distance_groups = [{} for _ in range(n_distance)]
    for key, corr, distance in zip(pair_keys, pair_corr, pair_distance):
        bi = min(int(distance / distance_bin), n_distance - 1)
        if np.isfinite(corr):
            distance_groups[bi][key] = corr
    distance_pair_count = np.array([len(group) for group in distance_groups], int)
    distance_event_count = np.array([sum(len(pair_groups[key]) for key in group)
                                     for group in distance_groups], int)
    distance_corr = np.array([np.mean(list(group.values())) if len(group) >= 2 else np.nan
                              for group in distance_groups])

    rng = np.random.default_rng(seed)
    temporal_null = np.full((int(shuffles), n_time), np.nan)
    distance_null = np.full((int(shuffles), n_distance), np.nan)
    for draw in range(int(shuffles)):
        shuffled = [rng.permutation(item["waits"]) for item in clean]
        for bi, group in enumerate(time_groups):
            temporal_null[draw, bi] = event_corr(list(group.values()), shuffled)
        shuffled_pair_corr = {key: event_corr([events], shuffled)
                              for key, events in pair_groups.items()}
        for bi, group in enumerate(distance_groups):
            values = [shuffled_pair_corr[key] for key in group
                      if np.isfinite(shuffled_pair_corr[key])]
            if len(values) >= 2:
                distance_null[draw, bi] = float(np.mean(values))

    temporal_ci_lo, temporal_ci_hi = np.full(n_time, np.nan), np.full(n_time, np.nan)
    for bi, group in enumerate(time_groups):
        if len(group) < 2:
            continue
        draws = _pair_bootstrap(group, lambda groups: event_corr(groups, waits), bootstrap, rng)
        draws = draws[np.isfinite(draws)]
        if len(draws):
            temporal_ci_lo[bi], temporal_ci_hi[bi] = np.percentile(draws, [2.5, 97.5])
    distance_ci_lo, distance_ci_hi = np.full(n_distance, np.nan), np.full(n_distance, np.nan)
    for bi, group in enumerate(distance_groups):
        if len(group) < 2:
            continue
        draws = _pair_bootstrap(group, lambda groups: float(np.mean(groups)), bootstrap, rng)
        draws = draws[np.isfinite(draws)]
        if len(draws):
            distance_ci_lo[bi], distance_ci_hi[bi] = np.percentile(draws, [2.5, 97.5])

    temporal_ok = bool(np.any((temporal_pair_count >= 2) & np.isfinite(temporal_corr)))
    distance_ok = bool(np.isfinite(distance_corr).any())
    supported = len(eligible) >= 3 and temporal_ok and distance_ok
    if supported:
        reason, additional_frames = "", base["additional_frames"]
    elif len(eligible) < 3:
        reason, additional_frames = (
            f"只有 {len(eligible)} 个颗粒有至少 {min_events} 个等待时间；"
            "至少需要三颗粒（两个独立无序颗粒对）才能进行非退化 pair bootstrap",
            base["additional_frames"])
    elif not temporal_ok:
        reason, additional_frames = ("时间延迟分箱缺少至少两个独立无序颗粒对；"
                                     "无法仅按帧数估计何时会落入同一延迟分箱", float("nan"))
    else:
        reason, additional_frames = ("距离分箱缺少至少两个独立、非退化无序颗粒对；"
                                     "无法仅按帧数改变固定颗粒间距或估计支持", float("nan"))
    base.update({"ok": supported, "reason": reason,
                 "additional_frames": additional_frames,
                 "temporal_count": temporal_count,
                 "temporal_pair_count": temporal_pair_count,
                 "temporal_usable_pair_count": temporal_pair_count,
                 "temporal_event_pair_count": temporal_count,
                 "temporal_corr": temporal_corr,
                 "temporal_null": temporal_null,
                 "temporal_ci_lo": temporal_ci_lo,
                 "temporal_ci_hi": temporal_ci_hi,
                 "pair_distance": pair_distance,
                 "pair_corr": pair_corr,
                 "distance_pair_count": distance_pair_count,
                 "distance_event_count": distance_event_count,
                 "distance_usable_pair_count": distance_pair_count,
                 "distance_event_pair_count": distance_event_count,
                 "distance_corr": distance_corr,
                 "distance_null": distance_null,
                 "distance_ci_lo": distance_ci_lo,
                 "distance_ci_hi": distance_ci_hi})
    return base


def burst_rate(n_bursts: int, duration_s: float) -> float:
    """Turnover rate from linked localisation events -- the reported metric.

    Deliberately named apart from trace_rate() below: the two measure different
    things and must never be compared or substituted for one another.
    """
    return n_bursts / duration_s if duration_s > 0 else float("nan")


def trace_rate(n_on_runs: int, duration_s: float) -> float:
    """Turnover rate from thresholding an intensity trace -- quality control only.

    Not the reported metric and not an input to the Langmuir fit. It exists so a
    systematic divergence from burst_rate can flag a problem in the filter chain.
    """
    return n_on_runs / duration_s if duration_s > 0 else float("nan")


def dwell_tau(n_frames, exp_time, detection="overlap"):
    """Characteristic residence time from frame counts, discretisation removed.

    A burst occupies at least one frame even if the molecule was on for a
    microsecond, so ``mean(n_frames) * exp_time`` has a hard floor at one
    exposure. That floor is an artefact of counting frames, not a measurement,
    and it dominates whenever tau is comparable to the exposure -- which is
    exactly this data's regime.

    For an exponential residence time starting at a uniformly random phase
    within a frame, the mean frame count is exactly ``1 + tau/exp_time`` when a
    burst is detected in every frame it overlaps at all. Inverting that:

        tau = (mean(n_frames) - 1) * exp_time

    Verified against simulation to within 0.4% over tau from 5 ms to 300 ms at
    the synthetic frame period test_kinetics.py uses. That period is arbitrary
    -- the correction depends only on the ratio tau/exp_time -- so the test is
    not restated when the instrument's exposure changes.

    ``detection`` picks the offset. "overlap" assumes any overlap is detected,
    which underestimates tau; "half" assumes a frame counts only if the molecule
    was on for more than half of it, which overestimates it. The truth lies
    between, so report both as a bracket rather than a single number when
    tau is close to the exposure.
    """
    n = np.asarray(n_frames, float)
    if len(n) == 0:
        return float("nan")
    offset = 1.0 if detection == "overlap" else 0.5
    return max((n.mean() - offset) * float(exp_time), 0.0)


def dwell_tau_bracket(n_frames, exp_time):
    """(low, high) for the residence time, spanning the two detection models."""
    return (dwell_tau(n_frames, exp_time, "overlap"),
            dwell_tau(n_frames, exp_time, "half"))


def waiting_autocorr(tau: np.ndarray, max_lag: int = None):
    """The group's waiting-time autocorrelation C(m).

    C(m) = [n_m*A - B^2] / [n_m*C - B^2] over the truncated window, with
    A = sum tau_j*tau_{j+m}, B = sum tau_j, C = sum tau_j^2, n_m = N - m.
    C(0) = 1 by construction. Deliberately not numpy.correlate -- the
    normalisation differs.
    """
    t = np.asarray(tau, float)
    n = len(t)
    if n < 3:
        return np.empty((0, 2))
    top = n - 1 if max_lag is None else min(max_lag + 1, n - 1)
    out = np.empty((top, 2))
    for m in range(top):
        nm = n - m
        a = float(np.dot(t[:nm], t[m:m + nm]))
        b = float(t[:nm].sum())
        c = float(np.dot(t[:nm], t[:nm]))
        den = nm * c - b * b
        out[m] = (m, (nm * a - b * b) / den if den != 0 else np.nan)
    return out


def choose_threshold(trace: np.ndarray, candidates, min_events: int = 12,
                     max_lag: int = 30):
    """Pick the on/off threshold objectively, replacing the manual step.

    The lab tunes the threshold by eye until the waiting-time autocorrelation
    decays smoothly. This scores each candidate the same way -- how well C(m)
    follows a single exponential -- and returns the best.
    """
    best = None
    for th in candidates:
        on, off, _ = digitise(trace, th)
        if len(off) < min_events or len(on) < min_events:
            continue
        cm = waiting_autocorr(off, max_lag)
        if len(cm) < 5:
            continue
        m, c = cm[1:, 0], cm[1:, 1]
        ok = np.isfinite(c) & (c > 1e-3)
        if ok.sum() < 4:
            continue
        # a single exponential is a straight line in log space
        coef = np.polyfit(m[ok], np.log(c[ok]), 1)
        if coef[0] >= 0:                    # must actually decay
            continue
        pred = np.polyval(coef, m[ok])
        resid = np.log(c[ok]) - pred
        ss_tot = np.sum((np.log(c[ok]) - np.log(c[ok]).mean()) ** 2)
        score = 1 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else -np.inf
        if best is None or score > best["score"]:
            best = {"threshold": th, "score": score, "decay_lag": -1 / coef[0],
                    "n_on": len(on), "n_off": len(off),
                    "mean_on": on.mean(), "mean_off": off.mean()}
    return best


def exponential_fit(durations: np.ndarray, exp_time: float, n_bins: int = 30):
    """Fit a single exponential to a dwell-time histogram.

    Returns the fitted time constant in seconds and the histogram used, so the
    fit can be judged against the raw distribution rather than trusted blind.
    """
    d = np.asarray(durations, float) * exp_time
    if len(d) < 10:
        return None
    hi = np.percentile(d, 99)
    counts, edges = np.histogram(d, bins=n_bins, range=(0, max(hi, exp_time * 2)))
    centres = 0.5 * (edges[1:] + edges[:-1])
    ok = counts > 0
    if ok.sum() < 4:
        return None
    coef = np.polyfit(centres[ok], np.log(counts[ok]), 1)
    tau = -1 / coef[0] if coef[0] < 0 else np.nan
    return {"tau": tau, "mean": d.mean(), "median": np.median(d),
            "n": len(d), "centres": centres, "counts": counts}


def exponential_test(waits, alpha: float = 0.05, n_boot: int = 2000, seed=0):
    """Is this waiting-time sample a single exponential, and with what tau?

    Two things the histogram fit above cannot give:

    * **tau by maximum likelihood, which for an exponential is just the sample
      mean.** No binning, no log-transform, no fit. ``exponential_fit`` regresses
      log(counts) on bin centre with equal weights, which treats a bin holding
      2 events as being as informative as one holding 200; the histogram is
      worth drawing, but it is not worth estimating from. The interval is exact:
      2*n*mean/tau is chi-square with 2n degrees of freedom.
    * **whether "exponential" is even the right shape.** For an exponential the
      coefficient of variation is exactly 1, whatever tau is. CV > 1 means the
      sample mixes several rates; CV < 1 means something delays the next event
      after the last. Either way a single tau stops describing the process, and
      that is the interesting result, not a nuisance.

    Interpreting CV needs care about *whose* rates are mixed. Pooling waiting
    times from particles with different turnover rates inflates CV even when
    every particle is individually memoryless -- so the caller should compare
    this on one particle against the pooled sample and read the difference as
    heterogeneity between particles rather than memory within one.
    """
    from scipy import stats          # imported lazily, as elsewhere here

    w = np.asarray(waits, float)
    w = w[np.isfinite(w) & (w > 0)]
    n = len(w)
    if n < 10:
        return None
    mean = float(w.mean())
    lo = 2 * n * mean / stats.chi2.ppf(1 - alpha / 2, 2 * n)
    hi = 2 * n * mean / stats.chi2.ppf(alpha / 2, 2 * n)
    cv = float(w.std(ddof=1) / mean) if mean > 0 else np.nan

    # CV's own sampling distribution under "it really is exponential", by
    # parametric bootstrap: at n = 20 the null CV scatters over roughly
    # 0.6 - 1.3, so calling 1.2 a deviation would be reading noise
    rng = np.random.default_rng(seed)
    null = rng.exponential(mean, size=(n_boot, n))
    null_cv = null.std(axis=1, ddof=1) / null.mean(axis=1)
    q_lo, q_hi = np.percentile(null_cv, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    single = bool(q_lo <= cv <= q_hi)
    return {"tau": mean, "tau_ci": (float(lo), float(hi)), "n": n,
            "cv": cv, "cv_null": (float(q_lo), float(q_hi)),
            "single_exponential": single,
            "shape": ("单指数" if single else
                      ("多个速率混合" if cv > q_hi else "有不应期/多步过程"))}
