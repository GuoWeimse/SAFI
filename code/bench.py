"""Where does the time actually go?

Splits the per-frame cost into disk read, band-pass, threshold, peak finding and
Gaussian fitting, so speed-up effort lands on whatever actually dominates.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_io as sio
import safi_detect as sd
import safi_fit as sf

SRC = r"E:\SAFI\data\high_Conc.Pd\100nmRZ"
N = 200
K = 7


def timeit(fn, n=1):
    t0 = time.perf_counter()
    out = fn()
    return (time.perf_counter() - t0) / n, out


def main():
    paths = sio.list_frames(SRC)
    spec = sio.probe(paths[0])
    sel = paths[3000:3000 + N + 200]

    # --- cold-ish read: how fast does the disk deliver frames ---
    dt_read, stack = timeit(lambda: sio.read_stack(sel, spec))
    mb = sum(os.path.getsize(p) for p in sel) / 1048576
    print(f"disk read       {dt_read*1000/len(sel):7.2f} ms/frame   "
          f"({mb/dt_read:6.0f} MB/s over {mb:.0f} MB, {len(sel)} files)")

    dt_bkg, (corrected, _) = timeit(lambda: sio.insitu_background(stack, 100, 100))
    print(f"bkg subtraction {dt_bkg*1000/len(corrected):7.2f} ms/frame")

    frames = corrected[:N]

    dt_bp, _ = timeit(lambda: [sd.bandpass(f) for f in frames], N)
    print(f"band-pass       {dt_bp*1000:7.2f} ms/frame")

    pre = [sd.bandpass(f) for f in frames]
    dt_th, _ = timeit(lambda: [sd.global_threshold(d, K) for d, _ in pre], N)
    print(f"threshold       {dt_th*1000:7.2f} ms/frame")

    ths = [sd.global_threshold(d, K)[0] for d, _ in pre]
    dt_pk, peaks = timeit(
        lambda: [sd.candidate_peaks(d, t) for (d, _), t in zip(pre, ths)], N)
    print(f"peak finding    {dt_pk*1000:7.2f} ms/frame")

    npk = sum(len(p) for p in peaks)
    half = 6

    def fit_all():
        for (d, fitim), pk in zip(pre, peaks):
            if len(pk) == 0:
                continue
            w = np.stack([fitim[r-half:r+half+1, c-half:c+half+1] for r, c in pk])
            sf.fit_batch(w, pk, 13)
    dt_fit, _ = timeit(fit_all, N)
    print(f"gaussian fit    {dt_fit*1000:7.2f} ms/frame   "
          f"({npk} spots total, {npk/N:.1f}/frame, "
          f"{dt_fit*1e6/max(npk,1):.0f} us/spot)")

    total = dt_read/len(sel)*1000 + dt_bkg*1000/len(corrected) + \
        (dt_bp + dt_th + dt_pk + dt_fit) * 1000
    print(f"\n{'total':<15} {total:7.2f} ms/frame  (single core)")
    parts = [("disk read", dt_read/len(sel)*1000), ("bkg sub", dt_bkg*1000/len(corrected)),
             ("band-pass", dt_bp*1000), ("threshold", dt_th*1000),
             ("peak find", dt_pk*1000), ("fit", dt_fit*1000)]
    for name, v in sorted(parts, key=lambda x: -x[1]):
        print(f"  {name:<13} {v:6.2f} ms  {100*v/total:5.1f}%")

    print(f"\n11 200 frames, 1 core:  {total*11200/1000/60:.1f} min")
    print(f"11 200 frames, 6 cores: {total*11200/1000/60/6:.1f} min (ideal scaling)")


if __name__ == "__main__":
    main()
