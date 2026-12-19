"""Correctness checks for the parts of the port that are easy to get subtly wrong.

Run with:  python test_core.py
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
import safi_io as sio
import safi_detect as sd
import safi_store as store
import safi_traj as st

rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


# --- in-situ background matches a literal translation of insitu_bkgsub.m -----
stack = rng.normal(1000, 50, (260, 9, 9)).astype(np.float32)
stack[130, 4, 4] += 5000
corr, first = sio.insitu_background(stack, 100, 100)
ref = np.empty_like(corr)
for n, i in enumerate(range(100, len(stack) - 100)):
    b = (stack[i - 100:i].sum(0) + stack[i + 1:i + 101].sum(0)) / 200.0
    ref[n] = stack[i] - b
check("insitu_background == literal MATLAB loop",
      np.abs(corr - ref).max() < 1e-2, f"max diff {np.abs(corr - ref).max():.2e}")
check("output length == n - (before + after)", len(corr) == len(stack) - 200)
check("a burst is not subtracted away by its own background",
      corr[30, 4, 4] > 4900, f"{corr[30, 4, 4]:.0f} of 5000")

# --- the 1-D trace shortcut equals the full 2-D computation ------------------
box = np.array([[f.sum()] for f in stack])
tr, _ = st.insitu_correct_traces(box, 100, 100)
check("trace box-sum == image box-sum",
      np.abs(tr[:, 0] - np.array([c.sum() for c in corr])).max() < 1.0)

# --- threshold uses the low 90%, so bright pixels cannot inflate it ----------
flat = rng.normal(0, 1, (128, 128))
t_clean, mu, sd_ = sd.global_threshold(flat, 6)
spiked = flat.copy()
spiked[rng.integers(0, 128, 300), rng.integers(0, 128, 300)] = 500
t_spiked, _, _ = sd.global_threshold(spiked, 6)
check("threshold robust to bright outliers",
      abs(t_spiked - t_clean) / abs(t_clean) < 0.05,
      f"{t_clean:.3f} -> {t_spiked:.3f}")

# --- a synthetic Gaussian is recovered at the right place and width ----------
img = rng.normal(0, 3, (64, 64))
yy, xx = np.mgrid[0:64, 0:64]
true_sx, true_sy, x0, y0 = 1.3, 1.1, 31.4, 27.6
img += 300 * np.exp(-0.5 * (((xx - x0) / true_sx) ** 2 + ((yy - y0) / true_sy) ** 2))
fit = sd.fit_spot(img, 28, 31, 13, 1.0)
check("Gaussian fit recovers position",
      fit is not None and abs(fit["col"] - x0) < 0.1 and abs(fit["row"] - y0) < 0.1,
      f"({fit['col']:.2f}, {fit['row']:.2f}) vs ({x0}, {y0})")
check("Gaussian fit recovers width",
      abs(fit["sigma_x_px"] - true_sx) < 0.1 and abs(fit["sigma_y_px"] - true_sy) < 0.1,
      f"({fit['sigma_x_px']:.2f}, {fit['sigma_y_px']:.2f}) vs ({true_sx}, {true_sy})")

# --- waiting-time autocorrelation -------------------------------------------
t = rng.exponential(2.0, 400)
cm = st.waiting_autocorr(t, 20)
check("C(0) == 1 by construction", abs(cm[0, 1] - 1) < 1e-9)
check("uncorrelated waiting times give C(1) ~ 0", abs(cm[1, 1]) < 0.15,
      f"C(1)={cm[1, 1]:.3f}")
u = t.copy()
for i in range(1, len(u)):
    u[i] = 0.7 * u[i - 1] + 0.3 * u[i]
check("AR(0.7) series gives a clearly positive C(1)",
      st.waiting_autocorr(u, 5)[1, 1] > 0.4,
      f"C(1)={st.waiting_autocorr(u, 5)[1, 1]:.3f}")

# --- digitise drops only the boundary-truncated runs -------------------------
sig = np.zeros(200)
sig[20:25] = sig[60:63] = sig[100:110] = 10
on, off, _ = st.digitise(sig, 5)
check("interior on-runs kept, in order", list(on) == [5, 3, 10], f"got {list(on)}")
sig2 = np.zeros(100)
sig2[:10] = 10           # on-run truncated by the start of the recording
sig2[40:45] = 10
on2, _, _ = st.digitise(sig2, 5)
check("run touching the recording edge is dropped", list(on2) == [5], f"got {list(on2)}")

# Removing a short on flicker must merge its two neighbouring off runs.  The
# old in-place list mutation dropped one neighbour and returned a stale state.
flicker = np.array([0, 0, 10, 10, 0, 10, 0, 0, 10, 10, 0], float)
on3, off3, state3 = st.digitise(flicker, 5, min_on=2)
check("min_on removes a short interior flicker without losing neighbouring runs",
      list(on3) == [2, 2] and list(off3) == [4],
      f"on={list(on3)}, off={list(off3)}")
check("digitise returns the post-min_on state",
      not state3[5] and state3[2] and state3[8])

# --- numeric frame ordering survives the unpadded final filename ------------
names = ["t000001.tif", "t000002.tif", "t011595.tif", "t11596.tif"]
key = lambda n: int(sio._NUM.search(n).group(1))
check("frames sort numerically, not lexicographically",
      [key(n) for n in sorted(names, key=key)] == [1, 2, 11595, 11596])

# --- short dataset names may point at nested acquisition folders -------------
mapped = {"src": r"E:\SAFI\data\pttio2",
          "dataset_paths": (r"PBS=E:\SAFI\data\pttio2\PBS\PBS;"
                            r"10nM=E:\SAFI\data\pttio2\10nmRZ\10nM001")}
check("dataset path mapping keeps a short scientific name",
      store.dataset_path("PBS", mapped) == r"E:\SAFI\data\pttio2\PBS\PBS")
check("an unmapped dataset still resolves below src",
      store.dataset_path("50nM", mapped) == r"E:\SAFI\data\pttio2\50nM")
try:
    store.dataset_path("PBS", {"src": r"E:\data",
                               "dataset_paths": "PBS-without-equals"})
except ValueError:
    bad_mapping_rejected = True
else:
    bad_mapping_rejected = False
check("malformed dataset path mapping is rejected", bad_mapping_rejected)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("all checks passed")
