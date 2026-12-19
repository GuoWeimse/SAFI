"""Batch 5: step 4's two edge cases -- an empty catalogue, and the column names.

Both are cases where the code produced a wrong answer or no answer at all for a
scientifically ordinary input:

  * a control movie with no surviving burst is the outcome the control exists to
    produce, and step 4 used to raise ValueError on it (``dwell.max()`` over an
    empty array), reporting the cleanest possible negative control as a crash
  * with the illumination correction on, ``per_particle`` gains two columns but
    the saved ``per_particle_columns`` stopped at five, so whoever read the table
    back would label ``burst_rate_raw`` as something else entirely

``analyse`` is driven directly with a stubbed store so neither case needs a real
movie: the point is the arithmetic and the bookkeeping, not the IO.
"""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
os.chdir(CODE)
import safi_config as cfg          # noqa: E402
import safi_detect as sd           # noqa: E402

r = []


def ck(n, ok, note=""):
    r.append((n, bool(ok), note))


class FakeNpz(dict):
    """Enough of an npz to satisfy ``with store.load(...) as z: z[key]``."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


saved = {}


def make_catalogue(n_events, n_frames=2000, size=512):
    """A step-3 style catalogue with ``n_events`` detections in one hot spot."""
    ev = np.zeros((n_events, len(sd.COL) + 12))
    density = np.zeros((size, size))
    if n_events:
        # the events must land on the density peak in nm, or every burst is
        # unassigned and the per-particle table comes out empty -- which would
        # make the column-count checks below pass for the wrong reason
        row = col = 100
        ev[:, sd.COL["frame"]] = np.arange(n_events) * 3      # gaps -> separate
        ev[:, sd.COL["x_nm"]] = col * sd.PIXEL_NM
        ev[:, sd.COL["y_nm"]] = row * sd.PIXEL_NM
        ev[:, sd.COL["intensity"]] = 500.0
        density[row, col] = n_events
    return FakeNpz(density=density, frames=n_frames, events_fitted=ev,
                   filter_pass=np.ones(n_events, bool))


def install(step4, catalogue, laser_rel=None):
    """Point step 4's store calls at in-memory objects."""
    step4.store.movie_id = lambda ds, *a, **k: {"kind": "fake", "n_frames": 1}

    def fake_load(step, stem, **kw):
        if step == "step1":
            return FakeNpz(laser_rel=laser_rel), "x"
        return catalogue, "x"

    def fake_save(step, stem, arrays, **kw):
        saved[stem] = (arrays, kw)
        return os.path.join("nowhere", stem + ".npz")

    step4.store.load = fake_load
    step4.store.save = fake_save


TABLE = {"centres": None, "ids": None, "registration": {}, "hash": "pm",
         "source": "auto", "draft": None}

# --- 1. an empty catalogue is a result, not a crash -----------------------
import step4_kinetics as s4         # noqa: E402

# A shared table without this dataset's measured registration must never fall
# back to zero: that would assign bursts to the wrong physical coordinates.
install(s4, make_catalogue(1))
missing_reg = {"centres": np.array([[100.0, 100.0]]),
               "ids": np.array([17]),
               "registration": {"reference": [0.0, 0.0, 1.0]},
               "hash": "pm", "source": "step5", "draft": "draft"}
try:
    s4.analyse("unregistered", missing_reg)
except s4.store.MissingProduct as e:
    ck("共用主表缺少本浓度配准时停止", "unregistered" in str(e))
else:
    ck("共用主表缺少本浓度配准时停止", False)

install(s4, make_catalogue(0))
try:
    res = s4.analyse("ctrl_empty", TABLE)
    crashed = None
except Exception as e:                                  # noqa: BLE001
    res, crashed = None, f"{type(e).__name__}: {e}"
ck("空事件目录不再抛异常", crashed is None, crashed or "")
if res is not None:
    ck("空目录仍写出产物", "bursts_ctrl_empty_th7" in saved
       or any("ctrl_empty" in k for k in saved))
    arrs = saved[next(k for k in saved if "ctrl_empty" in k)][0]
    ck("空产物的 burst 表长度为 0", len(arrs["bursts"]) == 0)
    ck("空产物的 per_particle 长度为 0", len(arrs["per_particle"]) == 0)
    ck("空产物的 per_particle 仍是 5 列",
       arrs["per_particle"].shape[1] == 5, str(arrs["per_particle"].shape))
    ck("空产物仍保存逐颗粒 burst 计数（含零）",
       len(arrs["burst_count_all"]) == len(arrs["particle_ids"])
       and np.all(arrs["burst_count_all"] == 0))

# --- 2. column names follow the table's real width ------------------------
saved.clear()
install(s4, make_catalogue(400))
was = cfg.DEFAULTS["use_illum_norm"]

cfg.DEFAULTS["use_illum_norm"] = False
os.environ.pop("SAFI_CONFIG", None)
cfg._CACHE = None if hasattr(cfg, "_CACHE") else None
s4.analyse("plain", TABLE)
arrs = saved[next(k for k in saved if "plain" in k)][0]
ck("不归一时列名与列数一致",
   len(arrs["per_particle_columns"]) == arrs["per_particle"].shape[1],
   f"{len(arrs['per_particle_columns'])} 名 vs "
   f"{arrs['per_particle'].shape[1]} 列")
ck("所有颗粒都有与编号对齐的 burst_count_all",
   len(arrs["burst_count_all"]) == len(arrs["particle_ids"])
   and int(arrs["burst_count_all"].sum()) == 400)

cfg.DEFAULTS["use_illum_norm"] = was

# a laser map that is bright everywhere, so no particle is dropped for being dim
rel = np.ones((512, 512))
saved.clear()
install(s4, make_catalogue(400), laser_rel=rel)
_get = cfg.get
cfg.get = lambda k, *a, **kw: True if k == "use_illum_norm" else _get(k, *a, **kw)
try:
    s4.analyse("normed", TABLE)
    arrs = saved[next(k for k in saved if "normed" in k)][0]
    pp, cols = arrs["per_particle"], list(arrs["per_particle_columns"])
    ck("归一后列名与列数一致", len(cols) == pp.shape[1],
       f"{len(cols)} 名 vs {pp.shape[1]} 列")
    ck("归一后多出的两列名字正确",
       cols[-2:] == ["burst_rate_raw", "illum_factor"], str(cols[-2:]))
    ck("保存时传给 store 的 columns 与数组同宽",
       saved[next(k for k in saved if "normed" in k)][1]["columns"] == cols)
finally:
    cfg.get = _get

# --- 3. each dataset counts at its own exposure (D-052) -------------------
# The same catalogue twice: once as a movie recorded at 100 ms, once as one
# with no record of its own, which falls back to the panel's 50 ms.
saved.clear()
install(s4, make_catalogue(400))
cfg.get = lambda k, *a, **kw: ("slow=0.1" if k == "dataset_exp_time"
                               else _get(k, *a, **kw))
try:
    s4.analyse("slow", TABLE)
    s4.analyse("panel", TABLE)
    slow = saved[next(k for k in saved if "slow" in k)][0]
    panel = saved[next(k for k in saved if "panel" in k)][0]
    ck("100 ms 的影片按 100 ms 算时长",
       float(slow["duration"]) == 2000 * 0.1, str(slow["duration"]))
    ck("没有记录的按面板的曝光",
       float(panel["duration"]) == 2000 * cfg.DEFAULTS["exp_time"], str(panel["duration"]))
    ck("同样的 burst 次数：100 ms 的速率是 50 ms 的一半",
       np.array_equal(slow["burst_count_all"], panel["burst_count_all"])
       and np.allclose(np.asarray(slow["burst_rate_all"]) * 2,
                       np.asarray(panel["burst_rate_all"])))
finally:
    cfg.get = _get

bad = 0
for n, ok, note in r:
    print(f"  {'ok  ' if ok else 'FAIL'} {n}" + (f"   {note}" if note else ""))
    bad += (not ok)
print(f"\n{len(r)-bad}/{len(r)} passed")
sys.exit(1 if bad else 0)
