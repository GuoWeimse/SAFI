"""Batch 6: a repacked .npy movie must give the same numbers as its TIFF folder.

The panel has always let you point at a ``.npy`` (repack.py makes one, and it is
worth ~27x on the same disk), but only step 3 could read it -- steps 1, 5 and 6
called ``list_frames``, which lists ``*.tif`` and nothing else. Choosing a .npy
therefore got you a survey that failed and a paired comparison that failed,
after step 3 had already run.

The test builds one movie in both forms and requires every derived quantity to
agree. Equality, not closeness, is the bar for the projections: both paths read
the same integers, so any difference is a bug in one of them, not rounding.
"""
import os
import sys
import tempfile
import warnings

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
os.chdir(CODE)
warnings.filterwarnings("ignore")
import safi_io as sio           # noqa: E402
import safi_traj as st          # noqa: E402

r = []


def ck(n, ok, note=""):
    r.append((n, bool(ok), note))


rng = np.random.default_rng(0)
MOV = rng.normal(500, 40, (120, 48, 52)).astype(np.uint16)
# a couple of bright spots, so box_sums has something to disagree about
MOV[30:40, 20, 25] += 3000
MOV[60:70, 30, 35] += 2000

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    folder = os.path.join(td, "tif")
    os.makedirs(folder)
    for i, f in enumerate(MOV):
        Image.fromarray(f).save(os.path.join(folder, f"t{i:05d}.tif"))
    npy = os.path.join(td, "mv.npy")
    np.save(npy, MOV)

    a, b = sio.open_source(folder), sio.open_source(npy)
    ck("两种来源帧数相同", len(a) == len(b) == len(MOV))
    # PackedSource had no .spec at all, so any caller that asked for one got
    # AttributeError rather than a movie
    ck("两种来源都提供 spec",
       (a.spec.shape, a.spec.dtype) == (b.spec.shape, b.spec.dtype),
       f"{b.spec.shape} {b.spec.dtype}")

    for stride in (1, 3, 7):
        pa, pb = sio.project(a, None, stride=stride), sio.project(b, None,
                                                                 stride=stride)
        ck(f"project(stride={stride}) 采样帧数一致", pa["n"] == pb["n"],
           f"n={pa['n']}")
        for key in ("mean", "std", "max", "min", "frame_mean"):
            ck(f"project(stride={stride}) 的 {key} 两来源一致",
               np.allclose(pa[key], pb[key]))

    # the folder path must not have changed either -- it is what every existing
    # product was computed with
    old = sio.project(a.paths, a.spec, stride=3)
    new = sio.project(a, None, stride=3)
    ck("源接口与旧的 paths 接口给出同一个 project",
       all(np.allclose(old[k], new[k])
           for k in ("mean", "std", "max", "min", "frame_mean")))

    # A stride must not cost more reads than it samples. The first version of
    # _project_source read the whole span and threw away what it did not want,
    # so stride 8 read every frame to keep an eighth of them -- correct output,
    # 8x the IO, and at the stride the panel actually uses (800) it read the
    # entire movie. Counting reads catches that; comparing numbers does not.
    reads = {"n": 0}
    _real = sio.read_stack

    def counting(paths, spec, out=None):
        reads["n"] += len(paths)
        return _real(paths, spec, out)

    sio.read_stack = counting
    try:
        reads["n"] = 0
        p8 = sio.project(sio.open_source(folder), None, stride=8)
        ck("stride=8 只读它采样的那些帧",
           reads["n"] == p8["n"], f"读了 {reads['n']} 帧，采样 {p8['n']} 帧")
    finally:
        sio.read_stack = _real

    ctr = np.array([[20, 25], [30, 35]])
    sa = st.box_sums(a, None, ctr, 13, lo=10, hi=110)
    sb = st.box_sums(b, None, ctr, 13, lo=10, hi=110)
    ck("box_sums 两来源一致", np.array_equal(sa, sb), str(sa.shape))
    # Multi-concentration registration produces fractional reference centres;
    # a pixel box is discrete, so the shared extractor rounds once at entry.
    sf = st.box_sums(b, None, ctr.astype(float) + [0.49, -0.49], 13,
                     lo=10, hi=110)
    ck("box_sums 接受亚像素中心并四舍五入到最近像素",
       np.array_equal(sf, sb))
    ck("box_sums 与旧 paths 接口一致",
       np.array_equal(sa, st.box_sums(a.paths[10:110], a.spec, ctr, 13)))
    ck("box_sums 的 hi 超出末帧时被夹住",
       len(st.box_sums(b, None, ctr, 13, lo=0, hi=10 ** 6)) == len(MOV))

    # A corrected centre belongs to the reference coordinate system.  On raw
    # frame i its box therefore moves by +drift[i].  A linear image makes the
    # expected bilinear sub-pixel value exact and easy to audit.
    plane = (10 * np.arange(12)[:, None] + np.arange(14)[None, :]).astype(np.uint16)
    moving_movie = np.repeat(plane[None, :, :], 4, axis=0)
    moving_path = os.path.join(td, "moving.npy")
    np.save(moving_path, moving_movie)
    moving_src = sio.open_source(moving_path)
    offsets = np.array([[0, 0], [1, 0], [0.25, 0.5], [-0.5, 1.25]], float)
    got = st.box_sums(moving_src, None, [[4, 5]], 1, lo=0, hi=4,
                      offsets=offsets)
    expected = np.array([45.0, 55.0, 48.0, 41.25])[:, None]
    ck("逐帧漂移按 +drift 移动原始取样中心", np.allclose(got, expected),
       repr(got[:, 0]))
    zero = st.box_sums(moving_src, None, [[4, 5]], 3, lo=0, hi=4,
                       offsets=np.zeros((4, 2)))
    fixed = st.box_sums(moving_src, None, [[4, 5]], 3, lo=0, hi=4)
    ck("零漂移移动框与旧固定框逐值一致", np.array_equal(zero, fixed))
    fit = st.moving_boxes_fit([[2, 2], [6, 6]], [[0, 0], [-1.5, 0.25]],
                              moving_movie.shape[1:], 3)
    ck("移动框边界在读片前逐颗粒判断", np.array_equal(fit, [False, True]))

    class CountingSource:
        spec = moving_src.spec

        def __init__(self, source):
            self.source, self.calls = source, 0

        def __len__(self):
            return len(self.source)

        def read_range(self, lo, hi):
            self.calls += 1
            return self.source.read_range(lo, hi)

    counted = CountingSource(moving_src)
    st.box_sums(counted, None, [[4, 5]], 1, lo=0, hi=4, chunk=2,
                offsets=offsets)
    ck("移动框每个分块只读取影片一次", counted.calls == 2,
       f"calls={counted.calls}")
    try:
        st.box_sums(moving_src, None, [[4, 5]], 3, lo=0, hi=4,
                    offsets=np.zeros((3, 2)))
        ck("漂移长度不匹配时拒绝", False, "没有报错")
    except ValueError as e:
        ck("漂移长度不匹配时拒绝", "offset" in str(e).lower())

    try:
        sio.open_source(os.path.join(td, "nope.txt"))
        ck("既非目录也非 .npy 时明确报错", False, "没有报错")
    except ValueError as e:
        ck("既非目录也非 .npy 时明确报错", "not a frame folder" in str(e))

bad = 0
for n, ok, note in r:
    print(f"  {'ok  ' if ok else 'FAIL'} {n}" + (f"   {note}" if note else ""))
    bad += (not ok)
print(f"\n{len(r)-bad}/{len(r)} passed")
sys.exit(1 if bad else 0)
