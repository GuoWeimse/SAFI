"""MAT v7.3: written as MATLAB writes it, read back as scipy reads v5 (D-038).

2026-10-29: 10-28's pd-rz50 fitted 14.05 M candidates. MAT v5 holds no
variable of 2 GB or more, and the MATLAB export's XYZ_all_combo would be
about 2.5 GB, so the export writes such a file as v7.3 -- MATLAB's ``load``
reads either -- and MATLAB s1 / s3 now save their big tables with ``-v7.3``,
so SAFI's MATLAB import has to read v7.3 too. Checked here without MATLAB
(tests/test_mat73_matlab.py has MATLAB itself load and write these files):

* the same variables written as v5 (scipy) and as v7.3 read back identical;
* the file follows the layout MATLAB R2022b writes: user block, reversed
  dimensions, class attributes, cells through /#refs#, empties as sizes;
* the export switches to v7.3 past the limit, and fills a second threshold
  column of a v7.3 combo it reads back;
* s1's XYZ_all_combo imports to the same events from v7.3 as from v5.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from scipy.io import savemat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import safi_mat  # noqa: E402
import safi_mat73  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def same(a, b, where="value"):
    """Recursively equal, the way two loadmat results of one file would be."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return f"{where}: shape {a.shape} vs {b.shape}"
    if a.dtype.hasobject or b.dtype.hasobject:
        if not (a.dtype.hasobject and b.dtype.hasobject):
            return f"{where}: cell vs {b.dtype}"
        for index in np.ndindex(a.shape):
            bad = same(a[index], b[index], f"{where}{list(index)}")
            if bad:
                return bad
        return ""
    if a.dtype.kind in "US" or b.dtype.kind in "US":
        return "" if a.tolist() == b.tolist() else f"{where}: {a!r} vs {b!r}"
    if a.dtype != b.dtype:
        return f"{where}: dtype {a.dtype} vs {b.dtype}"
    return "" if np.array_equal(a, b) else f"{where}: values differ"


def cell(*items, shape=None):
    out = np.empty(shape or (1, len(items)), dtype=object)
    for index, item in zip(np.ndindex(out.shape), items):
        out[index] = item
    return out


def main():
    import h5py
    rng = np.random.default_rng(3)
    mapping = {
        "matrix": rng.normal(size=(5, 22)),
        "row": np.arange(4.0),                              # 1-D -> 1x4, as oned_as="row"
        "empty": np.zeros((0, 22)),
        "combo": cell(rng.normal(size=(3, 22)), np.zeros((0, 22)),
                      cell(np.array([[1.0, 2.0]]), np.zeros((0, 3)))),
        "grid": cell(np.ones((2, 2)), np.full((1, 3), 7.0), np.zeros((0, 4)),
                     np.eye(2), shape=(2, 2)),
        "flags": np.array([[True, False, True]]),
        "counts": np.array([[7, 8]], np.uint16),
        "frames": np.array([[1, 2, 3]], np.int32),
        "label": "rz50 · 中文",
    }
    with tempfile.TemporaryDirectory() as tmp:
        v5 = os.path.join(tmp, "v5.mat")
        v73 = os.path.join(tmp, "v73.mat")
        savemat(v5, mapping, oned_as="row")
        safi_mat73.write(v73, mapping)
        check("v7.3 文件由文件头认出，v5 不会", safi_mat.is_v73(v73) and not safi_mat.is_v73(v5))
        a, b = safi_mat.load_matlab(v5), safi_mat.load_matlab(v73)
        for name in mapping:
            bad = same(a[name], b[name], name)
            check(f"{name}：v7.3 与 v5 读回相同", not bad, bad)
        check("只读指定变量", list(safi_mat.load_matlab(v73, ["combo"])) == ["combo"])

        with open(v73, "rb") as stream:
            head = stream.read(512)
        check("用户块：MATLAB 7.3 文件头、版本 0x0200 与 IM、其余为 0",
              head.startswith(b"MATLAB 7.3 MAT-file, Platform: ")
              and head[116:128] == bytes(9) + b"\x02IM" and not any(head[128:]))
        with h5py.File(v73, "r") as f:
            check("用户块 512 字节", f.userblock_size == 512)
            check("矩阵维度倒置、按转置存", f["matrix"].shape == (22, 5)
                  and np.array_equal(f["matrix"][()], mapping["matrix"].T))
            kind = h5py.h5a.open(f["matrix"].id, b"MATLAB_class").get_type()
            check("MATLAB_class 是定长 ASCII、长度等于类名、以 null 结尾",
                  kind.get_size() == len("double")
                  and kind.get_strpad() == h5py.h5t.STR_NULLTERM)
            check("空矩阵存它的 MATLAB 尺寸（uint64）并标 MATLAB_empty",
                  f["empty"].dtype == np.uint64 and list(f["empty"][()]) == [0, 22]
                  and int(f["empty"].attrs["MATLAB_empty"]) == 1)
            refs = f["combo"][()]
            check("cell 是引用数组、维度倒置，元素在 /#refs#",
                  f["combo"].attrs["MATLAB_class"] == b"cell" and refs.shape == (3, 1)
                  and all(f[r].name.startswith("/#refs#/") for r in refs.ravel()))
            check("/#refs#/a 是 canonical empty",
                  f["#refs#/a"].attrs["MATLAB_class"] == b"canonical empty")
            check("char 是 uint16、MATLAB_int_decode = 2；logical 是 uint8、= 1",
                  f["label"].dtype == np.uint16 and int(f["label"].attrs["MATLAB_int_decode"]) == 2
                  and f["flags"].dtype == np.uint8
                  and int(f["flags"].attrs["MATLAB_int_decode"]) == 1)
        try:
            safi_mat73.write(os.path.join(tmp, "struct.mat"), {"info": {"a": 1}})
        except TypeError as exc:
            check("struct 拒绝写出，而不是写错", "struct" in str(exc))
        else:
            check("struct 拒绝写出，而不是写错", False)

        # the MATLAB export past the limit: one combo column per threshold
        import safi_matlab_export as export
        limit, safi_mat.PART_BYTES = safi_mat.PART_BYTES, 2048
        try:
            path = os.path.join(tmp, "XYZ_all_combo.mat")
            first, second = rng.normal(size=(40, 22)), rng.normal(size=(30, 22))
            export._save(path, "XYZ_all_combo",
                         export._merge_combo(path, "XYZ_all_combo", first, 0, 2, 22, reset=True))
            check("超过上限的导出表存成 v7.3", safi_mat.is_v73(path))
            export._save(path, "XYZ_all_combo",
                         export._merge_combo(path, "XYZ_all_combo", second, 1, 2, 22))
            stored = safi_mat.load_matlab(path)["XYZ_all_combo"]
            check("第二个阈值读回 v7.3 文件并填进自己的一列", stored.shape == (1, 2)
                  and np.array_equal(stored[0, 0], first) and np.array_equal(stored[0, 1], second))
            small = os.path.join(tmp, "small.mat")
            export._save(small, "BKinfo_combo", cell(np.ones((2, 4))))
            check("没超过上限的仍是 v5", not safi_mat.is_v73(small))
        finally:
            safi_mat.PART_BYTES = limit

        # MATLAB s1's XYZ_all_combo, as it now saves it, imports as before
        from safi_thunderstorm import bridge
        rows = np.zeros((6, 22))
        rows[:, 0], rows[:, 1] = rng.uniform(5, 60, 6), rng.uniform(5, 60, 6)
        rows[:, 2], rows[:, 3] = rows[:, 0] * 106.4, rows[:, 1] * 106.4
        rows[:, 11] = np.arange(1, 7)
        rows[:, 12] = rng.uniform(100, 900, 6)
        combo = cell(rows[:3], rows[3:], shape=(2, 1))
        old, new = os.path.join(tmp, "s1_v5.mat"), os.path.join(tmp, "s1_v73.mat")
        savemat(old, {"XYZ_all_combo": combo})
        safi_mat73.write(new, {"XYZ_all_combo": combo})
        events_old = bridge.import_matlab_combo(old)
        events_new = bridge.import_matlab_combo(new)
        check("s1 的 v7.3 XYZ_all_combo 导入的事件与 v5 相同",
              events_old.shape == events_new.shape and np.array_equal(events_old, events_new))

    print(f"\nMAT v7.3: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
