"""MATLAB itself loads SAFI's v7.3 files and writes ones SAFI reads (D-038).

The same variables go to MATLAB twice: as v5 (scipy) and as v7.3
(safi_mat73). MATLAB loads both and requires every field to have the same
class, size and values, then saves the v5 set again with ``-v7.3`` -- what
s1 / s3 now do -- and SAFI reads that back equal to the v5 original. Skipped
when MATLAB is not on PATH; MATLAB takes a minute or two to start, so the
fast suite leaves this out.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import savemat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import safi_mat  # noqa: E402
import safi_mat73  # noqa: E402
from test_mat73 import cell, same  # noqa: E402

SCRIPT = r"""
R = load('ref_v5.mat'); S = load('py73.mat');
f = fieldnames(R);
assert(isequal(sort(f), sort(fieldnames(S))), 'fields differ');
for i = 1:numel(f)
    a = R.(f{i}); b = S.(f{i});
    assert(strcmp(class(a), class(b)), ['class differs: ' f{i}]);
    assert(isequal(size(a), size(b)), ['size differs: ' f{i}]);
    assert(isequaln(a, b), ['value differs: ' f{i}]);
    if iscell(a)
        assert(isequal(cellfun(@class, a, 'UniformOutput', false), ...
                       cellfun(@class, b, 'UniformOutput', false)), ['cell classes differ: ' f{i}]);
    end
end
save('ml73.mat', '-struct', 'R', '-v7.3');
disp('MATLAB_OK');
"""


def main():
    matlab = shutil.which("matlab")
    if not matlab:
        print("skip：PATH 上没有 MATLAB")
        return 0
    rng = np.random.default_rng(11)
    mapping = {
        "matrix": rng.normal(size=(5, 22)),
        "row": np.arange(4.0),
        "empty": np.zeros((0, 22)),
        "combo": cell(rng.normal(size=(3, 22)), np.zeros((0, 22)),
                      cell(np.array([[1.0, 2.0]]), np.zeros((0, 3)))),
        "grid": cell(np.ones((2, 2)), np.full((1, 3), 7.0), np.zeros((0, 4)),
                     np.eye(2), shape=(2, 2)),
        "flags": np.array([[True, False, True]]),
        "counts": np.array([[7, 8]], np.uint16),
        "frames": np.array([[1, 2, 3]], np.int32),
        "label": "rz50 sgm100",
    }
    with tempfile.TemporaryDirectory() as tmp:
        savemat(os.path.join(tmp, "ref_v5.mat"), mapping, oned_as="row")
        safi_mat73.write(os.path.join(tmp, "py73.mat"), mapping)
        with open(os.path.join(tmp, "verify73.m"), "w", encoding="ascii") as stream:
            stream.write(SCRIPT)
        run = subprocess.run([matlab, "-batch", f"cd('{tmp}'); verify73"],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=900)
        out = run.stdout + run.stderr
        if run.returncode != 0 or "MATLAB_OK" not in out:
            raise AssertionError("MATLAB 读 SAFI 写的 v7.3 不一致：\n" + out[-2000:])
        print("  ok  MATLAB load 读 SAFI 写的 v7.3：每个变量的类、尺寸、数值都与 v5 相同")
        reference = safi_mat.load_matlab(os.path.join(tmp, "ref_v5.mat"))
        written = os.path.join(tmp, "ml73.mat")
        mine = safi_mat.load_matlab(written)
        if not safi_mat.is_v73(written):
            raise AssertionError("MATLAB -v7.3 写出的文件没有被认作 v7.3")
        for name in mapping:
            bad = same(reference[name], mine[name], name)
            if bad:
                raise AssertionError("SAFI 读 MATLAB -v7.3 不一致：" + bad)
        print("  ok  SAFI 读 MATLAB -v7.3 写出的文件：与 v5 原件相同")
    print("\nMAT v7.3 与 MATLAB 互读：2 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
