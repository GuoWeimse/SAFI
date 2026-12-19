"""多浓度亚像素配准的方向、精度和完整性。"""
import os
import sys

import numpy as np
from scipy import ndimage

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
os.chdir(CODE)

import step5_paired as s5  # noqa: E402


bad = 0


def ck(name, cond, detail=""):
    global bad
    ok = bool(cond)
    bad += not ok
    print("  " + ("ok  " if ok else "FAIL") + " " + name
          + (f"  {detail}" if detail else ""))


# Several narrow objects on a smooth illumination field resemble the survey
# texture closely enough to exercise the same structural-edge path as real data.
rng = np.random.default_rng(7)
shape = (160, 176)
rr, cc = np.indices(shape)
ref = 100 + 0.08 * rr + 0.04 * cc
for r, c, amp, sig in ((31, 43, 700, 2.2), (62, 119, 520, 3.1),
                       (106, 72, 900, 2.7), (131, 145, 640, 2.0)):
    ref += amp * np.exp(-((rr-r)**2 + (cc-c)**2) / (2*sig**2))
ref += rng.normal(0, 0.8, shape)

displacement = np.array([1.35, -2.20])
moving = ndimage.shift(ref, displacement, order=3, mode="constant", cval=100)
align, corr = s5.registration_from_images(ref, moving)
ck("恢复小数像素平移", np.allclose(align, -displacement, atol=0.12),
   f"got {align}, expected {-displacement}")
ck("保存方向是 moving -> reference", align[0] < 0 and align[1] > 0)
ck("对齐后相关性高", corr > 0.98, f"corr={corr:.4f}")

# The real Pt/TiO2 surveys contain the same fixed debris, but it is bright in
# PBS/50 nM and dark in 10/100 nM because the backgrounds differ. Registration
# must use structure, not the sign of its contrast.
inverse_moving = 10000.0 - ndimage.shift(ref, displacement, order=3,
                                         mode="constant", cval=100)
inverse_align, inverse_corr = s5.registration_from_images(ref, inverse_moving)
ck("固定结构明暗反转仍恢复同一位移",
   np.allclose(inverse_align, -displacement, atol=0.15),
   f"got {inverse_align}, expected {-displacement}")
ck("明暗反转后的结构相关仍通过质量门", inverse_corr > 0.80,
   f"corr={inverse_corr:.4f}")


old = s5.registration_shift
try:
    measured = {"10nM": ((-0.25, 1.5), 0.91),
                "50nM": ((0.75, -2.0), 0.87)}
    s5.registration_shift = lambda ref_name, name: measured[name]
    reg = s5.register_datasets("100nM", ["PBS", "10nM", "50nM", "100nM"],
                               min_corr=0.30,
                               registration_fn=lambda ref_name, name:
                               ((1.0, 2.0), 0.80) if name == "PBS"
                               else measured[name])
    ck("参考浓度恒等配准", reg["100nM"] == [0.0, 0.0, 1.0])
    ck("全部浓度都有配准", set(reg) == {"PBS", "10nM", "50nM", "100nM"})
    ck("亚像素值不被取整", reg["10nM"][:2] == [-0.25, 1.5])

    try:
        s5.register_datasets("100nM", ["100nM", "PBS"], min_corr=0.81,
                             registration_fn=lambda *args: ((0.0, 0.0), 0.80))
    except s5.RegistrationError as e:
        ck("任一浓度低相关即停止", "PBS" in str(e) and "0.800" in str(e))
    else:
        ck("任一浓度低相关即停止", False)
finally:
    s5.registration_shift = old

print(f"\n{9-bad}/9 passed")
sys.exit(1 if bad else 0)
