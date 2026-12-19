"""富集判据：Python 与 MATLAB 的精确对拍。

一条命令跑完全程——写输入、调 MATLAB、比结果：

    python crosscheck_enrich.py

**为什么要传抽样进去**：MATLAB 与 numpy 的随机数流不同，同一个种子给不出
同一批点。不共享抽样就只能做统计比较，而统计比较分不清"真的分叉"和"抽样
噪声"。所以 Python 生成随机布点，两侧用同一批，差异就只能来自算法本身。

用真实数据（当前基线的 burst 位置与颗粒中心），不是合成的——合成数据比对
上了只说明两边都会算同一个公式，用真实数据才会撞上边界、并列、空集这些
实现细节。
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
from scipy import io as sio_mat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_config as cfg          # noqa: E402
import safi_store as store         # noqa: E402
import safi_traj as st             # noqa: E402

OUT = cfg.out_dir()
IN_MAT = os.path.join(OUT, "crosscheck_enrich_in.mat")
OUT_MAT = os.path.join(OUT, "crosscheck_enrich_out.mat")
MATLAB_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "matlab")

RADIUS = float(cfg.get("particle_nm"))
MIN_SEP = int(cfg.get("particle_min_sep_px"))
EDGE = 8
N_DRAWS = 200
SHAPE = (512, 512)
PX = float(cfg.get("pixel_nm"))

ok_all = True


def ck(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def load_case(ds):
    """当前基线里这个数据集的 burst 位置与颗粒中心。"""
    table = store.particle_table()
    movie = store.movie_id(ds)
    upstream = {"particle_master": table["hash"]}
    stem = f"bursts_{ds}_th{cfg.k_for_dataset(ds):g}"
    try:
        d, _ = store.load("step4", stem, extra_upstream=upstream, movie=movie,
                          dataset=ds)
    except store.MissingProduct:
        return None
    path = store.filename("step4", stem, extra_upstream=upstream, movie=movie,
                          dataset=ds)
    with d:
        bursts, centres = d["bursts"], d["centres"]
    return {"name": ds, "file": os.path.basename(path),
            "x": bursts[:, 2].astype(float), "y": bursts[:, 3].astype(float),
            "centres": centres.astype(float)}


cases = [c for c in (load_case(ds) for ds in cfg.get("datasets")) if c]
if not cases:
    print("找不到 exp=0.05 的 bursts 产物，先跑 step4")
    sys.exit(1)

# 随机布点由 Python 生成，两侧共用
rng = np.random.default_rng(0)
payload = []
for c in cases:
    n = len(c["centres"])
    draws = np.stack([st.random_centres(n, SHAPE, MIN_SEP, rng, EDGE)
                      for _ in range(N_DRAWS)], axis=0)
    if draws.shape[1] != n:
        print(f"  {c['name']}: 随机布点没放满 {n} 个，检验会不公平")
        sys.exit(1)
    c["draws"] = draws
    payload.append({
        "name": c["name"], "x": c["x"], "y": c["y"],
        "centres": c["centres"], "radius": RADIUS, "shape": np.array(SHAPE),
        "pixel": PX, "min_sep": MIN_SEP, "edge": EDGE,
        # MATLAB 侧要 (n_centres, 2, n_draws)
        "draws": np.transpose(draws, (1, 2, 0)),
    })
    print(f"  {c['name']:12s} 事件 {len(c['x']):6d}  颗粒 {n:4d}  "
          f"抽样 {N_DRAWS}  ← {c['file']}")

os.makedirs(OUT, exist_ok=True)
sio_mat.savemat(IN_MAT, {"cases": payload}, do_compression=True)
print(f"\n写入 {IN_MAT}")

print("调用 MATLAB（约 100 秒启动）...")
cmd = ["matlab", "-batch",
       f"cd('{MATLAB_DIR}'); crosscheck_enrich('{IN_MAT}', '{OUT_MAT}')"]
p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                   errors="replace")
for line in (p.stdout or "").strip().splitlines():
    print("   " + line)
if p.returncode != 0:
    print("MATLAB 失败：")
    for line in (p.stderr or "").strip().splitlines()[-15:]:
        print("   " + line)
    sys.exit(1)

M = sio_mat.loadmat(OUT_MAT, squeeze_me=True, struct_as_record=False)
res = {str(r.name): r for r in np.atleast_1d(M["res"])}

print("\n逐项比对（两侧用同一批随机布点，所以应当是机器精度）:")
FIELDS = ["observed", "null_median", "null_lo", "null_hi",
          "enrichment", "enrichment_lo", "enrichment_hi"]
for c in cases:
    r = res.get(c["name"])
    if r is None:
        ck(f"{c['name']}: MATLAB 有结果", False)
        continue
    py = st.spatial_enrichment(c["x"], c["y"],
                               c["centres"][:, ::-1] * PX, RADIUS,
                               SHAPE, PX, min_sep_px=MIN_SEP, edge=EDGE,
                               draws=c["draws"])
    print(f"\n  {c['name']}:")
    ck(f"{c['name']}: 事件数一致", int(r.n_events) == py["n_events"],
       f"{int(r.n_events)} vs {py['n_events']}")
    ck(f"{c['name']}: 颗粒数一致", int(r.n_centres) == py["n_centres"],
       f"{int(r.n_centres)} vs {py['n_centres']}")
    ck(f"{c['name']}: 抽样数一致", int(r.n_draws) == py["n_draws"],
       f"{int(r.n_draws)} vs {py['n_draws']}")
    for f in FIELDS:
        a, b = float(getattr(r, f)), float(py[f])
        d = abs(a - b) / max(abs(b), 1e-30)
        ck(f"{c['name']}: {f}", d < 1e-12,
           f"MATLAB {a:.12g} vs Python {b:.12g}   相对差 {d:.2e}")

print("\n" + ("富集判据两侧一致。" if ok_all else "富集判据两侧不一致。"))
sys.exit(0 if ok_all else 1)
