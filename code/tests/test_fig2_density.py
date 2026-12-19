"""The density Fig.2: events piled on a rod light up, chance does not (D-037).

2026-10-27 (operator's request): the dot Fig.2 drew 10-24's 55,000 events as
opaque dots, so the field was one sheet of blue and a site 40 times busier
than its surroundings did not stand out. 2c now also saves the events as a
density map in 'hot' on the dark, flattened mask, the busiest sites boxed,
numbered and enlarged. Checked on synthetic fields:

* events along a rod make a site on the rod; an even spread makes none;
* a lone event stays dim, a pile of them is white (the STACK_FLOOR rule);
* the mask plate shows the rod, and copes with flat, zero, 8-bit and RGB
  masks; ROIs are outlined; nothing handed in is changed.
"""
from __future__ import annotations

import io
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "tests"))
import safi_fig2_density as fd  # noqa: E402

PIXEL_NM = 106.4
count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def rod_field(shape=(256, 256)):
    """Bright field with slow shading and one dark rod from (60, 50) to (140, 110)."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
    image = 42000 + 3000 * np.sin(xx / 40.0) * np.cos(yy / 55.0)
    t = np.linspace(0, 1, 400)
    rr, cc = 60 + 80 * t, 50 + 60 * t
    rod = np.zeros(shape, bool)
    rod[np.round(rr).astype(int), np.round(cc).astype(int)] = True
    image[rod] -= 6000
    image += rng.normal(0, 400, shape)
    return np.clip(image, 0, 65535).astype(np.uint16), rr + 1.0, cc + 1.0


def png(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).astype(int)


def yellow(rgb):
    return int(((rgb[..., 0] > 200) & (rgb[..., 1] > 200) & (rgb[..., 2] < 80)).sum())


def main():
    rng = np.random.default_rng(7)
    mask, rod_y, rod_x = rod_field()
    h, w = mask.shape
    pick = rng.integers(0, len(rod_x), 300)
    on_x = rod_x[pick] + rng.normal(0, 0.3, 300)
    on_y = rod_y[pick] + rng.normal(0, 0.3, 300)
    any_x, any_y = rng.uniform(0.5, w + 0.5, 400), rng.uniform(0.5, h + 0.5, 400)
    x, y = np.concatenate([on_x, any_x]), np.concatenate([on_y, any_y])

    sites = fd.find_sites(x, y, mask.shape, PIXEL_NM)
    on_rod = [np.min(np.hypot(rod_x - s["x_px"], rod_y - s["y_px"])) for s in sites]
    check("沿棒的事件给出位点，且都在棒上（3 px 内）",
          len(sites) >= 1 and max(on_rod) <= 3.0, f"{sites} {on_rod}")
    check("位点从密到疏排列，且明显多于随机期望",
          all(a["events_within_300nm"] >= b["events_within_300nm"]
              for a, b in zip(sites, sites[1:]))
          and all(s["events_within_300nm"] >= fd.SITE_MIN_FOLD * s["expected_by_chance"]
                  for s in sites), str(sites))
    check("均匀散布（同样多的事件）没有位点",
          fd.find_sites(rng.uniform(0.5, w + 0.5, 700), rng.uniform(0.5, h + 0.5, 700),
                        mask.shape, PIXEL_NM) == [])
    check("没有事件时没有位点", fd.find_sites([], [], mask.shape, PIXEL_NM) == [])

    # STACK_FLOOR: one event is dim red, a pile of them reaches white
    from matplotlib.colors import PowerNorm
    lone = fd.density([128.0], [128.0], mask.shape, PIXEL_NM)
    vmax = fd.full_vmax(lone, PIXEL_NM)
    level = float(PowerNorm(fd.GAMMA, 0, vmax)(lone.max()))
    check("单个事件不会被画成白色（色标顶端至少 10 个事件叠在一处）",
          level <= (1 / fd.STACK_FLOOR) ** fd.GAMMA + 1e-6, f"{level:.3f}")
    pile = fd.density(np.full(60, 128.0), np.full(60, 128.0), mask.shape, PIXEL_NM)
    vmax = fd.full_vmax(pile, PIXEL_NM)
    check("60 个事件叠在一处时那里是色标顶端",
          float(PowerNorm(fd.GAMMA, 0, vmax)(pile.max())) >= 0.95)
    check("密度单位是每 µm² 的事件数（总和 × 网格面积 = 事件数）",
          abs(pile.sum() * (PIXEL_NM / fd.UP / 1000.0) ** 2 - 60) < 0.5)

    plate = fd.mask_plate(mask)
    rod_px = np.zeros(mask.shape, bool)
    rod_px[np.round(rod_y - 1).astype(int), np.round(rod_x - 1).astype(int)] = True
    check("mask 底图里棒是亮线、背景是黑的",
          plate[rod_px].mean() > 0.3 and np.median(plate[~rod_px]) == 0.0,
          f"{plate[rod_px].mean():.2f} {np.median(plate[~rod_px]):.2f}")
    check("均匀的 mask 得到全黑底图",
          not fd.mask_plate(np.full((64, 64), 80, np.uint8)).any())
    holes = mask.astype(float)
    holes[:20] = 0
    check("含 0 的 mask 不出 NaN", np.isfinite(fd.mask_plate(holes)).all())
    rgb_mask = np.repeat((mask // 256).astype(np.uint8)[..., None], 3, axis=2)
    check("RGB 的 mask 与灰度一样能用", fd.mask_plate(rgb_mask).shape == mask.shape)
    check("棒默认最亮 0.8 灰（原为 0.55，D-045）",
          fd.PLATE_CEILING == 0.8 and abs(float(plate.max()) - 0.8) < 1e-9,
          f"{plate.max():.3f}")
    dim, usual, bright = (float(png(fd.figure(mask, [], [], PIXEL_NM, brightness=b)[0]).mean())
                          for b in (0.5, 1.0, 2.0))
    check("图 2 底图亮度越大，密度版里的棒越亮", dim < usual < bright,
          f"{dim:.2f} {usual:.2f} {bright:.2f}")
    lines = fd.plate_lines(mask)
    steep = fd.tone_plate(lines, 1.0, 2.0)
    middle = (lines > 0.2) & (lines < 0.8)
    check("对比度 2：灰线中段变暗，黑仍是黑、最亮仍是 0.8（D-046）",
          middle.any() and np.all(steep[middle] < plate[middle])
          and np.array_equal(steep == 0, lines == 0)
          and abs(float(steep.max()) - 0.8) < 1e-9)
    check("对比度、亮度为 1 时与原来的底图相同",
          np.allclose(fd.tone_plate(lines, 1.0, 1.0), plate))

    before = (mask.copy(), x.copy(), y.copy())
    fig, drawn = fd.figure(mask, x, y, PIXEL_NM, label="rod · sgm100_th5")
    image = png(fig)
    check("出图，并返回与 find_sites 相同的位点", drawn == sites and image.size > 0)
    check("出图不改动传入的 mask 和事件坐标",
          np.array_equal(before[0], mask) and np.array_equal(before[1], x)
          and np.array_equal(before[2], y))
    fig, none = fd.figure(mask, any_x, any_y, PIXEL_NM)
    check("均匀散布出图时没有放大图", none == [] and png(fig).size > 0)
    fig, _ = fd.figure(mask, [], [], PIXEL_NM)
    check("没有事件也能出图", png(fig).size > 0)
    fig, _ = fd.figure(rgb_mask, x, y, PIXEL_NM)
    check("RGB 的 mask 能出图", png(fig).size > 0)

    # D-061: a ROI run holds only the ROI's events, so their chance count is spread over the ROI
    import safi_detect as sd
    import step3_events as s3
    roi = {"id": 1, "name": "ROI 1", "center": [h / 2, w / 4], "width_px": w / 6,
           "height_px": h / 3, "angle_deg": 0.0}
    inside = sd.analysis_region((h, w), [roi])
    rr, cc = np.nonzero(inside)
    pick = rng.integers(0, len(rr), 1500)
    ex = cc[pick] + 1 + rng.uniform(-0.5, 0.5, 1500)
    ey = rr[pick] + 1 + rng.uniform(-0.5, 0.5, 1500)
    spurious = fd.find_sites(ex, ey, (h, w), PIXEL_NM)
    check("事件只在 ROI 里均匀散布时，按整幅视野算随机期望会冒出假位点", len(spurious) >= 1,
          str(spurious))
    region = s3.site_region((h, w), [roi])
    check("site_region 就是分析 ROI 的像元", np.array_equal(region, inside))
    check("按 ROI 算随机期望就没有假位点",
          fd.find_sites(ex, ey, (h, w), PIXEL_NM, region=region) == [])
    check("没有分析 ROI、也不只留样品附近时，照旧按整幅视野算（None）",
          s3.site_region((h, w), []) is None and s3.site_region((h, w), None) is None)
    near = np.zeros((h, w), bool)
    near[:, : w // 3] = True
    check("同时只留样品附近时取两者交集；只有样品附近时就是它",
          np.array_equal(s3.site_region((h, w), [roi], near), inside & near)
          and np.array_equal(s3.site_region((h, w), [], near), near))

    import test_analysis_roi_end_to_end as roi_test
    small = np.full((64, 64), 30000, np.uint16)
    plain = png(fd.figure(small, [10.0], [10.0], PIXEL_NM)[0])
    outlined = png(fd.figure(small, [10.0], [10.0], PIXEL_NM, rois=roi_test.ROIS)[0])
    check("64×64 小视野也能出图，分析 ROI 画成黄色轮廓",
          yellow(outlined) > yellow(plain) + 20, f"{yellow(plain)} {yellow(outlined)}")

    print(f"\n图 2 密度版: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
