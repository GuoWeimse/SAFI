"""Current user-facing documents must describe the shipped pipeline, not history."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


checks = []


def check(name, condition):
    checks.append((name, bool(condition)))


qt_app = read("code/safi_qt/app.py")
config_source = read("code/safi_config.py")
guide = read("SAFI各步骤物理意义与参数完整说明.md")
status = read("STATUS.md")
project = read("PROJECT.md")
roadmap = read("ROADMAP.md")
handoff = read("docs/03_项目交接文档.md")
readme = read("README.md")
report = read("软件使用报告.md")
version_source = read("code/safi_version.py")

check("GUI uses the shared release version",
      "from safi_version import DISPLAY_VERSION" in qt_app
      and "DISPLAY_VERSION" in qt_app)
check("shared release version advertises V4.0",
      'RELEASE_VERSION = "V4.0"' in version_source
      and 'RELEASE_DATE = "2026-12-19"' in version_source)
check("parameter guide advertises V4.0", "SAFI Python V4.0" in guide)
check("usage report advertises V4.0", "适用版本：SAFI V4.0（2026-12-19）" in report)
check("status advertises V4.0", "**版本**：V4.0" in status)
check("handoff advertises V4.0", "**版本** V4.0" in handoff)
check("current docs use 106.4 nm/px",
      "像元 177.8 nm" not in project
      and "像元定案 177.8 nm" not in roadmap
      and "像元 177.8 nm" not in handoff)
check("roadmap knows Steps 8 and 9 exist", "step8 / step9 尚未实现" not in roadmap)
check("background defaults keep the 1000-frame window",
      '"bkg_back": 1000' in config_source
      and '"bkg_fwd": 1000' in config_source
      and '"bkg_ref_n": 1000' in config_source)
check("README does not promise retired figure artifacts",
      "PNG、可编辑文字的 SVG、PDF" not in readme
      and "*_veusz_process.py" not in readme
      and "PNG/SVG/PDF/Matplotlib" not in readme)
check("README does not promise the retired workbook or Veusz bundle",
      "*_plot_data.xlsx" not in readme and ".vsz" not in readme)
# V4.0 is packaged and published (D-069)
check("README points to the V4.0 Windows package",
      "### Windows V4.0" in readme
      and "SAFI-V4.0-Windows-x64.zip" in readme
      and "releases/tag/v4.0" in readme
      and "versions/V2.3" not in readme)
# the short user guide ships next to SAFI.exe, as V3.1's did
check("the V3.3 user guide exists and names V3.3.1",
      "V3.3.1" in read("verification/v3_3/SAFI_V3.3_使用说明.md"))
check("complete usage report is bundled and operationally complete",
      "# SAFI 软件完整使用报告" in report
      and "## 1. 软件定位与适用范围" in report
      and "## 4. 数据准备与实验模式" in report
      and "## 7. 推荐执行顺序" in report
      and "## 8. 各步骤操作说明" in report
      and "### 8.4 步骤 5" in report
      and "### 8.5 步骤 4" in report
      and "### 8.8 步骤 6A" in report
      and "### 8.9 步骤 6B" in report
      and "## 10. 输出目录与文件" in report
      and "## 13. 常见错误与处理" in report
      and "## 15. 科学解释边界" in report
      and all(term in report for term in
              ("V3.3", "V3.2", "106.4 nm/px", "±1000", "burst_rate",
               "trace_rate", "2a", "2c", ".fig", "NPZ", "Veusz")))
# it names Veusz and NPZ only as retired / legacy -- no promise of the old bundle
check("usage report does not promise retired figure artifacts",
      "*_plot_data.xlsx" not in report and "*_veusz" not in report
      and "*_subplots" not in report and "*_plot.py" not in report)

bad = [(name, ok) for name, ok in checks if not ok]
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-len(bad)}/{len(checks)} documentation checks passed")
raise SystemExit(1 if bad else 0)
