# SAFI 单分子荧光成像分析

SAFI 处理单颗粒纳米催化的单分子荧光成像数据：从 EMCCD 拍的 TIFF 影片里找出每一次荧光分子出现的事件，
拟合亚像素位置，校正漂移、筛选事件，把事件配到固定的催化颗粒上，再统计每个颗粒的反应速率、驻留时间，
多浓度时拟合 Langmuir 动力学，并可做区域超分辨重建。

*SAFI analyses single-molecule fluorescence movies of single-particle nanocatalysis: event detection and
sub-pixel fitting, drift correction, event filtering, particle registration, per-particle kinetics,
multi-concentration Langmuir fits and super-resolution reconstruction, with a Qt desktop interface.
The interface and documentation are in Chinese.*

典型体系是 resazurin（无荧光）→ resorufin（发射 580 nm）：每一次成功的催化转化产生一个荧光分子。
SAFI 是实验室内部 iQPALM MATLAB 流程的 Python 复现，并加了桌面界面与可复现性记录；MATLAB 原程序不在本仓库。

## 怎么用

### Windows 版

解压 `SAFI-<版本>-Windows-x64.zip`，双击 `SAFI/SAFI.exe`，不用装 Python。`SAFI.exe` 要和同目录的 `_internal`
文件夹一起保留。第一次打开会弹出「快速上手」，按七步做：打开实验目录 → 核对数据集 → 核对 mask → 设检测阈值 k →
运行 1a → 1b → 1c → 调筛选 → 颗粒动力学与结果。

自己构建：装好下面的依赖与 PyInstaller 后，在 Git Bash 里运行
`powershell -NoProfile -ExecutionPolicy Bypass -File packaging/build_windows.ps1`。

### 源码运行

```bash
pip install -r requirements.txt
python code/safi_app.py            # 打开面板
python code/run_tests.py --fast    # 不需要真实数据的测试（约 12 分钟）
```

在 Windows 11、Python 3.14、PySide6 6.11、NumPy 2.4、SciPy 1.17、Matplotlib 3.10 上测试。

## 文档

| 文档 | 内容 |
|---|---|
| [快速上手](verification/v4_0/SAFI_V4.0_使用说明.md) | 第一次怎么用、数据怎么放、文件夹怎么命名 |
| [软件使用报告](软件使用报告.md) | 完整的操作、输出与排错 |
| [各步骤物理意义与参数说明](SAFI各步骤物理意义与参数完整说明.md) | 计算方法、参数含义与推荐值 |
| [版本说明](VERSION.md) | 每个版本改了什么、要不要重跑 |

代码注释里的 `D-0xx` 是开发记录里的决定编号，那份记录没有放进本仓库。

## 数据怎么放

一个实验目录下每部影片一个文件夹（逐帧 TIFF）。文件夹名里的荧光分子、浓度和激光会被自动读出，例如
`RZ100-405`（RZ、100 nM、405 nm）、`CY5-100-637`（Cy5、100 nM、637 nm）；带 `pbs` 的是只有溶液的对照。
实验目录里直接放的光学图（`om.tif`、`mask.tif`）当作下面影片的光学参考图。详见快速上手。

## 许可证

SAFI 以 [GNU General Public License v3.0](LICENSE) 发布。其中 `code/safi_thunderstorm/` 移植自 ThunderSTORM v1.3
（GPL-3.0），致谢与第三方组件见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

Copyright © 2026 SAFI 作者。本程序不附带任何担保。
