# 第三方组件与致谢

## ThunderSTORM（代码移植，GPL-3.0）

`code/safi_thunderstorm/` 是 ThunderSTORM v1.3 分析模块的 Python 移植（参考版本：标签 v1.3，提交
`00e65735aad13b3868ea34e754c66d2894d61923`，`cz.cuni.lf1.lge.ThunderSTORM`），保留了原程序的数值方法
（填充与卷积、小波滤波、阈值公式、PSF 模型与拟合器）。它是 ThunderSTORM 的衍生作品，按 GPL-3.0 发布。

- 源码：https://github.com/zitmen/thunderstorm
- 许可证：GNU General Public License v3.0
- 引用：Ovesný M., Křížek P., Borkovec J., Švindrych Z., Hagen G. M. ThunderSTORM: a comprehensive ImageJ plug-in
  for PALM and STORM data analysis and super-resolution imaging. *Bioinformatics* 30(16), 2389–2390 (2014).

用 ThunderSTORM 引擎分析的数据发表时，请同时引用上面的文献。

## 运行与打包用到的库

源码运行需要自行安装（见 `requirements.txt`）；Windows 包里随附这些库的二进制文件，各自按其许可证分发：

| 组件 | 许可证 |
|---|---|
| Python | PSF License |
| Qt for Python（PySide6）与 Qt | LGPL-3.0 |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| Matplotlib | Matplotlib License（基于 PSF） |
| Pillow | MIT-CMU（HPND） |
| h5py | BSD-3-Clause |
| openpyxl | MIT |
| PyInstaller（只用于打包，引导程序按其例外条款） | GPL-2.0-or-later，含 bootloader 例外 |
