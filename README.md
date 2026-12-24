# UnJello — 果冻效应（Rolling Shutter）修复工具

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Platform: Windows Native](https://img.shields.io/badge/Platform-Windows%20Native-0078D6.svg)](#)
[![GPU: CUDA | Intel Arc | Vulkan/GL](https://img.shields.io/badge/GPU-CUDA%20%7C%20Intel%20Arc%20%7C%20DirectML%20%7C%20OpenGL-orange.svg)](#硬件自动适配机制)

**UnJello** 是一款面向摄影师与影视后期工作流的开源果冻效应（Rolling Shutter）矫正引擎与原生桌面工具，专注**高精度几何矫正**与**原数据无损保真**。

---

## 核心特性

1. **原数据域无损重采样 & 零额外噪声架构**
   - **原生平面 YUV 直通渲染**：Log 视频（`yuv420p10le / yuv422p10le / yuv444p10le` 等）全程直接在原生 `Y / U / V` 平面做 GPU 重采样，彻底消除 `YUV ↔ RGB` 色彩矩阵往返转换噪点与色度二次采样损失；保留原色彩空间标签（`S-Log3` / `C-Log` / `V-Log` / `N-Log` / `F-Log` / `HLG` / `PQ`）、时间码与音频无损直拷。
   - **结构自适应抑噪算子（`adaptive_cubic`）**：自动通过 Immerkaer 拉普拉斯 MAD 实时估算图像噪底 $\sigma$ —— 未偏移扫描行精确直通（0 dB 额外噪点），真实边缘采用抗振铃 Catmull-Rom，暗部/高感平坦区平滑收敛至无过冲 Mitchell-Netravali，色度 U/V 单独采用无振铃 Mitchell，彻底抑制噪点放大、黑白振铃光晕与水平相位条纹。
   - **高感抗噪代理分析**：视频光流与单图直线检测仅在代理轨进行保边预降噪，配合噪底自适应死区门控与 5-tap 镜头切点感知高斯时域平滑，高感夜景也能保持位移场丝滑无微抖。
   - **常规图片（JPG / PNG / TIFF / DNG）同格式进出**：保留完整 EXIF / ICC / 拍摄元数据。
   - **厂商私有 RAW（`.ARW` / `.CR3` / `.NEF` / `.RAF`）输出行业标准 Linear DNG 1.4**：采用与 Adobe / DxO PureRAW 相同的国际标准真 RAW 路线，保留 100% 线性动态范围与全部 EXIF/色彩矩阵信息。

2. **多引擎自动路由（Auto-Routing）**
   - **视频模式**：
     - **引擎 A（陀螺仪物理级解算）**：自动探测 Sony RTMD / GoPro GPMF / DJI / Sidecar CSV/JSON 陀螺仪数据，结合内置**相机传感器读出时间库（Readout Time DB）**精确反算每一行 3D 姿态。
     - **引擎 B（多帧视觉光流 / ONNX AI 位移场）**：无陀螺仪数据或存在局部运动物体时自动接管，联合前后帧估计逐行速度与局部形变场。
   - **照片模式**：
     - **连拍多帧模式（Burst）**：自动扫描同目录下毫秒级连拍序列（按 `SubSecDateTimeOriginal` 与焦段分组），借助相邻帧精准反推扫描位移。
     - **单图模式**：支持内置直线几何斜切求解（Manhattan / LSD 建筑垂直线约束）、ONNX AI 位移场插件接口，以及**交互式参考线矫正**（手动画 1~2 条本应笔直/竖直的参考线即可精确拉直）。

3. **四层自愈式全显卡硬件加速架构**
   - 启动即自动通过 Windows DXGI + CUDA + OpenGL + OpenCL + ONNX Runtime 探测本机硬件（自动拦截并跳过 RDP/软件渲染器）：
     - **层级 1 — NVIDIA CUDA 定制 RawKernel**：融合结构自适应抑噪 Catmull-Rom/Mitchell + 紧致位移网格插值 + GPU 端直接裁切 + NVDEC/NVENC。
     - **层级 2 — OpenGL 3.3+ 零拷贝原生位深 Shader**（Intel / NVIDIA / AMD 通吃）：原生单/三通道 `RGB8 / R8` 与 **16-bit UNORM `RGB16 / R16 (nu2)`** 零转换直传直读，内置结构自适应抑噪算子与 **自适应显存分块（VRAM Tiling）**（轻松处理 50MP–100MP RAW 与 8K 素材，零接缝不爆显存）。
     - **层级 3 — 跨厂商 OpenCL GPU 算子（`cv2.UMat`）**：Intel / AMD / NVIDIA 驱动自带，无 OpenGL 环境下无缝接管。
     - **层级 4 — 多线程 SIMD CPU Float32 + 运行时自愈降级**：若任意 GPU 后端在批处理中发生显存不足或驱动超时重置，引擎自动切换分块重试并平滑降级至备用后端，队列绝不中断。

4. **三合一形态：原生 HiDPI 桌面工具 + CLI 命令行 + DaVinci OFX 插件**
   - **原生桌面工具**：经典 Windows 系统工具箱界面（Per-Monitor DPI v2 感知，2K/3K/4K 高分屏 150%/200% 缩放下文字与矢量重绘图标锐利清晰，内置 4K GPU 测速与照片参考线校准）。
   - **CLI 命令行**：`unjello probe` / `unjello hwinfo` / `unjello repair --backend auto --kernel adaptive_cubic`。
   - **DaVinci Resolve OpenFX 插件源码**（`plugins/ofx/`）：原生 C++ 32-bit 浮点插件（支持结构自适应抑噪、1D 4-tap 极速路径与 9:16 竖屏扫描轴），直接在调色时间线挂载免转码。

---

## 快速开始

### 1. 安装依赖

```powershell
# 基础安装（跨显卡 GPU Shader 重采样 + 经典原生界面 + 内置 FFmpeg）
pip install -r requirements.txt
pip install -e .

# NVIDIA 显卡推荐追加 CUDA / RAW 扩展：
pip install -r requirements-cuda.txt

# Intel Arc 核显 或 AMD 显卡推荐追加 DirectML / RAW 扩展：
pip install -r requirements-intel.txt
```

### 2. 启动经典原生桌面工具

双击 `scripts/launch_unjello.bat`，或在终端执行：

```powershell
python -m unjello
```

### 3. 命令行（CLI）用法

```powershell
# 查看本机 GPU 与自动选定的加速引擎（CUDA / Intel Arc / DirectML / QSV / NVDEC）
python -m unjello hwinfo

# 查看内置相机传感器读出时间数据库（111 组机身档案 / 24 个品牌，支持按品牌与型号搜索）
python -m unjello cameras --brand Sony
python -m unjello cameras --search R5

# 检测视频或照片元数据（格式、Log 曲线、是否含陀螺仪、Sony XAVC XML 与匹配的读出时间）
python -m unjello probe path/to/clip.mp4

# 自动修复视频（可按需通过 --camera 手动指定机身，或用 ~/.unjello/custom_cameras.json 扩展自定义机身）
python -m unjello repair path/to/clip.mp4 -o path/to/clip_unjello.mp4 --camera "Sony FX3"

# 修复单张照片或连拍文件夹（自动识别连拍序列）
python -m unjello repair path/to/photo.jpg -o path/to/photo_unjello.jpg
```

---

## 打包发布 Windows 独立免安装版 / 安装程序

仓库已内置一键本地打包脚本与 GitHub Actions 自动构建发布流（[.github/workflows/release.yml](.github/workflows/release.yml)）：

```powershell
# 1. 一键生成独立免安装版（含 UnJello.exe + 内置 FFmpeg + 111 组相机库 + 达芬奇 OFX 插件）
python scripts/build_release.py
# 输出位于 release/UnJello-v0.3.1-win64-portable.zip（解压后双击 UnJello.exe 即可运行，无需 Python）

# 2. （可选）使用 Inno Setup 6 生成标准 Windows Setup.exe 安装包
iscc packaging/UnJello.iss
```

> **开源仓库发布建议**：建议将编译好的 `.zip / .exe` 安装包上传至 GitHub 仓库右侧的 **Releases** 页面（或推送 `v*` 标签自动触发 GitHub Actions 编译并发布），避免将大体积二进制直接写入 `.git` 历史拖慢克隆速度。

---

## 编译 DaVinci Resolve OpenFX 插件（C++）

`plugins/ofx/` 提供了自包含的 C++ OpenFX（OFX）标准插件源码，可直接在 Windows 下通过 CMake + MinGW-W64 / MSVC 编译为 `.ofx` 动态库：

```powershell
cmake -S plugins/ofx -B plugins/ofx/build
cmake --build plugins/ofx/build --config Release
```

将生成的 `UnJello.ofx.bundle` 放入 `C:\Program Files\Common Files\OFX\Plugins\` 即可在 DaVinci Resolve 的 OpenFX 面板中加载。

---

## 项目结构

```text
├── data/
│   └── camera_readout_db.json    # 主流相机传感器 Readout Time 数据库（可社区 PR 扩充）
├── docs/
│   └── ARCHITECTURE.md           # 详细技术架构与无损色彩/DNG 原理说明
├── plugins/
│   └── ofx/                      # DaVinci Resolve / Nuke 原生 C++ OpenFX 插件
├── scripts/
│   └── launch_unjello.bat        # Windows 一键启动脚本
├── src/unjello/
│   ├── hardware.py               # DXGI / CUDA / Intel Arc / OpenGL / FFmpeg 硬件自动探测与路由
│   ├── camera_db.py              # 机型读出时间匹配引擎
│   ├── metadata.py               # Log/色彩/陀螺仪/连拍分组解析与元数据无损拷贝
│   ├── solver/                   # 陀螺仪 3D 解算、视频多帧光流、照片连拍/几何/参考线/ONNX 求解器
│   ├── resampler/                # GPU Shader (ModernGL) + CUDA + 高精度浮点重采样引擎
│   ├── pipeline/                 # 无损色彩视频管线 & 照片/Linear DNG 管线
│   ├── cli.py                    # 命令行接口
│   └── gui/                      # 经典 Windows 原生系统工具界面
└── tests/                        # 端到端物理合成果冻测试与硬件/数据库自检套件
```

---

## 欢迎贡献（开源社区）

特别欢迎通过 Pull Request 共同完善：
- `data/camera_readout_db.json`：补充更多机身型号与视频/静音快门模式的实测读出时间（ms）
- 更多相机厂商私有陀螺仪二进制解析器（Canon / Nikon / Panasonic / Fuji）
- 轻量化 ONNX 果冻位移场预测模型权重适配

## License

本项目基于 [MIT License](LICENSE) 开源。
