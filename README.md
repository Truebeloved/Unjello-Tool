# UnJello — 开源无损果冻效应（Rolling Shutter）修复工具
# UnJello — 果冻效应（Rolling Shutter）修复工具

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Platform: Windows Native](https://img.shields.io/badge/Platform-Windows%20Native-0078D6.svg)](#)
[![GPU: CUDA | Intel Arc | Vulkan/GL](https://img.shields.io/badge/GPU-CUDA%20%7C%20Intel%20Arc%20%7C%20DirectML%20%7C%20OpenGL-orange.svg)](#硬件自动适配机制)

**UnJello** 是一款面向摄影师与影视后期工作流的开源果冻效应（Rolling Shutter）矫正引擎与原生桌面工具，采用经典系统级工具界面风格（类似 Windows 设备管理器 / CPU-Z / HWiNFO），零冗杂动效，专注**高精度几何矫正**与**原数据无损保真**。
**UnJello** 是一款面向摄影师与影视后期工作流的开源果冻效应（Rolling Shutter）矫正引擎与原生桌面工具，专注**高精度几何矫正**与**原数据无损保真**。

---

## 核心特性

1. **只算“位移场”，绝不篡改像素色彩（原数据域重采样）**
1. **原数据域重采样**
   - 算法/AI 仅在代理图上输出 32-bit 浮点二维几何位移场（Warp Field），最终重采样直接在**原始高比特率 Log / 线性 RAW 数值域**通过 GPU 高精度插值（Catmull-Rom / Lanczos）完成。
   - **Log 视频进 -> Log 视频出**：不套 LUT、不做色调映射、保留原色彩空间标签（`S-Log3` / `C-Log` / `V-Log` / `N-Log` / `F-Log` / `HLG` / `PQ`）、时间码、音频轨无损直拷。
   - **常规图片（JPG / PNG / TIFF / DNG）同格式进出**：保留完整 EXIF / ICC / 拍摄元数据。
   - **厂商私有 RAW（`.ARW` / `.CR3` / `.NEF` / `.RAF`）输出行业标准 Linear DNG**：由于厂商私有 RAW 加密封闭且 Bayer 阵列不可直接做非整数扭曲，采用与 Adobe / DxO PureRAW 相同的国际标准真 RAW 路线，保留 100% 线性动态范围与全部 EXIF/色彩矩阵信息。

2. **多引擎自动路由（Auto-Routing）**
   - **视频模式**：
     - **引擎 A（陀螺仪物理级解算）**：自动探测 Sony RTMD / GoPro GPMF / DJI / Sidecar CSV/JSON 陀螺仪数据，结合内置**相机传感器读出时间库（Readout Time DB）**精确反算每一行 3D 姿态。
     - **引擎 B（多帧视觉光流 / ONNX AI 位移场）**：无陀螺仪数据或存在局部运动物体时自动接管，联合前后帧估计逐行速度与局部形变场。
   - **照片模式**：
     - **连拍多帧模式（Burst）**：自动扫描同目录下毫秒级连拍序列（按 `SubSecDateTimeOriginal` 与焦段分组），借助相邻帧精准反推扫描位移。
     - **单图模式**：支持内置直线几何斜切求解（Manhattan / LSD 建筑垂直线约束）、ONNX AI 位移场插件接口，以及**交互式参考线矫正**（手动画 1~2 条本应笔直/竖直的参考线即可精确拉直）。

<<<<<<< HEAD
3. **四层自愈式全显卡硬件加速架构**
   - 启动即自动通过 Windows DXGI + CUDA + OpenGL + OpenCL + ONNX Runtime 探测本机硬件（自动拦截并跳过 RDP/软件渲染器）：
     - **层级 1 — NVIDIA CUDA 定制 RawKernel**（如 RTX 3060 12GB）：融合抗振铃 Catmull-Rom + 紧致位移网格插值 + GPU 端直接裁切 + NVDEC/NVENC。
     - **层级 2 — OpenGL 3.3+ 零拷贝原生位深 Shader**（如 Intel Arc B390 / NVIDIA / AMD）：原生 3 通道 `RGB8` / **16-bit UNORM `RGB16 (nu2)`** 零转换直传直读，内置 **抗振铃（Anti-Ringing）16-tap Catmull-Rom** 算子与 **自适应显存分块（VRAM Tiling）**（轻松处理 50MP–100MP RAW 与 8K 素材，零接缝不爆显存）。
     - **层级 3 — 跨厂商 OpenCL GPU 算子（`cv2.UMat`）**：Intel / AMD / NVIDIA 驱动自带，无 OpenGL 环境（如远程桌面）无缝接管。
     - **层级 4 — 多线程 SIMD CPU Float32 + 运行时自愈降级**：若任意 GPU 后端在批处理中发生显存不足或驱动超时重置，引擎自动切换分块重试并平滑降级至备用后端，队列绝不中断。
=======
3. **全显卡自动探测与硬件加速**
   - 启动即自动通过 Windows DXGI + OpenGL + CUDA + ONNX Runtime 探测本机所有显卡与加速能力：
     - **NVIDIA 显卡**：自动优先启用 **CUDA / TensorRT + NVDEC/NVENC + GPU Shader 重采样**。
     - **Intel 核显/独显**：自动启用 **OpenGL/Vulkan GPU Shader 重采样 + Intel QSV 10-bit 硬件编解码 + OpenVINO / DirectML**。
     - **AMD / 其他显卡**：自动启用 **DirectML + OpenGL GPU Shader**，极端情况下平滑降级至 32-bit 浮点 CPU 兜底。
>>>>>>> 82214e6647447676b20931049df4e96e4bd0dc54

4. **三合一形态：原生 HiDPI 桌面工具 + CLI 命令行 + DaVinci OFX 插件**
   - **原生桌面工具**：经典 Windows 系统工具箱界面（Per-Monitor DPI v2 感知，2K/3K/4K 高分屏 150%/200% 缩放下文字与矢量重绘图标锐利清晰，内置 4K GPU 测速与照片参考线校准）。
   - **CLI 命令行**：`unjello probe` / `unjello hwinfo` / `unjello repair --backend ... --kernel antiring`。
   - **DaVinci Resolve OpenFX 插件源码**（`plugins/ofx/`）：原生 C++ 32-bit 浮点插件（支持 1D 4-tap 极速路径与 9:16 竖屏扫描轴），直接在调色时间线挂载免转码。

---

## 快速开始

### 1. 安装依赖

```powershell
# 基础安装（跨显卡 GPU Shader 重采样 + 经典原生界面 + 内置 FFmpeg）
pip install -r requirements.txt
pip install -e .

# NVIDIA 显卡（例如 RTX 3060 12GB）推荐追加 CUDA / RAW 扩展：
# NVIDIA 显卡推荐追加 CUDA / RAW 扩展：
pip install -r requirements-cuda.txt

# Intel Arc 核显（例如 Arc B390）或 AMD 显卡推荐追加 DirectML / RAW 扩展：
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

# 查看内置相机传感器读出时间数据库
python -m unjello cameras

# 检测视频或照片元数据（格式、Log 曲线、是否含陀螺仪、匹配的传感器读出时间）
python -m unjello probe path/to/clip.mp4

# 自动修复视频（自动选择 陀螺仪 或 多帧视觉引擎，保持原格式与色彩元数据）
python -m unjello repair path/to/clip.mp4 -o path/to/clip_unjello.mp4

# 修复单张照片或连拍文件夹（自动识别连拍序列）
python -m unjello repair path/to/photo.jpg -o path/to/photo_unjello.jpg
```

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
