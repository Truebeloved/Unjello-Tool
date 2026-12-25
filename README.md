# UnJello — 开源果冻效应（Rolling Shutter）几何矫正工具

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Platform: Windows 64-bit](https://img.shields.io/badge/Platform-Windows%2064--bit-0078D6.svg)](#)

**UnJello** 是一个面向视频与照片的开源果冻效应（Rolling Shutter）几何矫正工具与实验性工程实现，采用经典 Windows 原生桌面界面（Tkinter HiDPI）+ 命令行（CLI）+ C++ OpenFX（DaVinci Resolve）插件三合一结构。

---

## 先说实话：工作原理与能力边界（必读）

在下载或使用前，请先明确以下事实，避免误解：

1. **独立文件导出必然经过 `解码 -> 像素级几何重采样 -> 重新编码`**
   - 任何独立导出新文件的果冻矫正工具，在物理和编码原理上都**不可能做到“原视频码流直拷且不改像素”**——只有音频轨通过 FFmpeg `-c:a copy` 保持原码流直拷。
   - **唯一不需要重新编码导出文件的方式**，是使用 `plugins/ofx/` 里的 C++ OpenFX 插件，在 DaVinci Resolve 时间线上直接做 32-bit 浮点实时几何矫正。
   - **关于“无损”的准确定义**：
     * **色彩与元数据保真**：视频全程在原生平面 YUV（8-bit / 10-bit）内做纯几何坐标重映射，**不转 RGB、不套 LUT、不做色调映射**，保留原文件的色彩标签（`color_primaries / color_trc / colorspace`）与容器元数据；照片保留 EXIF / ICC。
     * **编码压缩控制**：视频默认 `same` 档位是 `CRF 16` 高码率**有损**重编码；如果你需要重采样后的像素在编码环节**零压缩损失**，请显式选择 **`ffv1_lossless`（FFV1 数学无损 MKV）** 或 **`h265_lossless`（x265 `lossless=1` 数学无损 MP4）**。
     * **照片与 RAW 实情**：JPG 按原后缀重存（`quality=97`）会产生二次有损压缩，可改选 `--photo-format tiff` 或 `png` 避免二次有损；厂商私有加密 RAW（`.ARW / .CR3 / .NEF / .RAF`）通过 LibRaw（`rawpy`）去马赛克为 16-bit 线性 RGB 后写入 **Linear DNG 1.4**——它是标准线性真 RAW，但**不是**保留原始未去马赛克 Bayer 码流的原厂私有文件。

2. **技术栈实情（Python 调度 + GPU Shader + 外部 FFmpeg 进程，非纯 C++/Rust 零拷贝）**
   - 主程序界面、任务调度与管线控制由 **Python** 编写；
   - 像素重采样运行在 **OpenGL 3.3+ GLSL 着色器**（ModernGL）、**OpenCL (`cv2.UMat`)** 或 **CUDA C RawKernel**（需自装 CuPy）上；
   - 视频解码与编码（包括 Intel QSV / NVIDIA NVENC 硬件编码）通过调用外部 **FFmpeg C 二进制进程** 完成，**并非**自研 C/C++ `libavcodec` 显存零拷贝硬解硬编链路。因此帧数据仍需在 FFmpeg 管道、系统内存与 GPU 显存之间往返拷贝，无法达到纯 C++/Rust 显存直通架构的极限吞吐。

3. **当前各模块真实状态一览**

| 模块 / 功能 | 当前真实状态 | 说明与前提条件 |
| :--- | :--- | :--- |
| **OpenGL 3.3+ GPU 几何重采样** | ✅ 已实现并实测 | 跨厂商支持 Intel / NVIDIA / AMD；原生 8-bit / 16-bit UNORM (`nu2`) + 显存分块 + 结构自适应抑噪核 (`adaptive_cubic`) |
| **OpenCL GPU 通用重采样** | ✅ 已实现并实测 | 通过 `cv2.UMat` 调用驱动自带 OpenCL，作为 OpenGL 不可用时的备用后端 |
| **NVIDIA CUDA RawKernel** | ⚠️ 已实现代码，需手动装 CuPy | 需在 NVIDIA 机器安装 `requirements-cuda.txt`（含 `cupy-cuda12x`），未在本机无 N 卡环境实跑 |
| **视频编码：FFV1 / H.265 数学无损** | ✅ 已实现并实测位精确 | `--codec ffv1_lossless` / `h265_lossless`，实测编码后回读与重采样输出逐像素一致 |
| **视频编码：Intel QSV 硬件编码** | ✅ 已接入并实测 | `--codec hw_qsv` / `hw_auto` 调用 FFmpeg `hevc_qsv / h264_qsv` + `hevc_metadata` VUI 色彩标签保留 |
| **视频编码：NVIDIA NVENC 硬件编码** | ⚠️ 已接入 FFmpeg 参数 | `--codec hw_nvenc` / `hw_auto` 调用 `hevc_nvenc / h264_nvenc` + VUI BSF，需 N 卡实机验证 |
| **视频求解：陀螺仪 SO(3) SLERP** | ✅ 已实现（合成数据实测） | 支持 `.csv / .gcsv / .json` 伴随文件与基础 GoPro GPMF 二进制解析；Sony RTMD 仅做轨道探测，暂未内置私有二进制解码 |
| **视频求解：二阶多帧光流** | ✅ 已实现（合成数据实测） | 两遍代理分析 + 镜头硬切保护 + 5-tap 时域平滑 + 98% 分位全局裁切 |
| **照片求解：连拍多帧 / 单图几何 / 参考线** | ✅ 已实现（合成数据实测） | 支持 2~3 帧连拍、单图抗广角透视分离（Huber IRLS）与交互式手动画参考线 |
| **ONNX AI 位移场推理** | 🚧 仅预留接口，**不含内置模型权重** | 代码已实现 `ONNXDisplacementModel` 接口，但仓库**不附带**任何预训练 `.onnx` 权重文件 |
| **DaVinci Resolve OpenFX 插件** | ✅ 已可编译（C++17） | `plugins/ofx/` 可通过 CMake 编译出 `.ofx`，仅实现了基础扫描行斜切/曲率/缩放/抑噪参数，尚未接入自动光流 |
| **真实相机实拍验证** | 🚧 待补充 | 目前自动化测试（`tests/`）以合成几何/运动仿真为主，欢迎社区提交实拍样片与反馈 |

---

## 核心功能概要

- **111 组相机传感器读出时间库（24 个品牌）**：覆盖 Sony、Canon、Nikon、Fujifilm、Panasonic、Blackmagic、RED、ARRI、Leica、Hasselblad、GoPro、DJI、Insta360、Apple 等主流机身，支持按分辨率/帧率切换读出时间、Sony XAVC 伴随 XML（`*M01.XML`）解析及 `~/.unjello/custom_cameras.json` 自定义扩展。
- **结构自适应抑噪重采样算子（`adaptive_cubic`）**：自动估算画面噪底，未偏移行精确直通，真实边缘采用抗振铃 Catmull-Rom，暗部平坦区过渡至 Mitchell-Netravali，视频 U/V 色度通道单独采用无振铃 Mitchell，减少重采样噪点放大与水平相位条纹。
- **原生 HiDPI 经典工具箱界面**：开启 Windows Per-Monitor DPI v2 感知，提供硬件探测树、任务队列、可搜索机身数据库、照片参考线交互画布与 4K 重采样测速。

---

## 快速开始

### 1. 安装依赖（源码运行）

```powershell
# 基础安装（OpenGL Shader + OpenCL + 原生 GUI + 内置 FFmpeg，无需 SciPy）
pip install -r requirements.txt
pip install -e .

# NVIDIA 显卡用户（启用 CUDA RawKernel 与 LibRaw 私有 RAW 读取）：
pip install -r requirements-cuda.txt

# Intel / AMD 显卡用户（追加 LibRaw 私有 RAW 读取）：
pip install -r requirements-intel.txt
```

### 2. 启动桌面工具

双击 `scripts/launch_unjello.bat`，或在终端执行：

```powershell
python -m unjello
```

### 3. 命令行（CLI）用法

```powershell
# 查看本机 GPU 探测与重采样后端路由
python -m unjello hwinfo

# 查询内置相机读出时间库（111 组档案 / 24 个品牌）
python -m unjello cameras --brand Sony
python -m unjello cameras --search R5

# 探测视频或照片元数据
python -m unjello probe path/to/clip.mp4

# 修复视频（可选编码档位：same | ffv1_lossless | h265_lossless | prores_hq | hw_auto | hw_qsv | hw_nvenc）
python -m unjello repair path/to/clip.mp4 --codec ffv1_lossless --camera "Sony FX3"

# 修复照片（非 RAW 照片可选 --photo-format tiff / png 避免二次 JPG 有损压缩）
python -m unjello repair path/to/photo.jpg --photo-format tiff
```

---

## 打包 Windows 独立便携版 & 编译 OFX 插件

```powershell
# 构建独立便携包（生成 release/UnJello-v<ver>-win64-portable.zip，约 89 MB，含 FFmpeg 与 OFX 插件）
python scripts/build_release.py

# 单独编译 DaVinci Resolve OpenFX 插件（C++17）
cmake -S plugins/ofx -B plugins/ofx/build
cmake --build plugins/ofx/build --config Release
```

仓库已配置 GitHub Actions（[.github/workflows/release.yml](.github/workflows/release.yml)）与 Inno Setup 脚本（[packaging/UnJello.iss](packaging/UnJello.iss)），推送 `v*` 标签即可在 GitHub Releases 自动发布压缩包与安装程序。

---

## 开源协议与贡献

本项目采用 [MIT License](LICENSE) 开源。特别欢迎贡献：
- 真实相机实拍果冻样本与效果对比评测；
- `data/camera_readout_db.json` 更多机型实测读出时间；
- Sony RTMD / DJI 等厂商私有陀螺仪二进制解析器；
- 面向未来的纯 C++ / Rust + 显存零拷贝（libavcodec + Vulkan/D3D12）重构探索。
