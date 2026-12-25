# UnJello — 开源果冻效应（Rolling Shutter）几何矫正工具

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Platform: Windows 64-bit](https://img.shields.io/badge/Platform-Windows%2064--bit-0078D6.svg)](#)

**UnJello** 是一个面向视频与照片的开源果冻效应（Rolling Shutter）几何矫正工具与实验性工程实现，采用经典 Windows 原生桌面界面（Tkinter HiDPI）+ 命令行（CLI）+ C++ OpenFX（DaVinci Resolve）插件三合一结构。

---

## 先说实话：工作原理与能力边界（必读）

在下载或使用前，请先明确以下事实，避免误解：

1. **独立文件导出必然经过 `解码 -> 像素级几何重采样 -> 重新编码`**
   - 任何独立导出新文件的果冻矫正工具，在物理和编码原理上都**不可能做到“原视频码流直拷且不改像素”**——只有音频轨默认通过 FFmpeg `-c:a copy` 直拷（若源为未压缩 PCM 音频且导出 `.mp4`，则自动无损转封为 ALAC 避免封装报错），并同步复制章节（`-map_chapters 1`）与 Display Matrix 显示旋转角（兼容 FFmpeg 4~9 的竖拍视频）。
   - **`plugins/ofx/` 中的 C++17 OpenFX v2.0 插件**（`UnJello.ofx.bundle`）可在 DaVinci Resolve 的 32-bit 浮点时间线上直接作用于 **BRAW / R3D / ProRes RAW / Log / ACES**，省去中间转码文件（最终交付成片时 Resolve 仍会按交付格式编码）；支持**自动多帧时间光流（`t-1, t, t+1`）、3D 陀螺仪 SO(3) SLERP（`.gyro.csv`/`.gcsv`）/ UnJello 轨迹 CSV、以及手动精细微调**三种模式，且静态链接不依赖额外 MinGW DLL。
   - **关于“无损”与流元数据的真实边界**：
     * **色彩与原生位深链路**：视频全程在原生平面 YUV（8-bit / 10-bit / 12-bit，含 `yuvj*` Full-Range `pc` 保护）内做纯几何重映射，**不转 RGB、不套 LUT**；自动保留竖拍 `Display Matrix` 旋转信息。但需注意：**字幕、时间码轨、次要数据轨、VFR 可变帧率时间戳（输出强制 CFR）以及 HDR10+ / Dolby Vision RPU 动态元数据不会保留**；独立 CLI/GUI 无法直接解码封闭电影机 RAW（`.braw / .r3d`），此类素材请使用达芬奇 OFX 插件。
     * **编码压缩控制**：视频默认 `same` 档位是 `CRF 16` 高码率**有损**重编码；若需要重采样后的像素在**编码环节**零压缩损失，请选 **`ffv1_lossless`（支持 8/10/12-bit FFV1 MKV）** 或 **`h265_lossless`（8/10-bit `lossless=1` MP4）**——注意它仅代表编码环节数学无损，**不代表像素相对原片未变**。
     * **硬件编码约束**：显式指定 `--codec hw_qsv / hw_nvenc` 时若驱动不可用会**直接报错中止**（绝不静默降级）；`hw_auto` 遇到 `4:2:2 / 12-bit` 源拒绝静默降采样到 `4:2:0`，并显式输出警告。
     * **照片与 RAW 实情**：JPG 按原后缀重存（`quality=97`）会产生二次有损压缩，可改选 `--photo-format tiff` 或 `png`；厂商私有 RAW（`.ARW / .CR3 / .NEF / .RAF / .DNG` 等）通过内置 LibRaw (`rawpy`) 去马赛克为 16-bit 线性空间后，提取**每台相机真实的 `ColorMatrix1`（优先文件嵌入矩阵，其次 LibRaw 机身 `rgb_xyz_matrix`，缺失时回退标准线性 ProPhoto D50）**与 `AsShotNeutral`，并内置写入 `ExifIFD`（快门/光圈/ISO/焦距/镜头型号/拍摄时间），输出未压缩 16-bit **Linear DNG**（如未安装外部 `exiftool`，会如实标示 `metadata_preserved=False` 并提示原厂 MakerNotes/XMP 未复制；它不是未去马赛克的原始 Bayer 码流，但已通过独立 LibRaw 色彩与 EXIF 闭环验证）。
     * **安全裁切策略**：默认 `--crop-mode strict` 取全片所有非切点帧的 100% 严格交集（1 像素精度边界收紧，零边缘拉伸条纹）；可选 `percentile98` 牺牲极少数剧烈峰值帧边缘换取更大视野。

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
| **视频编码：FFV1 / H.265 编码数学无损** | ✅ 已实测全帧 Y+U+V 位精确 | `--codec ffv1_lossless`（支持 8/10/12-bit）与 `h265_lossless`，实测全片 Y/U/V 三平面逐像素一致（仅限编码环节） |
| **视频编码：Intel QSV 硬件编码** | ✅ 已实测（严格校验） | `--codec hw_qsv` 实测 `hevc_qsv` 10-bit + VUI（含 full-range）保留；驱动不可用时直接报错，拒绝静默降级 |
| **视频编码：NVIDIA NVENC 硬件编码** | ⚠️ 已接入 FFmpeg 参数 | `--codec hw_nvenc` 调用 `hevc_nvenc / h264_nvenc` + VUI BSF，无 N 卡环境已测 fail-fast，需 N 卡实机验证出片 |
| **视频求解：陀螺仪 SO(3) 旋转积分** | ⚠️ 已在合成数据验证 | 支持自定义 `--fov-deg / --focal-mm / --gyro-order / --gyro-signs / --gyro-offset-ms / --lens-k1/k2` 及 GPMF `ORIN+STMP` 解析；**真实相机使用仍需准确镜头 FOV、轴向与时间同步标定**（强鱼眼全自动方案推荐使用 Gyroflow） |
| **视频求解：二阶多帧光流** | ✅ 已实现（合成数据实测） | 两遍 `-noautorotate` 代理分析 + 强引用帧槽缓存 + 镜头硬切保护 + 5-tap 时域平滑 + 严格 100% 安全裁切 |
| **照片求解：连拍多帧 / 单图几何 / 参考线** | ✅ 已实现（合成数据实测） | 支持 2~3 帧连拍、单图抗广角透视分离（Huber IRLS）与交互式手动画参考线 |
| **相机传感器读出时间参考库** | ✅ 110 组参考初值（24 品牌） | 显式标注每条数据的 `basis`（公开评测参考 / 同传感器族估算 / 经验初值）；非实验室全模式标定，请按需用 `--readout-ms` 微调 |
| **照片 RAW → 16-bit Linear DNG** | ✅ 已通过独立 LibRaw 闭环实测 | 自动提取机身真实 `ColorMatrix1` + `AsShotNeutral` + 内置 `ExifIFD`（快门/光圈/ISO/镜头），独立 `rawpy` 回读零偏色；缺 `exiftool` 时如实告警（ACR/Lightroom 实机兼容性仍欢迎反馈） |
| **ONNX AI 位移场推理** | 🚧 仅预留接口，**不含内置模型权重** | 代码已实现 `ONNXDisplacementModel` 接口，但仓库**不附带**任何预训练 `.onnx` 权重文件 |
| **DaVinci Resolve OpenFX 插件 v2.0** | ✅ 已编译并通过 C++ 宿主实测 | 静态链接免外部 DLL；支持 **Mode 0 自动多帧光流（`t-1/t/t+1` HDR 32-bit 浮点）**、**Mode 1 3D 陀螺仪 SO(3) / UnJello 轨迹 CSV**、**Mode 2 手动精调**，适用于 BRAW/R3D/Log 无中间文件修复 |
| **真实相机实拍验证** | ✅ 已实测 Nikon Z 30，欢迎补充 | 已在实拍 Nikon Z 30 4K `yuvj420p(pc)` `.MOV` 与连拍 `.JPG` 验证（仍缺更多机身与真机 `.ARW/.CR3/.NEF` 样片） |

---

## 核心功能概要

- **110 组相机传感器读出时间参考库（24 个品牌，schema 3.0）**：每条档案明确标注数据依据（公开实测参考 / 全局快门规格 / 同传感器族估算 / 经验初值），支持按分辨率/帧率切换、Sony XAVC 伴随 XML 解析及 `~/.unjello/custom_cameras.json` 自定义覆盖。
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

# 查询内置相机读出时间参考库（110 组档案 / 24 个品牌）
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
