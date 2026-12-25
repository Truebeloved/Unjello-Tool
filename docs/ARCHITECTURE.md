# UnJello 技术架构与工程实情说明

## 1. 架构定位：混合式工程原型（Python 管线 + GPU 着色器 + FFmpeg + C++ OFX）

UnJello 当前版本的真实架构分为四层，不掩饰任何实现权衡：

```text
                ┌────────────────────────────────────────────────────┐
                │  外壳层: Tkinter HiDPI 桌面界面 / CLI / C++ OFX 插件 │
                └─────────────────────────┬──────────────────────────┘
                                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Python 控制与求解层 (src/unjello/)                                          │
│  • 元数据解析: FFmpeg stderr / Sony XAVC XML / Pillow EXIF / 110 机型参考库  │
│  • 运动求解: 纯 NumPy SO(3) SLERP 陀螺仪 / OpenCV DIS 二阶光流 / LSD+IRLS   │
│  • 输出数据: 紧致 32-bit Float 位移网格 WarpField(dx, dy) + 安全裁切框       │
└─────────────────────────┬──────────────────────────────────────────────────┘
                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  GPU / CPU 几何重采样算子层 (GLSL / CUDA C / OpenCL / OpenCV SIMD)           │
│  • OpenGL 3.3+ Shader (ModernGL): 原生 8-bit / 16-bit UNORM(nu2) + 显存分块  │
│  • CUDA C RawKernel (需安装 CuPy) / OpenCL cv2.UMat / CPU Float32 自愈兜底   │
└─────────────────────────┬──────────────────────────────────────────────────┘
                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  编解码封装层 (外部 FFmpeg CLI 管道 / Pillow / Linear DNG 1.4 写入器)        │
│  • 视频: 必然经过 解码 -> 原生平面 YUV 几何重采样 -> 重新编码 (音频 -c:a copy)│
│    - 数学无损档: FFV1 Level 3 (MKV) / libx265 lossless=1 (MP4)              │
│    - 硬件编码档: Intel QSV (hevc_qsv/h264_qsv) / NVIDIA NVENC + VUI BSF     │
│    - 常规高码率有损档: libx264 / libx265 CRF 16 / ProRes 422 HQ             │
│  • 照片: JPG 重存 Q97(有损) / 可选无损 TIFF/PNG / 私有 RAW -> Linear DNG     │
└────────────────────────────────────────────────────────────────────────────┘
```

### 已知架构权衡（为什么当前用 Python 而非全 C++/Rust）
- **现状优势**：重计算（GLSL/CUDA 像素重采样、OpenCV C++ 光流、FFmpeg C 编解码）实际都在 C/GPU 上执行，同时保持代码可读性与快速算法迭代。
- **已知短板**：视频帧通过操作系统管道在 `ffmpeg(解码) -> 系统内存 -> GPU 显存 -> 系统内存 -> ffmpeg(编码)` 之间复制，**不是**显存端到端零拷贝（Zero-Copy）。若未来演进为商业级超高速批量工具，应将视频主循环迁移至 C++ / Rust 并直接调用 `libavcodec` + D3D11/Vulkan/CUDA 显存互操作。

---

## 2. 色彩链路、重编码与 RAW 的真实边界

| 素材类型 | 几何重采样域 | 默认输出编码 | 数学无损编码选项 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **8/10/12-bit Log 视频** | 原生平面 YUV（不转 RGB、不套 LUT；`-noautorotate` + 保留 Display Matrix 旋转） | `libx265 / libx264 CRF 16`（有损） | `--codec ffv1_lossless` (8/10/12-bit MKV) 或 `h265_lossless` (MP4) | 仅编码环节数学无损，重采样必然改像素；保留主视频、音频直拷、章节与旋转角；不保留字幕/时间码轨/VFR/HDR10+动态元数据 |
| **JPG 照片** | 原生 RGB | 原后缀 JPG (`quality=97`, 有损重压) | `--photo-format tiff` 或 `png` | 如介意二次 JPEG 压缩，请选 TIFF/PNG 输出 |
| **PNG / TIFF 照片** | 原生 8/16-bit | 原后缀无损编码 | 原生即无损存储 | 仅几何重映射改像素，存储编码无压缩损失 |
| **厂商私有 RAW 照片** | LibRaw (`rawpy`) 解码为 16-bit 线性相机 RGB | **Linear DNG 1.4** | 未压缩 16-bit LinearRaw | 自动提取机身真实 `ColorMatrix1`（文件矩阵优先，其次 `rgb_xyz_matrix`，缺失时回退 ProPhoto D50）与 `AsShotNeutral`，内置写入 `ExifIFD`（快门/光圈/ISO/焦距/镜头）；缺 `exiftool` 时如实标记 `metadata_preserved=False` |
| **BRAW / R3D 电影机 RAW** | 达芬奇宿主 32-bit 浮点时间线 | **C++17 OpenFX v2.0 插件** | 无中间导出文件 | 独立 CLI/GUI 不直接解码封闭电影机 RAW；通过静态链接的 `UnJello.ofx.bundle`（支持 Mode 0 自动多帧光流、Mode 1 3D 陀螺仪 SO(3)/轨迹 CSV、Mode 2 手动精调）在达芬奇时间线上直接修复 |

---

## 3. 硬件加速实情与自愈降级链

1. **重采样算子路由**：`NVIDIA CUDA RawKernel (需装 cupy-cuda12x)` → `OpenGL 3.3+ Shader (Intel / NVIDIA / AMD 免配置直跑)` → `OpenCL (cv2.UMat)` → `CPU SIMD`。软件 OpenGL 渲染器（GDI Generic / Microsoft Basic / llvmpipe）会被自动拦截跳过；运行时 OOM 自动触发 2048px 显存分块重试与备用后端降级。
2. **视频硬件编码路由**：`--codec hw_qsv / hw_nvenc / hw_auto` 在运行前会先通过 FFmpeg 实测探测驱动可用性，并通过 `-bsf:v hevc_metadata / h264_metadata` 强制写回 CICP VUI 色彩标签，防止硬件编码器丢失 `bt2020 / HLG / PQ` 标记。
3. **ONNX AI 扩展钩子**：`src/unjello/solver/onnx_engine.py` 仅提供外部模型加载接口，仓库**不内置**预训练权重；默认求解完全依赖物理陀螺仪、二阶多帧光流与几何直线求解器。

---

## 4. 重采样抑噪与稳定性设计

1. **结构自适应抑噪核（`adaptive_cubic`）**：基于 Immerkaer 拉普拉斯 MAD 实时估算噪底 $\sigma$，未偏移行（`< 0.012px`）直接位精确直通，边缘用 2×2 抗振铃 Catmull-Rom，暗部平坦区平滑过渡至 Mitchell-Netravali，视频 U/V 色度通道单独使用无振铃 Mitchell。
2. **高感代理预降噪、镜头硬切保护与严格裁切**：仅在代理分析轨做保边预滤波（绝不改动原像素），遇到硬切镜头禁止跨镜头光流与跨镜头时域平滑；默认 `--crop-mode strict` 取全片非切点帧 100% 严格安全交集（零越界拉伸），可选 `percentile98` 牺牲至多 2% 峰值帧边缘以换取更少裁切。
