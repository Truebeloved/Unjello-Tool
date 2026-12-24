# UnJello 技术架构设计文档

## 1. 设计哲学：算子与原数据解耦

传统 AI 图像/视频修复工具往往将输入素材解码为 8-bit sRGB，交由端到端生成网络直接输出 RGB 像素。该模式对专业影像流程有致命缺陷：
- 破坏 10-bit/12-bit Log 曲线（S-Log3 / C-Log / V-Log 等）的高光滚降与色彩科学；
- 丢失 RAW 传感器的线性宽容度与白平衡无损调整空间；
- 引入神经网络纹理幻觉与噪点结构破坏。

**UnJello 采用严格的双轨解耦管线**：

```text
原始素材 (Log Video / RAW / TIFF / JPG)
   │
   ├──[轨 1: 代理分析轨]──► 轻量化代理帧 + 陀螺仪元数据 + 相机读出时间
   │                           │
   │                           ▼
   │                 运动求解器 (Gyro / Multi-Frame / Burst / AI ONNX / 几何参考线)
   │                           │
   │                           ▼
   │             32-bit Float 稠密二维位移场 WarpField(dx, dy) + 安全内接裁切框
   │                           │
   └──[轨 2: 原数据重采样轨]────┴──► GPU 高精度重采样 (Catmull-Rom / Lanczos3)
                                      │  * 零调色、零 LUT、零色调映射
                                      ▼
                    同格式无损色彩封装 + 元数据全量继承 (Log→Log, JPG→JPG, RAW→Linear DNG)
```

---

## 2. 自动引擎路由（Auto-Routing）

### 2.1 视频任务
1. **探测阶段**：使用 `ffprobe/ffmpeg` 与二进制轨道扫描检测视频是否内嵌 IMU 陀螺仪流（Sony RTMD、GoPro GPMF、DJI、CAMM）或同目录 `.csv/.json` 陀螺仪伴随文件。
2. **命中陀螺仪 -> 引擎 A（物理 3D 姿态反投影）**：
   - 从 `data/camera_readout_db.json` 匹配该机身与拍摄模式的传感器读出时间 $T_r$；
   - 对每一帧第 $y$ 行计算曝光时间戳 $t(y) = t_0 + \frac{y}{H} T_r$；
   - 将 $t(y)$ 时刻相对于帧中心时刻 $t_{\text{ref}}$ 的 3D 旋转增量 $\Delta R(y) \in SO(3)$ 投影到相机内参平面 $H(y) = K \Delta R(y) K^{-1}$，生成逐像素浮点坐标映射。
3. **无陀螺仪 / 局部运动 -> 引擎 B（多帧视觉光流 + 可选 ONNX AI）**：
   - 利用 $(t-1, t, t+1)$ 三帧构建双向稠密光流，估算时间连续速度场 $v(x, y)$；
   - 结合传感器读出占空比 $\gamma = T_r \cdot \text{FPS}$，将每个扫描行从曝光时刻 $t + \gamma(\frac{y}{H} - 0.5)$ 沿速度场精确对齐到中心全局快门时刻 $t$；
   - 若已安装 `.onnx` 深度学习果冻校正模型，直接由 `ONNXEngine` 推理稠密位移场。

### 2.2 照片任务
1. **连拍自动聚类（Burst Detection）**：扫描同目录下照片的 EXIF 精确拍摄时间（`SubSecDateTimeOriginal`）、相机型号与焦距。若相邻照片时间差 $\le 0.5\text{s}$ 且参数一致，自动归为同一连拍组，调用多帧光流速度场 + $T_r$ 精确还原单帧果冻。
2. **单张孤立照片**：
   - **自动几何斜切求解**：提取画面中强直线段（LSD/Hough），筛选近竖直建筑/电线杆结构，通过加权 RANSAC 估计逐行倾斜角与曲率参数；
   - **交互式参考线矫正**：摄影师在界面上标出 1~2 条现实中本应笔直或竖直的线段，算法直接解析求逆生成逐行校正位移场；
   - **ONNX AI 预测**：支持挂载单图果冻位移场模型。

---

## 3. 原数据保真策略

| 输入格式 | 输出格式 | 色彩与位深处理 | 元数据保真 |
| :--- | :--- | :--- | :--- |
| MP4 / MOV / MXF (8/10/12-bit Log) | 同容器后缀（或可选 ProRes 422 HQ） | 原 Log 空间重采样，不转 Rec.709，不套 LUT | 完整继承 `color_primaries` / `color_trc` / `colorspace` / 时间码 / 音频直拷 |
| JPG / PNG / TIFF / DNG | 原后缀 | 8/16-bit 原色域重采样 | 完整继承 EXIF / ICC Profile / XMP |
| 私有 RAW (`.ARW` / `.CR3` / `.NEF` / `.RAF`) | 行业标准 **Linear DNG** | 解码至相机原生 16-bit 线性空间后重采样（保留 100% 高光阴影宽容度） | 写入标准 DNG Tag + 色彩矩阵 + 全量 EXIF 继承（ExifTool / TIFF 标签迁移） |

---

## 4. 四层自愈式全硬件算子架构

UnJello 在启动时自动执行多层次硬件探测（`src/unjello/hardware.py`），并拦截伪装成 GPU 的软件渲染器（Microsoft Basic / GDI Generic / llvmpipe）：

1. **适配器枚举**：通过 Windows `dxgi.dll` 枚举所有物理显卡的精确名称、厂商 ID（NVIDIA `0x10DE` / Intel `0x8086` / AMD `0x1002`）与独立/共享显存，同时探测 `OpenCL` 与 `CUDA` 运行时。
2. **四层自愈重采样算子路由（`src/unjello/resampler/`）**：
   - **Tier 1 — NVIDIA CUDA Custom RawKernel**：融合抗振铃 Catmull-Rom + 紧致位移网格 + GPU 裁切，发挥 RTX 3060 12GB 满血算力；
   - **Tier 2 — OpenGL 3.3+ Zero-Copy Anti-Ringing Shader**：支持原生 3 通道 `RGB8 (f1)`、`RGB16 UNORM (nu2)` 与 `RGB32F (f4)` 零拷贝读写，带 2×2 邻域抗振铃包络钳位与自适应显存分块（VRAM Tiling）；
   - **Tier 3 — Cross-Vendor OpenCL (`cv2.UMat`)**：Intel Arc / AMD / NVIDIA 通用硬件加速，无 OpenGL 场景下无缝接管；
   - **Tier 4 — SIMD Multi-Threaded CPU Float32**：任意 GPU 运行时异常（OOM / TDR 驱动重置）自动触发分块重试并平滑降级至备用后端，保障长队列零崩溃。
3. **稳定性防护机制**：
   - **视频镜头硬切检测（Scene-Cut Guard）**：自动识别剪辑切换点，禁止跨镜头光流与跨镜头时域平滑，防止切点画面撕裂与裁切框塌缩；
   - **单图抗透视分离（Keystone-Immune IRLS）**：线性分离广角仰拍透视汇聚与果冻斜切，杜绝正常建筑广角照被误掰斜；
   - **NaN/Inf 与极端位移钳位**：全链路数值消毒 + 非阻塞 FFmpeg 异步管道排空，彻底杜绝长视频管道死锁。

---

## 5. 重采样额外噪声抑制架构

果冻效应几何矫正容易引入四类隐性额外噪声，UnJello 在信号处理底层逐一消除（无需破坏性 AI 涂抹）：
1. **插值核高频噪点放大与水平相位条纹（Phase-Banding）**：采用 `adaptive_cubic` 结构自适应核——利用 Immerkaer 快速拉普拉斯 MAD 实时估算图像噪底 $\sigma$，平坦暗部/高感区自动收敛至无过冲的 **Mitchell-Netravali (`B=1/3, C=1/3`)**，真实边缘使用 **2×2 邻域抗振铃 Catmull-Rom**，极微位移行（`< 0.012px`）直接位精确直通。
2. **高感噪点导致的光流位移场微抖（画面沸腾/Shimmer）**：仅在代理分析轨对高感素材执行保边预降噪，依据 $\sigma$ 动态抬高局部残差死区，并对紧致位移网格施加空间微平滑与 5-tap 镜头切点感知高斯时域平滑 `[0.06, 0.24, 0.40, 0.24, 0.06]`。
3. **Log 视频 `YUV ↔ RGB` 色彩矩阵往返量化噪声**：视频渲染管线全面升级为**原生平面 YUV GPU 重采样**，10-bit 码值经 `<< 6 / >> 6` 映射到原生 16-bit UNORM 纹理实现零矩阵漂移，`Y` 通道用结构自适应核、`U/V` 色度通道单独采用无振铃 Mitchell，彻底杜绝高感暗部彩色噪斑放大。
4. **8-bit 暗部渐变色带（Banding）**：仅对 8-bit 亮度/RGB 输出启用零均值三角概率分布（TPDF）亚 LSB 抖动（`±0.45 LSB`），10-bit/16-bit/float32 与色度平面保持纯位无抖动。

---

## 6. 插件化扩展（OpenFX）

`plugins/ofx/` 实现了符合 OpenFX 1.4 C ABI 规范的原生插件：
- 直接在 DaVinci Resolve / Nuke 的 32-bit 浮点时间线上读取源帧并做逐行果冻逆映射；
- 完全免去二次转码，真正实现 R3D / BRAW / ProRes RAW / S-Log3 时间线上的非破坏性果冻修复。
