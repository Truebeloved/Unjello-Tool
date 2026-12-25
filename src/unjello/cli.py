"""Command-Line Interface for UnJello (batch scripting & hardware diagnostics)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __app_name__, __version__
from .camera_db import CameraDatabase
from .hardware import probe_hardware
from .metadata import classify_media_type, probe_photo, probe_video
from .pipeline.photo_pipe import PhotoRepairOptions, repair_photo
from .pipeline.video_pipe import VideoRepairOptions, repair_video


def _cmd_hwinfo() -> int:
    prof = probe_hardware()
    print(f"=== {__app_name__} v{__version__} 硬件与 GPU 加速探测 ===")
    for k, v in prof.to_rows():
        print(f"  {k:<30}: {v}")
    return 0


def _cmd_cameras(brand: str = "", search: str = "") -> int:
    db = CameraDatabase()
    items = db.search(query=search, brand=brand)
    print(f"=== 相机传感器读出时间参考库 (共 {len(db.cameras)} 条档案 / {len(db.brands)} 个品牌 | 匹配 {len(items)} 条) ===")
    print("注: 数值为公开评测参考或同类估算初值，实际读出时间受分辨率/编码/固件影响，可用 --readout-ms 微调。")
    print(f"{'品牌':<11} {'机型':<28} {'数据依据':<14} {'静音照片':>7}  {'视频模式读出 (ms)'}")
    print("-" * 112)
    for c in items:
        print(
            f"{c.brand:<11} {c.model:<28} {c.basis_label:<14} {c.photo_silent_ms:>6.1f}  {c.video_modes_summary()}"
        )
    return 0


def _cmd_probe(target: Path) -> int:
    if not target.exists():
        print(f"错误: 文件不存在: {target}", file=sys.stderr)
        return 1
    db = CameraDatabase()
    mtype = classify_media_type(target)
    if mtype == "video":
        vm = probe_video(target, db=db)
        print(f"[视频] {vm.path}")
        print(f"  分辨率/帧率 : {vm.width}x{vm.height} @ {vm.fps:.3f} fps ({vm.frame_count} 帧)")
        if abs(vm.rotation_deg) > 1e-3:
            print(f"  显示旋转角  : {vm.rotation_deg:+.1f}° (Display Matrix，处理时自动保留)")
        print(f"  编码/位深   : {vm.codec_name} | {vm.pix_fmt} ({vm.bit_depth}-bit)")
        print(f"  Log/色彩    : {vm.log_profile} (prim={vm.color_primaries}, trc={vm.color_transfer}, cs={vm.color_space})")
        print(f"  陀螺仪轨道  : {vm.gyro_source}")
        print(f"  传感器读出  : {vm.readout_ms:.1f} ms ({vm.readout_source})")
        print(f"  自动路由    : {vm.recommended_engine}")
        return 0
    if mtype in ("photo", "raw_photo"):
        pm = probe_photo(target, db=db)
        print(f"[照片] {pm.path}")
        print(f"  分辨率/格式 : {pm.width}x{pm.height} | {pm.format_name} -> 输出 {pm.output_extension}")
        print(f"  相机机型    : {pm.camera_make} {pm.camera_model}")
        print(f"  拍摄时间    : {pm.datetime_str or '未标注'}")
        print(f"  传感器读出  : {pm.readout_ms:.1f} ms ({pm.readout_source})")
        print(f"  自动路由    : {pm.recommended_engine}")
        return 0
    if mtype == "cinema_raw":
        print(
            f"[提示] {target.name} 属于封闭电影机 RAW 格式（BRAW/R3D），FFmpeg 无法直接解码或写出。\n"
            f"  推荐方案: 将 `DaVinci_OFX_Plugin/UnJello.ofx.bundle` 安装至达芬奇 OpenFX 插件目录，\n"
            f"  在 32-bit 浮点时间线上直接无中间文件修复（支持自动多帧光流与陀螺仪 CSV）。"
        )
        return 2
    print(f"不支持的文件类型: {target}")
    return 2


def _cmd_repair(args: argparse.Namespace) -> int:
    src = Path(args.input)
    if not src.exists():
        print(f"错误: 文件不存在: {src}", file=sys.stderr)
        return 1

    out = Path(args.output) if args.output else None
    mtype = classify_media_type(src)
    db = CameraDatabase()

    # Allow `--camera "Sony FX3"` override when transcoded footage lost camera metadata
    readout_override = args.readout_ms
    if readout_override is None and getattr(args, "camera", None):
        if mtype == "video":
            vm_tmp = probe_video(src, db=db)
            ms_c, src_c = db.get_video_readout_ms(args.camera, vm_tmp.width, vm_tmp.height, vm_tmp.fps)
            readout_override = ms_c
            print(f"[机身覆盖] 匹配 {src_c} -> readout={ms_c:.1f} ms")
        elif mtype in ("photo", "raw_photo"):
            ms_c, src_c = db.get_photo_readout_ms(args.camera, silent_shutter=True)
            readout_override = ms_c
            print(f"[机身覆盖] 匹配 {src_c} -> readout={ms_c:.1f} ms")

    if mtype == "cinema_raw":
        print(
            f"错误: {src.name} 属于封闭电影机 RAW 格式（BRAW/R3D），独立命令行工具无法直接解码或写回原格式。\n"
            f"请使用达芬奇 OpenFX 插件（DaVinci_OFX_Plugin/UnJello.ofx.bundle）在 32-bit 浮点时间线上直接修复。",
            file=sys.stderr,
        )
        return 2

    if mtype == "video":
        signs_tuple = (1.0, 1.0, 1.0)
        if args.gyro_signs:
            parts = [float(x.strip()) for x in args.gyro_signs.split(",")]
            if len(parts) == 3:
                signs_tuple = (parts[0], parts[1], parts[2])
        opts = VideoRepairOptions(
            auto_crop=not args.no_crop,
            crop_mode=args.crop_mode,
            keep_aspect=args.keep_aspect,
            readout_ms_override=readout_override,
            engine_mode=args.engine,
            backend=args.backend,
            kernel=args.kernel,
            gyro_file_override=Path(args.gyro) if args.gyro else None,
            focal_length_mm=args.focal_mm,
            fov_deg=args.fov_deg,
            gyro_axis_order=args.gyro_order,
            gyro_axis_signs=signs_tuple,
            gyro_time_offset_ms=args.gyro_offset_ms,
            lens_k1=args.lens_k1,
            lens_k2=args.lens_k2,
            output_master_codec=args.codec,
            export_ofx_track_path=Path(args.export_ofx_track) if args.export_ofx_track else None,
        )

        def v_prog(cur: int, tot: int, msg: str) -> None:
            if cur == 1 or cur % 15 == 0 or cur >= tot:
                print(f"\r  {msg}", end="", flush=True)

        res = repair_video(src, output_path=out, options=opts, progress_cb=v_prog)
        print()
        print(f"[完成] 输出文件: {res.output_path}")
        print(f"  解算引擎  : {res.engine_used}")
        print(f"  重采样后端: {res.resampler_backend}")
        codec_tag = "编码环节数学无损 (重采样已改像素)" if res.codec_lossless else "有损重编码"
        if res.encoder_fallback:
            codec_tag += " [已触发回退]"
        print(f"  输出编码  : {res.encoder_used} ({codec_tag})")
        print(f"  画幅变化  : {res.original_size[0]}x{res.original_size[1]} -> {res.output_size[0]}x{res.output_size[1]}")
        print(f"  输入/输出位深: {res.input_bit_depth}-bit -> {res.output_bit_depth}-bit | {res.log_profile_preserved}")
        if abs(res.rotation_deg_preserved) > 1e-3:
            print(f"  显示旋转角: {res.rotation_deg_preserved:+.1f}° (Display Matrix 已保留)")
        for w_msg in res.encoder_warnings:
            print(f"  [注意] {w_msg}")
        return 0

    if mtype in ("photo", "raw_photo"):
        opts_p = PhotoRepairOptions(
            auto_crop=not args.no_crop,
            keep_aspect=args.keep_aspect,
            readout_ms_override=readout_override,
            backend=args.backend,
            kernel=args.kernel,
            output_format_policy=args.photo_format,
            burst_neighbor_path=Path(args.burst_neighbor) if args.burst_neighbor else None,
            burst_delta_t_sec=args.burst_dt,
        )
        res_p = repair_photo(src, output_path=out, options=opts_p)
        print(f"[完成] 输出文件: {res_p.output_path}")
        print(f"  求解算法  : {res_p.method_used} ({res_p.notes})")
        print(f"  重采样后端: {res_p.resampler_backend}")
        print(f"  画幅变化  : {res_p.original_size[0]}x{res_p.original_size[1]} -> {res_p.output_size[0]}x{res_p.output_size[1]}")
        if res_p.color_calibration_source:
            print(f"  色彩标定  : {res_p.color_calibration_source}")
        print(f"  元数据状态: {res_p.metadata_status or ('已保留' if res_p.metadata_preserved else '部分保留')}")
        for mw in res_p.metadata_warnings:
            print(f"  [注意] {mw}")
        return 0

    print(f"不支持的文件类型: {src}", file=sys.stderr)
    return 2


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="unjello",
        description="UnJello — 开源果冻效应 (Rolling Shutter) GPU 几何矫正工具",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="启动经典 Windows 原生桌面界面")
    sub.add_parser("hwinfo", help="探测本机 GPU (CUDA / Intel Arc / DirectML / FFmpeg)")
    p_cam = sub.add_parser("cameras", help="查询内置相机传感器读出时间数据库 (支持按品牌/型号搜索)")
    p_cam.add_argument("--brand", default="", help="按品牌筛选 (如 Sony / Canon / Nikon / DJI / Apple)")
    p_cam.add_argument("--search", default="", help="按机型或代号关键词搜索 (如 FX3 / R5 / ILCE-7M4)")

    p_probe = sub.add_parser("probe", help="探测单个视频或照片的元数据、Log 曲线与陀螺仪轨")
    p_probe.add_argument("input", help="输入视频或照片路径")

    p_rep = sub.add_parser("repair", help="修复单个视频或照片的果冻效应")
    p_rep.add_argument("input", help="输入视频或照片路径")
    p_rep.add_argument("-o", "--output", help="输出路径 (默认自动在原目录生成 *_unjello)")
    p_rep.add_argument("--backend", choices=("auto", "cuda", "gpu_gl", "opencl", "cpu"), default="auto", help="GPU/CPU 重采样后端")
    p_rep.add_argument(
        "--kernel",
        choices=("adaptive_cubic", "antiring", "mitchell", "catmull_rom", "fast_cubic"),
        default="adaptive_cubic",
        help="重采样算子核 (默认 adaptive_cubic: 边缘抗振铃锐利 + 暗部/高感无噪点放大)",
    )
    p_rep.add_argument("--engine", choices=("auto", "gyro", "visual_hybrid", "visual_scanline"), default="auto", help="视频求解引擎")
    p_rep.add_argument(
        "--codec",
        choices=("same", "ffv1_lossless", "h265_lossless", "prores_hq", "hw_auto", "hw_qsv", "hw_nvenc", "h265_10bit", "h264"),
        default="same",
        help="视频重编码档位 (ffv1_lossless/h265_lossless 为编码环节数学无损; hw_qsv/hw_nvenc 为硬件编码; same 为 CRF 16 高码率有损)",
    )
    p_rep.add_argument(
        "--photo-format",
        choices=("same", "tiff", "png"),
        default="same",
        help="非 RAW 照片输出格式 (same 保持原后缀，JPG 会以 Q97 重存；选 tiff/png 可避免二次有损压缩)",
    )
    p_rep.add_argument("--readout-ms", type=float, default=None, help="手动覆盖传感器读出时间 (毫秒)")
    p_rep.add_argument("--camera", default=None, help="手动指定相机型号以查表获取读出时间 (如 'Sony FX3' / 'Canon R5')")
    p_rep.add_argument("--gyro", default=None, help="指定伴随陀螺仪文件 (.csv / .gcsv / .json)")
    p_rep.add_argument("--focal-mm", type=float, default=None, help="陀螺仪模式: 35mm 等效焦距 (如 24 / 35 / 50)")
    p_rep.add_argument("--fov-deg", type=float, default=None, help="陀螺仪模式: 镜头水平视场角 FOV (度，优先于 --focal-mm)")
    p_rep.add_argument("--gyro-order", default="xyz", help="陀螺仪三轴顺序映射 (如 xyz / yxz / zxy)")
    p_rep.add_argument("--gyro-signs", default="1,1,1", help="陀螺仪三轴符号 (如 1,1,1 或 1,-1,1)")
    p_rep.add_argument("--gyro-offset-ms", type=float, default=0.0, help="陀螺仪相对视频的时间同步偏移 (毫秒)")
    p_rep.add_argument("--lens-k1", type=float, default=0.0, help="镜头径向畸变系数 k1 (鱼眼/超广角)")
    p_rep.add_argument("--lens-k2", type=float, default=0.0, help="镜头径向畸变系数 k2")
    p_rep.add_argument("--burst-neighbor", default=None, help="指定相邻连拍参考照片路径")
    p_rep.add_argument("--burst-dt", type=float, default=0.1, help="连拍帧间隔时间 (秒，当 EXIF 亚秒相同或缺失时使用)")
    p_rep.add_argument("--export-ofx-track", default=None, help="额外导出逐帧运动轨迹 CSV，供达芬奇 OFX 插件直接加载")
    p_rep.add_argument("--crop-mode", choices=("strict", "percentile98"), default="strict", help="裁切策略: strict=全片100%%无越界(默认), percentile98=少裁但极少数峰值帧边缘钳位")
    p_rep.add_argument("--no-crop", action="store_true", help="禁用自动安全裁切")
    p_rep.add_argument("--keep-aspect", action="store_true", help="裁切时保持原始画幅比例")

    args = parser.parse_args(argv)
    if args.command is None or args.command == "gui":
        from .gui.app import launch_gui

        launch_gui()
        return 0
    if args.command == "hwinfo":
        return _cmd_hwinfo()
    if args.command == "cameras":
        return _cmd_cameras(brand=args.brand, search=args.search)
    if args.command == "probe":
        return _cmd_probe(Path(args.input))
    if args.command == "repair":
        return _cmd_repair(args)
    return 0
