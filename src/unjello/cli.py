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


def _cmd_cameras() -> int:
    db = CameraDatabase()
    print(f"=== 内置传感器读出时间库 ({len(db.cameras)} 款机型) ===")
    print(f"{'品牌':<12} {'机型':<28} {'内嵌陀螺仪':<14} {'静音照片(ms)':>12} {'默认视频(ms)':>12}")
    print("-" * 84)
    for c in db.cameras:
        gyro = c.gyro_format if c.gyro_embedded else "无"
        print(
            f"{c.brand:<12} {c.model:<28} {gyro:<14} {c.photo_silent_ms:>12.1f} {c.video_modes.get('default', 18.0):>12.1f}"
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
    print(f"不支持的文件类型: {target}")
    return 2


def _cmd_repair(args: argparse.Namespace) -> int:
    src = Path(args.input)
    if not src.exists():
        print(f"错误: 文件不存在: {src}", file=sys.stderr)
        return 1

    out = Path(args.output) if args.output else None
    mtype = classify_media_type(src)

    if mtype == "video":
        opts = VideoRepairOptions(
            auto_crop=not args.no_crop,
            keep_aspect=args.keep_aspect,
            readout_ms_override=args.readout_ms,
            engine_mode=args.engine,
            backend=args.backend,
            kernel=args.kernel,
            gyro_file_override=Path(args.gyro) if args.gyro else None,
            output_master_codec=args.codec,
        )

        def v_prog(cur: int, tot: int, msg: str) -> None:
            if cur == 1 or cur % 15 == 0 or cur >= tot:
                print(f"\r  {msg}", end="", flush=True)

        res = repair_video(src, output_path=out, options=opts, progress_cb=v_prog)
        print()
        print(f"[完成] 输出文件: {res.output_path}")
        print(f"  解算引擎  : {res.engine_used}")
        print(f"  重采样后端: {res.resampler_backend}")
        print(f"  画幅变化  : {res.original_size[0]}x{res.original_size[1]} -> {res.output_size[0]}x{res.output_size[1]}")
        print(f"  保真色域  : {res.bit_depth_preserved}-bit | {res.log_profile_preserved}")
        return 0

    if mtype in ("photo", "raw_photo"):
        opts_p = PhotoRepairOptions(
            auto_crop=not args.no_crop,
            keep_aspect=args.keep_aspect,
            readout_ms_override=args.readout_ms,
            backend=args.backend,
            kernel=args.kernel,
            burst_neighbor_path=Path(args.burst_neighbor) if args.burst_neighbor else None,
        )
        res_p = repair_photo(src, output_path=out, options=opts_p)
        print(f"[完成] 输出文件: {res_p.output_path}")
        print(f"  求解算法  : {res_p.method_used} ({res_p.notes})")
        print(f"  重采样后端: {res_p.resampler_backend}")
        print(f"  画幅变化  : {res_p.original_size[0]}x{res_p.original_size[1]} -> {res_p.output_size[0]}x{res_p.output_size[1]}")
        print(f"  元数据保真: {'已保留' if res_p.metadata_preserved else '基础保留'}")
        return 0

    print(f"不支持的文件类型: {src}", file=sys.stderr)
    return 2


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="unjello",
        description="UnJello — 开源无损果冻效应 (Rolling Shutter) GPU 修复工具",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="启动经典 Windows 原生桌面界面")
    sub.add_parser("hwinfo", help="探测本机 GPU (CUDA / Intel Arc / DirectML / FFmpeg)")
    sub.add_parser("cameras", help="列出内置相机传感器读出时间数据库")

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
    p_rep.add_argument("--codec", choices=("same", "prores_hq", "h265_10bit", "h264"), default="same", help="视频无损母版封装")
    p_rep.add_argument("--readout-ms", type=float, default=None, help="手动覆盖传感器读出时间 (毫秒)")
    p_rep.add_argument("--gyro", default=None, help="指定伴随陀螺仪文件 (.csv / .gcsv / .json)")
    p_rep.add_argument("--burst-neighbor", default=None, help="指定相邻连拍参考照片路径")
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
        return _cmd_cameras()
    if args.command == "probe":
        return _cmd_probe(Path(args.input))
    if args.command == "repair":
        return _cmd_repair(args)
    return 0
