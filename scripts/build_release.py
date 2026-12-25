"""Reproducible Windows standalone release builder for UnJello.

Builds:
  1. Crisp multi-resolution `assets/unjello.ico`
  2. Standalone `dist/UnJello/UnJello.exe` (zero Python installation required!)
  3. Bundles `data/camera_readout_db.json`, `bin/ffmpeg.exe`, and compiled DaVinci `UnJello.ofx.bundle`
  4. Packages `release/UnJello-v<version>-win64-portable.zip`
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unjello import __version__
from unjello.hardware import find_ffmpeg_executable


EXCLUDED_MODULES = [
    "scipy",
    "matplotlib",
    "pandas",
    "playwright",
    "IPython",
    "ipykernel",
    "jupyter",
    "jupyter_client",
    "jupyter_core",
    "notebook",
    "openpyxl",
    "lxml",
    "trimesh",
    "manifold3d",
    "pypdf",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "torch",
    "tensorflow",
    "pytest",
    "sphinx",
    "unicorn",
    "zmq",
    "tornado",
    "jedi",
    "parso",
    "pygments",
    "rich",
    "prompt_toolkit",
]


def generate_app_ico(out_path: Path) -> Path:
    """Render crisp multi-size Windows .ico (16/24/32/48/64/128/256px)."""
    ss = 512
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = ss / 64.0

    # Classic precision instrument badge (slate-blue frame + green GPU/shutter core + straight vertical guide)
    d.rounded_rectangle([4 * s, 4 * s, 60 * s, 60 * s], radius=8 * s, fill="#2B5C8F", outline="#163554", width=int(2.5 * s))
    d.rounded_rectangle([9 * s, 9 * s, 55 * s, 55 * s], radius=5 * s, fill="#F2F5F8", outline="#B0BEC5", width=int(1.5 * s))
    # Tilted rolling-shutter red ghost bar vs straightened crisp blue vertical pillar
    d.line([(24 * s, 14 * s), (17 * s, 50 * s)], fill="#E06055", width=int(4 * s))
    d.line([(36 * s, 14 * s), (36 * s, 50 * s)], fill="#1E6FD9", width=int(5.5 * s))
    # Precision arrow showing unskew direction
    d.polygon([(25 * s, 32 * s), (32 * s, 26 * s), (32 * s, 38 * s)], fill="#2E8B57")
    # Small green hardware acceleration chip indicator at bottom-right
    d.rounded_rectangle([42 * s, 40 * s, 52 * s, 50 * s], radius=2 * s, fill="#2E8B57", outline="#194D30", width=int(1.5 * s))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    img.save(out_path, format="ICO", sizes=sizes)
    return out_path


def build_portable_release() -> Path:
    ico_path = generate_app_ico(ROOT / "assets" / "unjello.ico")
    print(f"[1/4] Generated icon: {ico_path}")

    dist_root = ROOT / "dist"
    build_root = ROOT / "build" / "pyinstaller"
    if (dist_root / "UnJello").exists():
        shutil.rmtree(dist_root / "UnJello")

    # Build standalone GUI/CLI executable with PyInstaller --onedir
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "UnJello",
        "--icon",
        str(ico_path),
        "--distpath",
        str(dist_root),
        "--workpath",
        str(build_root),
        "--specpath",
        str(build_root),
        "--paths",
        str(ROOT / "src"),
        "--add-data",
        f"{ROOT / 'data' / 'camera_readout_db.json'};data",
        "--add-data",
        f"{ico_path};assets",
        "--hidden-import",
        "glcontext",
        "--hidden-import",
        "glcontext.wgl",
        "--hidden-import",
        "moderngl",
        "--hidden-import",
        "PIL._tkinter_finder",
        "--collect-submodules",
        "glcontext",
        "--collect-data",
        "glcontext",
        "--collect-all",
        "rawpy",
    ]
    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "scripts" / "unjello_entry.py"))

    print("[2/4] Running PyInstaller standalone build...")
    subprocess.run(cmd, check=True, cwd=str(ROOT))

    app_dir = dist_root / "UnJello"
    assert (app_dir / "UnJello.exe").exists(), "UnJello.exe was not produced!"

    # Also build a lightweight CLI console launcher sharing the exact same _internal folder?
    # Copy bundled ffmpeg.exe cleanly into bin/ffmpeg.exe (skip duplicate imageio_ffmpeg binary inside _internal)
    ffmpeg_src = find_ffmpeg_executable()
    if ffmpeg_src:
        bin_dir = app_dir / "bin"
        bin_dir.mkdir(exist_ok=True)
        shutil.copy2(ffmpeg_src, bin_dir / "ffmpeg.exe")
        # Remove duplicate ffmpeg inside _internal/imageio_ffmpeg and redundant cv2 videoio ffmpeg DLL
        dup_dir = app_dir / "_internal" / "imageio_ffmpeg" / "binaries"
        if dup_dir.exists():
            shutil.rmtree(dup_dir, ignore_errors=True)
        for redundant_dll in (app_dir / "_internal" / "cv2").glob("opencv_videoio_ffmpeg*.dll"):
            redundant_dll.unlink(missing_ok=True)
        print(f"      Bundled ffmpeg.exe ({(bin_dir / 'ffmpeg.exe').stat().st_size / 1024 / 1024:.1f} MB)")

    # Copy camera_readout_db.json to top-level data/ so users can inspect or edit it directly!
    (app_dir / "data").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "data" / "camera_readout_db.json", app_dir / "data" / "camera_readout_db.json")

    # Copy compiled DaVinci Resolve OpenFX plugin if available
    ofx_src = ROOT / "plugins" / "ofx" / "build" / "UnJello.ofx.bundle"
    if ofx_src.exists():
        ofx_dst = app_dir / "DaVinci_OFX_Plugin" / "UnJello.ofx.bundle"
        if ofx_dst.exists():
            shutil.rmtree(ofx_dst)
        shutil.copytree(ofx_src, ofx_dst)
        print("      Bundled compiled DaVinci Resolve OpenFX plugin (UnJello.ofx.bundle)")

    # Copy LICENSE & concise Quick Start guide
    shutil.copy2(ROOT / "LICENSE", app_dir / "LICENSE.txt")
    (app_dir / "使用说明_README.txt").write_text(
        f"UnJello v{__version__} — 开源果冻效应 (Rolling Shutter) GPU 几何矫正工具 (Windows 64-bit)\n"
        "========================================================================================\n\n"
        "1. 快速启动\n"
        "   • 直接双击 `UnJello.exe` 即可打开原生高分屏桌面工具，无需单独安装 Python 或 FFmpeg。\n"
        "   • 启动后自动探测 NVIDIA / Intel Arc / AMD 显卡并匹配最优 GPU 几何重采样后端。\n\n"
        "2. 编码与质量说明\n"
        "   • 独立导出必然经过 解码 -> 几何重采样 -> 重新编码；视频全程在原生平面 YUV (8/10/12-bit) 处理。\n"
        "   • 如需编码环节零压缩损失，请选 `ffv1_lossless` (8/10/12-bit MKV) 或 `h265_lossless` (MP4)。\n\n"
        "3. 相机传感器读出时间参考库\n"
        "   • 内置 110 组主流相机参考档案（24 个品牌，data/camera_readout_db.json），已标注每条数据依据。\n"
        "   • 如需自定义或微调机型，可在 `%USERPROFILE%\\.unjello\\custom_cameras.json` 覆盖。\n\n"
        "4. DaVinci Resolve OpenFX 插件安装（可选）\n"
        "   • 将 `DaVinci_OFX_Plugin\\UnJello.ofx.bundle` 复制到：\n"
        "     C:\\Program Files\\Common Files\\OFX\\Plugins\\\n"
        "   • 重启达芬奇后可在 OpenFX -> UnJello 挂载至时间线（省去中间导出文件，当前为手动斜切/曲率参数）。\n\n"
        "5. 开源协议\n"
        "   • MIT License — 欢迎提交实拍样本、相机读出时间或代码贡献。\n",
        encoding="utf-8",
    )

    print("[3/5] Compressing portable Windows release archive (.zip)...")
    rel_dir = ROOT / "release"
    rel_dir.mkdir(exist_ok=True)
    zip_path = rel_dir / f"UnJello-v{__version__}-win64-portable.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_p in sorted(app_dir.rglob("*")):
            if file_p.is_file():
                arcname = Path(f"UnJello-v{__version__}-win64") / file_p.relative_to(app_dir)
                zf.write(file_p, arcname)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[4/5] Portable archive created: {zip_path} ({size_mb:.2f} MB)")

    setup_exe = build_setup_exe()
    if setup_exe is not None:
        exe_mb = setup_exe.stat().st_size / (1024 * 1024)
        print(f"[5/5] Windows installer created: {setup_exe} ({exe_mb:.2f} MB)")
    else:
        print("[5/5] Inno Setup (ISCC.exe) not found; skipped Setup.exe build.")
    return zip_path


def find_iscc_executable() -> Optional[Path]:
    """Locate Inno Setup 6 command-line compiler (ISCC.exe) in PATH or standard install roots."""
    on_path = shutil.which("iscc") or shutil.which("ISCC")
    if on_path:
        return Path(on_path)
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "Programs" / "Inno Setup 6" / "ISCC.exe" if local_app else Path(),
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
    ]
    for cand in candidates:
        if cand and cand.is_file():
            return cand
    return None


def build_setup_exe() -> Optional[Path]:
    """Compile standard Windows installer `release/UnJello-v<version>-win64-Setup.exe` via Inno Setup 6."""
    iscc = find_iscc_executable()
    iss_path = ROOT / "packaging" / "UnJello.iss"
    if iscc is None or not iss_path.exists():
        return None
    subprocess.run(
        [str(iscc), f"/DMyAppVersion={__version__}", str(iss_path)],
        check=True,
        cwd=str(ROOT),
    )
    out_exe = ROOT / "release" / f"UnJello-v{__version__}-win64-Setup.exe"
    return out_exe if out_exe.exists() else None


if __name__ == "__main__":
    build_portable_release()
