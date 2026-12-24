"""Reproducible Windows standalone release builder for UnJello.

Builds:
  1. Crisp multi-resolution `assets/unjello.ico`
  2. Standalone `dist/UnJello/UnJello.exe` (zero Python installation required!)
  3. Bundles `data/camera_readout_db.json`, `bin/ffmpeg.exe`, and compiled DaVinci `UnJello.ofx.bundle`
  4. Packages `release/UnJello-v<version>-win64-portable.zip`
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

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
        f"UnJello v{__version__} — 开源无损果冻效应 (Rolling Shutter) 修复工具 (Windows 64-bit 独立免安装版)\n"
        "========================================================================================\n\n"
        "1. 快速启动\n"
        "   • 直接双击本目录中的 `UnJello.exe` 即可打开原生高分屏桌面工具，无需安装 Python 或 FFmpeg。\n"
        "   • 启动后自动探测 NVIDIA / Intel Arc / AMD 显卡并匹配最优 GPU 加速算子。\n\n"
        "2. 相机传感器读出时间库\n"
        "   • 内置 111 组主流相机档案（24 个品牌，data/camera_readout_db.json）。\n"
        "   • 如需新增冷门/新款机身，可在 `%USERPROFILE%\\.unjello\\custom_cameras.json` 添加。\n\n"
        "3. DaVinci Resolve OpenFX 插件安装（可选）\n"
        "   • 将 `DaVinci_OFX_Plugin\\UnJello.ofx.bundle` 复制到：\n"
        "     C:\\Program Files\\Common Files\\OFX\\Plugins\\\n"
        "   • 重启达芬奇后即可在 OpenFX -> UnJello 中直接挂载至 32-bit 浮点时间线，免二次转码。\n\n"
        "4. 开源协议\n"
        "   • MIT License — 欢迎提交 Issue / PR 补充更多相机读出时间与 AI 位移模型。\n",
        encoding="utf-8",
    )

    print("[3/4] Compressing portable Windows release archive...")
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
    print(f"[4/4] Done! Package created: {zip_path} ({size_mb:.2f} MB)")
    return zip_path


if __name__ == "__main__":
    build_portable_release()
