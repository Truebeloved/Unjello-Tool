"""Classic Windows System Utility GUI for UnJello (Device Manager / CPU-Z / HWiNFO aesthetic).

Full Per-Monitor DPI v2 support for razor-sharp ClearType rendering on 2K/3K/4K HiDPI displays
(100% / 125% / 150% / 200% scaling) with zero bitmap blurring.
"""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageTk

from .. import __app_name__, __version__
from ..camera_db import CameraDatabase
from ..hardware import HardwareProfile, probe_hardware
from ..metadata import (
    PHOTO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    PhotoMetadata,
    VideoMetadata,
    classify_media_type,
    detect_burst_groups,
    probe_photo,
    probe_video,
)
from ..pipeline.photo_pipe import PhotoRepairOptions, load_photo_native, repair_photo
from ..pipeline.video_pipe import VideoRepairOptions, repair_video
from ..resampler.engine import ResamplerEngine
from ..solver.photo_solver import GuideLine, PhotoRollingShutterSolver
from ..solver.warp_field import WarpField
from .icons import build_classic_icons


def enable_windows_hidpi() -> None:
    """Enable Windows Per-Monitor DPI Awareness v2 BEFORE creating any Tk root window."""
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def detect_window_dpi_scale(root: tk.Tk) -> float:
    """Query true physical monitor DPI scale (e.g. 1.0, 1.5, 2.0)."""
    if sys.platform == "win32":
        try:
            root.update_idletasks()
            dpi = ctypes.windll.user32.GetDpiForWindow(root.winfo_id())
            if dpi >= 96:
                return float(dpi) / 96.0
        except Exception:
            pass
    try:
        fpix = float(root.winfo_fpixels("1i"))
        if fpix >= 72.0:
            return fpix / 96.0
    except Exception:
        pass
    return 1.0


@dataclass
class QueueTask:
    task_id: str
    path: Path
    media_type: str  # 'video' | 'photo' | 'raw_photo'
    video_meta: Optional[VideoMetadata] = None
    photo_meta: Optional[PhotoMetadata] = None
    status: str = "就绪"
    output_path: Optional[Path] = None
    guide_lines: Optional[List[GuideLine]] = None


class UnJelloApp(tk.Tk):
    """Native HiDPI classic Windows utility interface for UnJello."""

    def __init__(self) -> None:
        enable_windows_hidpi()
        super().__init__()
        self.dpi_scale = detect_window_dpi_scale(self)

        self.title(f"{__app_name__} v{__version__} — 开源果冻效应几何矫正工具")
        self.configure(bg="#F0F0F0")
        self._apply_window_icon()

        # Scale default window cleanly to physical screen without overflowing
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        win_w = min(int(sw * 0.88), self._s(1140))
        win_h = min(int(sh * 0.86), self._s(700))
        pos_x = max(0, (sw - win_w) // 2)
        pos_y = max(0, (sh - win_h) // 2 - self._s(16))
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(min(sw - 40, self._s(880)), min(sh - 60, self._s(540)))

        self._configure_classic_style()
        self.icons = build_classic_icons(self, scale=self.dpi_scale)
        self.db = CameraDatabase()
        self.hw_profile: Optional[HardwareProfile] = None
        self.tasks: Dict[str, QueueTask] = {}
        self._task_seq = 0
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._ui_queue: "queue.Queue[tuple]" = queue.Queue()

        # Preview / Interactive guide-line state
        self._preview_task_id: Optional[str] = None
        self._preview_orig_rgb: Optional[np.ndarray] = None
        self._preview_repaired_rgb: Optional[np.ndarray] = None
        self._preview_photo_tk: Optional[ImageTk.PhotoImage] = None
        self._preview_scale: float = 1.0
        self._preview_offset: Tuple[int, int] = (0, 0)
        self._drag_start: Optional[Tuple[int, int]] = None
        self._temp_line_id: Optional[int] = None
        self._show_after_var = tk.BooleanVar(value=False)

        # Parameter variables
        self.var_backend = tk.StringVar(value="auto")
        self.var_kernel = tk.StringVar(value="adaptive_cubic")
        self.var_video_engine = tk.StringVar(value="auto")
        self.var_master_codec = tk.StringVar(value="same")
        self.var_auto_crop = tk.BooleanVar(value=True)
        self.var_keep_aspect = tk.BooleanVar(value=False)
        self.var_readout_override = tk.StringVar(value="自动查表")
        self.var_output_dir = tk.StringVar(value="与源文件同目录 (*_unjello)")

        self._build_menubar()
        self._build_toolbar()
        self._build_main_panes()
        self._build_statusbar()

        self._log(
            f"UnJello v{__version__} 原生 HiDPI 引擎启动 (显示缩放={self.dpi_scale:.2f}x, "
            f"屏幕={sw}x{sh})，正在枚举 GPU 与媒体硬件..."
        )
        self.after(40, self._refresh_hardware)
        self.after(80, self._poll_ui_queue)

    def _s(self, px: int) -> int:
        """Scale a 96-DPI logical pixel value into crisp physical pixels."""
        return max(1, int(round(px * self.dpi_scale)))

    def _apply_window_icon(self) -> None:
        candidates = []
        if getattr(sys, "frozen", False):
            meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
            candidates.append(meipass / "assets" / "unjello.ico")
            candidates.append(Path(sys.executable).parent / "assets" / "unjello.ico")
        candidates.append(Path(__file__).resolve().parents[3] / "assets" / "unjello.ico")
        for p in candidates:
            if p.exists():
                try:
                    self.iconbitmap(default=str(p))
                    return
                except Exception:
                    pass

    def _configure_classic_style(self) -> None:
        style = ttk.Style(self)
        avail = style.theme_names()
        for preferred in ("vista", "winnative", "xpnative", "clam"):
            if preferred in avail:
                style.theme_use(preferred)
                break

        # Under Per-Monitor DPI v2, Tk auto-scales pt sizes via DPI — keep 9pt crisp!
        ui_font = ("Microsoft YaHei UI", 9)
        bold_font = ("Microsoft YaHei UI", 9, "bold")
        f_measure = tkfont.Font(root=self, family="Microsoft YaHei UI", size=9)
        line_h = int(f_measure.metrics("linespace"))
        row_h = max(self._s(24), line_h + self._s(6))

        style.configure(".", font=ui_font)
        style.configure(
            "Treeview",
            rowheight=row_h,
            font=ui_font,
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            indent=self._s(20),
        )
        style.configure("Treeview.Heading", font=bold_font, padding=(self._s(6), self._s(3)))
        style.configure("TNotebook.Tab", padding=(self._s(10), self._s(4)))
        style.configure("TButton", padding=(self._s(8), self._s(3)))
        style.configure("Classic.TFrame", background="#F0F0F0")
        style.configure("Status.TLabel", background="#F0F0F0", relief="sunken", padding=(self._s(6), self._s(2)))

    def _build_menubar(self) -> None:
        menubar = tk.Menu(self)

        m_file = tk.Menu(menubar, tearoff=0)
        m_file.add_command(label="添加视频 / 照片文件...", command=self._cmd_add_files)
        m_file.add_command(label="扫描文件夹 (自动识别连拍序列)...", command=self._cmd_add_folder)
        m_file.add_separator()
        m_file.add_command(label="设置统一输出目录...", command=self._cmd_choose_output_dir)
        m_file.add_separator()
        m_file.add_command(label="退出(X)", command=self.destroy)
        menubar.add_cascade(label="文件(F)", menu=m_file)

        m_act = tk.Menu(menubar, tearoff=0)
        m_act.add_command(label="开始修复全部队列", command=self._cmd_start_queue)
        m_act.add_command(label="仅修复当前选中项", command=self._cmd_start_selected)
        m_act.add_command(label="停止当前任务", command=self._cmd_stop_queue)
        m_act.add_separator()
        m_act.add_command(label="重新聚类连拍照片 (Burst)", command=self._recluster_bursts)
        m_act.add_command(label="清空任务队列", command=self._cmd_clear_queue)
        menubar.add_cascade(label="操作(A)", menu=m_act)

        m_eng = tk.Menu(menubar, tearoff=0)
        m_eng.add_command(label="重新扫描 GPU 与硬件加速后端", command=self._refresh_hardware)
        m_eng.add_command(label="运行 GPU vs CPU 4K 重采样性能基准测试", command=self._cmd_gpu_benchmark)
        m_eng.add_separator()
        m_eng.add_command(label="查看内置相机传感器读出时间库", command=self._cmd_show_camera_db)
        menubar.add_cascade(label="引擎(E)", menu=m_eng)

        m_help = tk.Menu(menubar, tearoff=0)
        m_help.add_command(label="关于 UnJello", command=self._cmd_about)
        menubar.add_cascade(label="帮助(H)", menu=m_help)

        self.config(menu=menubar)

    def _build_toolbar(self) -> None:
        bar = tk.Frame(self, bg="#F0F0F0", bd=1, relief="groove")
        bar.pack(side=tk.TOP, fill=tk.X)

        def add_btn(text: str, icon_key: str, cmd) -> tk.Button:
            btn = tk.Button(
                bar,
                text=f" {text}",
                image=self.icons[icon_key],
                compound=tk.LEFT,
                command=cmd,
                bg="#F0F0F0",
                activebackground="#DCEAF9",
                relief="flat",
                bd=1,
                padx=self._s(7),
                pady=self._s(3),
                font=("Microsoft YaHei UI", 9),
            )
            btn.pack(side=tk.LEFT, padx=self._s(1), pady=self._s(2))
            return btn

        add_btn("添加文件", "photo", self._cmd_add_files)
        add_btn("扫描目录", "folder", self._cmd_add_folder)
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=self._s(5), pady=self._s(4))
        self.btn_start = add_btn("开始修复", "play", self._cmd_start_queue)
        self.btn_stop = add_btn("停止", "stop", self._cmd_stop_queue)
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=self._s(5), pady=self._s(4))
        add_btn("硬件检测", "refresh", self._refresh_hardware)
        add_btn("GPU 测速", "bench", self._cmd_gpu_benchmark)
        add_btn("参考线校准", "ruler", lambda: self.notebook.select(1))
        add_btn("清空队列", "clear", self._cmd_clear_queue)

    def _build_main_panes(self) -> None:
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=self._s(5), pady=self._s(5))

        # LEFT PANE: Classic Device-Manager-style hierarchical TreeView
        left_frame = tk.Frame(paned, bg="#FFFFFF", bd=1, relief="sunken")
        paned.add(left_frame, weight=2)

        self.tree = ttk.Treeview(left_frame, columns=("info", "status"), show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="设备与任务树 (UnJello)", anchor=tk.W)
        self.tree.heading("info", text="路由 / 格式摘要", anchor=tk.W)
        self.tree.heading("status", text="状态", anchor=tk.W)
        self.tree.column("#0", width=self._s(270), minwidth=self._s(180))
        self.tree.column("info", width=self._s(175), minwidth=self._s(100))
        self.tree.column("status", width=self._s(70), minwidth=self._s(55), stretch=False)

        y_scroll = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=y_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.node_root = self.tree.insert("", tk.END, text="本机工作站 (UnJello)", image=self.icons["computer"], open=True)
        self.node_hw = self.tree.insert(self.node_root, tk.END, text="硬件与 GPU 加速引擎", image=self.icons["gpu"], open=True)
        self.node_videos = self.tree.insert(self.node_root, tk.END, text="视频任务队列 (0)", image=self.icons["video"], open=True)
        self.node_photos = self.tree.insert(self.node_root, tk.END, text="照片任务队列 (0)", image=self.icons["photo"], open=True)

        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # RIGHT PANE: Classic Tabbed Property Sheet / Preview / Log
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=3)

        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Properties & Parameters (CPU-Z / Device Manager style)
        tab_props = ttk.Frame(self.notebook, padding=self._s(6))
        self.notebook.add(tab_props, text="属性与参数配置")

        prop_box = ttk.LabelFrame(tab_props, text="当前选中项详细属性", padding=self._s(5))
        prop_box.pack(fill=tk.BOTH, expand=True)

        self.prop_tree = ttk.Treeview(prop_box, columns=("key", "val"), show="headings", height=12)
        self.prop_tree.heading("key", text="属性字段", anchor=tk.W)
        self.prop_tree.heading("val", text="检测值 / 参数", anchor=tk.W)
        self.prop_tree.column("key", width=self._s(220), minwidth=self._s(150), stretch=False)
        self.prop_tree.column("val", width=self._s(380), minwidth=self._s(200))
        prop_scroll = ttk.Scrollbar(prop_box, orient=tk.VERTICAL, command=self.prop_tree.yview)
        self.prop_tree.configure(yscrollcommand=prop_scroll.set)
        self.prop_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        prop_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Bottom parameters panel
        cfg_box = ttk.LabelFrame(tab_props, text="修复引擎与无损封装参数", padding=self._s(6))
        cfg_box.pack(fill=tk.X, pady=(self._s(6), 0))

        px = self._s(4)
        py = self._s(3)
        ttk.Label(cfg_box, text="GPU 加速后端:").grid(row=0, column=0, sticky=tk.W, padx=px, pady=py)
        ttk.Combobox(
            cfg_box,
            textvariable=self.var_backend,
            values=("auto", "cuda", "gpu_gl", "opencl", "cpu"),
            state="readonly",
            width=16,
        ).grid(row=0, column=1, sticky=tk.W, padx=px, pady=py)

        ttk.Label(cfg_box, text="重采样算子核:").grid(row=0, column=2, sticky=tk.W, padx=(self._s(14), px), pady=py)
        ttk.Combobox(
            cfg_box,
            textvariable=self.var_kernel,
            values=("adaptive_cubic", "antiring", "mitchell", "catmull_rom", "fast_cubic"),
            state="readonly",
            width=18,
        ).grid(row=0, column=3, sticky=tk.W, padx=px, pady=py)

        ttk.Label(cfg_box, text="视频编码档位:").grid(row=1, column=0, sticky=tk.W, padx=px, pady=py)
        ttk.Combobox(
            cfg_box,
            textvariable=self.var_master_codec,
            values=("same", "ffv1_lossless", "h265_lossless", "prores_hq", "hw_auto", "hw_qsv", "hw_nvenc", "h265_10bit", "h264"),
            state="readonly",
            width=16,
        ).grid(row=1, column=1, sticky=tk.W, padx=px, pady=py)

        ttk.Label(cfg_box, text="视频解算策略:").grid(row=1, column=2, sticky=tk.W, padx=(self._s(14), px), pady=py)
        ttk.Combobox(
            cfg_box,
            textvariable=self.var_video_engine,
            values=("auto", "gyro", "visual_hybrid", "visual_scanline"),
            state="readonly",
            width=18,
        ).grid(row=1, column=3, sticky=tk.W, padx=px, pady=py)

        ttk.Label(cfg_box, text="传感器读出时间 (ms):").grid(row=2, column=0, sticky=tk.W, padx=px, pady=py)
        ttk.Entry(cfg_box, textvariable=self.var_readout_override, width=18).grid(
            row=2, column=1, sticky=tk.W, padx=px, pady=py
        )

        ttk.Checkbutton(cfg_box, text="自动安全裁切 (消除黑边)", variable=self.var_auto_crop).grid(
            row=2, column=2, sticky=tk.W, padx=(self._s(14), px), pady=py
        )
        ttk.Checkbutton(cfg_box, text="保持原始画幅比例", variable=self.var_keep_aspect).grid(
            row=2, column=3, sticky=tk.W, padx=px, pady=py
        )

        ttk.Label(cfg_box, text="输出目录:").grid(row=3, column=0, sticky=tk.W, padx=px, pady=py)
        ttk.Entry(cfg_box, textvariable=self.var_output_dir, state="readonly", width=44).grid(
            row=3, column=1, columnspan=2, sticky=tk.EW, padx=px, pady=py
        )
        ttk.Button(cfg_box, text="更改...", command=self._cmd_choose_output_dir, width=8).grid(
            row=3, column=3, sticky=tk.W, padx=px, pady=py
        )
        cfg_box.columnconfigure(2, weight=1)

        # Tab 2: Interactive Photo Preview & Reference Guide-Line Canvas
        tab_prev = ttk.Frame(self.notebook, padding=self._s(6))
        self.notebook.add(tab_prev, text="照片预览与参考线校准")

        prev_ctrl = ttk.Frame(tab_prev)
        prev_ctrl.pack(fill=tk.X, pady=(0, self._s(5)))
        ttk.Label(
            prev_ctrl,
            text="选中照片后按住左键沿歪斜电线杆/墙角画 1~2 条竖直参考线：",
        ).pack(side=tk.LEFT)
        ttk.Button(prev_ctrl, text="清除参考线", command=self._cmd_clear_guides).pack(side=tk.RIGHT, padx=self._s(2))
        ttk.Button(prev_ctrl, text="GPU 实时预览校正", command=self._cmd_preview_photo).pack(side=tk.RIGHT, padx=self._s(2))
        ttk.Checkbutton(
            prev_ctrl, text="显示校正后", variable=self._show_after_var, command=self._redraw_preview_canvas
        ).pack(side=tk.RIGHT, padx=self._s(6))

        self.preview_canvas = tk.Canvas(tab_prev, bg="#202020", bd=1, relief="sunken", cursor="crosshair")
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<ButtonPress-1>", self._on_canvas_down)
        self.preview_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_canvas_up)
        self.preview_canvas.bind("<Configure>", lambda _e: self._redraw_preview_canvas())

        # Tab 3: Diagnostic Log
        tab_log = ttk.Frame(self.notebook, padding=self._s(6))
        self.notebook.add(tab_log, text="引擎诊断日志")

        self.log_text = tk.Text(
            tab_log,
            font=("Consolas", 9),
            bg="#FFFFFF",
            fg="#1A1A1A",
            bd=1,
            relief="sunken",
            state=tk.DISABLED,
        )
        log_scroll = ttk.Scrollbar(tab_log, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_statusbar(self) -> None:
        sb = tk.Frame(self, bg="#F0F0F0", bd=1, relief="sunken")
        sb.pack(side=tk.BOTTOM, fill=tk.X)

        self.lbl_status_gpu = ttk.Label(sb, text="GPU: 正在探测...", style="Status.TLabel", width=44)
        self.lbl_status_gpu.pack(side=tk.LEFT, padx=self._s(2), pady=self._s(2))

        self.lbl_status_msg = ttk.Label(sb, text="就绪", style="Status.TLabel")
        self.lbl_status_msg.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=self._s(2), pady=self._s(2))

        self.progress = ttk.Progressbar(sb, mode="determinate", length=self._s(180))
        self.progress.pack(side=tk.RIGHT, padx=self._s(4), pady=self._s(2))

    # ---------------- Hardware & Benchmark ----------------

    def _log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"{msg}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _refresh_hardware(self) -> None:
        def _worker() -> None:
            prof = probe_hardware()
            self._ui_queue.put(("hw_done", prof))

        threading.Thread(target=_worker, daemon=True).start()

    def _cmd_gpu_benchmark(self) -> None:
        self.lbl_status_msg.configure(text="正在运行 4K (3840x2160) GPU vs CPU 几何重采样测速...")
        self.notebook.select(2)

        def _bench() -> None:
            try:
                h, w = 2160, 3840
                img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
                warp = WarpField.from_scanline_shear(h, w, shear_x_per_row=0.04)

                with ResamplerEngine(backend="auto") as gpu_eng:
                    # Warmup
                    _ = gpu_eng.remap(img, warp)
                    t0 = time.perf_counter()
                    for _ in range(5):
                        _ = gpu_eng.remap(img, warp)
                    t_gpu = (time.perf_counter() - t0) / 5.0
                    gpu_name = gpu_eng.backend_description

                with ResamplerEngine(backend="cpu") as cpu_eng:
                    _ = cpu_eng.remap(img, warp)
                    t1 = time.perf_counter()
                    for _ in range(3):
                        _ = cpu_eng.remap(img, warp)
                    t_cpu = (time.perf_counter() - t1) / 3.0

                speedup = t_cpu / max(1e-6, t_gpu)
                msg = (
                    f"[4K 基准测试完成] 3840x2160 RGB 重采样:\n"
                    f"  • {gpu_name}: {t_gpu * 1000:.1f} ms/帧 ({1.0 / t_gpu:.1f} FPS)\n"
                    f"  • CPU Float32 Lanczos4: {t_cpu * 1000:.1f} ms/帧 ({1.0 / t_cpu:.1f} FPS)\n"
                    f"  • 加速比: {speedup:.2f}x"
                )
                self._ui_queue.put(("bench_done", msg))
            except Exception as exc:
                self._ui_queue.put(("log", f"[基准测试失败] {exc}"))

        threading.Thread(target=_bench, daemon=True).start()

    def _apply_hardware_profile(self, prof: HardwareProfile) -> None:
        self.hw_profile = prof
        for child in self.tree.get_children(self.node_hw):
            self.tree.delete(child)

        for gpu in prof.gpus:
            self.tree.insert(
                self.node_hw,
                tk.END,
                text=gpu.name,
                values=(gpu.vendor, "软件" if gpu.is_software else "硬件"),
                image=self.icons["gpu"],
            )
        self.tree.insert(self.node_hw, tk.END, text=f"重采样: {prof.selected_resampler}", values=("自动路由", "就绪"))
        self.tree.insert(self.node_hw, tk.END, text=f"AI 后端: {prof.selected_ai_backend}", values=("自动路由", "就绪"))
        self.tree.insert(self.node_hw, tk.END, text=f"视频编解码: {prof.selected_video_hwaccel}", values=("FFmpeg", "就绪"))

        self.lbl_status_gpu.configure(text=f"GPU: {prof.primary_gpu_name}")
        self.lbl_status_msg.configure(text=f"已就绪 | 重采样引擎: {prof.selected_resampler}")
        self._log(f"[硬件探测完成] 主 GPU: {prof.primary_gpu_name}")
        self._log(f"[自动路由] 重采样={prof.selected_resampler} | AI={prof.selected_ai_backend}")

        self.tree.selection_set(self.node_hw)
        self._show_props(prof.to_rows())

    def _show_props(self, rows: List[tuple[str, str]]) -> None:
        for item in self.prop_tree.get_children():
            self.prop_tree.delete(item)
        for k, v in rows:
            self.prop_tree.insert("", tk.END, values=(k, v))

    # ---------------- Queue Management ----------------

    def _cmd_add_files(self) -> None:
        all_exts = sorted(VIDEO_EXTENSIONS | PHOTO_EXTENSIONS)
        pattern = " ".join(f"*{e}" for e in all_exts)
        paths = filedialog.askopenfilenames(
            title="选择视频或照片素材",
            filetypes=[("支持的视频与照片", pattern), ("所有文件", "*.*")],
        )
        if paths:
            self._ingest_paths([Path(p) for p in paths])

    def _cmd_add_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择素材文件夹 (自动识别视频与连拍照片)")
        if not folder:
            return
        found = [
            p
            for p in sorted(Path(folder).iterdir())
            if p.is_file() and classify_media_type(p) != "unknown"
        ]
        if not found:
            messagebox.showinfo("提示", "所选目录中未发现支持的视频或照片文件。")
            return
        self._ingest_paths(found)

    def _ingest_paths(self, paths: List[Path]) -> None:
        existing = {t.path.resolve() for t in self.tasks.values()}
        new_paths = [p for p in paths if p.resolve() not in existing and classify_media_type(p) != "unknown"]
        if not new_paths:
            return

        self.lbl_status_msg.configure(text=f"正在解析 {len(new_paths)} 个文件元数据...")
        self.update_idletasks()

        for p in new_paths:
            mtype = classify_media_type(p)
            self._task_seq += 1
            tid = f"task_{self._task_seq}"
            if mtype == "video":
                vm = probe_video(p, db=self.db)
                t = QueueTask(task_id=tid, path=p, media_type="video", video_meta=vm)
                self.tasks[tid] = t
                self._log(
                    f"[加入视频] {p.name} | {vm.width}x{vm.height} {vm.bit_depth}-bit {vm.log_profile} | {vm.recommended_engine}"
                )
            else:
                pm = probe_photo(p, db=self.db)
                t = QueueTask(task_id=tid, path=p, media_type=mtype, photo_meta=pm)
                self.tasks[tid] = t
                self._log(f"[加入照片] {p.name} | {pm.width}x{pm.height} {pm.format_name} -> {pm.output_extension}")

        self._recluster_bursts()
        self._rebuild_task_tree()
        self.lbl_status_msg.configure(text=f"已导入 {len(new_paths)} 个文件，共 {len(self.tasks)} 项任务")

    def _recluster_bursts(self) -> None:
        photo_metas = [t.photo_meta for t in self.tasks.values() if t.photo_meta is not None]
        if photo_metas:
            groups = detect_burst_groups(photo_metas)
            if groups:
                self._log(f"[连拍聚类] 自动识别到 {len(groups)} 组连拍序列")
        self._rebuild_task_tree()

    def _rebuild_task_tree(self) -> None:
        for child in self.tree.get_children(self.node_videos):
            self.tree.delete(child)
        for child in self.tree.get_children(self.node_photos):
            self.tree.delete(child)

        v_count = 0
        p_count = 0
        burst_nodes: Dict[str, str] = {}

        for tid, t in self.tasks.items():
            if t.media_type == "video" and t.video_meta is not None:
                v_count += 1
                vm = t.video_meta
                badge = f"{vm.bit_depth}b {vm.log_profile}"
                if vm.has_gyro:
                    badge += " | 陀螺仪"
                self.tree.insert(
                    self.node_videos,
                    tk.END,
                    iid=tid,
                    text=t.path.name,
                    values=(badge, t.status),
                    image=self.icons["video"],
                )
            elif t.photo_meta is not None:
                p_count += 1
                pm = t.photo_meta
                parent = self.node_photos
                if pm.burst_group_id:
                    if pm.burst_group_id not in burst_nodes:
                        burst_nodes[pm.burst_group_id] = self.tree.insert(
                            self.node_photos,
                            tk.END,
                            text=f"连拍序列 {pm.burst_group_id}",
                            values=("多帧连拍引擎", ""),
                            image=self.icons["folder"],
                            open=True,
                        )
                    parent = burst_nodes[pm.burst_group_id]
                badge = f"{pm.format_name}→{pm.output_extension.upper().lstrip('.')}"
                if t.guide_lines:
                    badge += f" ({len(t.guide_lines)}线)"
                self.tree.insert(
                    parent,
                    tk.END,
                    iid=tid,
                    text=t.path.name,
                    values=(badge, t.status),
                    image=self.icons["photo"],
                )

        self.tree.item(self.node_videos, text=f"视频任务队列 ({v_count})")
        self.tree.item(self.node_photos, text=f"照片任务队列 ({p_count})")

    def _on_tree_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        if iid in (self.node_root, self.node_hw) or self.tree.parent(iid) == self.node_hw:
            if self.hw_profile:
                self._show_props(self.hw_profile.to_rows())
            return

        task = self.tasks.get(iid)
        if not task:
            return

        if task.video_meta:
            vm = task.video_meta
            self._show_props(
                [
                    ("文件路径", str(vm.path)),
                    ("分辨率 / 帧率", f"{vm.width} × {vm.height} @ {vm.fps:.3f} fps ({vm.frame_count} 帧)"),
                    ("显示旋转 (Display Matrix)", f"{vm.rotation_deg:+.1f}° (自动保留)" if abs(vm.rotation_deg) > 1e-3 else "0° (无旋转)"),
                    ("原始编码 / 像素格式", f"{vm.codec_name} | {vm.pix_fmt} ({vm.bit_depth}-bit)"),
                    (
                        "色彩与 Log 曲线",
                        f"{vm.log_profile} (prim={vm.color_primaries or 'auto'}, trc={vm.color_transfer or 'auto'})",
                    ),
                    ("音频轨", "保留 (无损直拷 -c:a copy)" if vm.has_audio else "无音频"),
                    ("识别相机型号", vm.camera_model or "未标注"),
                    ("匹配传感器读出时间", f"{vm.readout_ms:.1f} ms ({vm.readout_source})"),
                    ("陀螺仪元数据", vm.gyro_source),
                    ("自动路由引擎", vm.recommended_engine),
                    ("任务状态", task.status),
                    ("输出路径", str(task.output_path) if task.output_path else "待处理"),
                ]
            )
        elif task.photo_meta:
            pm = task.photo_meta
            self._show_props(
                [
                    ("文件路径", str(pm.path)),
                    ("分辨率 / 原始格式", f"{pm.width} × {pm.height} | {pm.format_name}"),
                    ("无损输出格式", f"{pm.output_extension.upper()} ({'Linear DNG 真 RAW' if pm.is_proprietary_raw else '原格式保真'})"),
                    ("相机厂商 / 型号", f"{pm.camera_make} {pm.camera_model}".strip() or "未标注"),
                    ("拍摄时间 (含毫秒)", pm.datetime_str or "未标注"),
                    ("匹配传感器读出时间", f"{pm.readout_ms:.1f} ms ({pm.readout_source})"),
                    ("连拍分组", pm.burst_group_id or "孤立单张"),
                    ("交互参考线数量", f"{len(task.guide_lines or [])} 条"),
                    ("自动路由引擎", pm.recommended_engine),
                    ("任务状态", task.status),
                    ("输出路径", str(task.output_path) if task.output_path else "待处理"),
                ]
            )
            self._load_photo_into_preview(task)

    # ---------------- Preview & Interactive Guide Lines ----------------

    def _load_photo_into_preview(self, task: QueueTask) -> None:
        try:
            img, _ = load_photo_native(task.path)
            if img.dtype == np.uint16:
                rgb8 = np.clip(img.astype(np.float32) / 257.0, 0, 255).astype(np.uint8)
            else:
                rgb8 = img[:, :, :3] if img.ndim == 3 else np.stack([img, img, img], axis=-1)
            self._preview_task_id = task.task_id
            self._preview_orig_rgb = rgb8
            self._preview_repaired_rgb = None
            self._show_after_var.set(False)
            self._redraw_preview_canvas()
        except Exception as exc:
            self._log(f"[预览提示] 无法预览 {task.path.name}: {exc}")

    def _redraw_preview_canvas(self) -> None:
        self.preview_canvas.delete("all")
        img_rgb = (
            self._preview_repaired_rgb
            if (self._show_after_var.get() and self._preview_repaired_rgb is not None)
            else self._preview_orig_rgb
        )
        cw = max(100, self.preview_canvas.winfo_width())
        ch = max(100, self.preview_canvas.winfo_height())
        if img_rgb is None:
            self.preview_canvas.create_text(
                cw // 2, ch // 2, text="在左侧选择一张照片即可预览与绘制参考线", fill="#CCCCCC", font=("Microsoft YaHei UI", 10)
            )
            return

        ih, iw = img_rgb.shape[:2]
        pad = self._s(16)
        scale = min((cw - pad) / float(iw), (ch - pad) / float(ih), 1.0)
        dw = max(1, int(round(iw * scale)))
        dh = max(1, int(round(ih * scale)))
        ox = (cw - dw) // 2
        oy = (ch - dh) // 2
        self._preview_scale = scale
        self._preview_offset = (ox, oy)

        pil = Image.fromarray(img_rgb).resize((dw, dh), Image.Resampling.LANCZOS)
        self._preview_photo_tk = ImageTk.PhotoImage(pil)
        self.preview_canvas.create_image(ox, oy, anchor=tk.NW, image=self._preview_photo_tk)

        if not self._show_after_var.get() and self._preview_task_id in self.tasks:
            guides = self.tasks[self._preview_task_id].guide_lines or []
            lw = max(2, self._s(2))
            r = self._s(4)
            for x1, y1, x2, y2 in guides:
                cx1, cy1 = ox + x1 * scale, oy + y1 * scale
                cx2, cy2 = ox + x2 * scale, oy + y2 * scale
                self.preview_canvas.create_line(cx1, cy1, cx2, cy2, fill="#FF3B30", width=lw)
                self.preview_canvas.create_oval(cx1 - r, cy1 - r, cx1 + r, cy1 + r, fill="#FFCC00", outline="#000")
                self.preview_canvas.create_oval(cx2 - r, cy2 - r, cx2 + r, cy2 + r, fill="#FFCC00", outline="#000")

    def _on_canvas_down(self, event) -> None:
        if self._preview_orig_rgb is None or self._show_after_var.get():
            return
        self._drag_start = (event.x, event.y)
        self._temp_line_id = self.preview_canvas.create_line(
            event.x, event.y, event.x, event.y, fill="#FFCC00", width=max(2, self._s(2)), dash=(6, 3)
        )

    def _on_canvas_drag(self, event) -> None:
        if self._drag_start and self._temp_line_id:
            self.preview_canvas.coords(self._temp_line_id, self._drag_start[0], self._drag_start[1], event.x, event.y)

    def _on_canvas_up(self, event) -> None:
        if not self._drag_start or not self._preview_task_id:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None
        if self._temp_line_id:
            self.preview_canvas.delete(self._temp_line_id)
            self._temp_line_id = None

        if abs(y1 - y0) < self._s(12):
            return
        ox, oy = self._preview_offset
        s = max(1e-6, self._preview_scale)
        gl: GuideLine = ((x0 - ox) / s, (y0 - oy) / s, (x1 - ox) / s, (y1 - oy) / s)
        task = self.tasks.get(self._preview_task_id)
        if task:
            if task.guide_lines is None:
                task.guide_lines = []
            task.guide_lines.append(gl)
            self._log(f"[参考线] {task.path.name} 已添加竖直参考线 #{len(task.guide_lines)}")
            self._rebuild_task_tree()
            self._redraw_preview_canvas()

    def _cmd_clear_guides(self) -> None:
        if self._preview_task_id and self._preview_task_id in self.tasks:
            self.tasks[self._preview_task_id].guide_lines = []
            self._preview_repaired_rgb = None
            self._show_after_var.set(False)
            self._rebuild_task_tree()
            self._redraw_preview_canvas()

    def _cmd_preview_photo(self) -> None:
        if not self._preview_task_id or self._preview_orig_rgb is None:
            messagebox.showinfo("提示", "请先在左侧任务树中选择一张照片。")
            return
        task = self.tasks[self._preview_task_id]
        img = self._preview_orig_rgb
        h, w = img.shape[:2]
        solver = PhotoRollingShutterSolver(readout_ms=task.photo_meta.readout_ms if task.photo_meta else 30.0)
        if task.guide_lines:
            warp = solver.solve_from_guide_lines(h, w, task.guide_lines)
        else:
            warp = solver.solve_single_geometric(img)

        crop = warp.compute_safe_crop(keep_aspect=self.var_keep_aspect.get()) if self.var_auto_crop.get() else None
        with ResamplerEngine(backend=self.var_backend.get(), kernel=self.var_kernel.get()) as eng:
            self._preview_repaired_rgb = eng.remap(img, warp, crop_box=crop)
            self._log(f"[预览完成] {warp.method_name} | {warp.notes} | 后端={eng.backend_description}")
        self._show_after_var.set(True)
        self._redraw_preview_canvas()

    # ---------------- Queue Execution ----------------

    def _parse_readout_override(self) -> Optional[float]:
        raw = self.var_readout_override.get().strip()
        if not raw or "自动" in raw:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def _resolve_output_path(self, task: QueueTask) -> Path:
        out_dir_str = self.var_output_dir.get()
        use_custom = out_dir_str and not out_dir_str.startswith("与源文件同目录")
        base_dir = Path(out_dir_str) if use_custom else task.path.parent
        if task.media_type == "video":
            codec_mode = self.var_master_codec.get()
            if codec_mode == "prores_hq":
                ext = ".mov"
            elif codec_mode == "ffv1_lossless":
                ext = ".mkv"
            elif codec_mode == "h265_lossless":
                ext = ".mp4"
            else:
                ext = task.path.suffix
        else:
            ext = task.photo_meta.output_extension if task.photo_meta else task.path.suffix
        return base_dir / f"{task.path.stem}_unjello{ext}"

    def _cmd_choose_output_dir(self) -> None:
        d = filedialog.askdirectory(title="选择修复结果输出目录")
        if d:
            self.var_output_dir.set(d)

    def _cmd_start_selected(self) -> None:
        sel = self.tree.selection()
        if not sel or sel[0] not in self.tasks:
            messagebox.showinfo("提示", "请先在左侧列表中选中一个视频或照片任务。")
            return
        self._run_tasks([self.tasks[sel[0]]])

    def _cmd_start_queue(self) -> None:
        if not self.tasks:
            messagebox.showinfo("提示", "任务队列为空，请先添加视频或照片文件。")
            return
        self._run_tasks(list(self.tasks.values()))

    def _cmd_stop_queue(self) -> None:
        self._stop_event.set()
        self._log("[操作] 正在请求停止当前队列...")

    def _cmd_clear_queue(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            messagebox.showwarning("提示", "任务正在运行，请先停止。")
            return
        self.tasks.clear()
        self._preview_task_id = None
        self._preview_orig_rgb = None
        self._preview_repaired_rgb = None
        self._rebuild_task_tree()
        self._redraw_preview_canvas()

    def _run_tasks(self, task_list: List[QueueTask]) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            messagebox.showwarning("提示", "已有修复任务正在运行中。")
            return

        self._stop_event.clear()
        readout_ov = self._parse_readout_override()
        backend = self.var_backend.get()
        kernel = self.var_kernel.get()
        vid_engine = self.var_video_engine.get()
        master_codec = self.var_master_codec.get()
        auto_crop = self.var_auto_crop.get()
        keep_aspect = self.var_keep_aspect.get()

        def _worker() -> None:
            for idx, task in enumerate(task_list, start=1):
                if self._stop_event.is_set():
                    break
                self._ui_queue.put(("task_status", task.task_id, "处理中", None))
                out_p = self._resolve_output_path(task)
                try:
                    if task.media_type == "video":
                        opts = VideoRepairOptions(
                            auto_crop=auto_crop,
                            keep_aspect=keep_aspect,
                            readout_ms_override=readout_ov,
                            engine_mode=vid_engine,
                            backend=backend,
                            kernel=kernel,
                            output_master_codec=master_codec,
                        )

                        def v_cb(cur: int, tot: int, text: str) -> None:
                            pct = min(100.0, (cur / max(1, tot)) * 100.0)
                            self._ui_queue.put(("progress", pct, f"[{idx}/{len(task_list)}] {task.path.name}: {text}"))

                        res = repair_video(
                            task.path,
                            output_path=out_p,
                            options=opts,
                            db=self.db,
                            progress_cb=v_cb,
                            stop_event=self._stop_event,
                        )
                        if res.cancelled:
                            self._ui_queue.put(("task_status", task.task_id, "已取消", None))
                        else:
                            self._ui_queue.put(("task_status", task.task_id, "完成", res.output_path))
                            self._ui_queue.put(
                                (
                                    "log",
                                    f"[完成] {task.path.name} -> {res.output_path.name} | {res.engine_used} | {res.encoder_used} | {res.resampler_backend}",
                                )
                            )
                    else:
                        opts_p = PhotoRepairOptions(
                            auto_crop=auto_crop,
                            keep_aspect=keep_aspect,
                            readout_ms_override=readout_ov,
                            backend=backend,
                            kernel=kernel,
                            guide_lines=task.guide_lines,
                        )

                        def p_cb(frac: float, text: str) -> None:
                            self._ui_queue.put(("progress", frac * 100.0, f"[{idx}/{len(task_list)}] {text}"))

                        res_p = repair_photo(
                            task.path,
                            output_path=out_p,
                            options=opts_p,
                            db=self.db,
                            progress_cb=p_cb,
                        )
                        self._ui_queue.put(("task_status", task.task_id, "完成", res_p.output_path))
                        self._ui_queue.put(
                            (
                                "log",
                                f"[完成] {task.path.name} -> {res_p.output_path.name} | {res_p.method_used} | {res_p.resampler_backend} | {res_p.notes}",
                            )
                        )
                except Exception as exc:
                    self._ui_queue.put(("task_status", task.task_id, "失败", None))
                    self._ui_queue.put(("log", f"[错误] {task.path.name}: {exc}"))

            self._ui_queue.put(("queue_done", None))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _poll_ui_queue(self) -> None:
        try:
            while True:
                item = self._ui_queue.get_nowait()
                kind = item[0]
                if kind == "hw_done":
                    self._apply_hardware_profile(item[1])
                elif kind == "bench_done":
                    self._log(item[1])
                    self.lbl_status_msg.configure(text="GPU 基准测试完成 (详见引擎诊断日志)")
                elif kind == "log":
                    self._log(item[1])
                elif kind == "progress":
                    self.progress["value"] = item[1]
                    self.lbl_status_msg.configure(text=item[2])
                elif kind == "task_status":
                    tid, status, out_p = item[1], item[2], item[3]
                    if tid in self.tasks:
                        self.tasks[tid].status = status
                        if out_p is not None:
                            self.tasks[tid].output_path = out_p
                        if self.tree.exists(tid):
                            vals = list(self.tree.item(tid, "values"))
                            if len(vals) >= 2:
                                vals[1] = status
                                self.tree.item(tid, values=vals)
                elif kind == "queue_done":
                    self.progress["value"] = 0
                    self.lbl_status_msg.configure(text="队列处理完成")
        except queue.Empty:
            pass
        self.after(80, self._poll_ui_queue)

    def _cmd_show_camera_db(self) -> None:
        win = tk.Toplevel(self)
        win.title(f"内置相机传感器读出时间库 — 共 {len(self.db.cameras)} 组机身 / {len(self.db.brands)} 个品牌")
        win.geometry(f"{self._s(980)}x{self._s(540)}")
        win.configure(bg="#F0F0F0")

        # Top classic filter bar (Brand dropdown + live keyword search)
        top = ttk.Frame(win, padding=self._s(6))
        top.pack(side=tk.TOP, fill=tk.X)

        var_brand = tk.StringVar(value="全部")
        var_query = tk.StringVar(value="")

        ttk.Label(top, text="品牌筛选:").pack(side=tk.LEFT, padx=(0, self._s(4)))
        cb_brand = ttk.Combobox(
            top,
            textvariable=var_brand,
            values=("全部", *self.db.brands),
            state="readonly",
            width=14,
        )
        cb_brand.pack(side=tk.LEFT, padx=(0, self._s(12)))

        ttk.Label(top, text="关键词搜索 (型号 / EXIF 代号):").pack(side=tk.LEFT, padx=(0, self._s(4)))
        ent_q = ttk.Entry(top, textvariable=var_query, width=28)
        ent_q.pack(side=tk.LEFT, padx=(0, self._s(8)))

        lbl_count = ttk.Label(top, text="")
        lbl_count.pack(side=tk.RIGHT)

        # Main Treeview table
        body = ttk.Frame(win, padding=(self._s(6), 0, self._s(6), 0))
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        tv = ttk.Treeview(
            body,
            columns=("brand", "model", "basis", "gyro", "photo_e", "video_modes"),
            show="headings",
            selectmode="browse",
        )
        tv.heading("brand", text="品牌", anchor=tk.W)
        tv.heading("model", text="机身型号", anchor=tk.W)
        tv.heading("basis", text="数据依据", anchor=tk.W)
        tv.heading("gyro", text="内嵌陀螺仪", anchor=tk.W)
        tv.heading("photo_e", text="照片静音(ms)", anchor=tk.E)
        tv.heading("video_modes", text="视频各模式读出参考", anchor=tk.W)

        tv.column("brand", width=self._s(88), stretch=False)
        tv.column("model", width=self._s(210))
        tv.column("basis", width=self._s(125), stretch=False)
        tv.column("gyro", width=self._s(110), stretch=False)
        tv.column("photo_e", width=self._s(95), anchor=tk.E, stretch=False)
        tv.column("video_modes", width=self._s(290))

        sc = ttk.Scrollbar(body, orient=tk.VERTICAL, command=tv.yview)
        tv.configure(yscrollcommand=sc.set)
        tv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sc.pack(side=tk.RIGHT, fill=tk.Y)

        def _populate(*_args) -> None:
            for item in tv.get_children():
                tv.delete(item)
            matches = self.db.search(query=var_query.get(), brand=var_brand.get())
            for c in matches:
                tv.insert(
                    "",
                    tk.END,
                    iid=c.id,
                    values=(
                        c.brand,
                        c.model,
                        c.basis_label,
                        c.gyro_format if c.gyro_embedded else "无",
                        f"{c.photo_silent_ms:.1f}",
                        c.video_modes_summary(),
                    ),
                )
            lbl_count.configure(text=f"显示 {len(matches)} / {len(self.db.cameras)} 组参考档案")

        # Bottom action bar: apply selected camera directly to readout override!
        bot = ttk.Frame(win, padding=self._s(6))
        bot.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(
            bot,
            text="提示：可在 ~/.unjello/custom_cameras.json 添加自定义机身参数",
        ).pack(side=tk.LEFT)

        def _apply_selected(mode: str) -> None:
            sel = tv.selection()
            if not sel:
                messagebox.showinfo("提示", "请先在列表中选中一款相机。", parent=win)
                return
            cam = self.db.get_by_id(sel[0])
            if not cam:
                return
            ms = cam.photo_silent_ms if mode == "photo" else cam.video_modes.get("default", 18.0)
            self.var_readout_override.set(f"{ms:.1f}")
            self._log(f"[机身查表应用] {cam.display_name} ({'照片静音快门' if mode == 'photo' else '视频默认'}) -> {ms:.1f} ms")
            win.destroy()

        ttk.Button(bot, text="应用选中机身【照片静音快门】", command=lambda: _apply_selected("photo")).pack(
            side=tk.RIGHT, padx=self._s(4)
        )
        ttk.Button(bot, text="应用选中机身【视频读出时间】", command=lambda: _apply_selected("video")).pack(
            side=tk.RIGHT, padx=self._s(4)
        )

        cb_brand.bind("<<ComboboxSelected>>", _populate)
        var_query.trace_add("write", _populate)
        _populate()
        ent_q.focus_set()

    def _cmd_about(self) -> None:
        messagebox.showinfo(
            f"关于 {__app_name__}",
            f"{__app_name__} v{__version__}\n"
            "开源果冻效应 (Rolling Shutter) 几何矫正工具\n\n"
            "• 独立导出流程：解码 -> GPU 几何重采样 -> 重新编码 (可选 FFV1 / H.265 数学无损)\n"
            "• 色彩与元数据保真：原生平面 YUV 保留 Log 曲线，私有 RAW 输出 16-bit Linear DNG\n"
            "• 支持 OpenGL / OpenCL / CUDA(需 CuPy) 重采样与 QSV/NVENC 硬件编码\n"
            f"• 当前窗口 DPI 缩放: {self.dpi_scale:.2f}x (原生 HiDPI)\n"
            "• MIT 开源协议",
        )


def launch_gui() -> None:
    enable_windows_hidpi()
    app = UnJelloApp()
    app.mainloop()
