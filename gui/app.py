# -*- coding: utf-8 -*-
"""
聚类实验平台 GUI 应用

基于 tkinter 构建的桌面应用程序，提供:
- 可视化算法选择和数据集配置
- 多进程并行实验调度
- 实时进度追踪与日志
- 实验结果表格展示和导出

运行: python main_gui.py
"""

import os
import sys
import time
import json
import queue
import threading
from datetime import datetime
from functools import partial

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config import (
    ALGORITHM_INFO,
    WECOM_WEBHOOK_URL, WECOM_ENABLE, WECOM_NOTIFY_ON_START,
    WECOM_NOTIFY_ON_DONE, WECOM_NOTIFY_ON_FAIL, WECOM_NOTIFY_ON_FINISH,
    WECOM_MENTION_ALL,
)
from gui.worker import ExperimentWorker, ALGORITHM_REGISTRY
from gui.notifier import WeComNotifier
from gui.dataset_scanner import scan_datasets, get_dataset_preview_info

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

ALL_ALGORITHMS = sorted(ALGORITHM_REGISTRY)

METRIC_NAMES = [
    "ACC", "Purity", "RI", "ARI", "NI", "NMI", "AMI",
    "Homogeneity", "Completeness", "V-measure",
    "Silhouette", "FMI", "Duration(s)"
]


class ClusteringGUI:
    """主应用窗口"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("聚类实验平台 v2.0")
        self.root.geometry("1400x920")
        self.root.minsize(1150, 750)

        # 运行时状态
        self._running = False
        self._worker = None
        self._report_queue = queue.Queue()
        self._results = []
        self._done_count = 0
        self._total_count = 0
        self._start_time = 0.0

        self._experiment_timestamp = ""

        self._notifier = WeComNotifier(
            webhook_url=WECOM_WEBHOOK_URL, enable=WECOM_ENABLE,
            notify_on_start=WECOM_NOTIFY_ON_START,
            notify_on_done=WECOM_NOTIFY_ON_DONE,
            notify_on_fail=WECOM_NOTIFY_ON_FAIL,
            notify_on_finish=WECOM_NOTIFY_ON_FINISH,
            mention_all=WECOM_MENTION_ALL,
        )

        self._result_files = {}
        self._all_categories = scan_datasets()

        self._log_file_path = "./results/logs/gui_experiment.log"
        os.makedirs("./results/logs", exist_ok=True)

        # 绑定快捷键
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Control-q>", lambda e: self._on_close())

        self._setup_style()
        self._build_menu()
        self._build_ui()
        self._poll_reports()

    def _setup_style(self):
        style = ttk.Style()
        available = style.theme_names()
        preferred = [t for t in ("clam", "alt", "default") if t in available]
        if preferred:
            style.theme_use(preferred[0])
        style.configure("Title.TLabel", font=("Microsoft YaHei", 11, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Microsoft YaHei", 10, "bold"))
        style.configure("Status.TLabel", relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3))
        style.configure("Danger.TButton", foreground="red")

    # ========================================================================
    # 菜单栏
    # ========================================================================
    def _build_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="导出结果 (Excel)...", command=self._export_excel, accelerator="Ctrl+E")
        file_menu.add_command(label="导出结果 (CSV)...", command=self._export_csv, accelerator="Ctrl+S")
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self._on_close, accelerator="Ctrl+Q")
        menubar.add_cascade(label="文件", menu=file_menu)
        self.root.bind("<Control-e>", lambda e: self._export_excel())
        self.root.bind("<Control-s>", lambda e: self._export_csv())

        exp_menu = tk.Menu(menubar, tearoff=0)
        exp_menu.add_command(label="全选算法", command=lambda: self._toggle_all_algorithms(True))
        exp_menu.add_command(label="取消全选算法", command=lambda: self._toggle_all_algorithms(False))
        exp_menu.add_separator()
        exp_menu.add_command(label="全选数据集", command=lambda: self._toggle_all_datasets(True))
        exp_menu.add_command(label="取消全选数据集", command=lambda: self._toggle_all_datasets(False))
        exp_menu.add_separator()
        exp_menu.add_command(label="开始运行", command=self._start_experiment, accelerator="F5")
        exp_menu.add_command(label="停止运行", command=self._stop_experiment, accelerator="Escape")
        menubar.add_cascade(label="实验", menu=exp_menu)
        self.root.bind("<F5>", lambda e: self._start_experiment())
        self.root.bind("<Escape>", lambda e: self._stop_experiment())

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="关于", command=self._show_about)
        menubar.add_cascade(label="帮助", menu=help_menu)

    # ========================================================================
    # 主界面布局
    # ========================================================================
    def _build_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 0))

        self._build_config_tab()
        self._build_run_tab()
        self._build_results_tab()
        self._build_config_edit_tab()

        self.notebook.add(self.frame_config, text="  实验配置  ")
        self.notebook.add(self.frame_run, text="  运行控制  ")
        self.notebook.add(self.frame_results, text="  结果查看  ")
        self.notebook.add(self.frame_config_edit, text="  配置编辑  ")

        # 状态栏
        status_frame = ttk.Frame(self.root)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=(2, 5))

        self.status_text = tk.StringVar(value="就绪 | 已扫描 " + str(sum(len(v) for v in self._all_categories.values())) + " 个数据集 ─ 请选择算法和数据集后点击 [开始运行]")
        ttk.Label(status_frame, textvariable=self.status_text, style="Status.TLabel").pack(
            fill=tk.X, side=tk.LEFT, expand=True
        )

        self.time_var = tk.StringVar(value="")
        ttk.Label(status_frame, textvariable=self.time_var, style="Status.TLabel",
                  width=20).pack(side=tk.RIGHT)

    # ========================================================================
    # Tab 1: 实验配置
    # ========================================================================
    def _build_config_tab(self):
        self.frame_config = ttk.Frame(self.notebook, padding=10)

        paned = ttk.PanedWindow(self.frame_config, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        # ---- 左侧: 算法选择 ----
        left = ttk.Labelframe(paned, text="聚类算法", padding=5)
        paned.add(left, weight=1)

        algo_canvas = tk.Canvas(left, highlightthickness=0)
        algo_scrollbar = ttk.Scrollbar(left, orient=tk.VERTICAL, command=algo_canvas.yview)
        self.algo_inner = ttk.Frame(algo_canvas)

        self.algo_inner.bind("<Configure>",
                             lambda e: algo_canvas.configure(scrollregion=algo_canvas.bbox("all")))
        algo_canvas.create_window((0, 0), window=self.algo_inner, anchor=tk.NW)
        algo_canvas.configure(yscrollcommand=algo_scrollbar.set)

        algo_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        algo_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.root.bind("<MouseWheel>", lambda e: algo_canvas.yview_scroll(-1 * (e.delta // 120), "units"))

        # 分类标签
        algo_categories = {
            "经典方法": ["KMeans", "DBSCAN", "SC", "FCM"],
            "密度峰值": ["DPC", "DPCKNN"],
            "模糊聚类": ["BFCM", "RL_FCM", "DirFCM", "SPFCM", "GBFCM"],
            "粒球方法": ["GBSC", "CBCG", "GFDC", "RKMeans"],
            "深度/拓扑": ["DECS", "AuToMATo", "HIACSP"],
            "证据/关系": ["ECM", "RFKMeans"],
            "其他": ["AG-CPC", "SHCA"],
        }
        categorized = set()
        self.algo_vars = {}

        for cat, algos in algo_categories.items():
            cat_frame = ttk.LabelFrame(self.algo_inner, text=cat, padding=4)
            cat_frame.pack(fill=tk.X, padx=3, pady=2)
            for algo in algos:
                if algo in ALL_ALGORITHMS:
                    var = tk.BooleanVar(value=(algo in ["GBFCM", "KMeans"]))
                    cb = ttk.Checkbutton(cat_frame, text=self._format_algo_label(algo), variable=var)
                    cb.pack(anchor=tk.W, padx=8, pady=1)
                    self.algo_vars[algo] = var
                    categorized.add(algo)

        # 未分类算法
        remaining = [a for a in ALL_ALGORITHMS if a not in categorized]
        if remaining:
            other_frame = ttk.LabelFrame(self.algo_inner, text="未分类", padding=4)
            other_frame.pack(fill=tk.X, padx=3, pady=2)
            for algo in remaining:
                var = tk.BooleanVar(value=False)
                cb = ttk.Checkbutton(other_frame, text=self._format_algo_label(algo), variable=var)
                cb.pack(anchor=tk.W, padx=8, pady=1)
                self.algo_vars[algo] = var

        # ---- 右侧: 数据集 + 配置 ----
        right = ttk.Frame(paned)
        paned.add(right, weight=1)

        # 数据集分类选择 (自动扫描)
        type_frame = ttk.LabelFrame(right, text="数据集分类 (已扫描)", padding=5)
        type_frame.pack(fill=tk.X, pady=(0, 5))

        self.dataset_category_var = tk.StringVar()
        first_cat = ""
        for i, cat in enumerate(self._all_categories.keys()):
            if i == 0:
                first_cat = cat
                self.dataset_category_var.set(cat)
            count = len(self._all_categories[cat])
            ttk.Radiobutton(type_frame, text=f"{cat} ({count}个)",
                           variable=self.dataset_category_var, value=cat,
                           command=self._refresh_dataset_list).pack(anchor=tk.W, padx=5, pady=1)

        # 数据集搜索
        search_frame = ttk.Frame(right)
        search_frame.pack(fill=tk.X, pady=2)
        ttk.Label(search_frame, text="搜索:").pack(side=tk.LEFT, padx=(0, 4))
        self.dataset_search_var = tk.StringVar()
        self.dataset_search_var.trace_add("write", lambda *a: self._filter_datasets())
        ttk.Entry(search_frame, textvariable=self.dataset_search_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(search_frame, text="×", width=3, command=lambda: self.dataset_search_var.set("")).pack(side=tk.RIGHT)

        # 数据集列表
        ds_frame = ttk.LabelFrame(right, text="数据集 (多选)", padding=5)
        ds_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        self.dataset_listbox = tk.Listbox(ds_frame, selectmode=tk.EXTENDED, exportselection=False,
                                          height=14, font=("Consolas", 10))
        ds_scroll = ttk.Scrollbar(ds_frame, orient=tk.VERTICAL, command=self.dataset_listbox.yview)
        self.dataset_listbox.configure(yscrollcommand=ds_scroll.set)
        self.dataset_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ds_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        ds_btn_frame = ttk.Frame(right)
        ds_btn_frame.pack(fill=tk.X, pady=2)
        ttk.Button(ds_btn_frame, text="全选", command=lambda: self.dataset_listbox.select_set(0, tk.END)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ds_btn_frame, text="反选", command=self._invert_dataset_selection).pack(side=tk.LEFT, padx=2)
        ttk.Button(ds_btn_frame, text="预览", command=self._preview_selected_dataset).pack(side=tk.LEFT, padx=2)

        # 并行配置
        cfg_frame = ttk.LabelFrame(right, text="运行配置", padding=8)
        cfg_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(cfg_frame, text="并行进程数:").grid(row=0, column=0, sticky=tk.W, pady=3)
        self.worker_spin = ttk.Spinbox(cfg_frame, from_=1, to=max(1, os.cpu_count() or 4),
                                       width=6, state="readonly")
        self.worker_spin.set(min(4, max(1, (os.cpu_count() or 4) - 1)))
        self.worker_spin.grid(row=0, column=1, sticky=tk.W, padx=8)

        self.parallel_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(cfg_frame, text="启用多进程并行", variable=self.parallel_var,
                        command=self._toggle_parallel).grid(row=0, column=2, padx=16, pady=3)

        ttk.Label(cfg_frame, text="实验批次:").grid(row=1, column=0, sticky=tk.W, pady=3)
        self.timestamp_var = tk.StringVar(value=time.strftime("%Y%m%d%H%M%S"))
        ttk.Entry(cfg_frame, textvariable=self.timestamp_var, width=18).grid(row=1, column=1, sticky=tk.W, padx=8)
        ttk.Button(cfg_frame, text="刷新", command=lambda: self.timestamp_var.set(
            time.strftime("%Y%m%d%H%M%S"))).grid(row=1, column=2, padx=8)

        # 底部操作按钮
        btn_frame = ttk.Frame(right)
        btn_frame.pack(fill=tk.X, pady=8)

        self.start_btn = ttk.Button(btn_frame, text="▶  开始运行", command=self._start_experiment)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8), ipadx=10)

        self.stop_btn = ttk.Button(btn_frame, text="⏹  停止", command=self._stop_experiment,
                                   state=tk.DISABLED, style="Danger.TButton")
        self.stop_btn.pack(side=tk.LEFT, padx=4)

        ttk.Button(btn_frame, text="清空结果", command=self._clear_results).pack(side=tk.RIGHT, padx=4)

        # ---- 企业微信通知设置 ----
        wecom_frame = ttk.LabelFrame(right, text="企业微信通知", padding=8)
        wecom_frame.pack(fill=tk.X, pady=(4, 0))

        self.wecom_enable_var = tk.BooleanVar(value=WECOM_ENABLE)
        ttk.Checkbutton(wecom_frame, text="启用企业微信通知", variable=self.wecom_enable_var).grid(row=0, column=0, sticky=tk.W, columnspan=2, pady=2)

        self.wecom_url_var = tk.StringVar(value=WECOM_WEBHOOK_URL or "")

        ttk.Label(wecom_frame, text="触发条件:", font=("", 8, "bold")).grid(row=1, column=0, sticky=tk.W, pady=(6, 1))
        self.wecom_start_var = tk.BooleanVar(value=WECOM_NOTIFY_ON_START)
        self.wecom_done_var = tk.BooleanVar(value=WECOM_NOTIFY_ON_DONE)
        self.wecom_fail_var = tk.BooleanVar(value=WECOM_NOTIFY_ON_FAIL)
        self.wecom_finish_var = tk.BooleanVar(value=WECOM_NOTIFY_ON_FINISH)
        self.wecom_mention_var = tk.BooleanVar(value=WECOM_MENTION_ALL)

        ttk.Checkbutton(wecom_frame, text="实验开始时", variable=self.wecom_start_var).grid(row=2, column=0, sticky=tk.W, padx=8)
        ttk.Checkbutton(wecom_frame, text="任务完成时", variable=self.wecom_done_var).grid(row=2, column=1, sticky=tk.W, padx=8)
        ttk.Checkbutton(wecom_frame, text="任务失败时", variable=self.wecom_fail_var).grid(row=3, column=0, sticky=tk.W, padx=8)
        ttk.Checkbutton(wecom_frame, text="全部结束时", variable=self.wecom_finish_var).grid(row=3, column=1, sticky=tk.W, padx=8)
        ttk.Checkbutton(wecom_frame, text="@所有人", variable=self.wecom_mention_var).grid(row=4, column=0, sticky=tk.W, padx=8, pady=(2, 0))

        self._refresh_dataset_list()

    # ========================================================================
    # Tab 2: 运行控制
    # ========================================================================
    def _build_run_tab(self):
        self.frame_run = ttk.Frame(self.notebook, padding=10)

        # 顶部控制栏
        ctrl = ttk.Frame(self.frame_run)
        ctrl.pack(fill=tk.X, pady=(0, 8))

        self.run_start_btn = ttk.Button(ctrl, text="▶  开始运行", command=self._start_experiment)
        self.run_start_btn.pack(side=tk.LEFT, padx=(0, 6), ipadx=10)

        self.run_stop_btn = ttk.Button(ctrl, text="⏹  停止", command=self._stop_experiment,
                                       state=tk.DISABLED, style="Danger.TButton")
        self.run_stop_btn.pack(side=tk.LEFT, padx=4)

        ttk.Button(ctrl, text="清空日志", command=self._clear_log).pack(side=tk.RIGHT, padx=4)

        # 进度条区域
        prog_frame = ttk.LabelFrame(self.frame_run, text="运行进度", padding=8)
        prog_frame.pack(fill=tk.X, pady=(0, 8))

        self.progress_bar = ttk.Progressbar(prog_frame, mode="determinate", length=400)
        self.progress_bar.pack(fill=tk.X, padx=5, pady=3)

        info_row = ttk.Frame(prog_frame)
        info_row.pack(fill=tk.X, padx=5)
        self.progress_label = ttk.Label(info_row, text="等待开始...")
        self.progress_label.pack(side=tk.LEFT)
        self.progress_pct = ttk.Label(info_row, text="0%")
        self.progress_pct.pack(side=tk.RIGHT)

        # 当前任务列表
        task_frame = ttk.LabelFrame(self.frame_run, text="当前运行任务", padding=5)
        task_frame.pack(fill=tk.X, pady=(0, 8))

        self.task_tree = ttk.Treeview(task_frame, columns=("method", "dataset", "cpu"), show="headings", height=4)
        self.task_tree.heading("method", text="算法")
        self.task_tree.heading("dataset", text="数据集")
        self.task_tree.heading("cpu", text="CPU核心")
        self.task_tree.column("method", width=140)
        self.task_tree.column("dataset", width=180)
        self.task_tree.column("cpu", width=80)
        self.task_tree.pack(fill=tk.X, padx=5, pady=3)

        # 日志区域
        log_frame = ttk.LabelFrame(self.frame_run, text="运行日志", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_area = scrolledtext.ScrolledText(
            log_frame, height=12, font=("Consolas", 9),
            wrap=tk.WORD, state=tk.DISABLED
        )
        self.log_area.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)

    # ========================================================================
    # Tab 3: 结果查看
    # ========================================================================
    def _build_results_tab(self):
        self.frame_results = ttk.Frame(self.notebook, padding=10)

        paned = ttk.PanedWindow(self.frame_results, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        # ---- 左侧：结果表格 ----
        left_frame = ttk.Frame(paned)
        paned.add(left_frame, weight=2)

        toolbar = ttk.Frame(left_frame)
        toolbar.pack(fill=tk.X, pady=(0, 6))

        self.result_count_var = tk.StringVar(value="共 0 条结果")
        ttk.Label(toolbar, textvariable=self.result_count_var).pack(side=tk.LEFT)

        ttk.Button(toolbar, text="导出 Excel", command=self._export_excel).pack(side=tk.RIGHT, padx=2)
        ttk.Button(toolbar, text="导出 CSV", command=self._export_csv).pack(side=tk.RIGHT, padx=2)
        ttk.Button(toolbar, text="清空结果", command=self._clear_results).pack(side=tk.RIGHT, padx=2)
        ttk.Button(toolbar, text="浏览文件夹", command=self._browse_results_dir).pack(side=tk.RIGHT, padx=2)

        columns = ("algorithm", "dataset") + tuple(METRIC_NAMES) + ("params",)
        col_widths = [100, 140] + [70] * len(METRIC_NAMES) + [0]

        table_frame = ttk.Frame(left_frame)
        table_frame.pack(fill=tk.BOTH, expand=True)

        self.result_tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=15)
        for col, w in zip(columns, col_widths):
            label = col.replace("_", " ").title()
            if w == 0:
                self.result_tree.column(col, width=0, stretch=False)
            else:
                self.result_tree.heading(col, text=label)
                self.result_tree.column(col, width=w, anchor=tk.CENTER, minwidth=50)
        self.result_tree.column("dataset", anchor=tk.W)
        self.result_tree.heading("algorithm", text="算法")
        self.result_tree.heading("dataset", text="数据集")

        v_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.result_tree.yview)
        h_scroll = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=self.result_tree.xview)
        self.result_tree.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        self.result_tree.grid(row=0, column=0, sticky="nsew")
        v_scroll.grid(row=0, column=1, sticky="ns")
        h_scroll.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        self.result_tree.bind("<Double-1>", self._show_result_detail)
        self.result_tree.bind("<<TreeviewSelect>>", self._on_result_select)

        # ---- 右侧：详情面板 ----
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=1)

        detail_nb = ttk.Notebook(right_frame)
        detail_nb.pack(fill=tk.BOTH, expand=True)

        # 子Tab: 结果详情 + 散点图
        detail_frame = ttk.Frame(detail_nb, padding=5)
        detail_nb.add(detail_frame, text="  算法详情  ")

        text_container = ttk.Frame(detail_frame)
        text_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 4))

        self.detail_text = tk.Text(text_container, height=10, font=("Consolas", 9),
                                   wrap=tk.WORD, state=tk.DISABLED, relief=tk.FLAT,
                                   bg="#f5f5f5")
        detail_scroll = ttk.Scrollbar(text_container, orient=tk.VERTICAL, command=self.detail_text.yview)
        self.detail_text.configure(yscrollcommand=detail_scroll.set)
        self.detail_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        detail_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        img_preview_frame = ttk.LabelFrame(detail_frame, text="聚类散点图", padding=4)
        img_preview_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.detail_img_label = ttk.Label(img_preview_frame)
        self.detail_img_label.pack(fill=tk.BOTH, expand=True)

        img_btn = ttk.Frame(img_preview_frame)
        img_btn.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(img_btn, text="打开原图", command=self._open_image_external).pack(side=tk.LEFT, padx=2)
        ttk.Button(img_btn, text="浏览 Fig 目录", command=self._browse_fig_dir).pack(side=tk.LEFT, padx=2)
        self._current_img_path = tk.StringVar(value="")
        ttk.Label(img_btn, textvariable=self._current_img_path, font=("", 7),
                  foreground="gray").pack(side=tk.LEFT, padx=8)

        # 子Tab: 文件浏览
        file_frame = ttk.Frame(detail_nb, padding=5)
        detail_nb.add(file_frame, text="  文件  ")

        self.file_tree = ttk.Treeview(file_frame, columns=("path",), show="tree", height=12)
        self.file_tree.heading("#0", text="文件名")
        self.file_tree.column("#0", width=200)
        file_v_scroll = ttk.Scrollbar(file_frame, orient=tk.VERTICAL, command=self.file_tree.yview)
        self.file_tree.configure(yscrollcommand=file_v_scroll.set)
        self.file_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        file_v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_tree.bind("<Double-1>", self._open_selected_file)

        file_btn = ttk.Frame(file_frame)
        file_btn.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(file_btn, text="刷新文件列表", command=self._refresh_file_browser).pack(side=tk.LEFT, padx=2)
        ttk.Button(file_btn, text="打开选中", command=self._open_selected_file).pack(side=tk.LEFT, padx=2)

        self._refresh_file_browser()

    def _browse_results_dir(self):
        import subprocess
        rdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
        os.makedirs(rdir, exist_ok=True)
        subprocess.Popen(f'explorer "{rdir}"', shell=True)

    def _browse_fig_dir(self):
        import subprocess
        rdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "Fig")
        os.makedirs(rdir, exist_ok=True)
        subprocess.Popen(f'explorer "{rdir}"', shell=True)

    def _open_image_external(self):
        path = self._current_img_path.get()
        if path and os.path.isfile(path):
            os.startfile(path)
        else:
            messagebox.showinfo("提示", "请先在结果表格中选择一条记录查看对应图片。")

    def _refresh_file_browser(self):
        for item in self.file_tree.get_children():
            self.file_tree.delete(item)
        exp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for top in ["results", "config.py", "requirements.txt", "README.md"]:
            full = os.path.join(exp_root, top)
            if os.path.isdir(full):
                parent = self.file_tree.insert("", tk.END, text=top, open=False)
                self._populate_file_tree(parent, full)
            elif os.path.isfile(full):
                self.file_tree.insert("", tk.END, text=top)

    def _populate_file_tree(self, parent, path, depth=0):
        if depth > 3:
            return
        try:
            items = sorted(os.listdir(path))
        except PermissionError:
            return
        for item in items:
            if item.startswith(".") or item == "__pycache__":
                continue
            full = os.path.join(path, item)
            if os.path.isdir(full):
                child = self.file_tree.insert(parent, tk.END, text=item, open=False)
                self._populate_file_tree(child, full, depth + 1)
            else:
                self.file_tree.insert(parent, tk.END, text=item)

    def _open_selected_file(self, event=None):
        sel = self.file_tree.selection()
        if not sel:
            return
        item = sel[0]
        text = self.file_tree.item(item, "text")
        exp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = self._resolve_file_path(item, exp_root)
        if path and os.path.isfile(path):
            os.startfile(path)
        elif path and os.path.isdir(path):
            import subprocess
            subprocess.Popen(f'explorer "{path}"', shell=True)

    def _resolve_file_path(self, item, base):
        parts = [self.file_tree.item(item, "text")]
        parent = self.file_tree.parent(item)
        while parent:
            parts.append(self.file_tree.item(parent, "text"))
            parent = self.file_tree.parent(parent)
        parts.reverse()
        full = os.path.join(base, *parts)
        return full

    def _on_result_select(self, event):
        sel = self.result_tree.selection()
        if not sel:
            return
        values = self.result_tree.item(sel[0])["values"]
        if len(values) < 2:
            return
        method, dataset = values[0], values[1]
        lines = [f"算法: {method}", f"数据集: {dataset}", ""]
        info = ALGORITHM_INFO.get(method, ("", ""))
        if info[0] or info[1]:
            lines.append(f"论文: [{info[0]}] {info[1]}")
        lines.append("")
        for i, name in enumerate(METRIC_NAMES):
            if i + 2 < len(values):
                lines.append(f"{name:15s}: {values[i+2]}")
        lines.append("")
        lines.append("参数配置:")
        lines.append(f"  实验批次: {self._experiment_timestamp or self.timestamp_var.get()}")
        lines.append(f"  数据集分类: {self._get_selected_category()}")
        lines.append(f"  并行进程数: {self.worker_spin.get()}")
        self.detail_text.configure(state=tk.NORMAL)
        self.detail_text.delete(1.0, tk.END)
        self.detail_text.insert(tk.END, "\n".join(lines))
        self.detail_text.configure(state=tk.DISABLED)

        self._show_result_image(method, dataset)

    def _show_result_image(self, method, dataset):
        if not hasattr(self, 'detail_img_label'):
            return
        fig_root = os.path.join(PROJECT_ROOT, "results", "Fig")
        img_path = ""
        if self._experiment_timestamp:
            ts_dir = os.path.join(fig_root, f"{method}_{self._experiment_timestamp}")
            if os.path.isdir(ts_dir):
                for fname in sorted(os.listdir(ts_dir)):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg", ".gif")):
                        if dataset.lower() in fname.lower():
                            img_path = os.path.join(ts_dir, fname)
                            break
        if not img_path:
            for root, dirs, files in os.walk(fig_root):
                for fname in sorted(files):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg", ".gif")):
                        if method.lower() in fname.lower() and dataset.lower() in fname.lower():
                            img_path = os.path.join(root, fname)
                            break
                if img_path:
                    break
        if img_path:
            self._current_img_path.set(img_path)
            if HAS_PIL:
                try:
                    img = Image.open(img_path)
                    img.thumbnail((380, 320), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    self.detail_img_label.configure(image=photo, text="")
                    self.detail_img_label.image = photo
                except Exception:
                    self.detail_img_label.configure(image="", text="(图片加载失败)")
                    self.detail_img_label.image = None
            else:
                self.detail_img_label.configure(image="", text=f"图片: {os.path.basename(img_path)}\n(安装 Pillow 可预览)")
                self.detail_img_label.image = None
        else:
            self._current_img_path.set("")
            self.detail_img_label.configure(image="", text="(未找到聚类散点图\n运行实验后自动显示)")
            self.detail_img_label.image = None

    # ========================================================================
    # Tab 4: 可视化配置编辑器
    # ========================================================================
    def _build_config_edit_tab(self):
        self.frame_config_edit = ttk.Frame(self.notebook, padding=10)

        paned = ttk.PanedWindow(self.frame_config_edit, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        # ---- 左侧：配置文件文本编辑器 ----
        left_frame = ttk.Labelframe(paned, text="config.py 内容", padding=5)
        paned.add(left_frame, weight=2)

        self.config_editor = scrolledtext.ScrolledText(
            left_frame, height=30, font=("Consolas", 10),
            wrap=tk.NONE, undo=True
        )
        self.config_editor.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
        h_scroll = ttk.Scrollbar(left_frame, orient=tk.HORIZONTAL, command=self.config_editor.xview)
        self.config_editor.configure(xscrollcommand=h_scroll.set)
        h_scroll.pack(fill=tk.X, padx=3)

        btn_row = ttk.Frame(left_frame)
        btn_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(btn_row, text="📂 重新加载", command=self._load_config_text).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="💾 保存配置", command=self._save_config_text).pack(side=tk.LEFT, padx=2)
        self._config_status = tk.StringVar(value="")
        ttk.Label(btn_row, textvariable=self._config_status, foreground="green").pack(side=tk.LEFT, padx=8)

        # ---- 右侧：快捷设置面板 ----
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=1)

        quick_frame = ttk.LabelFrame(right_frame, text="快捷设置", padding=8)
        quick_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(quick_frame, text="默认数据集类型:", font=("", 9, "bold")).pack(anchor=tk.W, pady=(0, 3))
        self.cfg_type_var = tk.StringVar(value="Synthetic")
        type_frame = ttk.Frame(quick_frame)
        type_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(type_frame, text="Synthetic", variable=self.cfg_type_var,
                        value="Synthetic").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(type_frame, text="UCI", variable=self.cfg_type_var,
                        value="UCI").pack(side=tk.LEFT, padx=4)
        ttk.Button(type_frame, text="应用", command=self._apply_quick_type).pack(side=tk.RIGHT)

        ttk.Separator(quick_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        ttk.Label(quick_frame, text="默认算法列表 (逗号分隔):", font=("", 9, "bold")).pack(anchor=tk.W, pady=(0, 3))
        self.cfg_methods_var = tk.StringVar(value="GBFCM")
        methods_frame = ttk.Frame(quick_frame)
        methods_frame.pack(fill=tk.X, pady=2)
        ttk.Entry(methods_frame, textvariable=self.cfg_methods_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(methods_frame, text="应用", command=self._apply_quick_methods).pack(side=tk.RIGHT)

        ttk.Separator(quick_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        ttk.Label(quick_frame, text="并行进程数:", font=("", 9, "bold")).pack(anchor=tk.W, pady=(0, 3))
        worker_frame = ttk.Frame(quick_frame)
        worker_frame.pack(fill=tk.X, pady=2)
        self.cfg_workers_var = tk.StringVar(value="4")
        ttk.Spinbox(worker_frame, from_=1, to=max(1, os.cpu_count() or 4),
                    textvariable=self.cfg_workers_var, width=6).pack(side=tk.LEFT)
        ttk.Button(worker_frame, text="应用", command=self._apply_quick_workers).pack(side=tk.RIGHT)

        ttk.Separator(quick_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        ttk.Label(quick_frame, text="常用预设:", font=("", 9, "bold")).pack(anchor=tk.W, pady=(0, 3))
        preset_frame = ttk.Frame(quick_frame)
        preset_frame.pack(fill=tk.X, pady=2)
        ttk.Button(preset_frame, text="全算法-Synthetic",
                   command=lambda: self._load_preset("all_synthetic")).pack(fill=tk.X, pady=1)
        ttk.Button(preset_frame, text="全算法-UCI",
                   command=lambda: self._load_preset("all_uci")).pack(fill=tk.X, pady=1)
        ttk.Button(preset_frame, text="经典方法-Synthetic",
                   command=lambda: self._load_preset("classic_synthetic")).pack(fill=tk.X, pady=1)
        ttk.Button(preset_frame, text="粒球方法-Synthetic",
                   command=lambda: self._load_preset("granular_synthetic")).pack(fill=tk.X, pady=1)

        ttk.Separator(quick_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        ttk.Label(quick_frame, text="提示: 修改后需点击 [保存配置]\n并重启 GUI 方可生效",
                  font=("", 8), foreground="gray").pack(anchor=tk.W)

        self._load_config_text()

    # ---- 配置编辑器操作方法 ----
    def _load_config_text(self):
        try:
            config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
            with open(config_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.config_editor.delete(1.0, tk.END)
            self.config_editor.insert(tk.END, content)
            self._config_status.set("已加载 con" + "fig.py")
        except Exception as e:
            self._config_status.set(f"加载失败: {e}")

    def _save_config_text(self):
        try:
            config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.py")
            content = self.config_editor.get(1.0, tk.END)
            with open(config_path, "w", encoding="utf-8") as f:
                f.write(content)
            self._config_status.set("已保存 con" + "fig.py")
            messagebox.showinfo("保存成功", "config.py 已保存。\n重启 GUI 或重新加载配置即可生效。")
        except Exception as e:
            self._config_status.set(f"保存失败: {e}")
            messagebox.showerror("保存失败", str(e))

    def _replace_config_value(self, content, key, new_value):
        import re
        if isinstance(new_value, list):
            items = ", ".join(f"'{v}'" for v in new_value)
            new_str = f"{key} = [{items}]"
        elif isinstance(new_value, str):
            new_str = f'{key} = "{new_value}"'
        elif isinstance(new_value, (int, float)):
            new_str = f"{key} = {new_value}"
        else:
            return content
        pattern = rf'^{key}\s*=\s*.*$'
        if re.search(pattern, content, re.MULTILINE):
            return re.sub(pattern, new_str, content, flags=re.MULTILINE)
        return content

    def _apply_quick_type(self):
        content = self.config_editor.get(1.0, tk.END)
        content = self._replace_config_value(content, "DATASET_CLASS", self.cfg_type_var.get())
        self.config_editor.delete(1.0, tk.END)
        self.config_editor.insert(tk.END, content)
        self._config_status.set("数据集类型已更新 (未保存)")

    def _apply_quick_methods(self):
        methods = [m.strip().strip("'\"") for m in self.cfg_methods_var.get().split(",") if m.strip()]
        content = self.config_editor.get(1.0, tk.END)
        content = self._replace_config_value(content, "CLUSTER_METHODS", methods)
        self.config_editor.delete(1.0, tk.END)
        self.config_editor.insert(tk.END, content)
        self._config_status.set("算法列表已更新 (未保存)")

    def _apply_quick_workers(self):
        try:
            n = int(self.cfg_workers_var.get())
        except ValueError:
            n = 4
        content = self.config_editor.get(1.0, tk.END)
        import re
        content = re.sub(
            r'^MAX_WORKERS\s*=\s*.*$',
            f'MAX_WORKERS = {n}',
            content, flags=re.MULTILINE
        )
        self.config_editor.delete(1.0, tk.END)
        self.config_editor.insert(tk.END, content)
        self._config_status.set("并行度已更新 (未保存)")

    def _load_preset(self, preset_name):
        all_algos = sorted(ALGORITHM_REGISTRY)
        presets = {
            "all_synthetic": {
                "CLUSTER_METHODS": all_algos,
                "DATASET_CLASS": "Synthetic",
            },
            "all_uci": {
                "CLUSTER_METHODS": all_algos,
                "DATASET_CLASS": "UCI",
            },
            "classic_synthetic": {
                "CLUSTER_METHODS": ["KMeans", "DBSCAN", "SC", "DPC", "DPCKNN", "FCM"],
                "DATASET_CLASS": "Synthetic",
            },
            "granular_synthetic": {
                "CLUSTER_METHODS": ["GBSC", "CBCG", "GFDC", "RKMeans", "GBFCM"],
                "DATASET_CLASS": "Synthetic",
            },
        }
        preset = presets.get(preset_name)
        if not preset:
            return
        content = self.config_editor.get(1.0, tk.END)
        for key, value in preset.items():
            content = self._replace_config_value(content, key, value)
        self.config_editor.delete(1.0, tk.END)
        self.config_editor.insert(tk.END, content)
        self._config_status.set(f"已加载预设: {preset_name} (未保存)")

    # ========================================================================
    # 辅助方法
    # ========================================================================
    def _format_algo_label(self, algo):
        info = ALGORITHM_INFO.get(algo, ("", ""))
        year, venue = info[0], info[1]
        if year and venue:
            return f"{algo}  [{year}, {venue[:25]}]"
        elif year:
            return f"{algo}  [{year}]"
        return algo

    def _refresh_dataset_list(self):
        self.dataset_listbox.delete(0, tk.END)
        cat = self.dataset_category_var.get()
        if not cat:
            for cat_name in self._all_categories:
                self.dataset_category_var.set(cat_name)
                cat = cat_name
                break
        if not cat:
            return
        self._current_category = cat
        datasets = self._all_categories.get(cat, [])
        for ds in datasets:
            self.dataset_listbox.insert(tk.END, ds)
        if datasets:
            self.dataset_listbox.select_set(0, min(2, len(datasets) - 1))

    def _filter_datasets(self):
        keyword = self.dataset_search_var.get().lower()
        cat = getattr(self, '_current_category', None)
        if not cat:
            return
        full = self._all_categories.get(cat, [])
        self.dataset_listbox.delete(0, tk.END)
        for ds in full:
            if keyword in ds.lower():
                self.dataset_listbox.insert(tk.END, ds)
        if self.dataset_listbox.size() > 0:
            self.dataset_listbox.select_set(0)

    def _invert_dataset_selection(self):
        for i in range(self.dataset_listbox.size()):
            if self.dataset_listbox.selection_includes(i):
                self.dataset_listbox.selection_clear(i)
            else:
                self.dataset_listbox.selection_set(i)

    def _toggle_all_algorithms(self, select):
        for var in self.algo_vars.values():
            var.set(select)

    def _toggle_all_datasets(self, select):
        self.dataset_listbox.selection_clear(0, tk.END)
        if select:
            self.dataset_listbox.select_set(0, tk.END)

    def _toggle_parallel(self):
        if not self.parallel_var.get():
            self.worker_spin.set(1)
            self.worker_spin.configure(state=tk.DISABLED)
        else:
            self.worker_spin.configure(state="readonly")
            self.worker_spin.set(min(4, max(1, (os.cpu_count() or 4) - 1)))

    def _get_selected_methods(self):
        return [a for a, v in self.algo_vars.items() if v.get()]

    def _get_selected_datasets(self):
        return [self.dataset_listbox.get(i) for i in self.dataset_listbox.curselection()]

    def _get_selected_category(self):
        return self.dataset_category_var.get()

    def _preview_selected_dataset(self):
        sel = self.dataset_listbox.curselection()
        if not sel:
            messagebox.showinfo("提示", "请先在列表中选择一个数据集。")
            return
        ds_name = self.dataset_listbox.get(sel[0])
        cat = self._get_selected_category()
        info = get_dataset_preview_info(cat, ds_name)

        win = tk.Toplevel(self.root)
        win.title(f"数据集预览: {ds_name} ({cat})")
        win.geometry("800x600")
        win.transient(self.root)
        win.grab_set()

        nb = ttk.Notebook(win)
        nb.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        tab1 = ttk.Frame(nb)
        nb.add(tab1, text="  基本信息  ")
        sum_frame = ttk.Frame(tab1, padding=10)
        sum_frame.pack(fill=tk.X)
        ttk.Label(sum_frame, text=f"数据集名称: {ds_name}", font=("", 11, "bold")).pack(anchor=tk.W)
        ttk.Label(sum_frame, text=f"所属分类: {cat}").pack(anchor=tk.W)
        if info:
            ttk.Label(sum_frame, text=f"样本数量: {info['samples']}").pack(anchor=tk.W)
            ttk.Label(sum_frame, text=f"特征维度: {info['features']}").pack(anchor=tk.W)
            ttk.Label(sum_frame, text=f"类别数量: {info['classes']}").pack(anchor=tk.W)
            ttk.Label(sum_frame, text=f"特征列: {', '.join(info['columns'][:8])}{'...' if len(info['columns'])>8 else ''}").pack(anchor=tk.W)

        tab2 = ttk.Frame(nb)
        nb.add(tab2, text="  数据预览  ")
        head_text = scrolledtext.ScrolledText(tab2, font=("Consolas", 9), wrap=tk.NONE)
        head_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        if info:
            head_text.insert(tk.END, info['head'])
        head_text.configure(state=tk.DISABLED)

        tab3 = ttk.Frame(nb)
        nb.add(tab3, text="  统计摘要  ")
        desc_text = scrolledtext.ScrolledText(tab3, font=("Consolas", 9), wrap=tk.NONE)
        desc_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        if info:
            desc_text.insert(tk.END, info['describe'])
        desc_text.configure(state=tk.DISABLED)

        tab4 = ttk.Frame(nb)
        nb.add(tab4, text="  类别分布  ")
        cd_text = scrolledtext.ScrolledText(tab4, font=("Consolas", 9), wrap=tk.NONE)
        cd_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        if info:
            cd_text.insert(tk.END, info['class_dist'])
        cd_text.configure(state=tk.DISABLED)

        ttk.Button(win, text="关闭", command=win.destroy).pack(pady=8)

    def _set_controls_state(self, running):
        self._running = running
        state = tk.DISABLED if running else tk.NORMAL
        for btn in (self.start_btn, self.run_start_btn):
            btn.configure(state=state)
        for btn in (self.stop_btn, self.run_stop_btn):
            btn.configure(state=tk.NORMAL if running else tk.DISABLED)

    # ========================================================================
    # 实验控制
    # ========================================================================
    def _start_experiment(self):
        if self._running:
            return

        methods = self._get_selected_methods()
        datasets = self._get_selected_datasets()
        if not methods:
            messagebox.showwarning("未选择算法", "请至少选择一个聚类算法。")
            return
        if not datasets:
            messagebox.showwarning("未选择数据集", "请至少选择一个数据集。")
            return

        data_class = self._get_selected_category()
        max_workers = int(self.worker_spin.get()) if self.parallel_var.get() else 1

        self._experiment_timestamp = self.timestamp_var.get()

        self._results = []
        self._done_count = 0
        self._total_count = len(methods) * len(datasets)
        self._start_time = time.time()

        self._clear_log()
        self._clear_results()
        self._set_controls_state(True)
        self.progress_bar["maximum"] = self._total_count
        self.progress_bar["value"] = 0
        self._log(f"═══ 实验启动 ═══")
        self._log(f"算法: {len(methods)} 个 → {methods}")
        self._log(f"数据集分类: {data_class} | 数据集: {len(datasets)} 个")
        self._log(f"总任务: {self._total_count} | 并行度: {max_workers}")
        self._log(f"批次: {self._experiment_timestamp}")
        self._log("")

        self.notebook.select(self.frame_run)

        self._notifier.webhook_url = self.wecom_url_var.get()
        self._notifier.enable = self.wecom_enable_var.get()
        self._notifier.notify_on_start = self.wecom_start_var.get()
        self._notifier.notify_on_done = self.wecom_done_var.get()
        self._notifier.notify_on_fail = self.wecom_fail_var.get()
        self._notifier.notify_on_finish = self.wecom_finish_var.get()
        self._notifier.mention_all = self.wecom_mention_var.get()

        self._worker = ExperimentWorker(methods, datasets, data_class, max_workers,
                                        self._report_queue, notifier=self._notifier)
        self._worker.start()

        self.status_text.set(f"运行中 - 0/{self._total_count} 任务完成")
        self._update_time()

    def _stop_experiment(self):
        if not self._running:
            return
        if messagebox.askyesno("确认停止", "确定要停止当前实验吗？已完成的任务结果会保留。"):
            if self._worker and self._worker.is_alive():
                self._worker.stop()
            self._on_experiment_done(stopped=True)
            self._log("⚠ 用户手动停止了实验")

    def _on_experiment_done(self, stopped=False):
        self._set_controls_state(False)
        self._update_time()
        elapsed = time.time() - self._start_time if self._start_time else 0
        prefix = "已停止" if stopped else "全部完成"
        self.status_text.set(f"{prefix} - {self._done_count}/{self._total_count} 任务 | 耗时 {elapsed:.1f}s")
        self._log(f"\n═══ 实验{prefix} ═══")
        self._log(f"完成: {self._done_count}/{self._total_count} | 耗时: {elapsed:.1f}s")
        messagebox.showinfo("实验结束",
                            f"实验{prefix}。\n完成 {self._done_count}/{self._total_count} 个任务\n耗时 {elapsed:.1f} 秒")

    def _update_time(self):
        if self._running and self._start_time:
            elapsed = time.time() - self._start_time
            self.time_var.set(f"已运行: {elapsed:.0f}s")
            self.root.after(1000, self._update_time)

    # ========================================================================
    # 报告轮询 (主线程)
    # ========================================================================
    def _poll_reports(self):
        try:
            while True:
                msg = self._report_queue.get_nowait()
                msg_type = msg.get("type")
                if msg_type == "start":
                    pass
                elif msg_type == "progress":
                    done = msg["done"]
                    total = msg["total"]
                    running = msg.get("running", [])
                    self._done_count = done
                    self.progress_bar["value"] = done
                    pct = done / total * 100 if total else 0
                    self.progress_pct.config(text=f"{pct:.1f}%")
                    self.progress_label.config(text=f"已完成 {done}/{total}")
                    self.status_text.set(f"运行中 - {done}/{total} 任务完成")

                    for item in self.task_tree.get_children():
                        self.task_tree.delete(item)
                    for i, task in enumerate(running):
                        self.task_tree.insert("", tk.END, values=(
                            task["method"], task["dataset"], f"CPU {i + 1}"
                        ))

                elif msg_type == "task_done":
                    method = msg["method"]
                    dataset = msg["dataset"]
                    result = msg.get("result")
                    self._log(f"✓ {method:12s} | {dataset:25s} 完成")
                    if isinstance(result, (tuple, list)) and len(result) >= 3:
                        self._add_result(method, dataset, result[2])

                elif msg_type == "task_error":
                    method = msg["method"]
                    dataset = msg["dataset"]
                    error = msg.get("error", "未知错误")
                    self._log(f"✗ {method:12s} | {dataset:25s} 失败: {error}")

                elif msg_type == "log":
                    self._log(msg["message"])

                elif msg_type == "finish":
                    self._log(f"\n═══ 所有任务调度完成 ═══")
                    self._on_experiment_done()

        except queue.Empty:
            pass

        self.root.after(200, self._poll_reports)

    # ========================================================================
    # 日志
    # ========================================================================
    def _log(self, text):
        self.log_area.configure(state=tk.NORMAL)
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {text}"
        self.log_area.insert(tk.END, line + "\n")
        self.log_area.see(tk.END)
        self.log_area.configure(state=tk.DISABLED)
        try:
            with open(self._log_file_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _clear_log(self):
        self.log_area.configure(state=tk.NORMAL)
        self.log_area.delete(1.0, tk.END)
        self.log_area.configure(state=tk.DISABLED)

    # ========================================================================
    # 结果管理
    # ========================================================================
    def _add_result(self, method, dataset, metrics):
        if isinstance(metrics, dict):
            values = [metrics.get(k, "") for k in METRIC_NAMES]
        elif isinstance(metrics, (list, tuple)):
            values = list(metrics[:len(METRIC_NAMES)])
            while len(values) < len(METRIC_NAMES):
                values.append("")
        else:
            values = [str(metrics)] + [""] * (len(METRIC_NAMES) - 1)

        display_vals = []
        for v in values:
            if isinstance(v, float):
                display_vals.append(f"{v:.4f}")
            else:
                display_vals.append(str(v))

        self.result_tree.insert("", tk.END, values=(method, dataset) + tuple(display_vals))
        self._results.append((method, dataset, values))
        self.result_count_var.set(f"共 {len(self._results)} 条结果")

    def _clear_results(self):
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        self._results = []
        self.result_count_var.set("共 0 条结果")

    def _show_result_detail(self, event):
        selection = self.result_tree.selection()
        if not selection:
            return
        item = self.result_tree.item(selection[0])
        values = item["values"]
        lines = [f"{col}: {val}" for col, val in zip(
            ("算法", "数据集") + tuple(METRIC_NAMES), values
        )]
        messagebox.showinfo("结果详情", "\n".join(lines))

    # ========================================================================
    # 导出
    # ========================================================================
    def _export_excel(self):
        import pandas as pd
        if not self._results:
            messagebox.showinfo("提示", "没有可导出的结果。")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel 工作簿", "*.xlsx")],
            initialfile=f"clustering_results_{time.strftime('%Y%m%d%H%M%S')}.xlsx"
        )
        if not path:
            return
        columns = ["Algorithm", "Dataset"] + METRIC_NAMES
        rows = [[m, d] + list(v) for m, d, v in self._results]
        df = pd.DataFrame(rows, columns=columns)
        df.to_excel(path, index=False)
        self._log(f"结果已导出至: {path}")
        messagebox.showinfo("导出成功", f"已导出 {len(rows)} 条结果至:\n{path}")

    def _export_csv(self):
        import csv
        if not self._results:
            messagebox.showinfo("提示", "没有可导出的结果。")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")],
            initialfile=f"clustering_results_{time.strftime('%Y%m%d%H%M%S')}.csv"
        )
        if not path:
            return
        columns = ["Algorithm", "Dataset"] + METRIC_NAMES
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for m, d, v in self._results:
                writer.writerow([m, d] + list(v))
        self._log(f"结果已导出至: {path}")
        messagebox.showinfo("导出成功", f"已导出 {len(self._results)} 条结果至:\n{path}")

    # ========================================================================
    # 窗口管理
    # ========================================================================
    def _on_close(self):
        if self._running:
            if not messagebox.askyesno("确认退出", "实验正在运行中，确定退出吗？"):
                return
            if self._worker and self._worker.is_alive():
                self._worker.stop()
        self.root.destroy()

    def _show_about(self):
        messagebox.showinfo(
            "关于 - 聚类实验平台 v2.0",
            "聚类算法对比实验平台 (GUI版)\n\n"
            f"支持的算法: {len(ALGORITHM_REGISTRY)} 种\n"
            "合成数据集 + UCI 真实数据集\n"
            "多进程并行调度\n\n"
            "基于 tkinter 构建"
        )
