# -*- coding: utf-8 -*-
"""
聚类实验平台 GUI 入口

运行方式:
    python main_gui.py

首次运行确保已安装依赖:
    pip install -r requirements.txt
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tkinter as tk
from gui.app import ClusteringGUI


def main():
    root = tk.Tk()

    try:
        root.iconbitmap(default="")
    except Exception:
        pass

    app = ClusteringGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
