# -*- coding: utf-8 -*-
"""
数据集自动扫描器 - 扫描 Dataset/ 目录，自动归类所有可用数据集
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = os.path.join(PROJECT_ROOT, "Dataset")


def scan_datasets(base_dir=None):
    """
    扫描数据集目录，返回 {类别名: [数据集名列表]}
    只识别 .csv 文件，排除临时文件（~$开头）、非csv文件
    """
    if base_dir is None:
        base_dir = DATASET_ROOT
    if not os.path.isdir(base_dir):
        return {}

    categories = {}
    for entry in sorted(os.listdir(base_dir)):
        entry_path = os.path.join(base_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        if entry.startswith(".") or entry.startswith("~"):
            continue
        if entry in ("fig", "fig_archive", "__pycache__"):
            continue

        datasets = []
        for fname in sorted(os.listdir(entry_path)):
            full = os.path.join(entry_path, fname)
            if not os.path.isfile(full):
                continue
            if fname.startswith("~$"):
                continue
            if fname.lower().endswith(".csv"):
                name = os.path.splitext(fname)[0]
                datasets.append(name)
        if datasets:
            categories[entry] = datasets

    return categories


def get_dataset_preview_info(category, dataset_name, base_dir=None):
    """获取数据集预览信息：行数、列数、前几行、统计摘要"""
    import pandas as pd
    if base_dir is None:
        base_dir = DATASET_ROOT
    filepath = os.path.join(base_dir, category, f"{dataset_name}.csv")
    if not os.path.isfile(filepath):
        return None
    try:
        df = pd.read_csv(filepath)
    except Exception:
        return None
    n, d_plus = df.shape
    d = d_plus - 1
    info = {
        "name": dataset_name,
        "category": category,
        "samples": n,
        "features": d,
        "classes": int(df.iloc[:, -1].nunique()),
        "columns": list(df.columns[:d]),
        "head": df.head(10).to_string(index=False),
        "describe": df.iloc[:, :d].describe().to_string(),
        "class_dist": df.iloc[:, -1].value_counts().sort_index().to_string(),
    }
    return info
