#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载模块
支持CSV文件读取和预处理
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from utils.logger_config import logger
def load_csv_data(file_path, label_column=None, normalize=True, pca_components=None):
    """
    加载CSV数据文件
    
    参数:
        file_path: CSV文件路径
        label_column: 标签列名（如果有的话）
        normalize: 是否标准化数据
        pca_components: PCA降维组件数（如果指定的话）
    
    返回:
        x: 特征数据 (numpy array)
        y: 标签数据 (numpy array 或 None)
        feature_names: 特征名称列表
    """
    logger.info(f"正在加载数据文件: {file_path}")
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # 读取CSV文件
    try:
        df = pd.read_csv(file_path)
        logger.info(f"数据形状: {df.shape}")
        logger.info(f"列名: {list(df.columns)}")
    except Exception as e:
        raise ValueError(f"无法读取CSV文件: {e}")
    y = np.array(df.iloc[:,-1])
    x = np.array(df.iloc[:,:-1])

    
    # 数据类型检查
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("特征数据必须为数值类型")
    
    logger.info(f"特征数据形状: {x.shape}")
    logger.info(f"特征数量: {len(y)}")
    
    # 数据预处理
    if normalize:
        logger.info("正在进行数据标准化...")
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        logger.info("数据标准化完成")
    
    # PCA降维（如果指定）
    if pca_components is not None and pca_components < x.shape[1]:
        logger.info(f"正在进行PCA降维: {x.shape[1]} -> {pca_components}")
        pca = PCA(n_components=pca_components)
        x = pca.fit_transform(x)
        # 更新特征名称
        feature_names = [f"PC_{i+1}" for i in range(pca_components)]
        logger.info(f"PCA降维完成，新特征数量: {len(feature_names)}")
    
    # 数据质量检查
    if np.isnan(x).any():
        logger.info("警告: 数据中存在NaN值，将进行填充")
        x = np.nan_to_num(x, nan=0.0)
    
    if np.isinf(x).any():
        logger.info("警告: 数据中存在无穷值，将进行填充")
        x = np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
    
    logger.info(f"最终数据形状: {x.shape}")
    feature_names = ''
    return x, y, feature_names

def save_data_info(x, y, feature_names, output_file):
    """
    保存数据信息到文件
    
    参数:
        x: 特征数据
        y: 标签数据
        feature_names: 特征名称
        output_file: 输出文件路径
    """
    info = {
        "数据形状": x.shape,
        "特征数量": len(feature_names),
        "样本数量": x.shape[0],
        "数据类型": str(x.dtype),
        "特征名称": feature_names
    }
    
    if y is not None:
        info.update({
            "标签数量": len(np.unique(y)),
            "标签分布": dict(zip(*np.unique(y, return_counts=True)))
        })
    
    # 保存为JSON格式
    import json
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    
    logger.info(f"数据信息已保存到: {output_file}")

def create_sample_data(output_file, n_samples=1000, n_features=50, n_clusters=3):
    """
    创建示例数据用于测试
    
    参数:
        output_file: 输出文件路径
        n_samples: 样本数量
        n_features: 特征数量
        n_clusters: 聚类数量
    """
    np.random.seed(42)
    
    # 生成聚类数据
    cluster_centers = np.random.randn(n_clusters, n_features) * 2
    cluster_sizes = [n_samples // n_clusters] * n_clusters
    cluster_sizes[0] += n_samples % n_clusters  # 处理余数
    
    x_list = []
    y_list = []
    
    for i, size in enumerate(cluster_sizes):
        cluster_data = np.random.randn(size, n_features) * 0.5 + cluster_centers[i]
        x_list.append(cluster_data)
        y_list.append([i] * size)
    
    x = np.vstack(x_list)
    y = np.hstack(y_list)
    
    # 创建特征名称
    feature_names = [f"feature_{i+1}" for i in range(n_features)]
    
    # 创建DataFrame
    df = pd.DataFrame(x, columns=feature_names)
    df['label'] = y
    
    # 保存到CSV
    df.to_csv(output_file, index=False)
    logger.info(f"示例数据已创建: {output_file}")
    logger.info(f"数据形状: {x.shape}, 聚类数量: {n_clusters}")
    
    return output_file
