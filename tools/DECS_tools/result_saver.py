#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结果保存模块
负责将聚类结果保存为CSV文件
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

def save_results(output_file, x, y_pred, y_true=None, feature_names=None, 
                evaluation_results=None, training_info=None):
    """
    保存聚类结果到CSV文件
    
    参数:
        output_file: 输出CSV文件路径
        x: 原始特征数据
        y_pred: 预测的聚类标签
        y_true: 真实标签（可选）
        feature_names: 特征名称列表
        evaluation_results: 评估结果
        training_info: 训练信息
    """
    print(f"正在保存结果到: {output_file}")
    
    # 创建输出目录
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 准备数据
    data_dict = {}
    
    # 添加特征数据
    if feature_names is None:
        feature_names = [f"feature_{i+1}" for i in range(x.shape[1])]
    
    for i, name in enumerate(feature_names):
        if i < x.shape[1]:
            data_dict[name] = x[:, i]
    
    # 添加聚类标签
    data_dict['cluster_label'] = y_pred
    
    # 添加真实标签（如果有）
    if y_true is not None:
        data_dict['true_label'] = y_true
    
    # 创建DataFrame
    df = pd.DataFrame(data_dict)
    
    # 保存主要结果
    df.to_csv(output_file, index=False)
    print(f"主要结果已保存到: {output_file}")
    
    # 保存详细信息
    base_name = os.path.splitext(output_file)[0]
    

    # 保存训练信息
    if training_info:
        train_file = f"{base_name}_training.json"
        with open(train_file, 'w', encoding='utf-8') as f:
            json.dump(training_info, f, ensure_ascii=False, indent=2)
        print(f"训练信息已保存到: {train_file}")
    
    # 保存聚类统计信息
    cluster_stats = get_cluster_statistics(x, y_pred, feature_names)
    stats_file = f"{base_name}_cluster_stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(cluster_stats, f, ensure_ascii=False, indent=2)
    print(f"聚类统计信息已保存到: {stats_file}")
    
    # 保存聚类摘要
    summary_file = f"{base_name}_summary.txt"
    save_clustering_summary(summary_file, x, y_pred, y_true, evaluation_results, training_info)
    print(f"聚类摘要已保存到: {summary_file}")

def get_cluster_statistics(x, y_pred, feature_names):
    """
    计算聚类统计信息
    
    参数:
        x: 特征数据
        y_pred: 预测标签
        feature_names: 特征名称
    
    返回:
        stats: 统计信息字典
    """
    stats = {}
    
    unique_clusters = np.unique(y_pred)
    
    for cluster_id in unique_clusters:
        cluster_mask = y_pred == cluster_id
        cluster_data = x[cluster_mask]
        
        cluster_stats = {
            "样本数量": int(np.sum(cluster_mask)),
            "特征统计": {}
        }
        
        # 计算每个特征的统计信息
        for i, feature_name in enumerate(feature_names):
            if i < cluster_data.shape[1]:
                feature_values = cluster_data[:, i]
                cluster_stats["特征统计"][feature_name] = {
                    "均值": float(np.mean(feature_values)),
                    "标准差": float(np.std(feature_values)),
                    "最小值": float(np.min(feature_values)),
                    "最大值": float(np.max(feature_values)),
                    "中位数": float(np.median(feature_values))
                }
        
        stats[f"cluster_{cluster_id}"] = cluster_stats
    
    return stats

def save_clustering_summary(output_file, x, y_pred, y_true=None, evaluation_results=None, training_info=None):
    """
    保存聚类摘要到文本文件
    
    参数:
        output_file: 输出文件路径
        x: 特征数据
        y_pred: 预测标签
        y_true: 真实标签
        evaluation_results: 评估结果
        training_info: 训练信息
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("DECS聚类结果摘要\n")
        f.write("=" * 50 + "\n\n")
        
        # 基本信息
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据形状: {x.shape}\n")
        f.write(f"聚类数量: {len(np.unique(y_pred))}\n\n")
        
        # 聚类分布
        unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
        f.write("聚类分布:\n")
        for cluster_id, count in zip(unique_pred, counts_pred):
            f.write(f"  聚类 {cluster_id}: {count} 个样本\n")
        f.write("\n")
        
        # 评估结果
        if evaluation_results:
            f.write("评估结果:\n")
            if "有监督指标" in evaluation_results:
                f.write("  有监督指标:\n")
                for metric, value in evaluation_results["有监督指标"].items():
                    f.write(f"    {metric}: {value:.4f}\n")
                f.write("\n")
            
            if "无监督指标" in evaluation_results:
                f.write("  无监督指标:\n")
                for metric, value in evaluation_results["无监督指标"].items():
                    f.write(f"    {metric}: {value:.4f}\n")
                f.write("\n")
        
        # 训练信息
        if training_info:
            f.write("训练信息:\n")
            for key, value in training_info.items():
                if isinstance(value, dict):
                    f.write(f"  {key}:\n")
                    for sub_key, sub_value in value.items():
                        f.write(f"    {sub_key}: {sub_value}\n")
                else:
                    f.write(f"  {key}: {value}\n")
            f.write("\n")
        
        # 真实标签比较（如果有）
        if y_true is not None:
            f.write("真实标签比较:\n")
            unique_true, counts_true = np.unique(y_true, return_counts=True)
            for label_id, count in zip(unique_true, counts_true):
                f.write(f"  真实标签 {label_id}: {count} 个样本\n")
            f.write("\n")

def create_sample_output():
    """
    创建示例输出文件结构
    """
    print("创建示例输出文件...")
    
    # 创建示例数据
    np.random.seed(42)
    n_samples = 100
    n_features = 10
    n_clusters = 3
    
    x = np.random.randn(n_samples, n_features)
    y_pred = np.random.randint(0, n_clusters, n_samples)
    y_true = np.random.randint(0, n_clusters, n_samples)
    
    feature_names = [f"feature_{i+1}" for i in range(n_features)]
    
    # 示例评估结果
    evaluation_results = {
        "有监督指标": {
            "ACC": 0.75,
            "NMI": 0.68,
            "ARI": 0.72
        },
        "无监督指标": {
            "Silhouette": 0.45,
            "Calinski_Harabasz": 125.6,
            "Davies_Bouldin": 0.89
        }
    }
    
    # 示例训练信息
    training_info = {
        "预训练轮数": 500,
        "聚类迭代次数": 20000,
        "批次大小": 256,
        "优化器": "adam",
        "学习率": 0.001
    }
    
    # 保存示例结果
    output_file = "example_output.csv"
    save_results(output_file, x, y_pred, y_true, feature_names, evaluation_results, training_info)
    
    print("示例输出文件创建完成！")
    return output_file
