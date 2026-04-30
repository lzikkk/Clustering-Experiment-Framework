#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估模块
负责聚类结果评估和指标计算
"""

import numpy as np
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import sys
import os
from tools.DECS_tools import metrics
from utils.logger_config import logger
def evaluate_results(y_true, y_pred, x=None):
    """
    评估聚类结果
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
        x: 特征数据（可选，用于计算无监督指标）
    
    返回:
        results: 评估结果字典
    """
    logger.info("开始评估聚类结果...")
    
    if y_true is None:
        logger.info("无真实标签，跳过有监督评估")
        return None
    
    # 确保标签是整数类型
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    
    # 计算有监督聚类指标
    try:
        acc = metrics.acc(y_true, y_pred)
        nmi = metrics.nmi(y_true, y_pred)
        ari = metrics.ari(y_true, y_pred)
        
        logger.info(f"有监督评估结果:")
        logger.info(f"  ACC: {acc:.4f}")
        logger.info(f"  NMI: {nmi:.4f}")
        logger.info(f"  ARI: {ari:.4f}")
        
    except Exception as e:
        logger.info(f"有监督评估失败: {e}")
        acc, nmi, ari = 0.0, 0.0, 0.0
    
            # 计算无监督聚类指标
        try:
            # 使用特征数据计算无监督指标
            if hasattr(x, 'shape') and len(x.shape) == 2:
                # 如果有特征数据，使用特征数据计算
                silhouette = silhouette_score(x, y_pred)
                calinski = calinski_harabasz_score(x, y_pred)
                davies = davies_bouldin_score(x, y_pred)
            else:
                # 否则使用标签数据（降维到1D）
                silhouette = silhouette_score(y_true.reshape(-1, 1), y_pred)
                calinski = calinski_harabasz_score(y_true.reshape(-1, 1), y_pred)
                davies = davies_bouldin_score(y_true.reshape(-1, 1), y_pred)
        
            logger.info(f"无监督评估结果:")
            logger.info(f"  Silhouette Score: {silhouette:.4f}")
            logger.info(f"  Calinski-Harabasz Score: {calinski:.4f}")
            logger.info(f"  Davies-Bouldin Score: {davies:.4f}")
            
        except Exception as e:
            logger.info(f"无监督评估失败: {e}")
            silhouette, calinski, davies = 0.0, 0.0, 0.0
    
    # 计算聚类分布
    unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
    unique_true, counts_true = np.unique(y_true, return_counts=True)
    
    logger.info(f"聚类分布:")
    logger.info(f"  预测聚类: {dict(zip(unique_pred, counts_pred))}")
    logger.info(f"  真实聚类: {dict(zip(unique_true, counts_true))}")
    
    # 返回评估结果
    results = {
        "有监督指标": {
            "ACC": float(acc),
            "NMI": float(nmi),
            "ARI": float(ari)
        },

        "聚类分布": {
            "预测聚类数量": len(unique_pred),
            "真实聚类数量": len(unique_true),
            "预测分布": dict(zip(unique_pred.astype(str), counts_pred.astype(int))),
            "真实分布": dict(zip(unique_true.astype(str), counts_true.astype(int)))
        }
    }
    
    return results
