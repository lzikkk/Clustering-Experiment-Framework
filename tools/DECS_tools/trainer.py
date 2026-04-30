#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练模块
负责模型预训练和聚类训练
"""

import os
import numpy as np
from time import time
import tensorflow as tf
from utils.logger_config import logger

def train_model(model, x, y, pretrain_epochs=500, maxiter=20000, batch_size=256,
                update_interval=140, save_dir='results/decs_output', verbose=0,
                aug_pretrain=False, aug_cluster=False, optimizer='adam', lr=0.001):
    """
    训练模型（预训练 + 聚类训练）
    
    参数:
        model: 模型对象
        x: 训练数据
        y: 真实标签（可选）
        pretrain_epochs: 预训练轮数
        maxiter: 聚类最大迭代次数
        batch_size: 批次大小
        update_interval: 更新间隔
        save_dir: 保存目录
        verbose: 详细输出级别
        aug_pretrain: 预训练时是否使用数据增强
        aug_cluster: 聚类时是否使用数据增强
        optimizer: 优化器
        lr: 学习率
    
    返回:
        y_pred: 预测的聚类标签
        training_info: 训练信息
    """
    logger.info("开始模型训练...")

    # 兼容性处理：如果误把 (model, x_for_model) 传进来了，自动解包
    if isinstance(model, (tuple, list)) and len(model) == 2 and not hasattr(model, 'fit'):
        model, x = model
        logger.info("检测到(model, x)元组，已自动解包以继续训练")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 训练信息记录
    training_info = {
        "预训练轮数": pretrain_epochs,
        "聚类迭代次数": maxiter,
        "批次大小": batch_size,
        "优化器": optimizer,
        "学习率": lr,
        "数据增强": {"预训练": aug_pretrain, "聚类": aug_cluster}
    }
    
    # 第1步: 预训练
    logger.info(f"\n[预训练阶段] 开始预训练，轮数: {pretrain_epochs}")
    t0 = time()
    
    try:
        # 设置优化器
        if optimizer.lower() == 'adam':
            opt = tf.keras.optimizers.Adam(learning_rate=lr)
        elif optimizer.lower() == 'sgd':
            opt = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
        else:
            opt = tf.keras.optimizers.Adam(learning_rate=lr)
        
        # 预训练
        model.pretrain(
            x, y, 
            optimizer=opt, 
            epochs=pretrain_epochs, 
            batch_size=batch_size,
            save_dir=save_dir, 
            verbose=verbose, 
            aug_pretrain=aug_pretrain
        )
        
        t1 = time()
        pretrain_time = t1 - t0
        logger.info(f"预训练完成，耗时: {pretrain_time:.2f}秒")
        training_info["预训练时间"] = pretrain_time
        
    except Exception as e:
        logger.info(f"预训练失败: {e}")
        logger.info("跳过预训练，直接进行聚类...")
        training_info["预训练状态"] = "失败"
        pretrain_time = 0
    
    # 第2步: 聚类训练
    logger.info(f"\n[聚类阶段] 开始聚类训练，最大迭代次数: {maxiter}")
    t2 = time()
    
    try:
        # 创建新的优化器实例并构建
        cluster_opt = tf.keras.optimizers.Adam(learning_rate=lr)
        cluster_opt.build(model.model.trainable_variables)
        
        # 聚类训练
        y_pred = model.fit(
            x, y=y,
            maxiter=maxiter,
            batch_size=batch_size,
            update_interval=update_interval,
            save_dir=save_dir,
            aug_cluster=aug_cluster,
            optimizer=cluster_opt
        )
        
        t3 = time()
        cluster_time = t3 - t2
        logger.info(f"聚类训练完成，耗时: {cluster_time:.2f}秒")
        training_info["聚类训练时间"] = cluster_time
        
    except Exception as e:
        logger.info(f"聚类训练失败: {e}")
        raise e
    
    # 总训练时间
    total_time = pretrain_time + cluster_time
    training_info["总训练时间"] = total_time
    training_info["训练状态"] = "成功"
    
    logger.info(f"\n训练完成！总耗时: {total_time:.2f}秒")
    logger.info(f"预训练: {pretrain_time:.2f}秒")
    logger.info(f"聚类训练: {cluster_time:.2f}秒")
    
    return y_pred, training_info

def save_training_log(training_info, save_dir):
    """
    保存训练日志
    
    参数:
        training_info: 训练信息
        save_dir: 保存目录
    """
    import json
    
    log_file = os.path.join(save_dir, 'training_log.json')
    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump(training_info, f, ensure_ascii=False, indent=2)
    
    logger.info(f"训练日志已保存到: {log_file}")

def load_training_log(save_dir):
    """
    加载训练日志
    
    参数:
        save_dir: 保存目录
    
    返回:
        training_info: 训练信息
    """
    import json
    
    log_file = os.path.join(save_dir, 'training_log.json')
    if os.path.exists(log_file):
        with open(log_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        return None
