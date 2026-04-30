#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型构建模块
支持DECS和FcDEC两种聚类方法
"""

import sys
import os
import numpy as np
from utils.logger_config import logger

# 延迟导入，避免循环依赖
# from FcDEC import FcDEC
# from DECS import DECS

def build_model(method, x, n_clusters):
    """
    构建聚类模型
    
    参数:
        method: 聚类方法 ('DECS' 或 'FcDEC')
        x: 输入数据
        n_clusters: 聚类数量
    
    返回:
        model: 构建好的模型
        x_for_model: 与模型输入形状匹配的数据（DECS为4D，FcDEC为2D）
    """
    logger.info(f"正在构建 {method} 模型...")
    
    if method.upper() == 'FCDEC':
        # 使用FcDEC（全连接自编码器）
        logger.info("使用FcDEC方法（全连接自编码器）")
        
        # 延迟导入，避免循环依赖
        from tools.DECS_tools.FcDEC import FcDEC
        
        # 使用网络结构搜索找到最佳参数
        best_dims = FcDEC._search_best_network_structure(x, n_clusters)
        logger.info(f"最佳网络结构: {best_dims}")
        
        model = FcDEC(dims=best_dims, n_clusters=n_clusters)
        x_for_model = x
        logger.info("FcDEC模型构建完成")
        
    elif method.upper() == 'DECS':
        # 使用DECS（卷积自编码器）
        logger.info("使用DECS方法（卷积自编码器）")
        
        # 延迟导入，避免循环依赖
        from DECS import DECS
        
        # 检查数据是否为图像格式
        if len(x.shape) == 2:
            # 表格数据，需要重塑为图像格式
            logger.info("检测到表格数据，正在重塑为图像格式...")
            
            # 计算合适的图像尺寸
            n_features = x.shape[1]
            img_size = int(np.ceil(np.sqrt(n_features)))
            
            # 填充到正方形
            padded_features = img_size * img_size
            if padded_features > n_features:
                # 用零填充
                x_padded = np.zeros((x.shape[0], padded_features))
                x_padded[:, :n_features] = x
                x = x_padded
                logger.info(f"数据已填充: {n_features} -> {padded_features}")
            
            # 重塑为图像格式
            x_img = x.reshape(-1, img_size, img_size, 1)
            logger.info(f"数据重塑完成: {x_img.shape}")
        else:
            x_img = x
        
        # 构建DECS模型
        input_shape = x_img.shape[1:]
        logger.info(f"输入形状: {input_shape}")
        
        # 根据输入尺寸选择合适的滤波器配置
        if input_shape[0] <= 32:
            filters = [16, 32, 64, 128, 10]
        elif input_shape[0] <= 64:
            filters = [32, 64, 128, 256, 10]
        else:
            filters = [64, 128, 256, 512, 10]
        
        logger.info(f"滤波器配置: {filters}")
        
        model = DECS(input_shape=input_shape, filters=filters, n_clusters=n_clusters)
        x_for_model = x_img
        logger.info("DECS模型构建完成")
        
    else:
        raise ValueError(f"不支持的聚类方法: {method}")
    
    return model, x_for_model

def get_model_info(model):
    """
    获取模型信息
    
    参数:
        model: 模型对象
    
    返回:
        info: 模型信息字典
    """
    info = {
        "模型类型": type(model).__name__,
        "聚类数量": getattr(model, 'n_clusters', 'Unknown'),
    }
    
    if hasattr(model, 'dims'):
        info["网络结构"] = model.dims
    if hasattr(model, 'input_shape'):
        info["输入形状"] = model.input_shape
    
    return info

def validate_model(model, x):
    """
    验证模型是否适合输入数据
    
    参数:
        model: 模型对象
        x: 输入数据
    
    返回:
        is_valid: 是否有效
        message: 验证消息
    """
    try:
        # 尝试前向传播
        if hasattr(model, 'encoder'):
            features = model.encoder.predict(x[:1])  # 只测试一个样本
            logger.info(f"编码器输出形状: {features.shape}")
        elif hasattr(model, 'model'):
            output = model.model.predict(x[:1])
            logger.info(f"模型输出形状: {output.shape}")
        
        return True, "模型验证通过"
        
    except Exception as e:
        return False, f"模型验证失败: {e}"
