# -*- coding: utf-8 -*-
"""
Created on Mon Jul 14 16:56:27 2025

@author: Administrator
"""

# 日志配置模块：统一配置loguru，提供全局可用的logger
from loguru import logger
import os

def init_logger():
    """初始化日志配置，返回logger实例"""
    # 创建日志目录
    os.makedirs("./results/logs", exist_ok=True)
    log_path = "./results/logs/clustering_logs.jsonl"
    
    # 关闭默认输出
    logger.remove()
    
    # 添加文件输出（结构化、进程安全）
    logger.add(
        log_path,
        rotation="1024 MB",
        encoding="utf-8",
        serialize=True,
        backtrace=True,
        diagnose=True,
        enqueue=True  # 多进程安全
    )
    return logger

# 全局logger实例
logger = init_logger()