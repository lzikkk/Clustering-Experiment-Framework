# -*- coding: utf-8 -*-
"""
向后兼容包装器 - 实际逻辑已迁移至 core.scheduler

保留此文件以兼容历史导入路径 `from utils.task_scheduler import run_scheduler`
"""

from core.scheduler import run_scheduler, run_clustering_task

__all__ = ['run_scheduler', 'run_clustering_task']
