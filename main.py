# -*- coding: utf-8 -*-
"""
实验主程序入口

功能：批量运行多种聚类算法在多个数据集上的实验，支持多进程并行调度。
使用方式：配置 config.py 中的参数，然后运行 `python main.py`。
"""

import os
import time
import warnings

from config import CLUSTER_METHODS, DATASET_CLASS, DATASET_LIST, MAX_WORKERS
from utils.logger_config import logger
from core.scheduler import run_scheduler

warnings.filterwarnings("ignore")

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def main():
    global_timestamp = time.strftime("%Y%m%d%H%M%S")
    os.environ["CLUSTERING_EXP_TIMESTAMP"] = global_timestamp

    print("=" * 60)
    print(f"  聚类实验启动")
    print(f"  时间戳: {global_timestamp}")
    print(f"  算法数: {len(CLUSTER_METHODS)}")
    print(f"  算法列表: {CLUSTER_METHODS}")
    print(f"  数据集类型: {DATASET_CLASS}")
    print(f"  数据集数: {len(DATASET_LIST)}")
    print(f"  并行度: {MAX_WORKERS}")
    print("=" * 60)

    try:
        tasks = [
            (method, dataset, DATASET_CLASS)
            for method in CLUSTER_METHODS
            for dataset in DATASET_LIST
        ]
        run_scheduler(tasks=tasks, max_workers=MAX_WORKERS, global_timestamp=global_timestamp)
    except Exception as e:
        logger.error(f"主程序异常: {str(e)}", exc_info=True)


if __name__ == "__main__":
    main()
