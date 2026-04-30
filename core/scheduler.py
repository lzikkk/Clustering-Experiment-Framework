# -*- coding: utf-8 -*-
"""
核心任务调度器 - 负责任务分发、进程管理、结果收集与进度追踪
"""

from multiprocessing import Process, Queue, cpu_count
from collections import deque
import psutil
import time
import json

from utils.logger_config import logger
from utils.result_saver import save_metrics_to_csv_single, save_metrics_to_excel

from clustering.kmeans import run_kmeans
from clustering.dbscan import run_dbscan
from clustering.dpc import run_dpc
from clustering.dpcknn import run_dpcknn
from clustering.sc import run_sc
from clustering.gfdc import run_gfdc
from clustering.rkmeans import run_rkmeans
from clustering.ecm import run_ecm
from clustering.cbcg import run_cbcg
from clustering.gbsc import run_gbsc
from clustering.bfcm import run_bfcm
from clustering.rlfcm import run_rlfcm
from clustering.automato import run_automato
from clustering.agcpc import run_agcpc
from clustering.rfkmeans import run_rfkmeans
from clustering.dirfcm import run_dirfcm
from clustering.fcm import run_fcm
from clustering.spfcm import run_spfcm
from clustering.hiacsp import run_hiacsp
from clustering.decs import run_decs
from clustering.gbfcm import run_gbfcm
from clustering.shca import run_shca


ALGORITHM_REGISTRY = {
    "KMeans": run_kmeans,
    "DBSCAN": run_dbscan,
    "DPC": run_dpc,
    "DPCKNN": run_dpcknn,
    "SC": run_sc,
    "GFDC": run_gfdc,
    "RKMeans": run_rkmeans,
    "ECM": run_ecm,
    "CBCG": run_cbcg,
    "GBSC": run_gbsc,
    "BFCM": run_bfcm,
    "RL_FCM": run_rlfcm,
    "AuToMATo": run_automato,
    "AG-CPC": run_agcpc,
    "RFKMeans": run_rfkmeans,
    "DirFCM": run_dirfcm,
    "FCM": run_fcm,
    "SPFCM": run_spfcm,
    "HIACSP": run_hiacsp,
    "DECS": run_decs,
    "GBFCM": run_gbfcm,
    "SHCA": run_shca,
}


def run_clustering_task(method, dataset_name, dataSetClass, cpu_id, queue, global_timestamp):
    try:
        if method in ALGORITHM_REGISTRY:
            if method == "GBSC":
                result = ALGORITHM_REGISTRY[method](dataset_name, dataSetClass, method)
            elif method == "AuToMATo":
                result = ALGORITHM_REGISTRY[method](dataset_name, dataSetClass, method)
            else:
                result = ALGORITHM_REGISTRY[method](dataset_name, dataSetClass)
        else:
            raise ValueError(f"未知聚类方法: {method}")

        save_metrics_to_csv_single(result, global_timestamp)
        queue.put(result)
        logger.bind(cpu_id=cpu_id, method=method, dataset=dataset_name).info("任务完成")

    except Exception as e:
        import traceback
        error_msg = str(e)
        tb_str = traceback.format_exc()
        logger.bind(cpu_id=cpu_id, method=method, dataset=dataset_name).error(
            f"任务失败: {error_msg}\n{tb_str}"
        )
        queue.put((method, dataset_name, None))


def run_scheduler(tasks, max_workers, global_timestamp):
    """
    任务调度器

    参数:
        tasks: 任务列表 [(method, dataset, dataSetClass), ...]
        max_workers: 最大并行进程数
        global_timestamp: 全局时间戳
    返回:
        所有任务结果列表
    """
    total_tasks = len(tasks)
    if total_tasks == 0:
        logger.warning("无任务可执行")
        return []

    task_queue = deque(tasks)
    result_queue = Queue()
    processes = []
    results = []

    Max_ParallelTaskNum = min(cpu_count() - 1, total_tasks)
    logger.info(f"开始调度任务，总任务数: {total_tasks}，并行数: {max_workers}")
    print("=" * 40)
    print(f"Total tasks: {total_tasks}")
    print(f"Using workers: {Max_ParallelTaskNum} (CPU cores 1-{cpu_count() - 1})")
    print("=" * 40)

    start_time = time.time()
    running_tasks = [None] * max_workers

    for worker_id in range(max_workers):
        if task_queue:
            method, dataset, dataSetClass = task_queue.popleft()
            p = Process(
                target=run_clustering_task,
                args=(method, dataset, dataSetClass, worker_id + 1, result_queue, global_timestamp),
            )
            processes.append(p)
            running_tasks[worker_id] = {
                "method": method,
                "dataset": dataset,
                "dataSetClass": str(dataSetClass),
            }
            try:
                psutil.Process(p.pid).cpu_affinity([worker_id + 1])
            except Exception as e:
                logger.warning(f"无法绑定CPU核心 {worker_id + 1}: {str(e)}")
            p.start()
            time.sleep(0.1)

    progress_bar_length = 25
    while True:
        while not result_queue.empty():
            result = result_queue.get()
            results.append(result)
            if isinstance(result, dict):
                method = result.get("method")
                dataset = result.get("dataset")
            elif isinstance(result, (tuple, list)) and len(result) >= 2:
                method, dataset = result[0], result[1]
            else:
                method, dataset = None, None
            for idx, task in enumerate(running_tasks):
                if task and task.get("method") == method and task.get("dataset") == dataset:
                    running_tasks[idx] = None
                    break

        done_tasks = len(results)
        progress = done_tasks / total_tasks if total_tasks > 0 else 0
        completed_length = int(progress * progress_bar_length)
        remaining_length = progress_bar_length - completed_length
        progress_bar = (
            f"\r进度 |"
            f"{'█' * completed_length}"
            f"{'—' * remaining_length}"
            f"| {progress * 100:.1f}% "
            f"({done_tasks}/{total_tasks})"
        )
        print(progress_bar, end="", flush=True)

        for i in range(len(processes)):
            if not processes[i].is_alive() and task_queue:
                method, dataset, dataSetClass = task_queue.popleft()
                p = Process(
                    target=run_clustering_task,
                    args=(method, dataset, dataSetClass, i + 1, result_queue, global_timestamp),
                )
                processes[i] = p
                running_tasks[i] = {
                    "method": method,
                    "dataset": dataset,
                    "dataSetClass": str(dataSetClass),
                }
                try:
                    psutil.Process(p.pid).cpu_affinity([i + 1])
                except Exception as e:
                    logger.warning(f"无法绑定CPU核心 {i + 1}: {str(e)}")
                p.start()
                time.sleep(0.1)

        num_running = total_tasks - done_tasks
        current_running = [task for task in running_tasks if task is not None][:num_running]
        with open("./results/progress.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "done": done_tasks,
                    "total": total_tasks,
                    "progress": done_tasks / total_tasks if total_tasks > 0 else 0,
                    "running_tasks": current_running,
                },
                f,
            )

        if done_tasks == total_tasks:
            while not result_queue.empty():
                results.append(result_queue.get())
            for p in processes:
                if p.is_alive():
                    p.join(timeout=10)
            print()
            break

        time.sleep(0.5)

    end_time = time.time()
    total_time = end_time - start_time
    logger.info(f"所有任务完成，总耗时: {total_time:.2f}秒")
    print(f"\n总耗时: {total_time:.2f} 秒")

    save_metrics_to_excel(results, f"./results/all_results_{global_timestamp}.xlsx")
    return results
