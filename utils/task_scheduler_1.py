# -*- coding: utf-8 -*-
"""
任务调度器：保留优化形式，修复全失败问题（兼容原逻辑）
"""
import os
import time
import traceback
from threading import Thread
from queue import Queue as ThreadQueue
from multiprocessing import Pool, cpu_count
import psutil

from utils.logger_config import logger
from utils.result_saver import save_metrics_to_csv_single, save_metrics_to_excel

# 聚类算法导入（与原代码完全一致）
from clustering.kmeans import run_kmeans
from clustering.dbscan import run_dbscan
from clustering.dpc import run_dpc
from clustering.dpcknn import run_dpcknn
from clustering.sc import run_sc
from clustering.gfdc import run_gfdc
from clustering.rkmeans import run_rkmeans
from clustering.cbcg import run_cbcg
from clustering.gbsc import run_gbsc
from clustering.bfcm import run_bfcm
from clustering.rlfcm import run_rlfcm
from clustering.automato import run_automato
from clustering.agcpc import run_agcpc


def run_clustering_task(method, dataset_name, dataSetClass, cpu_id, global_timestamp):
    """
    修复点：
    1. 还原原任务结果格式（避免强制update字典，兼容原聚类算法返回）
    2. 弱化CPU绑定异常（绑定失败不影响任务执行）
    3. 还原原异常返回格式（(method, dataset_name, None)，与原逻辑一致）
    """
    # 动态CPU亲和性：修复“绑定失败导致任务中断”问题（仅警告，不阻断）
    try:
        current_pid = os.getpid()
        psutil.Process(current_pid).cpu_affinity([cpu_id])
        logger.bind(cpu_id=cpu_id, method=method, dataset=dataset_name).debug(f"绑定CPU核心 {cpu_id} 成功")
    except Exception as e:
        # 修复：仅警告，不抛出异常，避免因CPU绑定失败导致任务终止
        logger.bind(cpu_id=cpu_id, method=method, dataset=dataset_name).warning(
            f"CPU核心 {cpu_id} 绑定失败（不影响任务执行）: {str(e)}"
        )

    # 核心聚类计算：还原原逻辑（不强制修改算法返回结果）
    try:
        # 原逻辑：直接调用算法，不修改返回格式
        if method == "KMeans":
            result = run_kmeans(dataset_name, dataSetClass)
        elif method == "DBSCAN":
            result = run_dbscan(dataset_name, dataSetClass)
        elif method == "DPC":
            result = run_dpc(dataset_name, dataSetClass)
        elif method == "DPCKNN":
            result = run_dpcknn(dataset_name, dataSetClass)
        elif method == "SC":
            result = run_sc(dataset_name, dataSetClass)
        elif method == "GFDC":
            result = run_gfdc(dataset_name, dataSetClass)
        elif method == "RKMeans":
            result = run_rkmeans(dataset_name, dataSetClass)
        elif method == "CBCG":
            result = run_cbcg(dataset_name, dataSetClass)
        elif method == "GBSC":
            result = run_gbsc(dataset_name, dataSetClass, method)
        elif method == "BFCM":
            result = run_bfcm(dataset_name, dataSetClass)
        elif method == "RL_FCM":
            result = run_rlfcm(dataset_name, dataSetClass)
        elif method == "AuToMATo":
            result = run_automato(dataset_name, dataSetClass, method)
        elif method == "AG-CPC":
            result = run_agcpc(dataset_name, dataSetClass)
        else:
            raise ValueError(f"未知聚类方法: {method}")

        # 修复：保留原“单任务CSV保存”逻辑（兼容原save_metrics_to_csv_single参数）
        # 原代码中该函数直接接收算法返回的result，此处不修改result格式
        save_metrics_to_csv_single(result, global_timestamp)
        logger.bind(cpu_id=cpu_id, method=method, dataset=dataset_name).info("聚类任务完成（含CSV保存）")

        # 修复：返回带状态的结果（兼容后续IO线程和统计，不破坏原result结构）
        return {
            "method": method,
            "dataset": dataset_name,
            "cpu_id": cpu_id,
            "status": "success",
            "original_result": result,  # 保留原算法返回结果
            "global_timestamp": global_timestamp
        }

    except Exception as e:
        error_msg = str(e)
        tb_str = traceback.format_exc()
        logger.bind(cpu_id=cpu_id, method=method, dataset=dataset_name).error(
            f"聚类任务失败: {error_msg}\n{tb_str}"
        )
        # 修复：还原原异常返回格式（(method, dataset_name, None)），兼容原错误处理
        return {
            "method": method,
            "dataset": dataset_name,
            "cpu_id": cpu_id,
            "status": "failed",
            "error_msg": error_msg,
            "traceback": tb_str,
            "original_result": None,  # 对应原逻辑的None
            "global_timestamp": global_timestamp
        }


def run_scheduler(tasks, max_workers, global_timestamp):
    """
    保留现有形式（进度条、统计汇总、IO异步化框架），仅修复结果处理逻辑
    """
    total_tasks = len(tasks)
    if total_tasks == 0:
        logger.warning("无任务可执行，直接返回空结果")
        return []

    # 1. 基础配置（与原优化一致，不修改）
    os.makedirs('./results', exist_ok=True)
    available_cpus = max(1, cpu_count() - 1)
    actual_workers = min(max_workers, available_cpus, total_tasks)
    logger.info(
        f"调度器初始化完成 | 总任务数: {total_tasks} | 并行进程数: {actual_workers} | "
        f"可用CPU核心: {available_cpus} | 全局时间戳: {global_timestamp}"
    )

    # 2. IO异步组件（保留框架，修复结果处理）
    io_queue = ThreadQueue(maxsize=actual_workers * 2)
    all_results = []  # 最终返回的结果列表（兼容原格式）
    task_counter = {"done": 0}  # 线程安全计数器

    def io_worker():
        """
        修复：IO线程仅处理“Excel汇总所需的结果收集”，不重复处理CSV（原CSV已在任务中保存）
        避免因IO线程处理CSV格式不兼容导致失败
        """
        while True:
            item = io_queue.get()
            if item is None:  # 终止信号
                logger.debug("IO线程收到终止信号，准备退出")
                io_queue.task_done()
                break

            # 修复：收集结果（用于最终Excel汇总，兼容原save_metrics_to_excel参数）
            if item["status"] == "success":
                # 还原原Excel汇总的输入格式（直接用算法返回的original_result）
                all_results.append(item["original_result"])
            else:
                # 失败任务也记录（便于排查，与原逻辑一致）
                all_results.append((item["method"], item["dataset"], None))

            # 更新计数器（与原优化一致）
            task_counter["done"] += 1
            io_queue.task_done()
            logger.bind(method=item["method"], dataset=item["dataset"]).debug("IO线程：结果收集完成")

    # 启动IO线程（保留框架）
    io_thread = Thread(target=io_worker, daemon=True)
    io_thread.start()
    logger.debug("IO线程启动成功（仅负责结果收集，用于Excel汇总）")

    # 3. 进程池（保留框架，修复回调逻辑）
    def task_callback(result):
        """修复：仅将结果传入IO队列，不额外处理（避免格式不兼容）"""
        io_queue.put(result)
        logger.bind(method=result["method"], dataset=result["dataset"]).debug("计算结果传入IO队列")

    def task_error_callback(error):
        """修复：仅捕获“进程崩溃”级异常，不混淆“任务失败”和“进程崩溃”"""
        error_msg = f"进程池任务崩溃（非任务执行错误）: {str(error)}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")
        # 崩溃任务单独标记，与正常任务失败区分
        io_queue.put({
            "method": "unknown",
            "dataset": "unknown",
            "status": "crashed",
            "error_msg": error_msg,
            "original_result": None,
            "global_timestamp": global_timestamp
        })
        task_counter["done"] += 1

    # 进程池提交任务（与原优化一致，不修改）
    start_time = time.time()
    with Pool(processes=actual_workers) as pool:
        for task_idx, task in enumerate(tasks):
            method, dataset_name, dataSetClass = task
            cpu_id = (task_idx % actual_workers) + 1  # 动态轮询分配核心（保留）
            pool.apply_async(
                func=run_clustering_task,
                args=(method, dataset_name, dataSetClass, cpu_id, global_timestamp),
                callback=task_callback,
                error_callback=task_error_callback
            )
        logger.info("所有任务已提交到进程池，等待计算完成")

        # 4. 实时进度条（保留用户喜欢的形式，不修改）
        progress_bar_length = 25
        while task_counter["done"] < total_tasks:
            done = task_counter["done"]
            progress = done / total_tasks if total_tasks > 0 else 0
            completed = int(progress * progress_bar_length)
            remaining = progress_bar_length - completed
            progress_str = (
                f"\r进度 |{'█' * completed}{'—' * remaining}| "
                f"{progress * 100:.1f}% | 已完成: {done}/{total_tasks} | "
                f"耗时: {time.time() - start_time:.1f}秒"
            )
            print(progress_str, end="", flush=True)
            time.sleep(0.5)
        # 进度条完成（保留格式）
        print(f"\r进度 |{'█' * progress_bar_length}| 100.0% | 已完成: {total_tasks}/{total_tasks} | "
              f"耗时: {time.time() - start_time:.1f}秒", flush=True)

    # 5. 等待IO线程（保留框架，不修改）
    logger.info(f"所有计算任务完成，等待IO线程收集结果（剩余队列: {io_queue.qsize()}）")
    io_queue.put(None)
    io_queue.join()
    io_thread.join(timeout=30)
    if io_thread.is_alive():
        logger.warning("IO线程超时未退出（可能存在未收集的结果）")

    # 6. 结果汇总（修复：兼容原save_metrics_to_excel参数）
    total_time = time.time() - start_time
    try:
        # 还原原Excel汇总逻辑：传入all_results（格式与原代码一致）
        save_metrics_to_excel(all_results, f'./results/all_results_{global_timestamp}.xlsx')
        logger.info(f"Excel汇总完成 | 文件: ./results/all_results_{global_timestamp}.xlsx")
    except Exception as e:
        logger.error(f"Excel汇总失败: {str(e)}\n{traceback.format_exc()}")

    # 7. 最终统计（保留用户喜欢的形式，仅修正统计逻辑）
    # 统计成功/失败/崩溃数（基于all_results的格式）
    success_count = sum(1 for res in all_results if not isinstance(res, tuple) or res[2] is not None)
    failed_count = sum(1 for res in all_results if isinstance(res, tuple) and res[2] is None)
    crashed_count = sum(1 for res in all_results if isinstance(res, dict) and res["status"] == "crashed")

    # 保留原统计输出形式
    logger.info(
        f"调度器执行完成 | 总耗时: {total_time:.2f}秒 | 成功: {success_count} | "
        f"失败: {failed_count} | 进程崩溃: {crashed_count} | 总任务: {total_tasks}"
    )
    print(f"\n=== 任务执行汇总 ===")
    print(f"总任务数: {total_tasks}")
    print(f"成功: {success_count} | 失败: {failed_count} | 进程崩溃: {crashed_count}")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"Excel汇总文件: ./results/all_results_{global_timestamp}.xlsx")
    print("===================")

    # 还原原返回格式（all_results与原代码一致）
    return all_results