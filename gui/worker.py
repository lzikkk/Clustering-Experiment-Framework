# -*- coding: utf-8 -*-
"""
后台任务执行器 - 在子线程中运行聚类调度器，通过队列与 GUI 通信

设计要点:
- 使用 threading.Thread 在后台运行 scheduler，保持 GUI 响应
- 通过 queue.Queue 将进度和结果安全传递到主线程
- 每个算法任务作为独立进程运行（multiprocessing），确保 CPU 隔离
- 算法模块采用懒加载，避免导入时因单个算法问题导致全部失败
- 检测子进程静默崩溃并上报错误
"""

import os
import sys
import time
import json
import threading
import queue
import importlib
import traceback as tb_module
from datetime import datetime
from multiprocessing import Process, Queue as MPQueue, cpu_count
from collections import deque
import psutil

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.logger_config import logger
from utils.result_saver import save_metrics_to_csv_single, save_metrics_to_excel

_ALGORITHM_MODULE_MAP = {
    "KMeans":   ("clustering.kmeans",    "run_kmeans"),
    "DBSCAN":   ("clustering.dbscan",    "run_dbscan"),
    "DPC":      ("clustering.dpc",       "run_dpc"),
    "DPCKNN":   ("clustering.dpcknn",    "run_dpcknn"),
    "SC":       ("clustering.sc",        "run_sc"),
    "GFDC":     ("clustering.gfdc",      "run_gfdc"),
    "RKMeans":  ("clustering.rkmeans",   "run_rkmeans"),
    "ECM":      ("clustering.ecm",       "run_ecm"),
    "CBCG":     ("clustering.cbcg",      "run_cbcg"),
    "GBSC":     ("clustering.gbsc",      "run_gbsc"),
    "BFCM":     ("clustering.bfcm",      "run_bfcm"),
    "RL_FCM":   ("clustering.rlfcm",     "run_rlfcm"),
    "AuToMATo": ("clustering.automato",  "run_automato"),
    "AG-CPC":   ("clustering.agcpc",     "run_agcpc"),
    "RFKMeans": ("clustering.rfkmeans",  "run_rfkmeans"),
    "DirFCM":   ("clustering.dirfcm",    "run_dirfcm"),
    "FCM":      ("clustering.fcm",       "run_fcm"),
    "SPFCM":    ("clustering.spfcm",     "run_spfcm"),
    "HIACSP":   ("clustering.hiacsp",    "run_hiacsp"),
    "DECS":     ("clustering.decs",      "run_decs"),
    "GBFCM":    ("clustering.gbfcm",     "run_gbfcm"),
    "SHCA":     ("clustering.shca",      "run_shca"),
}

ALGORITHM_REGISTRY = set(_ALGORITHM_MODULE_MAP.keys())


def _find_func_in_module(module, func_name):
    for attr_name in (func_name,):
        if hasattr(module, attr_name):
            return getattr(module, attr_name)
    raise AttributeError(f"模块中未找到函数 {func_name}")


def _run_single_task(method, dataset, data_class, worker_id, result_queue, timestamp):
    try:
        module_name, func_name = _ALGORITHM_MODULE_MAP[method]
        module = importlib.import_module(module_name)
        func = getattr(module, func_name)

        if method in ("GBSC", "AuToMATo"):
            result = func(dataset, data_class, method)
        else:
            result = func(dataset, data_class)
        save_metrics_to_csv_single(result, timestamp)
        result_queue.put(result)
    except Exception as e:
        error_trace = tb_module.format_exc()
        result_queue.put((method, dataset, str(e), error_trace))


class ExperimentWorker(threading.Thread):

    def __init__(self, methods, datasets, data_class, max_workers, report_queue: queue.Queue,
                 notifier=None):
        super().__init__(daemon=True)
        self.methods = list(methods)
        self.datasets = list(datasets)
        self.data_class = data_class
        self.max_workers = max_workers
        self.notifier = notifier
        self.report_queue = report_queue
        self._stop_flag = threading.Event()
        self.global_timestamp = time.strftime("%Y%m%d%H%M%S")
        self._task_start_times = {}

    def stop(self):
        self._stop_flag.set()

    def _report(self, msg_type, **kwargs):
        self.report_queue.put({"type": msg_type, "timestamp": time.time(), **kwargs})

    def _task_key(self, method, dataset):
        return f"{method}|||{dataset}"

    def run(self):
        self._start_time = time.time()
        tasks = [
            (m, d, self.data_class)
            for m in self.methods for d in self.datasets
        ]
        total = len(tasks)
        self._report("start", total=total, timestamp_str=self.global_timestamp)

        if self.notifier:
            self.notifier.on_start(self.methods, self.datasets, self.data_class,
                                   self.global_timestamp)

        if total == 0:
            self._report("finish", results=[])
            return

        n_workers = min(self.max_workers, total, max(1, cpu_count() - 1))
        task_deque = deque(tasks)
        mp_queue = MPQueue()
        processes = [None] * n_workers
        running_info = [None] * n_workers
        results = []
        done_count = 0

        self._report("progress", done=0, total=total, running=[])

        def _launch_task(wid):
            if task_deque and not self._stop_flag.is_set():
                m, d, dc = task_deque.popleft()
                p = Process(
                    target=_run_single_task,
                    args=(m, d, dc, wid + 1, mp_queue, self.global_timestamp)
                )
                processes[wid] = p
                running_info[wid] = {"method": m, "dataset": d}
                self._task_start_times[(m, d)] = time.time()
                try:
                    psutil.Process(p.pid).cpu_affinity([wid + 1])
                except Exception:
                    pass
                p.start()
                return True
            return False

        for wid in range(n_workers):
            _launch_task(wid)
            time.sleep(0.05)

        self._report("progress", done=0, total=total,
                     running=[i for i in running_info if i is not None])

        while not self._stop_flag.is_set():
            while not mp_queue.empty():
                result = mp_queue.get_nowait()
                results.append(result)
                done_count += 1

                if isinstance(result, (tuple, list)) and len(result) >= 2:
                    m, d = result[0], result[1]
                    is_error = (len(result) >= 3 and isinstance(result[2], str))
                elif isinstance(result, dict):
                    m, d = result.get("method"), result.get("dataset")
                    is_error = False
                else:
                    m, d = None, None
                    is_error = False

                for idx, info in enumerate(running_info):
                    if info and info.get("method") == m and info.get("dataset") == d:
                        running_info[idx] = None
                        break

                if is_error:
                    err_msg = result[2] if len(result) >= 3 else "未知错误"
                    err_trace = result[3] if len(result) >= 4 else ""
                    self._report("task_error", method=m, dataset=d,
                                 error=f"{err_msg}\n{err_trace}")
                    if self.notifier:
                        self.notifier.on_task_fail(m, d, err_msg)
                else:
                    self._report("task_done", method=m, dataset=d, result=result)
                    if self.notifier:
                        self.notifier.on_task_done(m, d)

                self._report("progress", done=done_count, total=total,
                             running=[i for i in running_info if i is not None])

            for wid, p in enumerate(processes):
                if p is not None and not p.is_alive():
                    exitcode = p.exitcode
                    info = running_info[wid]
                    if info and exitcode is not None and exitcode != 0:
                        m, d = info["method"], info["dataset"]
                        err_msg = f"子进程异常退出 (exitcode={exitcode})，可能因模块导入失败。请检查该算法所需依赖是否完整。"
                        self._report("task_error", method=m, dataset=d, error=err_msg)
                        if self.notifier:
                            self.notifier.on_task_fail(m, d, err_msg)
                        running_info[wid] = None
                        done_count += 1
                        results.append((m, d, f"exitcode={exitcode}", ""))
                        self._report("progress", done=done_count, total=total,
                                     running=[i for i in running_info if i is not None])
                    elif info is None:
                        pass
                    _launch_task(wid)
                    time.sleep(0.05)
                    self._report("progress", done=done_count, total=total,
                                 running=[i for i in running_info if i is not None])
                elif p is None and task_deque:
                    _launch_task(wid)
                    time.sleep(0.05)

            if done_count >= total:
                for p in processes:
                    if p is not None and p.is_alive():
                        p.join(timeout=10)
                break

            time.sleep(0.3)

        while not mp_queue.empty():
            r = mp_queue.get_nowait()
            results.append(r)
            done_count += 1

        for p in processes:
            if p is not None and p.is_alive():
                p.join(timeout=5)

        self._report("progress", done=done_count, total=total, running=[])

        if not self._stop_flag.is_set():
            try:
                save_metrics_to_excel(results, f"./results/all_results_{self.global_timestamp}.xlsx")
                self._report("log", message=f"汇总结果已保存至 results/all_results_{self.global_timestamp}.xlsx")
            except Exception as e:
                self._report("log", message=f"汇总保存失败: {e}")

        self._report("finish", results=results)

        if self.notifier:
            elapsed = time.time() - self._start_time
            self.notifier.on_finish(elapsed, stopped=self._stop_flag.is_set())

        os.makedirs("./results", exist_ok=True)
        with open("./results/progress.json", "w", encoding="utf-8") as f:
            json.dump({"done": done_count, "total": total}, f)
