import pandas as pd
import os
from collections import defaultdict


def save_metrics_to_excel(results, excel_path):
    dir_path = os.path.dirname(excel_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    # results: List of (method, dataset_name, metrics_list)
    method_metrics = defaultdict(list)
    for method, dataset_name, metrics_method in results:
        if metrics_method is not None:
            method_metrics[method].append([dataset_name] + list(metrics_method))
    with pd.ExcelWriter(excel_path) as writer:
        wrote_sheet = False
        for method, rows in method_metrics.items():
            if not rows:
                continue
            metric_len = len(rows[0]) - 1
            columns = ['Dataset'] + [f'Metric{i+1}' for i in range(metric_len)]
            df = pd.DataFrame(rows, columns=columns)
            if df.empty:
                continue
            df.to_excel(writer, sheet_name=method, index=False)
            wrote_sheet = True
        if not wrote_sheet:
            pd.DataFrame([["No results"]], columns=["Info"]).to_excel(writer, sheet_name="Empty", index=False)
    print(f"所有算法评估指标已汇总到 {excel_path}")

def save_metrics_to_excel_single(result, method, global_timestamp, file_lock):
    """将单个聚类结果保存到对应算法的Excel文件中"""
    method, dataset_name, metrics = result
    
    # 创建算法文件夹
    method_folder = f'./results/{method}'
    os.makedirs(method_folder, exist_ok=True)
    
    # Excel文件路径 - 使用全局时间戳命名文件
    excel_path = f'{method_folder}/{method}_results_{global_timestamp}.xlsx'
    
    # 准备数据
    if metrics is not None:
        # 将metrics字典转换为DataFrame
        metrics_df = pd.DataFrame([metrics])
        metrics_df.insert(0, 'Dataset', dataset_name)
        
        # 检查文件是否存在
        with file_lock:#要锁，否则缺结果
            
            if os.path.exists(excel_path):
                # 读取现有数据
                existing_df = pd.read_excel(excel_path)
                # 追加新数据
                updated_df = pd.concat([existing_df, metrics_df], ignore_index=True)
                # 保存更新后的数据
                updated_df.to_excel(excel_path, index=False)
            else:
                # 创建新文件
                metrics_df.to_excel(excel_path, index=False)
            
        #logging.info(f'已保存结果: {method} on {dataset_name} -> {excel_path}')
    else:
        # 处理结果为空的情况
        error_df = pd.DataFrame({
            'Dataset': [dataset_name],
            'Status': ['Failed']
        })
        
        # 保存错误信息
        if os.path.exists(excel_path):
            existing_df = pd.read_excel(excel_path)
            updated_df = pd.concat([existing_df, error_df], ignore_index=True)
            updated_df.to_excel(excel_path, index=False)
        else:
            error_df.to_excel(excel_path, index=False)
        
        #logging.error(f'保存失败结果: {method} on {dataset_name}')
def save_metrics_to_csv_single(result, global_timestamp):
    method, dataset, metrics = result
    if metrics is None:
        return

    # 1. 组装行数据 & 统一列名
    if isinstance(metrics, (list, tuple)):
        metric_len = len(metrics)
        columns = ['Dataset'] + [f'Metric{i+1}' for i in range(metric_len)]
        row = [dataset] + list(metrics)
    elif isinstance(metrics, dict):
        columns = ['Dataset'] + list(metrics.keys())
        row = [dataset] + list(metrics.values())
    else:
        raise ValueError("metrics 必须是 list/tuple 或 dict")

    # 2. 路径
    csv_path = f'./results/{method}/{method}_{global_timestamp}.csv'
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    # 3. 直接追加
    write_header = not os.path.exists(csv_path)
    pd.DataFrame([row], columns=columns).to_csv(
        csv_path, mode='a', header=write_header, index=False
    )
    
    
    #df.to_csv(csv_path, index=False)



def save_results(experiment_result, folder_path, dataSetClass, method):
    experiment_result.index = ['#sample', '#dimension', '#class', 'ACC', 'Duration', 'AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI', 'Duration_pro']
    experiment_result.T.to_csv(os.path.join(folder_path, f'{method}_{dataSetClass}_result_average.csv')) 