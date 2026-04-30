from datetime import datetime
import os
#import sys
import pandas as pd
from utils.data_loader import load_data
from utils.plotting import plotScatter
from utils.metrics import cluster_estimate, clustering_accuracy
from tools.automato import Automato
from sklearn.model_selection import ParameterGrid
from utils.logger_config import logger

def run_automato(dataset_name, dataSetClass, method="AuToMATo"):
    logger.info(f"[{dataset_name}] Step 1: Start run_automato")
    folder_path = './results/AuToMATo'
    os.makedirs(folder_path, exist_ok=True)
    logger.info(f"[{dataset_name}] Step 2: Before load_data")
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    logger.info(f"[{dataset_name}] Step 3: Data loaded, shape={X.shape}")
    param_grid = {
    'alpha': [0.01],
    'n_bootstrap': [2],
    'parallelize': [0],
    'tomato_params': [
        {'density_type': 'KDE', 'k': 5},
    ]}
    logger.info(f"[{dataset_name}] Step 4: Start param search")
    best_score = -1  # 最优指标值（初始化为最小值）
    best_params = None  # 最优参数组合
    search_results = []  # 保存所有参数组合的结果
    start_time = datetime.now()
    for i, params in enumerate(ParameterGrid(param_grid)):
        logger.info(f"[{dataset_name}] Step 4.{i}: Init Automato with params {params}")
        automato = Automato(**params)
        logger.info(f"[{dataset_name}] Step 4.{i}: Before fit (即将进入fit，参数={params})")
        automato.fit(X.values)
        logger.info(f"[{dataset_name}] Step 4.{i}: After fit (fit已完成)")
        labels = automato.labels_
        n_clusters_pred = automato.n_clusters_
        ACC = clustering_accuracy(Y, labels, cluster_num)
        estimate_result = cluster_estimate(Y, labels)  # 包含FMI等指标
        fmi = estimate_result[-1]  # 提取FMI作为优化目标
        current_result = {
            'params': params,
            'metrics': [n, d, cluster_num, ACC, n_clusters_pred] + estimate_result,
            'fmi': fmi
        }
        search_results.append(current_result)
        if fmi > best_score:
            best_score = fmi
            best_params = params
            logger.info(f"[{dataset_name}] Step 4.{i}: 更新最优参数 FMI={fmi:.4f}，参数={params}")
    logger.info(f"[{dataset_name}] Step 5: 保存所有参数组合的结果")
    all_results_df = pd.DataFrame()
    for res in search_results:
        param_str = str(res['params']).replace('\n', '; ')  # 参数转为字符串
        metrics = res['metrics']
        all_results_df.loc[param_str, 'FMI'] = res['fmi']
        all_results_df.loc[param_str, 'ACC'] = metrics[3]
        all_results_df.loc[param_str, 'Duration(s)'] = metrics[5] if len(metrics) > 5 else None
    all_results_df.to_csv(os.path.join(folder_path, f"{dataSetClass}_{dataset_name}_all_params.csv"))
    logger.info(f"[{dataset_name}] Step 6: 用最优参数重新运行并保存最终结果")
    best_automato = Automato(**best_params)
    logger.info(f"[{dataset_name}] Step 6: Before best_automato.fit")
    best_automato.fit(X.values)
    logger.info(f"[{dataset_name}] Step 6: After best_automato.fit")
    best_labels = best_automato.labels_
    n_clusters = best_automato.n_clusters_
    best_label_path = os.path.join(folder_path, f"AuToMATo_{dataSetClass}_{dataset_name}_labels.csv")
    pd.DataFrame(best_labels, columns=['label']).to_csv(best_label_path, index_label='index')
    end_time = datetime.now() 
    duration = (end_time - start_time).total_seconds()
    estimate_result = cluster_estimate(Y, best_labels)
    ACC = clustering_accuracy(Y, best_labels, cluster_num)
    print_estimate_result = [n, d, cluster_num, ACC, n_clusters, duration] + estimate_result
    AuToMATo_Experiment_result = pd.DataFrame()
    AuToMATo_Experiment_result[dataset_name] = print_estimate_result
    plotScatter("AuToMATo", dataset_name, X, best_labels, cluster_num, dataSetClass)
    AuToMATo_Experiment_result.index = ['#sample','#class','#cluster','ACC','n_clusters_pred','Duration', 'purity', 'AC', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI']
    AuToMATo_Experiment_result.T.to_csv('./'+folder_path+'/AuToMATo_'+ dataSetClass +'_result_average.csv')
    logger.info(f"[{dataset_name}] Step 7: run_automato finished")
    return (method, dataset_name, print_estimate_result) 