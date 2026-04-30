#保存最佳参数及时间
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import euclidean

def _calculate_CG(data):
    n = data.shape[0]
    CG_dict = {}
    for i in range(n):
        CG_down = np.where(np.all(data <= data[i], axis=1))[0]
        CG_up = np.where(np.all(data >= data[i], axis=1))[0]
        CG_dict[i] = (CG_down, CG_up)
    return CG_dict

def _select_cluster_centers(data, CG_dict, n_clusters):
    n = data.shape[0]
    DCC = []
    sizes = [len(CG_dict[i][0]) + len(CG_dict[i][1]) for i in range(n)]
    first_center = np.argmax(sizes)
    DCC.append(first_center)
    for _ in range(1, n_clusters):
        FID = np.zeros(n)
        for i in range(n):
            if i in DCC:
                FID[i] = -np.inf
                continue
            numerator = len(CG_dict[i][0]) + len(CG_dict[i][1])
            denominator = 0
            for center in DCC:
                inter_down = len(np.intersect1d(CG_dict[center][0], CG_dict[i][0]))
                inter_up = len(np.intersect1d(CG_dict[center][1], CG_dict[i][1]))
                denominator += inter_down + inter_up
            FID[i] = numerator / denominator if denominator != 0 else np.inf
        new_center = np.argmax(FID)
        DCC.append(new_center)
    return DCC

def _k_bidirectional_CG(data, CG_dict, k):
    k_CG_dict = {}
    n = data.shape[0]
    for i in range(n):
        CG_down, CG_up = CG_dict[i]
        if len(CG_down) > 0:
            dists = np.array([euclidean(data[i], data[j]) for j in CG_down])
            k_indices = np.argsort(dists)[:min(k, len(CG_down))]
            k_CG_down = CG_down[k_indices]
        else:
            k_CG_down = np.array([])
        if len(CG_up) > 0:
            dists = np.array([euclidean(data[i], data[j]) for j in CG_up])
            k_indices = np.argsort(dists)[:min(k, len(CG_up))]
            k_CG_up = CG_up[k_indices]
        else:
            k_CG_up = np.array([])
        k_CG_dict[i] = (k_CG_down, k_CG_up)
    return k_CG_dict

def _fuzzy_similarity(i, j, k_CG_dict):
    k_CG_i_down, k_CG_i_up = k_CG_dict[i]
    k_CG_j_down, k_CG_j_up = k_CG_dict[j]
    def jaccard(set1, set2):
        intersection = len(np.intersect1d(set1, set2))
        union = len(np.union1d(set1, set2))
        return intersection / union if union != 0 else 0
    sim_down = jaccard(k_CG_i_down, k_CG_j_down)
    sim_up = jaccard(k_CG_i_up, k_CG_j_up)
    return sim_down, sim_up

def _assign_stable_area(data, DCC, labels, k_CG_dict):
    n = data.shape[0]
    for center_idx in DCC:
        for i in range(n):
            if labels[i] != 0 or i in DCC:
                continue
            sim_down, sim_up = _fuzzy_similarity(i, center_idx, k_CG_dict)
            if sim_down >= 0.5 and sim_up >= 0.5:
                cluster_idx = DCC.index(center_idx) + 1
                labels[i] = cluster_idx
    return labels

def _assign_active_area(data, DCC, labels, k_CG_dict):
    n = data.shape[0]
    n_clusters = len(DCC)
    clusters = {i: [] for i in range(1, n_clusters + 1)}
    for i, label in enumerate(labels):
        if label != 0:
            clusters[label].append(i)
    for i in range(n):
        if labels[i] != 0:
            continue
        cluster_sims = np.zeros(n_clusters)
        for c in range(1, n_clusters + 1):
            members = clusters[c]
            if len(members) == 0:
                continue
            sims_down = []
            sims_up = []
            for m in members:
                sim_down, sim_up = _fuzzy_similarity(i, m, k_CG_dict)
                sims_down.append(sim_down)
                sims_up.append(sim_up)
            avg_sim_down = np.mean(sims_down)
            avg_sim_up = np.mean(sims_up)
            cluster_sims[c - 1] = avg_sim_down * avg_sim_up
        best_cluster = np.argmax(cluster_sims) + 1
        labels[i] = best_cluster
        clusters[best_cluster].append(i)
    return labels
'''
def run_cbcg(dataset_name, dataSetClass):
    folder_path = './results/CBCG'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    start_time = datetime.now()
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    scaler = MinMaxScaler()
    data_normalized = scaler.fit_transform(X)
    CG_dict = _calculate_CG(data_normalized)
    DCC = _select_cluster_centers(data_normalized, CG_dict, cluster_num)
    k = 5
    k_CG_dict = _k_bidirectional_CG(data_normalized, CG_dict, k)
    labels = np.zeros(n, dtype=int)
    for idx in DCC:
        labels[idx] = DCC.index(idx) + 1
    labels = _assign_stable_area(data_normalized, DCC, labels, k_CG_dict)
    labels = _assign_active_area(data_normalized, DCC, labels, k_CG_dict)
    total_estimate_result = pd.DataFrame()
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    estimate_result = cluster_estimate(Y, labels)
    ACC = clustering_accuracy(Y, labels, cluster_num)
    print_estimate_result = [n, d, cluster_num, ACC, duration] + estimate_result
    total_estimate_result[0] = print_estimate_result
    average_estimate_result = total_estimate_result.mean(axis=1)
    file_path = os.path.join(folder_path, f'CBCG_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(labels, columns=['label']).to_csv(file_path, index_label='index')
    plotScatter("CBCG", dataset_name, X, labels, cluster_num, dataSetClass)
    CBCG_Experiment_result = pd.DataFrame()
    CBCG_Experiment_result[dataset_name] = print_estimate_result
    CBCG_Experiment_result.index = ['#sample', '#d', '#class', 'ACC', 'duration', 'purity', 'AC', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI']
    CBCG_Experiment_result.T.to_csv(os.path.join(folder_path, f'CBCG_{dataSetClass}_result_{dataset_name}.csv'))

    return ("CBCG", dataset_name, list(average_estimate_result))
'''
def run_cbcg(dataset_name, dataSetClass):
    folder_path = './results/CBCG'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    # 加载数据
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    scaler = MinMaxScaler()
    data_normalized = scaler.fit_transform(X)
    CG_dict = _calculate_CG(data_normalized)
    DCC = _select_cluster_centers(data_normalized, CG_dict, cluster_num)
    
    # 定义k的搜索范围（可根据实际情况调整）
    k_candidates = range(2, 16)  # 从2到15搜索最佳k值
    best_k = 2
    best_ari = -1  # ARI的最小值为-1
    k_results = {}  # 存储不同k值的结果
    start = datetime.now()
    # 搜索最佳k值
    for k in k_candidates:
        start_time = datetime.now()
        
        k_CG_dict = _k_bidirectional_CG(data_normalized, CG_dict, k)
        labels = np.zeros(n, dtype=int)
        for idx in DCC:
            labels[idx] = DCC.index(idx) + 1
        labels = _assign_stable_area(data_normalized, DCC, labels, k_CG_dict)
        labels = _assign_active_area(data_normalized, DCC, labels, k_CG_dict)
        
        # 计算评估指标
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        estimate_result = cluster_estimate(Y, labels)
        ACC = clustering_accuracy(Y, labels, cluster_num)
        
        # 提取ARI作为主要评估指标（也可使用其他指标如AMI、FMI）
        ari = estimate_result[3]  # 假设ARI在estimate_result中的索引为3
        k_results[k] = {
            'labels': labels,
            'ACC': ACC,
            'duration': duration,
            'estimate_result': estimate_result,
            'ari': ari
        }
        
        # 更新最佳k值
        if ari > best_ari:
            best_ari = ari
            best_k = k
    
    # 使用最佳k值的结果
    best_results = k_results[best_k]
    labels = best_results['labels']
    ACC = best_results['ACC']
    duration = best_results['duration']
    estimate_result = best_results['estimate_result']
    duration_total = (datetime.now()- start).total_seconds()
    # 准备结果数据
    total_estimate_result = pd.DataFrame()
    print_estimate_result = [n, d, cluster_num, ACC, duration,duration_total, best_k] + estimate_result
    total_estimate_result[0] = print_estimate_result
    average_estimate_result = total_estimate_result.mean(axis=1)
    
    # 保存标签结果
    file_path = os.path.join(folder_path, f'CBCG_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(labels, columns=['label']).to_csv(file_path, index_label='index')
    
    # 绘制散点图
    plotScatter("CBCG", dataset_name, X, labels, cluster_num, dataSetClass)
    
    # 保存实验结果，包含最佳k值
    CBCG_Experiment_result = pd.DataFrame()
    CBCG_Experiment_result[dataset_name] = print_estimate_result
    # 在索引中添加最佳k值
    CBCG_Experiment_result.index = ['#sample', '#d', '#class', 'ACC', 'duration','duration_total', 'best_k', 
                                   'purity', 'AC', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 
                                   'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI']
    CBCG_Experiment_result.T.to_csv(os.path.join(folder_path, f'CBCG_{dataSetClass}_result_{dataset_name}.csv'))
    
    return ("CBCG", dataset_name, list(average_estimate_result))