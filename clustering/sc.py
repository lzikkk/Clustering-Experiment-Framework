'''
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 10 17:25:46 2025

@author: Administrator
"""

from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
from datetime import datetime
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_kernels, adjusted_rand_score
import numpy as np

def run_sc(dataset_name, dataSetClass, random_state=42):
    """
    执行谱聚类并进行参数调优
    
    参数:
    - dataset_name: 数据集名称
    - dataSetClass: 数据集类别
    - random_state: 随机种子，确保结果可重现
    - save_figures: 是否保存可视化结果
    """
    folder_path = './results/SC'
    os.makedirs(folder_path, exist_ok=True)
    
    try:
        # 加载数据
        X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
        
        # 数据标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 记录最佳结果
        best_ARI = -1
        best_params = {}
        best_labels = []
        param_search_results = []
        
        start_time_pro = datetime.now()
        
        # 第一阶段：粗粒度搜索
        #print("开始第一阶段：粗粒度搜索...")
        gamma_coarse = np.logspace(-2, 2, 5)  # 对数尺度的粗粒度搜索 [0.01, 0.1, 1, 10, 100]
        n_neighbors_coarse = [5, 15, 25]
        affinity_types = ['rbf']
        
        # 生成粗粒度参数组合
        coarse_combinations = []
        for gamma in gamma_coarse:
            for affinity in affinity_types:
                if affinity == 'nearest_neighbors':
                    for n_neighbors in n_neighbors_coarse:
                        coarse_combinations.append((gamma, affinity, n_neighbors))
                else:
                    coarse_combinations.append((gamma, affinity, None))
        
        # 第一阶段：预计算相似矩阵
        coarse_affinity_matrices = {}
        for gamma, affinity, n_neighbors in coarse_combinations:
            key = (gamma, affinity, n_neighbors)
            
            if affinity == 'rbf':
                sim_matrix = pairwise_kernels(X_scaled, metric='rbf', gamma=gamma)
            else:
                sim_matrix = pairwise_kernels(X_scaled, metric='nearest_neighbors', n_neighbors=n_neighbors)
            
            # 确保对称
            sim_matrix = 0.5 * (sim_matrix + sim_matrix.T)
            np.fill_diagonal(sim_matrix, 1)
            coarse_affinity_matrices[key] = sim_matrix
        
        # 执行粗粒度搜索
        first_stage_best_ARI = -1
        first_stage_best_params = None
        
        for gamma, affinity, n_neighbors in coarse_combinations:
            key = (gamma, affinity, n_neighbors)
            
            sc = SpectralClustering(
                n_clusters=cluster_num,
                affinity='precomputed',
                random_state=random_state
            ).fit(coarse_affinity_matrices[key])
            
            ARI = adjusted_rand_score(Y, sc.labels_)
            
            if ARI > first_stage_best_ARI:
                first_stage_best_ARI = ARI
                first_stage_best_params = {
                    'gamma': gamma,
                    'affinity': affinity,
                    'n_neighbors': n_neighbors
                }
            
            # 记录粗粒度搜索结果
            param_search_results.append({
                'stage': 1,
                'gamma': gamma,
                'affinity': affinity,
                'n_neighbors': n_neighbors,
                'ARI': ARI
            })
        
        #print(f"第一阶段最佳参数: {first_stage_best_params}, ARI: {first_stage_best_ARI:.4f}")
        
        # 第二阶段：细粒度搜索
        #print("开始第二阶段：细粒度搜索...")
        
        # 根据粗粒度结果确定搜索范围
        best_gamma_coarse = first_stage_best_params['gamma']
        best_affinity = first_stage_best_params['affinity']
        
        # 确定细粒度搜索范围
        if best_affinity == 'rbf':
            # 在最佳gamma附近进行细粒度搜索
            gamma_fine = np.logspace(
                np.log10(best_gamma_coarse) - 0.5,  # 下限
                np.log10(best_gamma_coarse) + 0.5,  # 上限
                7  # 7个点
            )
            
            fine_combinations = [(g, best_affinity, None) for g in gamma_fine]
        else:  # nearest_neighbors
            best_n_neighbors_coarse = first_stage_best_params['n_neighbors']
            n_neighbors_fine = list(range(
                max(1, best_n_neighbors_coarse - 5),  # 下限
                best_n_neighbors_coarse + 6,          # 上限
                2  # 步长
            ))
            
            gamma_fine = np.logspace(
                np.log10(best_gamma_coarse) - 0.5,
                np.log10(best_gamma_coarse) + 0.5,
                5
            )
            
            # 生成细粒度参数组合
            fine_combinations = []
            for gamma in gamma_fine:
                for n_neighbors in n_neighbors_fine:
                    fine_combinations.append((gamma, best_affinity, n_neighbors))
        
        # 第二阶段：预计算相似矩阵
        fine_affinity_matrices = {}
        for gamma, affinity, n_neighbors in fine_combinations:
            key = (gamma, affinity, n_neighbors)
            
            if affinity == 'rbf':
                sim_matrix = pairwise_kernels(X_scaled, metric='rbf', gamma=gamma)
            else:
                sim_matrix = pairwise_kernels(X_scaled, metric='nearest_neighbors', n_neighbors=n_neighbors)
            
            sim_matrix = 0.5 * (sim_matrix + sim_matrix.T)
            np.fill_diagonal(sim_matrix, 1)
            fine_affinity_matrices[key] = sim_matrix
        
        # 执行细粒度搜索
        for gamma, affinity, n_neighbors in fine_combinations:
            key = (gamma, affinity, n_neighbors)
            
            sc = SpectralClustering(
                n_clusters=cluster_num,
                affinity='precomputed',
                random_state=random_state
            ).fit(fine_affinity_matrices[key])
            
            ARI = adjusted_rand_score(Y, sc.labels_)
            
            if ARI > best_ARI:
                best_ARI = ARI
                best_params = {
                    'gamma': gamma,
                    'affinity': affinity,
                    'n_neighbors': n_neighbors
                }
                best_labels = sc.labels_
            
            # 记录细粒度搜索结果
            param_search_results.append({
                'stage': 2,
                'gamma': gamma,
                'affinity': affinity,
                'n_neighbors': n_neighbors,
                'ARI': ARI
            })
        
        end_time_pro = datetime.now()
        duration_pro = (end_time_pro - start_time_pro).total_seconds()
        
        # 计算评估指标
        estimate_result = cluster_estimate(Y, best_labels)
        ACC = clustering_accuracy(Y, best_labels, cluster_num)
        
        # 保存参数搜索结果
        param_df = pd.DataFrame(param_search_results)
        param_df.to_csv(os.path.join(folder_path, f'SC_{dataSetClass}_param_search_{dataset_name}.csv'), index=False)
        
        # 保存最佳标签
        file_path = os.path.join(folder_path, f'SC_{dataSetClass}_{dataset_name}.csv')
        pd.DataFrame(best_labels, columns=['label']).to_csv(file_path, index_label='index')
        
        # 保存实验结果
        print_estimate_result = [n, cluster_num, best_params['gamma'], ACC, best_ARI] + estimate_result + [duration_pro]
        plotScatter("SC", dataset_name, X, best_labels, cluster_num, dataSetClass)
        SC_Experiment_result = pd.DataFrame()
        SC_Experiment_result[dataset_name] = print_estimate_result
        SC_Experiment_result.index = ['#sample', '#class', 'best_gamma', 'ACC', 'best_ARI', 'AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI', 'total_time']
        SC_Experiment_result.T.to_csv(os.path.join(folder_path, f'SC_{dataSetClass}_result_{dataset_name}.csv'))
        
        
        return ("SC", dataset_name, print_estimate_result)
    
    except Exception as e:
        print(f"Error processing dataset {dataset_name}: {str(e)}")
        return None    
'''


# -*- coding: utf-8 -*-
"""
修改后：新增SC参数敏感性分析数据汇总功能
生成包含所有数据集gamma-ARI及类型的数据文件
"""

from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
from datetime import datetime
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_kernels, adjusted_rand_score
import numpy as np

def run_sc(dataset_name, dataSetClass, random_state=42):
    """
    执行谱聚类并生成参数敏感性分析所需数据
    新增：汇总所有数据集的gamma-ARI数据，并标记data_type
    """
    # -------------------------- 新增：数据汇总配置 --------------------------
    # 1. 定义数据集类型映射（根据你的20个合成数据集特征手动填写，关键！）
    # data_type：非凸数据/密度差异数据/边界模糊数据（与绘图代码对应）
    DATA_TYPE_MAP = {
        # 示例：根据你的数据集实际特征补充完整
        '2spiral': '非凸数据',
        'Cassini': '非凸数据',
        'Smile1': '非凸数据',
        'Smile2': '非凸数据',
        'Smile3': '非凸数据',
        'Zelnik5': '非凸数据',  # 假设6个非凸数据
        
        'Donut2': '密度差异数据',
        'Donut3': '密度差异数据',
        'Dartboard1': '密度差异数据',
        'Lsun': '密度差异数据',
        'Triangle2': '密度差异数据',  # 假设5个密度差异数据
        
        '2d-10c': '边界模糊数据',
        '3MC': '边界模糊数据',
        'Aggregation': '边界模糊数据',
        'Banana-Ori': '边界模糊数据',
        'Cure-t0-2000n-2D': '边界模糊数据',
        'DS-577': '边界模糊数据',
        'DS-850': '边界模糊数据',
        'Jain': '边界模糊数据',
        'Zelnik3': '边界模糊数据'  # 假设9个边界模糊数据
    }
    
    # 2. 全局汇总文件路径（所有数据集的gamma-ARI数据存在这里）
    sensitivity_data_path = './results/SC/sc_gamma_all_datasets.csv'
    
    # -------------------------- 原有路径配置 --------------------------
    result_root = './results/SC'
    param_record_path = os.path.join(result_root, 'param_records')
    os.makedirs(result_root, exist_ok=True)
    os.makedirs(param_record_path, exist_ok=True)
    
    try:
        # 1. 加载数据
        X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
        
        # 2. 数据标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 3. 初始化参数记录容器
        param_search_results = []  # 记录当前数据集的所有gamma-ARI
        start_time_total = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        best_ARI = -1
        best_params = {}
        best_labels = []
        
        # 4. 第一阶段：粗粒度参数搜索（仅保留rbf核，与绘图一致）
        start_time_pro = datetime.now()
        gamma_coarse = np.logspace(-2, 2, 5)  # [0.01, 0.1, 1, 10, 100]
        affinity_types = ['rbf']  # 只关注rbf核（绘图需要）
        
        coarse_combinations = [(gamma, 'rbf', None) for gamma in gamma_coarse]
        
        # 预计算相似矩阵并执行搜索
        coarse_affinity_matrices = {}
        for gamma, affinity, n_nei in coarse_combinations:
            key = (gamma, affinity, n_nei)
            sim_matrix = pairwise_kernels(X_scaled, metric='rbf', gamma=gamma)
            sim_matrix = 0.5 * (sim_matrix + sim_matrix.T)
            np.fill_diagonal(sim_matrix, 1)
            coarse_affinity_matrices[key] = sim_matrix
            
            # 计算ARI
            sc_model = SpectralClustering(
                n_clusters=cluster_num,
                affinity='precomputed',
                random_state=random_state
            ).fit(sim_matrix)
            current_ARI = adjusted_rand_score(Y, sc_model.labels_)
            
            # 记录当前gamma-ARI（用于后续汇总）
            param_search_results.append({
                'gamma': gamma,
                'ARI': current_ARI,
                'search_stage': 'coarse'
            })
            
            # 更新最佳结果
            if current_ARI > best_ARI:
                best_ARI = current_ARI
                best_params = {'gamma': gamma, 'affinity': affinity, 'n_neighbors': n_nei}
                best_labels = sc_model.labels_
        
        # 5. 第二阶段：细粒度参数搜索（仅rbf核）
        best_gamma_coarse = best_params['gamma']
        # gamma在粗粒度最佳值附近±0.5个数量级，取7个点
        gamma_fine = np.logspace(
            np.log10(best_gamma_coarse) - 0.5,
            np.log10(best_gamma_coarse) + 0.5,
            7
        )
        fine_combinations = [(g, 'rbf', None) for g in gamma_fine]
        
        # 预计算相似矩阵并执行搜索
        fine_affinity_matrices = {}
        for gamma, affinity, n_nei in fine_combinations:
            key = (gamma, affinity, n_nei)
            sim_matrix = pairwise_kernels(X_scaled, metric='rbf', gamma=gamma)
            sim_matrix = 0.5 * (sim_matrix + sim_matrix.T)
            np.fill_diagonal(sim_matrix, 1)
            fine_affinity_matrices[key] = sim_matrix
            
            # 计算ARI
            sc_model = SpectralClustering(
                n_clusters=cluster_num,
                affinity='precomputed',
                random_state=random_state
            ).fit(sim_matrix)
            current_ARI = adjusted_rand_score(Y, sc_model.labels_)
            
            # 记录当前gamma-ARI（用于后续汇总）
            param_search_results.append({
                'gamma': gamma,
                'ARI': current_ARI,
                'search_stage': 'fine'
            })
            
            # 更新最佳结果
            if current_ARI > best_ARI:
                best_ARI = current_ARI
                best_params = {'gamma': gamma, 'affinity': affinity, 'n_neighbors': n_nei}
                best_labels = sc_model.labels_
        
        # -------------------------- 新增：汇总当前数据集的gamma-ARI数据 --------------------------
        # 1. 转换为DataFrame并补充字段
        current_dataset_df = pd.DataFrame(param_search_results)
        current_dataset_df['dataset'] = dataset_name  # 补充数据集名
        # 补充数据类型（从DATA_TYPE_MAP获取）
        current_dataset_df['data_type'] = DATA_TYPE_MAP.get(dataset_name, '未知类型')
        
        # 2. 追加到全局汇总文件（若文件不存在则创建）
        if os.path.exists(sensitivity_data_path):
            # 存在则追加，避免重复（按dataset+gamma去重）
            existing_df = pd.read_csv(sensitivity_data_path)
            combined_df = pd.concat([existing_df, current_dataset_df], ignore_index=True)
            combined_df.drop_duplicates(subset=['dataset', 'gamma'], keep='last', inplace=True)
            combined_df.to_csv(sensitivity_data_path, index=False, encoding='utf-8')
        else:
            # 不存在则创建新文件
            current_dataset_df.to_csv(sensitivity_data_path, index=False, encoding='utf-8')
        print(f"已将 {dataset_name} 的gamma-ARI数据添加到汇总文件：{sensitivity_data_path}")
        
        # -------------------------- 原有功能：保存参数记录和最佳结果 --------------------------
        # 7. 保存当前数据集的详细参数记录（单数据集文件，可选保留）
        detailed_param_df = pd.DataFrame([{
            'dataset_name': dataset_name,
            'dataSetClass': dataSetClass,
            'experiment_time': start_time_total,
            'search_stage': item['search_stage'],
            'gamma': item['gamma'],
            'affinity': 'rbf',
            'n_neighbors': None,
            'ARI': item['ARI'],
            'cluster_num': cluster_num,
            'sample_num': n
        } for item in param_search_results])
        detailed_save_path = os.path.join(
            param_record_path,
            f'SC_param_record_{dataSetClass}_{dataset_name}_{start_time_total.replace(" ", "_").replace(":", "-")}.csv'
        )
        detailed_param_df.to_csv(detailed_save_path, index=False, encoding='utf-8')
        
        # 8. 保存最佳结果
        end_time_pro = datetime.now()
        duration_pro = (end_time_pro - start_time_pro).total_seconds()
        estimate_result = cluster_estimate(Y, best_labels)
        ACC = clustering_accuracy(Y, best_labels, cluster_num)
        
        best_result_df = pd.DataFrame({
            'dataset_name': [dataset_name],
            'dataSetClass': [dataSetClass],
            'sample_num': [n],
            'cluster_num': [cluster_num],
            'best_gamma': [best_params['gamma']],
            'best_affinity': [best_params['affinity']],
            'best_n_neighbors': [best_params['n_neighbors']],
            'best_ACC': [ACC],
            'best_ARI': [best_ARI],
            'total_time(s)': [duration_pro]
        })
        best_result_df = pd.concat([
            best_result_df,
            pd.DataFrame(estimate_result).T.set_axis(['AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI'], axis=1)
        ], axis=1)
        best_result_df.to_csv(
            os.path.join(result_root, f'SC_best_result_{dataSetClass}_{dataset_name}.csv'),
            index=False, encoding='utf-8'
        )
        
        # 9. 可视化与返回
        plotScatter("SC", dataset_name, X, best_labels, cluster_num, dataSetClass)
        print(f"谱聚类完成：{dataset_name} 最佳ARI={best_ARI:.4f}，最佳参数={best_params}")
        return ("SC", dataset_name, [n, cluster_num, best_params['gamma'], ACC, best_ARI] + estimate_result + [duration_pro])
    
    except Exception as e:
        print(f"处理数据集 {dataset_name} 时出错：{str(e)}")
        return None