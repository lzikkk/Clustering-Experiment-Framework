'''
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy, upper_tri_indexing
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
from datetime import datetime
from sklearn.cluster import DBSCAN
from sklearn import metrics
import numpy as np

def run_dbscan(dataset_name, dataSetClass):
    folder_path = './results/DBSCAN'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    best_ARI = 0
    best_eps = 0
    best_min_samples = 0
    best_labels = []
    best_duration = 0.0
    # 参数搜索
    distance_metrix = metrics.pairwise_distances(X)
    mean_dis = np.mean(upper_tri_indexing(distance_metrix))
    start_time_pro = datetime.now()
    for eps in np.arange(0.01, mean_dis, 0.05):
        for min_samples in [5, 6, 7, 8, 9, 10]:
            start_time = datetime.now()
            db_clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            ARI = metrics.adjusted_rand_score(Y, db_clustering.labels_)
            if ARI > best_ARI:
                best_eps = eps
                best_min_samples = min_samples
                best_ARI = ARI
                if (db_clustering.labels_ == -1).sum() != 0:
                    pred_cluster_num = np.size(np.unique(db_clustering.labels_)) - 1
                    noise_num = (db_clustering.labels_ == -1).sum()
                else:
                    pred_cluster_num = np.size(np.unique(db_clustering.labels_))
                    noise_num = 0
                best_labels = db_clustering.labels_
                best_duration = duration
    end_time_pro = datetime.now()
    duration_pro = (end_time_pro - start_time_pro).total_seconds()
    if len(best_labels) == 0:
        best_labels = [1] * len(Y)
        pred_cluster_num = 1
        noise_num = len(Y)
    estimate_result = cluster_estimate(Y, best_labels)
    print_estimate_result = [n, d, cluster_num, pred_cluster_num, best_duration, duration_pro, noise_num, best_eps, best_min_samples] + estimate_result
    file_path = os.path.join(folder_path, f'DBSCAN_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(best_labels, columns=['label']).to_csv(file_path, index_label='index')
    DBSCAN_Experiment_result = pd.DataFrame()
    DBSCAN_Experiment_result[dataset_name] = print_estimate_result
    plotScatter("DBSCAN", dataset_name, X, best_labels, cluster_num, dataSetClass)
    DBSCAN_Experiment_result.index = ['#sample', '#dimension', '#class', '#cluster', 'Duration', 'Duration_pro', '#noise', 'eps', 'min_samples', 'AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI']
    DBSCAN_Experiment_result.T.to_csv(os.path.join(folder_path, f'DBSCAN_{dataSetClass}_result_{dataset_name}.csv'))
    return ("DBSCAN", dataset_name, print_estimate_result) 
'''
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy, upper_tri_indexing
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
from datetime import datetime
from sklearn.cluster import DBSCAN
from sklearn import metrics
import numpy as np

def run_dbscan(dataset_name, dataSetClass, random_state=42):
    """
    执行DBSCAN聚类并记录所有(eps, min_samples)组合的性能指标
    用于参数敏感性分析
    """
    # 结果保存路径（区分参数记录和最佳结果）
    result_root = './results/DBSCAN'
    param_record_path = os.path.join(result_root, 'param_records')  # 保存参数-性能记录
    os.makedirs(result_root, exist_ok=True)
    os.makedirs(param_record_path, exist_ok=True)
    
    try:
        # 1. 加载数据
        X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
        
        # 2. 初始化参数记录容器（记录所有参数组合的结果）
        param_search_results = []  # 存储(eps, min_samples, ARI, ...)
        best_ARI = -1  # ARI范围[-1,1]，初始值设为-1（比0更合理）
        best_eps = 0.0
        best_min_samples = 0
        best_labels = np.array([-1] * n)  # 最佳聚类标签（-1表示噪声）
        best_duration = 0.0
        best_noise_num = 0
        best_pred_cluster_num = 0
        
        # 3. 参数搜索范围（保持原逻辑，基于平均距离设置eps范围）
        distance_metrix = metrics.pairwise_distances(X)
        mean_dis = np.mean(upper_tri_indexing(distance_metrix)) if len(upper_tri_indexing(distance_metrix)) > 0 else 1.0
        eps_values = np.arange(0.01, mean_dis, 0.05)  # eps从0.01到mean_dis，步长0.05
        min_samples_values = [5, 6, 7, 8, 9, 10]  # min_samples候选值
        
        # 4. 遍历所有参数组合
        start_time_pro = datetime.now()
        for eps in eps_values:
            for min_samples in min_samples_values:
                # 记录当前参数组合的耗时
                start_time = datetime.now()
                db_clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
                end_time = datetime.now()
                duration = (end_time - start_time).total_seconds()
                
                # 计算评估指标
                labels = db_clustering.labels_
                ARI = metrics.adjusted_rand_score(Y, labels)
                
                # 计算噪声数量和预测的聚类数（排除噪声）
                noise_num = np.sum(labels == -1)
                unique_labels = np.unique(labels)
                pred_cluster_num = len(unique_labels) if -1 not in unique_labels else len(unique_labels) - 1
                
                # 记录当前参数组合的结果（用于敏感性分析）
                param_search_results.append({
                    'dataset_name': dataset_name,
                    'dataSetClass': dataSetClass,
                    'eps': eps,
                    'min_samples': min_samples,
                    'ARI': ARI,
                    'noise_num': noise_num,
                    'pred_cluster_num': pred_cluster_num,
                    'duration(s)': duration,
                    'timestamp': start_time_pro.strftime("%Y-%m-%d %H:%M:%S")
                })
                
                # 更新最佳结果
                if ARI > best_ARI:
                    best_ARI = ARI
                    best_eps = eps
                    best_min_samples = min_samples
                    best_labels = labels.copy()
                    best_duration = duration
                    best_noise_num = noise_num
                    best_pred_cluster_num = pred_cluster_num
        
        # 5. 计算总耗时
        end_time_pro = datetime.now()
        duration_pro = (end_time_pro - start_time_pro).total_seconds()
        
        # 6. 保存所有参数组合的记录（敏感性分析数据源）
        param_df = pd.DataFrame(param_search_results)
        param_save_path = os.path.join(
            param_record_path,
            f'DBSCAN_param_record_{dataSetClass}_{dataset_name}_{start_time_pro.strftime("%Y%m%d_%H%M%S")}.csv'
        )
        param_df.to_csv(param_save_path, index=False, encoding='utf-8')
        print(f"DBSCAN参数记录已保存至：{param_save_path}")
        
        # 7. 保存最佳结果（保持原有功能）
        estimate_result = cluster_estimate(Y, best_labels)
        print_estimate_result = [
            n, d, cluster_num, best_pred_cluster_num, 
            best_duration, duration_pro, best_noise_num, 
            best_eps, best_min_samples
        ] + estimate_result
        
        # 保存最佳标签
        label_save_path = os.path.join(result_root, f'DBSCAN_{dataSetClass}_{dataset_name}.csv')
        pd.DataFrame(best_labels, columns=['label']).to_csv(label_save_path, index_label='index')
        
        # 保存实验结果表格
        result_df = pd.DataFrame({dataset_name: print_estimate_result}, index=[
            '#sample', '#dimension', '#class', '#cluster', 'Duration', 'Duration_pro', 
            '#noise', 'eps', 'min_samples', 'AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 
            'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI'
        ])
        result_save_path = os.path.join(result_root, f'DBSCAN_{dataSetClass}_result_{dataset_name}.csv')
        result_df.T.to_csv(result_save_path)
        
        # 可视化聚类结果
        plotScatter("DBSCAN", dataset_name, X, best_labels, cluster_num, dataSetClass)
        print(f"DBSCAN完成：{dataset_name} 最佳参数(eps={best_eps:.2f}, min_samples={best_min_samples})，最佳ARI={best_ARI:.4f}")
        return ("DBSCAN", dataset_name, print_estimate_result)
    
    except Exception as e:
        print(f"处理数据集 {dataset_name} 时出错：{str(e)}")
        return None