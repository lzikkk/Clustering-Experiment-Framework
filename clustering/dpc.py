'''
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy, Purity
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn import metrics

def upper_tri_indexing(A):
    m = A.shape[0]
    r, c = np.triu_indices(m, 1)
    return A[r, c]

def density_DPC(distance_metrix, dc):
    density = np.sum(distance_metrix < dc, axis=1)
    return density

def delta_function(distance_metrix, density):
    n = density.shape[0]
    judge_metrix = pd.DataFrame(distance_metrix)[pd.DataFrame(density > density.reshape((n, 1)))]
    judge_metrix[judge_metrix == 0] = 1000000
    delta = judge_metrix.min(axis=1)
    max_density = np.max(density)
    delta[density == max_density] = distance_metrix[density == max_density].max(axis=1)
    return delta

def decision_graph(dataset_name, data, label, cluster_num, p):
    distance_metrix = metrics.pairwise_distances(data)
    D = np.sort(upper_tri_indexing(distance_metrix))
    Yd = np.size(D)
    dc = D[int(np.ceil(Yd * p))]
    density = density_DPC(distance_metrix, dc)
    delta = delta_function(distance_metrix, density)
    gama = np.array(density) * np.array(delta)
    center_set = np.argpartition(gama, kth=-cluster_num)[-cluster_num:]
    return distance_metrix, density, delta, center_set

def run_dpc(dataset_name, dataSetClass):
    folder_path = './results/DPC'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    best_ARI = -10
    best_p = 0
    best_labels = []
    Flag = False
    for p in np.linspace(0.01, 0.9, 90):
        distance_metrix, density, delta, center_set = decision_graph(dataset_name, X, Y, cluster_num, p)
        target = -1 * np.ones(n)
        judge_metrix = pd.DataFrame(distance_metrix)[pd.DataFrame(density > density.reshape((n, 1)))]
        nearest = judge_metrix.idxmin(axis=1)
        nearest[center_set] = 'None'
        start_time = datetime.now()
        for label in range(len(center_set)):
            i = 0
            cluster_list = [center_set[label]]
            while i < len(cluster_list):
                cluster_list.extend(list(np.where(nearest == cluster_list[i])[0]))
                i = i + 1
            target[cluster_list] = label
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        ARI = metrics.adjusted_rand_score(Y, target)
        if ARI > best_ARI:
            best_p = p
            best_ARI = ARI
            best_labels = target
            best_duration = duration
            best_purity = Purity(Y, target)
            estimate_result = cluster_estimate(Y, best_labels)
            noise = np.size(np.where(target == -1))
        if best_ARI == 1.0 and best_purity == 1.0:
            break
    estimate_result = cluster_estimate(Y, best_labels)
    noise = np.size(np.where(best_labels == -1))
    print_estimate_result = [n, cluster_num, best_p, best_duration, noise] + estimate_result
    file_path = os.path.join(folder_path, f'DPC_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(best_labels, columns=['label']).to_csv(file_path, index_label='index')
    DPC_Experiment_result = pd.DataFrame()
    DPC_Experiment_result[dataset_name] = print_estimate_result
    plotScatter("DPC", dataset_name, X, best_labels, cluster_num, dataSetClass)
    DPC_Experiment_result.index = ['#sample', '#class', 'p', 'Duration', 'noise', 'AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI']
    DPC_Experiment_result.T.to_csv(os.path.join(folder_path, f'DPC_{dataSetClass}_result_{dataset_name}.csv'))
    return ("DPC", dataset_name, print_estimate_result) 
'''
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy, Purity
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn import metrics

def upper_tri_indexing(A):
    m = A.shape[0]
    r, c = np.triu_indices(m, 1)
    return A[r, c]

def density_DPC(distance_metrix, dc):
    density = np.sum(distance_metrix < dc, axis=1)
    return density

def delta_function(distance_metrix, density):
    n = density.shape[0]
    judge_metrix = pd.DataFrame(distance_metrix)[pd.DataFrame(density > density.reshape((n, 1)))]
    judge_metrix[judge_metrix == 0] = 1000000
    delta = judge_metrix.min(axis=1)
    max_density = np.max(density)
    delta[density == max_density] = distance_metrix[density == max_density].max(axis=1)
    return delta

def decision_graph(dataset_name, data, label, cluster_num, p):
    distance_metrix = metrics.pairwise_distances(data)
    D = np.sort(upper_tri_indexing(distance_metrix))
    Yd = np.size(D)
    dc = D[int(np.ceil(Yd * p))] if Yd > 0 else 0  # 避免空数据集报错
    density = density_DPC(distance_metrix, dc)
    delta = delta_function(distance_metrix, density)
    gama = np.array(density) * np.array(delta)
    center_set = np.argpartition(gama, kth=-cluster_num)[-cluster_num:] if cluster_num > 0 else []
    return distance_metrix, density, delta, center_set

def run_dpc(dataset_name, dataSetClass, random_state=42):
    """
    执行DPC聚类并记录所有p值对应的ARI（增强参数记录功能）
    """
    # 结果保存路径（区分参数记录和最佳结果）
    result_root = './results/DPC'
    param_record_path = os.path.join(result_root, 'param_records')  # 保存p-ARI记录
    os.makedirs(result_root, exist_ok=True)
    os.makedirs(param_record_path, exist_ok=True)
    
    try:
        # 1. 加载数据
        X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
        
        # 2. 初始化参数记录容器（记录所有p值的结果）
        param_search_results = []  # 存储每个p对应的指标
        best_ARI = -1  # 最佳ARI初始值
        best_p = 0
        best_labels = []
        best_duration = 0
        best_purity = 0
        noise = 0
        
        # 3. 遍历p值（0.01到0.9，共90个）
        start_time_total = datetime.now()
        p_values = np.linspace(0.01, 0.9, 90)  # p的搜索范围
        
        for p in p_values:
            # 计算距离矩阵、密度、 delta和中心集
            distance_metrix, density, delta, center_set = decision_graph(dataset_name, X, Y, cluster_num, p)
            
            # 聚类标签初始化（-1表示噪声）
            target = -1 * np.ones(n)
            judge_metrix = pd.DataFrame(distance_metrix)[pd.DataFrame(density > density.reshape((n, 1)))]
            nearest = judge_metrix.idxmin(axis=1)
            nearest[center_set] = 'None'  # 中心点的最近邻设为None
            
            # 分配聚类标签
            start_time = datetime.now()
            for label in range(len(center_set)):
                cluster_list = [center_set[label]]
                i = 0
                while i < len(cluster_list):
                    # 扩展聚类成员（最近邻指向当前聚类中心的样本）
                    new_members = list(np.where(nearest == cluster_list[i])[0])
                    cluster_list.extend(new_members)
                    i += 1
                target[cluster_list] = label  # 分配标签
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            # 计算评估指标
            ARI = metrics.adjusted_rand_score(Y, target)
            purity = Purity(Y, target)
            current_noise = np.size(np.where(target == -1))  # 噪声点数量
            
            # 记录当前p值的结果（用于敏感性分析）
            param_search_results.append({
                'dataset_name': dataset_name,
                'dataSetClass': dataSetClass,
                'p': p,
                'ARI': ARI,
                'purity': purity,
                'noise_count': current_noise,
                'duration(s)': duration,
                'timestamp': start_time_total.strftime("%Y-%m-%d %H:%M:%S")
            })
            
            # 更新最佳结果
            if ARI > best_ARI:
                best_ARI = ARI
                best_p = p
                best_labels = target.copy()
                best_duration = duration
                best_purity = purity
                noise = current_noise
            
            # 若已达到完美聚类，提前跳出循环
            if best_ARI == 1.0 and best_purity == 1.0:
                break
        
        # 4. 计算最终评估指标
        estimate_result = cluster_estimate(Y, best_labels)
        print_estimate_result = [n, cluster_num, best_p, best_duration, noise] + estimate_result
        
        # 5. 保存所有p值的参数记录（核心：敏感性分析数据源）
        param_df = pd.DataFrame(param_search_results)
        param_save_path = os.path.join(
            param_record_path,
            f'DPC_param_record_{dataSetClass}_{dataset_name}_{start_time_total.strftime("%Y%m%d_%H%M%S")}.csv'
        )
        param_df.to_csv(param_save_path, index=False, encoding='utf-8')
        print(f"DPC参数记录已保存至：{param_save_path}")
        
        # 6. 保存最佳结果（保持原有功能）
        # 保存最佳标签
        label_save_path = os.path.join(result_root, f'DPC_{dataSetClass}_{dataset_name}.csv')
        pd.DataFrame(best_labels, columns=['label']).to_csv(label_save_path, index_label='index')
        
        # 保存实验结果表格
        result_df = pd.DataFrame({dataset_name: print_estimate_result}, index=[
            '#sample', '#class', 'p', 'Duration', 'noise', 'AC', 'purity', 'RI', 'ARI', 
            'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI'
        ])
        result_df.T.to_csv(os.path.join(result_root, f'DPC_{dataSetClass}_result_{dataset_name}.csv'))
        
        # 可视化聚类结果
        plotScatter("DPC", dataset_name, X, best_labels, cluster_num, dataSetClass)
        print(f"DPC完成：{dataset_name} 最佳p={best_p:.3f}，最佳ARI={best_ARI:.4f}")
        return ("DPC", dataset_name, print_estimate_result)
    
    except Exception as e:
        print(f"处理数据集 {dataset_name} 时出错：{str(e)}")
        return None