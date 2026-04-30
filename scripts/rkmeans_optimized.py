# -*- coding: utf-8 -*-
"""
RKMeans Optimized Version (Fixed for Python 3.7 + Detailed Print)
Features:
1. Fast KNN Graph Construction (KD-Tree)
2. Robust Connectivity Check (Prevents infinite distances)
3. Parallel BFS for Minimax Distance (Numba)
4. Vectorized Centroid Update (Pure Numpy implementation)
5. Detailed Console Output
"""

import os
import time
import warnings
import operator
import numpy as np
import pandas as pd
from collections import Counter
from scipy.optimize import linear_sum_assignment

# --- 科学计算库 ---
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from sklearn.neighbors import KDTree
from sklearn import metrics

# --- Numba 并行库 ---
from numba import jit, prange, set_num_threads

# --- 1. 系统配置与并行安全设置 ---
try:
    PHYSICAL_CORES = os.cpu_count()
except:
    PHYSICAL_CORES = 4

# 保留 1 个核心给系统，避免卡死
SAFE_THREADS = max(1, PHYSICAL_CORES - 1)
set_num_threads(SAFE_THREADS)

print(f"系统物理核心: {PHYSICAL_CORES}, RKMeans 并行线程数: {SAFE_THREADS}")
warnings.filterwarnings('ignore')

# --- 2. 数据加载 ---
def load_dataset(dataset_name):
    #filepath = os.path.join('.', 'Dataset', 'UCI', dataset_name + '.csv')
    filepath = os.path.join('.', 'Dataset', 'Synthetic', dataset_name + '.csv')
    
    if not os.path.exists(filepath):
        filepath = dataset_name + '.csv'
        
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到数据集文件: {filepath}")

    df = pd.read_csv(filepath)
    df.columns = [col.capitalize() if col.lower() == 'class' else col for col in df.columns]
    
    y = df.iloc[:,-1]
    n = df.shape[0]
    cluster_num = np.size(np.unique(df['Class']))
    # print(f'数据集: {dataset_name} | 样本数: {n} | 类别数: {cluster_num}')
    
    return y, df, n, cluster_num

# --- 3. 鲁棒图构建 ---
def build_mst_graph_robust(df, k_neighbors=15):
    n = df.shape[0]
    data_values = df.iloc[:, :-1].values
    
    tree = KDTree(data_values, leaf_size=40)
    dists, inds = tree.query(data_values, k=k_neighbors)
    
    row = np.repeat(np.arange(n), k_neighbors)
    col = inds.flatten()
    data = dists.flatten()
    
    sparse_graph = csr_matrix((data, (row, col)), shape=(n, n))
    
    # 连通性修复
    n_components, labels = connected_components(sparse_graph, directed=False, return_labels=True)
    
    if n_components > 1:
        comp_representatives = []
        for i in range(n_components):
            comp_representatives.append(np.where(labels == i)[0][0])
            
        new_rows = []
        new_cols = []
        new_data = []
        
        for i in range(n_components - 1):
            u = comp_representatives[i]
            v = comp_representatives[i+1]
            dist = np.linalg.norm(data_values[u] - data_values[v])
            new_rows.extend([u, v])
            new_cols.extend([v, u])
            new_data.extend([dist, dist])
            
        fix_matrix = csr_matrix((new_data, (new_rows, new_cols)), shape=(n, n))
        sparse_graph = sparse_graph + fix_matrix
    
    T = minimum_spanning_tree(sparse_graph)
    T = T + T.T 
    
    return T.tocsr()

# --- 4. 并行 BFS (Numba) ---
@jit(nopython=True, parallel=True) 
def parallel_bfs_minimax(centroids, n, indptr, indices, data):
    k = len(centroids)
    dist_matrix = np.full((n, k), np.inf)
    
    for i in prange(k):
        start_node = centroids[i]
        dist_matrix[start_node, i] = 0.0
        
        queue = np.zeros(n, dtype=np.int32)
        head = 0
        tail = 0
        
        queue[tail] = start_node
        tail += 1
        
        while head < tail:
            u = queue[head]
            head += 1
            
            start_idx = indptr[u]
            end_idx = indptr[u+1]
            
            for edge_i in range(start_idx, end_idx):
                v = indices[edge_i]
                w = data[edge_i]
                
                current_dist_u = dist_matrix[u, i]
                new_bottleneck = max(current_dist_u, w)
                
                if new_bottleneck < dist_matrix[v, i]:
                    dist_matrix[v, i] = new_bottleneck
                    queue[tail] = v
                    tail += 1
                    
    return dist_matrix

# --- 5. 质心更新 (Python 3.7 兼容版) ---
def update_centroids_optimized(k, labels, dist_matrix, centroids):
    new_centroids = centroids.copy()
    
    for cent in range(k):
        mask = (labels == cent)
        if not np.any(mask):
            continue
            
        select_k_indices = np.where(mask)[0]
        dists_to_curr = dist_matrix[select_k_indices, cent]
        
        # 使用 np.unique 替代 scipy.stats.mode (兼容旧版 Scipy)
        vals, counts = np.unique(dists_to_curr, return_counts=True)
        mode_index = np.argmax(counts)
        best_dist_val = vals[mode_index]
        
        candidate_mask = (dists_to_curr == best_dist_val)
        candidates = select_k_indices[candidate_mask]
        
        if len(candidates) > 0:
            new_centroids[cent] = np.random.choice(candidates)
            
    return new_centroids

# --- 6. RKMeans 主流程 ---
def RKMeans_Parallel(df, centroids, k, mst_csr):
    n = df.shape[0]
    labels = np.zeros(n).astype(int)
    indptr = mst_csr.indptr
    indices = mst_csr.indices
    data = mst_csr.data
    
    iteration = 0
    max_iter = 100
    
    while iteration < max_iter:
        iteration += 1
        dist_matrix = parallel_bfs_minimax(centroids, n, indptr, indices, data)
        newLabels = np.argmin(dist_matrix, axis=1)
        
        if np.array_equal(labels, newLabels):
            break
        labels = newLabels
        centroids = update_centroids_optimized(k, labels, dist_matrix, centroids)
                
    return centroids, labels

# --- 7. 评估指标 ---
def Purity(labels_true, labels_pred):
    unique_true = np.unique(labels_true)
    unique_pred = np.unique(labels_pred)
    num_true = np.size(unique_true)
    num_pred = np.size(unique_pred)
    overlap_matrix = pd.DataFrame(np.zeros((num_true, num_pred)),index=unique_true,columns=unique_pred)
    for i in unique_true:
        for j in unique_pred:            
            overlap_matrix.loc[i][j] = len(set(np.where(labels_true == i)[0]) & set(np.where(labels_pred == j)[0]))
    n = np.shape(labels_true)[0]
    purity = (overlap_matrix.max(axis=0)).sum() / n
    return purity

def cluster_estimate(labels_true, labels_pred):
    # --- 新增：标签对齐逻辑 ---
    # 计算混淆矩阵
    n_classes = max(labels_true.max(), labels_pred.max()) + 1
    cm = metrics.confusion_matrix(labels_true, labels_pred, labels=range(n_classes))
    
    # 使用匈牙利算法找到最佳匹配 (最大化对角线元素之和)
    row_ind, col_ind = linear_sum_assignment(cm.max() - cm)
    
    # 创建一个新的预测标签数组，根据最佳匹配进行置换
    new_pred = np.zeros_like(labels_pred)
    for i, j in zip(row_ind, col_ind):
        # 将预测的簇 j 映射回真实的类别 i
        new_pred[labels_pred == j] = i
        
    # 现在计算 AC 就是对齐后的准确率了
    AC = metrics.accuracy_score(labels_true, new_pred)
    # -------------------------

    purity = Purity(labels_true, labels_pred)
    RI = metrics.rand_score(labels_true, labels_pred)
    ARI = metrics.adjusted_rand_score(labels_true, labels_pred)
    NI = metrics.mutual_info_score(labels_true, labels_pred)
    NMI = metrics.normalized_mutual_info_score(labels_true, labels_pred)
    AMI = metrics.adjusted_mutual_info_score(labels_true, labels_pred)
    homogeneity = metrics.homogeneity_score(labels_true, labels_pred)
    completeness = metrics.completeness_score(labels_true, labels_pred)
    V_measure = metrics.v_measure_score(labels_true, labels_pred)
    
    try:
        si_score = metrics.silhouette_score(np.array(labels_true).reshape(-1,1), labels_pred.reshape(-1,1))
    except:
        si_score = 0

    FMI = metrics.fowlkes_mallows_score(labels_true, labels_pred)
    
    return [AC, purity, RI, ARI, NI, NMI, AMI, homogeneity, completeness, V_measure, si_score, FMI]

def clustering_accuracy(labels_true, labels_pred, cluster_num):
     overlap_matrix = pd.DataFrame(np.zeros((cluster_num, cluster_num)))
     unique_true = np.unique(labels_true)
     unique_pred = np.unique(labels_pred)
     limit_i = min(cluster_num, len(unique_true))
     limit_j = min(cluster_num, len(unique_pred))
     for i in range(limit_i):
         for j in range(limit_j):
             overlap_matrix.iloc[i, j] = ((labels_true == unique_true[i]) & (labels_pred == unique_pred[j])).sum()
     n = np.shape(labels_true)[0]
     CAC = (overlap_matrix.max(axis=1)).sum() / n
     return CAC

def getInitialCentroidsFromClasses(df):
    class_column = 'Class' if 'Class' in df.columns else 'class'
    class_counts = df[class_column].value_counts()
    class_indices = {cls: df[df[class_column] == cls].index.tolist() for cls in class_counts.index}
    K = len(class_counts)
    centroIDs = [np.median(indices) if indices else 0 for indices in class_indices.values()]
    centroIDs = np.array(centroIDs).astype(int)
    centroIDs = np.clip(centroIDs, 0, df.shape[0]-1)
    return K, centroIDs

# --- 主程序入口 ---
# --- 主程序入口 (Grid Search 版本) ---
if __name__ == "__main__":
    synthetic_dataset_origin = ['2d-3c-no123', '2d-4c', '2d-4c-no4', '2d-4c-no9', '2d-10c', '2d-20c-no0', '2dnormals', '2sp2glob', '2spiral',
                     '3MC', '3-spiral', 'aggregation', 'aml28', 'banana-Ori', 'blobs', 'cassini', 'circle', 'complex8', 'complex9',
                     'compound', 'cure-t0-2000n-2D', 'cure-t1-2000n-2D', 'curves1', 'curves2', 'D31', 'dartboard1', 'dartboard2',
                     'dense-disk-3000', 'dense-disk-5000', 'diamond9', 'disk-1000n', 'disk-3000n', 'disk-4000n', 'disk-4500n', 
                     'disk-4600n', 'disk-5000n', 'disk-6000n', 'donut1', 'donut2', 'donut3', 'donutcurves', 'ds2c2sc13', 'ds3c3sc6',
                     'ds4c2sc8', 'DS-577', 'DS-850', 'elliptical_10_2', 'engytime', 'flame', 'fourty', 'gaussians1', 'jain', 'long1',
                     'long2', 'long3', 'longsquare', 'lsun', 'pathbased', 'R15', 'rings', 'shapes', 'sizes1', 'sizes2', 'sizes3',
                     'sizes4', 'sizes5', 'smile1', 'smile2', 'smile3', 'spherical_5_2', 'spherical_6_2', 'spiralsquare',
                     'square1', 'square2', 'square3', 'square4', 'square5', 's-set1', 's-set2', 'st900', 'target', 'triangle1', 
                     'triangle2', 'twenty','twodiamonds', 'wingnut', 'zelnik1', 'zelnik3', 'zelnik5', 'zelnik6']
    UCI_Dataset = ['Dermatology','Iris','German','Glass','Mammographic-mass','Newthyroid','Segment','Statlog(Image Segmentation)','Teaching','Thytoid']
    # 1. 基础配置
    synthetic_dataset = ['smile1']  # 你要跑的数据集
    
    # 2. 定义 K 值 (方案一：灵活配置)
    # 方式1：单个值
    KNN_K_values = [10]
    
    # 方式2：多个值
    # KNN_K_values = [10, 15, 20, 25, 26]
    
    # 方式3：使用range生成等间距值
    #KNN_K_values = list(range(10, 21, 1))  # 生成 10, 11, 12, ..., 20
    
    RKmeans_Experiment_result_average = pd.DataFrame()
    
    # 定义指标名称用于打印
    metric_names = ['AC', 'Purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 
                    'Homogeneity', 'Completeness', 'V-measure', 'Silhouette', 'FMI']

    print("=" * 60)
    print(f"{'RKMeans Grid Search (Auto-Tuning K)':^60}")
    print(f"{'K Values: ' + str(KNN_K_values):^60}")
    print("=" * 60)
    
    total_iterations = len(KNN_K_values) * len(synthetic_dataset)
    current_iter = 0
    
    for KNN_K in KNN_K_values:
        for dataset_name in synthetic_dataset:
            current_iter += 1
            try:
                # 打印进度条风格的头
                progress = f"[{current_iter}/{total_iterations}]"
                print(f"\n>>> {progress} Testing K={KNN_K} on {dataset_name}...")
                
                # 1. 加载
                y, df, n, cluster_num = load_dataset(dataset_name)
            
                # 2. 建图
                start_build = time.perf_counter()
                mst_csr = build_mst_graph_robust(df, k_neighbors=KNN_K)
                end_build = time.perf_counter()
                
                # 3. 初始化
                K, centroIDs = getInitialCentroidsFromClasses(df)
                
                # 4. 聚类
                start_cluster = time.perf_counter()
                final_centroids, final_labels = RKMeans_Parallel(df, centroIDs, K, mst_csr)
                end_cluster = time.perf_counter()
                
                time_total = (end_build - start_build) + (end_cluster - start_cluster)
                
                # 5. 评估
                CAC = clustering_accuracy(y, final_labels, cluster_num)
                estimate_result = cluster_estimate(y, final_labels)
                
                # 简单打印核心指标，详细的存 Excel
                print(f"    Done! Time: {time_total:.2f}s | CAC: {CAC:.4f} | NMI: {estimate_result[5]:.4f}")
                
                # 记录数据 (列名格式: Dataset_Kxx)
                full_result = [KNN_K, n, cluster_num, CAC, end_build-start_build, end_cluster-start_cluster, time_total] + estimate_result
                column_name = f"{dataset_name}_K{KNN_K}"
                RKmeans_Experiment_result_average[column_name] = full_result
                
            except Exception as e:
                print(f"    ❌ Error with K={KNN_K}: {e}")
                # 遇到错误不中断，继续测下一个 K

    # --- 结果汇总与排名 ---
    print("\n" + "="*80)
    print(f"{'🏆 最终排行榜 (按 CAC 降序)':^80}")
    print("="*80)
    
    if not RKmeans_Experiment_result_average.empty:
        # 关键修正：先给 DataFrame 的行起好名字，再转置！
        # 这样转置后的 results_T 就会自动拥有正确的列名 (CAC, Time 等)
        all_column_names = ['KNN_K', '#sample', '#class', 'CAC', 'time_build', 'time_cluster', 'time_total'] + metric_names
        RKmeans_Experiment_result_average.index = all_column_names
        
        # 转置
        results_T = RKmeans_Experiment_result_average.T
        
        # 现在 results_T 已经有 'CAC' 这一列了，可以安全排序
        results_sorted = results_T.sort_values(by='CAC', ascending=False)
        
        # 打印表头
        print(f"{'Config Name':<25} | {'CAC':<10} | {'ARI':<10} | {'NMI':<10} | {'Time (s)':<10}")
        print("-" * 80)
        
        # 打印前 10 名
        for idx, row in results_sorted.head(10).iterrows():
            print(f"{idx:<25} | {row['CAC']:.4f}     | {row['ARI']:.4f}     | {row['NMI']:.4f}     | {row['time_total']:.4f}")
            
        print("-" * 80)
        
        # 找到最佳 K 值
        best_run_name = results_sorted.index[0]
        try:
            # 尝试提取 K 值 (例如 pendigits_K25 -> 25)
            best_k_val = int(best_run_name.split('_K')[-1])
            print(f"\n✨ 推荐的最佳参数: K = {best_k_val}")
        except:
            print(f"\n✨ 推荐的最佳配置: {best_run_name}")
            
        print(f"✨ 对应的最高精度: {results_sorted.iloc[0]['CAC']:.4f}")

        # 保存所有结果
        output_file = 'RKmeans_GridSearch_Result.xlsx'
        
        if os.path.exists(output_file):
            try:
                print(f"\n[IO] 发现已有结果文件: {output_file}，正在读取并合并...")
                # 读取旧文件，index_col=0 确保把之前的 'Config Name' 读回为索引
                old_df = pd.read_excel(output_file, index_col=0)
                
                # 合并数据 (concat): 新的结果追加到旧的结果后面
                # sort=False 防止列顺序被打乱
                final_save_df = pd.concat([old_df, results_T], sort=False)
            except Exception as e:
                print(f"[IO Warning] 读取旧文件失败: {e}，将直接覆盖...")
                final_save_df = results_T
        else:
            print(f"\n[IO] 创建新的结果文件: {output_file}")
            final_save_df = results_T

        # 保存合并后的总表
        final_save_df.to_excel(output_file)
        print(f"[Finished] 当前及历史实验数据已保存至: {output_file}")
        # --- 修改结束 ---
        
    else:
        print("没有产生有效的结果数据。")
       