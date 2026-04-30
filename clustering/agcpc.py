import os
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.linalg import eigh
from collections import deque
from sklearn.neighbors import KDTree
from utils.logger_config import logger
from utils.plotting import plotScatter
from utils.data_loader import load_data
from scipy.spatial.distance import cdist
from utils.metrics import cluster_estimate, clustering_accuracy



def compute_neighbors(X, k_knn):
    """计算k近邻（KNN）、反向k近邻（RKNN）、互近邻（MNN）"""
    tree = KDTree(X)
    # KNN：每个点的k近邻索引（不含自身）
    distances, knn_indices = tree.query(X, k=k_knn + 1)  # 多查1个排除自身
    knn_indices = knn_indices[:, 1:]  # 移除自身索引

    # RKNN：对于点i，所有将i纳入其KNN的点j的集合
    rknn_indices = [[] for _ in range(len(X))]
    for j in range(len(X)):
        for i in knn_indices[j]:
            rknn_indices[i].append(j)
    rknn_indices = [np.unique(indices) for indices in rknn_indices]  # 去重

    # MNN：同时在KNN和RKNN中的点
    mnn_indices = [np.intersect1d(knn, rknn) for knn, rknn in zip(knn_indices, rknn_indices)]

    return knn_indices, rknn_indices, mnn_indices


def compute_connectivity_and_density(X, knn_indices, rknn_indices, k_knn):
    """
    计算γ（公式5）、λ（公式6）、ρ（公式8)
    """
    n = len(X)
    gamma = np.zeros(n)    # 边界增强系数
    lambda_ = np.zeros(n)  # 连通性
    rho = np.zeros(n)      # 连通性密度

    for i in range(n):
        # 获取x_i的KNN索引（论文中KNN(x_i)的范围）
        knn_i = knn_indices[i]
        if len(knn_i) == 0:
            gamma[i] = 1.0
            lambda_[i] = 0.0
            rho[i] = 0.0
            continue

        # --------------------------
        # 1. 计算γ(x_i)（公式5）
        # --------------------------
        # 分子：min{ sum_{x_j'∈KNN(x_j)} d(x_j, x_j') | x_j∈KNN(x_i) }
        min_sum_dist_j = np.inf
        for j in knn_i:  # 遍历x_i的KNN内所有x_j
            knn_j = knn_indices[j]  # x_j的KNN
            sum_dist_j = np.sum(cdist([X[j]], X[knn_j])[0])  # x_j的KNN内距离和
            if sum_dist_j < min_sum_dist_j:
                min_sum_dist_j = sum_dist_j

        # 分母：sum_{x_j∈KNN(x_i)} d(x_i, x_j)
        sum_dist_i = np.sum(cdist([X[i]], X[knn_i])[0])  # x_i到其KNN内所有点的距离和

        # 公式5：γ(x_i) = 分子 / 分母（避免除零）
        gamma[i] = min_sum_dist_j / (sum_dist_i + 1e-8)

        # --------------------------
        # 2. 计算λ(x_i)（公式6）
        # --------------------------
        # λ(x_i) = (|RKNN(x_i)| / |KNN(x_i)|) × γ(x_i)
        rknn_i = rknn_indices[i]  # 反向KNN（所有包含x_i的KNN集合）
        lambda_[i] = (len(rknn_i) / (len(knn_i) + 1e-8)) * gamma[i]

        # --------------------------
        # 3. 计算ρ(x_i)（公式8）
        # --------------------------
        sum_term = 0.0
        for j in knn_i:  # 仅遍历x_i的KNN内的点x_j
            # 计算x_j的KNN内距离和：sum_{x_j'∈KNN(x_j)} d(x_j, x_j')
            knn_j = knn_indices[j]
            sum_dist_j = np.sum(cdist([X[j]], X[knn_j])[0]) if len(knn_j) > 0 else 1e-8

            # 分子：d(x_i, x_j) × |KNN(x_j)|
            dist_ij = cdist([X[i]], [X[j]])[0][0]
            numerator = dist_ij * len(knn_j)

            # 累加项：分子 / 分母（sum_dist_j）
            sum_term += numerator / (sum_dist_j + 1e-8)

        # 公式8：ρ(x_i) = exp( - sum_term / λ(x_i) )
        rho[i] = np.exp(-sum_term / (lambda_[i] + 1e-8))  # 避免λ为0导致除零

    return gamma, lambda_, rho


def select_density_peaks(rho, X, k_init):
    """计算相对距离δ，通过Γ=ρ×δ选择前k_init个峰值作为锚点（论文公式3）"""
    n = len(rho)
    distances = cdist(X, X)  # 全距离矩阵
    delta = np.zeros(n)

    for i in range(n):
        # 找到密度比i高的点
        higher_density = np.where(rho > rho[i])[0]
        if len(higher_density) == 0:
            # 排除自身距离（0），取i到其他所有样本的最大距离
            delta[i] = np.max(distances[i][np.arange(n) != i])  # 关键修正
        else:
            delta[i] = np.min(distances[i, higher_density])

    # 计算Γ并选择前k_init个峰值
    gamma = rho * delta
    peak_indices = np.argsort(gamma)[-k_init:]  # 取前k_init个索引
    return peak_indices, delta


def two_stage_assignment(X, knn_indices, mnn_indices, lambda_, peaks, k_knn):
    """
    两阶段自适应分配（严格遵循论文Algorithm 1）
    Input:
        X: 数据集
        knn_indices: 每个点的k近邻索引（论文中KNN(x_i)）
        mnn_indices: 每个点的互近邻索引（论文中MNN(x_i)）
        lambda_: 连通性计算结果（论文公式6）
        peaks: 密度峰值（初始锚点，论文中P）
        k_knn: k近邻数
    Output:
        f: 标签（-2为噪声，其他为聚类ID）
    """
    n = len(X)
    f = np.full(n, -1)  # -1: 未分配
    
    # 初始化锚点标签（论文步骤1）
    for cid, peak in enumerate(peaks):
        f[peak] = cid  # 锚点标记为各自聚类ID
    
    # 区分高/低连通性点（论文4.1节）
    lambda_mean = np.mean(lambda_)  # 全局平均连通性σ
    X_high = set()  # 高连通性点（动态扩展）
    X_low = set()   # 低连通性点（动态扩展）
    for i in range(n):
        if lambda_[i] >= lambda_mean:
            X_high.add(i)
        else:
            X_low.add(i)
    
    # 第一阶段：扩展高连通性点（论文Algorithm 1步骤3-19）
    Q = deque(peaks)  # 队列初始化为锚点
    # 记录高/低连通性点的当前集合（初始高连通性点为锚点）
    current_high = set(peaks)
    current_low = set()
    
    while Q:
        x_t = Q.popleft()
        current_cid = f[x_t]
        
        # 遍历MNN(x_t)扩展（论文步骤6）
        for x in mnn_indices[x_t]:
            if f[x] == -1:  # 未分配
                # 计算第一阶段阈值（论文公式9）：高/低连通性点的平均连通性均值的1/2
                mean_high = np.mean([lambda_[p] for p in current_high]) if current_high else 1.0
                mean_low = np.mean([lambda_[p] for p in current_low]) if current_low else 1.0
                threshold = (mean_high + mean_low) / 2
                
                if lambda_[x] >= threshold:
                    # 标记为高连通性点，加入当前聚类
                    f[x] = current_cid
                    current_high.add(x)
                    Q.append(x)  # 继续扩展
                else:
                    # 暂存为低连通性点，不加入队列
                    current_low.add(x)
    
    # 第二阶段：处理边界点（论文Algorithm 1步骤20-33）
    # 队列重新初始化为高连通性点（核心点）
    Q = deque(current_high)
    while Q:
        x_t = Q.popleft()
        current_cid = f[x_t]
        
        # 遍历MNN(x_t)中的未分配点（论文步骤22）
        for x in mnn_indices[x_t]:
            if f[x] == -1:  # 仍未分配
                if lambda_[x] > lambda_mean:  # 高连通性剩余点
                    f[x] = current_cid
                    Q.append(x)
                else:  # 低连通性点，验证距离约束（论文公式10）
                    # 计算x_t的KNN内平均距离
                    knn_xt = knn_indices[x_t]
                    dist_xt_knn = cdist([X[x_t]], X[knn_xt])[0]
                    mean_xt = np.mean(dist_xt_knn) if knn_xt.size > 0 else 0
                    
                    # 计算x的KNN内平均距离
                    knn_x = knn_indices[x]
                    dist_x_knn = cdist([X[x]], X[knn_x])[0]
                    mean_x = np.mean(dist_x_knn) if knn_x.size > 0 else 0
                    
                    # 距离约束：d(x_t, x) ≤ min(mean_xt, mean_x)
                    dist_xt_x = cdist([X[x_t]], [X[x]])[0][0]
                    if dist_xt_x <= min(mean_xt, mean_x):
                        f[x] = current_cid
                        Q.append(x)
    
    # 未分配点标记为噪声（论文步骤34-36）
    f[f == -1] = -2
    return f


def build_anchor_graph_and_merge(f, X, knn_indices, mnn_indices, lambda_, peaks, k, k_init):
    """构建锚图并合并聚类（论文4.3节）"""
    # 步骤1：计算核心域（Co）和边界域（Fr）（严格遵循公式12）
    clusters = np.unique([lab for lab in f if lab != -2])
    Co = {c: [] for c in clusters}  # 核心域：MNN(x)完全在聚类内
    Fr = {c: [] for c in clusters}  # 边界域：MNN(x)部分在聚类外

    for i in range(len(X)):
        if f[i] == -2:
            continue
        c = f[i]
        # 核心域判断：MNN(x_i)中所有非噪声点均属于当前聚类
        mnn_i = mnn_indices[i]  # 互近邻（MNN）
        is_core = all(f[j] == c for j in mnn_i if f[j] != -2)
        if is_core:
            Co[c].append(i)
        else:
            Fr[c].append(i)  # 内边界点
        # 外边界点：MNN与当前聚类有交集的其他聚类点
        for j in mnn_i:
            if f[j] != -2 and f[j] != c:
                Fr[c].append(j)
        Fr[c] = list(np.unique(Fr[c]))  # 去重
    # 添加模糊连通性计算（公式14-15）
    def compute_fuzzy_connectivity(i, c):
        conn_values = []
        for y in mnn_indices[i]:
            if f[y] == c:  # 属于目标聚类的邻居
                path_conn = min(lambda_[i], lambda_[y])
                conn_values.append(path_conn)
        return max(conn_values) if conn_values else 0.0
    # 步骤2：构建关系矩阵Z（公式17）
    Z = np.zeros((k_init, len(X)))
    for i, c in enumerate(clusters):
        # 计算α_i（公式13）
        co = Co[c]
        fr = Fr[c]
        if len(co) < 2:
            alpha = 1.0
        else:
            sum_co_dist = np.sum(cdist(X[co], X[co]))
            term1 = (len(co) * (len(co) - 1) + 1) / (sum_co_dist + 1e-8)
            sum_co_fr_dist = np.sum(cdist(X[co], X[fr])) if fr else 0
            term2 = (len(co) * len(fr) + 1) / (sum_co_fr_dist + 1 + 1e-8)
            alpha = term1 / term2

        # 填充Z矩阵
        for j in Fr[c]:
            if f[j] == c:
                # 本聚类边界点：Z[i,j] = α_i * λ[j]
                Z[i, j] = alpha * lambda_[j]
            else:          # 外聚类边界点
                lambda_double_prime = compute_fuzzy_connectivity(j, c)
                # 计算β_i(y)（公式16）
                same_cluster_points = [p for p in Fr[c] if f[p] == f[j]]
                sum_dist_same = sum(cdist([X[j]], [X[p]])[0][0] for p in same_cluster_points)
                connected_points = [p for p in mnn_indices[j] if f[p] == c]
                sum_dist_connected = sum(cdist([X[j]], [X[p]])[0][0] for p in connected_points)
                beta = sum_dist_same / (sum_dist_connected + 1e-8)
                Z[i, j] = beta * lambda_double_prime

    # 步骤3：构建锚图矩阵W（公式18）
    A = np.diag(np.sum(Z, axis=0) + 1e-8)  # 对角矩阵A
    A_inv = np.diag(1 / np.diag(A))
    W = Z @ A_inv @ Z.T

    # 处理孤立锚点（Algorithm 2步骤9-13）
    n_is = 0
    isolated = []
    for i in range(k_init):
        if np.sum(W[i]) == 0:  # 孤立锚点（无连接）
            isolated.append(i)
            n_is += 1
    # 孤立锚点标记为独立聚类，不参与后续图割
    non_isolated = [i for i in range(k_init) if i not in isolated]
    W_non_isolated = W[non_isolated][:, non_isolated]
    k_pruned = len(non_isolated)

    # --------------------------
    # 锚图剪枝（Algorithm 2关键步骤）
    # --------------------------
    min_edges = min(4, k_init)  # 保留至少min(4, k_init)条边
    W_pruned = W_non_isolated.copy()
    for i in range(k_pruned):
        # 获取第i个锚点的所有边权重（排除自身）
        edges = W_pruned[i].copy()
        edges[i] = -np.inf  # 排除自环
        # 排序边权重（从大到小）
        sorted_indices = np.argsort(edges)[::-1]
        #sorted_weights = edges[sorted_indices]
        # 保留前min_edges条有效边，其余置0
        keep = sorted_indices[:min_edges]
        mask = np.zeros_like(edges, dtype=bool)
        mask[keep] = True
        W_pruned[i] = np.where(mask, W_pruned[i], 0)

    # 归一化与对称化（Algorithm 2步骤）
    for i in range(k_pruned):
        if np.sum(W_pruned[i]) == 0:
            W_pruned[i, i] = 1.0  # 避免零行
    row_sums = W_pruned.sum(axis=1, keepdims=True)
    W_norm = W_pruned / (row_sums + 1e-8)
    W_sym = (W_norm + W_norm.T) / 2  # 对称化（W'''）

    # --------------------------
    # 图割优化（Algorithm 2步骤14）
    # --------------------------
    if k_pruned == 0:
        # 所有锚点都是孤立的，直接返回孤立聚类
        merged_labels = np.arange(n_is)  # 孤立锚点各自为聚类
    else:
        D = np.diag(np.sum(W_sym, axis=1))
        L = D - W_sym  # 拉普拉斯矩阵（维度k_pruned x k_pruned）
        
        # 修正特征值索引范围：确保end不超过矩阵维度-1，且start <= end
        max_possible_end = k_pruned - 1  # 最大有效索引
        target_end = k - n_is - 1
        # 调整end为有效范围（至少为0，且不超过max_possible_end）
        end = max(0, min(target_end, max_possible_end))
        start = 0
        if start > end:
            end = start  # 强制start <= end
        
        # 求解特征值和特征向量
        eigvals, eigvecs = eigh(L, subset_by_index=[start, end])
        H = eigvecs
        merged_labels = np.argmax(H, axis=1)  # 合并聚类
    # 定义最终标签映射规则：非孤立簇用merged_labels，孤立簇用独立标签
    # 非孤立簇标签：0 ~ k_pruned-1
    # 孤立簇标签：k_pruned ~ k_pruned + n_is - 1（独立编号）
    isolated_labels = np.arange(k_pruned, k_pruned + n_is)  # 孤立簇标签
    # 构建初始簇到最终标签的映射表
    cluster_to_final = {}
    for i, c in enumerate(non_isolated):
        # 非孤立簇：映射到merged_labels[i]
        cluster_to_final[c] = merged_labels[i]
    for i, c in enumerate(isolated):
        # 孤立簇：映射到isolated_labels[i]
        cluster_to_final[c] = isolated_labels[i]
    # 映射到最终标签
    final_labels = np.full(len(X), -2)
    for i in range(len(X)):
        if f[i] == -2:
            # 噪声点：找到最近锚点并判断是否为孤立
            nearest_peak = np.argmin(cdist([X[i]], X[peaks])[0])
            if nearest_peak in isolated:
                # 最近锚点是孤立的，映射到对应的孤立簇标签
                isolated_idx = isolated.index(nearest_peak)
                final_labels[i] = isolated_labels[isolated_idx]
            else:
                # 最近锚点是非孤立的，映射到merged_labels
                non_isolated_idx = non_isolated.index(nearest_peak)
                final_labels[i] = merged_labels[non_isolated_idx]
        else:
            # 非噪声点：直接用映射表
            c = f[i]
            final_labels[i] = cluster_to_final[c]
    return final_labels
def find_optimal_params(X, Y, k):
    """
    两阶段搜索最优k_knn和k_init（基于ARI）
    1. 粗搜索：大步长遍历宽范围，定位较优参数
    2. 细搜索：在粗搜索最优参数附近，以小步长精确搜索
    """
    n = len(X)
    # --------------------------
    # 1. 定义参数搜索边界（确保有效性）
    # --------------------------
    # k_knn边界：[min_knn, max_knn]
    min_knn = max(5, int(np.log(n)))  # 最小k近邻数（至少5）
    max_knn = min(20, int(np.sqrt(n)))  # 最大k近邻数（不超过50）
    # k_init边界：[min_init, max_init]（需≥k，≤3k或数据集规模相关上限）
    min_init = max(k, 2)  # 至少为目标聚类数k
    max_init = min(3 * k, int(1.5 * np.sqrt(n)))  # 不超过3k或数据集规模相关值


    # --------------------------
    # 2. 粗搜索：大步长快速定位
    # --------------------------
    coarse_step_knn = 5  # 粗搜索k_knn步长（可根据范围调整）
    coarse_step_init = k  # 粗搜索k_init步长
    # 生成粗搜索范围（确保步长合理，避免空范围）
    coarse_knn_range = range(min_knn, max_knn + 1, coarse_step_knn)
    coarse_init_range = range(min_init, max_init + 1, coarse_step_init)
    # 处理范围为空的极端情况
    if not coarse_knn_range:
        coarse_knn_range = [min_knn]
    if not coarse_init_range:
        coarse_init_range = [min_init]

    best_coarse_ari = -1
    best_coarse_knn = min_knn
    best_coarse_init = min_init

    # 粗搜索遍历
    for k_knn in coarse_knn_range:
        for k_init in coarse_init_range:
            try:
                # 计算近邻与聚类指标
                knn_indices, rknn_indices, mnn_indices = compute_neighbors(X, k_knn)
                gamma, lambda_, rho = compute_connectivity_and_density(X, knn_indices, rknn_indices, k_knn)
                peaks, delta = select_density_peaks(rho, X, k_init)
                initial_labels = two_stage_assignment(X, knn_indices, mnn_indices, lambda_, peaks, k_knn)
                final_labels = build_anchor_graph_and_merge(initial_labels, X, knn_indices, mnn_indices, lambda_, peaks, k, k_init)
                ari = cluster_estimate(Y, final_labels)[3]

                # 更新粗搜索最优值
                if ari > best_coarse_ari:
                    best_coarse_ari = ari
                    best_coarse_knn = k_knn
                    best_coarse_init = k_init
                    logger.info(f"粗搜索：k_knn={k_knn},k_knn_range={coarse_knn_range},k_init={k_init},k_init_range={coarse_init_range}")

                    if best_coarse_ari == 1:  # 已找到完美聚类，提前终止
                        return best_coarse_knn, best_coarse_init, best_coarse_ari
            except Exception as e:
                logger.warning(f"粗搜索(k_knn={k_knn}, k_init={k_init})出错: {str(e)}")
                continue


    # --------------------------
    # 3. 细搜索：在粗搜索最优附近精确搜索
    # --------------------------
    # 定义细搜索范围（围绕粗搜索最优值，扩展±coarse_step）
    # k_knn细搜索范围
    fine_knn_start = max(min_knn, best_coarse_knn - coarse_step_knn)
    fine_knn_end = min(max_knn, best_coarse_knn + coarse_step_knn)
    fine_step_knn = 1  # 细搜索步长（1为最小单位）
    fine_knn_range = range(fine_knn_start, fine_knn_end + 1, fine_step_knn)

    # k_init细搜索范围
    fine_init_start = max(min_init, best_coarse_init - coarse_step_init)
    fine_init_end = min(max_init, best_coarse_init + coarse_step_init)
    fine_step_init = 1
    fine_init_range = range(fine_init_start, fine_init_end + 1, fine_step_init)

    # 处理细搜索范围为空的情况
    if not fine_knn_range:
        fine_knn_range = [best_coarse_knn]
    if not fine_init_range:
        fine_init_range = [best_coarse_init]

    # 细搜索遍历
    best_fine_ari = best_coarse_ari
    best_fine_knn = best_coarse_knn
    best_fine_init = best_coarse_init

    for k_knn in fine_knn_range:
        for k_init in fine_init_range:
            # 跳过粗搜索已计算过的最优值，避免重复计算
            if k_knn == best_coarse_knn and k_init == best_coarse_init:
                continue
            try:
                # 重复聚类计算
                knn_indices, rknn_indices, mnn_indices = compute_neighbors(X, k_knn)
                gamma, lambda_, rho = compute_connectivity_and_density(X, knn_indices, rknn_indices, k_knn)
                peaks, delta = select_density_peaks(rho, X, k_init)
                initial_labels = two_stage_assignment(X, knn_indices, mnn_indices, lambda_, peaks, k_knn)
                final_labels = build_anchor_graph_and_merge(initial_labels, X, knn_indices, mnn_indices, lambda_, peaks, k, k_init)
                ari = cluster_estimate(Y, final_labels)[3]

                # 更新细搜索最优值
                if ari > best_fine_ari:
                    best_fine_ari = ari
                    best_fine_knn = k_knn
                    best_fine_init = k_init
                    logger.info(f"细搜索：k_knn={k_knn},k_knn_range={coarse_knn_range},k_init={k_init},k_init_range={coarse_init_range}")
                    if best_fine_ari == 1:  # 完美聚类，提前终止
                        return best_fine_knn, best_fine_init, best_fine_ari
            except Exception as e:
                logger.warning(f"细搜索(k_knn={k_knn}, k_init={k_init})出错: {str(e)}")
                continue


    # 返回最终最优参数
    logger.info(f"最优参数：k_knn={best_fine_knn}, k_init={best_fine_init}, ARI={best_fine_ari:.4f}")
    return best_fine_knn, best_fine_init, best_fine_ari

def run_agcpc(dataset_name, dataSetClass):
    """AG-CPC算法流程"""
    folder_path = './results/AG-CPC'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    #filepath = './Dataset/' + dataSetClass + '/' + dataset_name + '.csv'
    X_df, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    X = np.array(X_df)
    n = len(X)

    k = len(np.unique(Y))
    start_time = datetime.now()
    k_knn,k_init, best_ari = find_optimal_params(X, Y, k)
    # 1. 计算近邻
    knn_indices, rknn_indices, mnn_indices = compute_neighbors(X, k_knn)

    # 2. 计算连通性和密度
    gamma, lambda_, rho = compute_connectivity_and_density(X, knn_indices, rknn_indices, k_knn)

    # 3. 选择初始锚点
    peaks, delta = select_density_peaks(rho, X, k_init)

    # 4. 两阶段分配
    initial_labels = two_stage_assignment(X, knn_indices, mnn_indices, lambda_, peaks, k_knn)

    # 5. 锚图合并
    final_labels = build_anchor_graph_and_merge(initial_labels, X, knn_indices, mnn_indices, lambda_, peaks, k, k_init)

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    estimate_result = cluster_estimate(Y, final_labels)
    ACC = clustering_accuracy(Y, final_labels, cluster_num)
    print_estimate_result = [n, cluster_num, ACC, duration] + estimate_result
    
    
    file_path = os.path.join(folder_path, f'AG-CPC_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(final_labels, columns=['label']).to_csv(file_path, index_label='index')
    AGCPC_Experiment_result = pd.DataFrame()
    AGCPC_Experiment_result[dataset_name] = print_estimate_result
    plotScatter("AG-CPC", dataset_name, X_df, final_labels, cluster_num, dataSetClass)
    AGCPC_Experiment_result.index = ['#sample','#class','ACC','Duration','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    AGCPC_Experiment_result.T.to_csv('./'+folder_path+'/AG-CPC_'+ dataSetClass +'_result.csv')

    return ("AG-CPC", dataset_name, list(print_estimate_result))

