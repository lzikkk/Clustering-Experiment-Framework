# clustering/rfkmeans.py
# -*- coding: utf-8 -*-
"""
RFKMeans wrapper for task scheduler
Integrates: direction strength + convertEu2R (transitive closure) + fuzzy membership
Interface matches other run_* functions: run_rfkmeans(dataset_name, dataSetClass)
"""
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from collections import Counter
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
from numba import jit
from scipy import stats
from sklearn.neighbors import NearestNeighbors

# 依赖：convertEu2R, identify_outliers_easy, correct_density_discrepancy
from clustering.rkmeans import convertEu2R, identify_outliers_easy, correct_density_discrepancy, getInitialCentroidsFromClasses

def compute_direction_vectors(X, k=10):
    """Compute local direction vectors D and intensities I for each sample."""
    n = X.shape[0]
    nbrs = NearestNeighbors(n_neighbors=min(k, n-1)).fit(X)
    distances, indices = nbrs.kneighbors(X)
    D = np.zeros_like(X)
    for i in range(n):
        neigh = indices[i]
        vecs = X[neigh] - X[i]
        distsq = np.sum(vecs**2, axis=1)
        distsq[distsq == 0] = 1e-8
        weights = 1.0 / distsq
        weighted = (vecs.T * weights).T
        D[i] = np.sum(weighted, axis=0)
    I = np.linalg.norm(D, axis=1)
    return D, I

def compute_direction_similarity(X, D, k_sparse=None, verbose=False):
    """
    Compute direction similarity matrix sim in [0,1].
    If k_sparse is provided, compute only kNN-sparse similarities for efficiency.
    verbose: print summary stats (not full matrix) with flush=True.
    """
    n = X.shape[0]
    sim = np.zeros((n, n), dtype=float)

    if k_sparse is None:
        if verbose:
            print(f'compute_direction_similarity: dense version n={n}', flush=True)
        for i in range(n):
            vecs = X - X[i]  # shape (n, d)
            den = np.linalg.norm(D[i]) * np.linalg.norm(vecs, axis=1)  # shape (n,)
            cos_i = np.zeros(n)
            nonzero = den > 1e-8
            if np.any(nonzero):
                # safer, clearer dot product
                cos_i[nonzero] = vecs[nonzero].dot(D[i]) / den[nonzero]
            cos_i = np.clip(cos_i, -1.0, 1.0)
            sim_i = np.maximum(0.0, cos_i)
            sim[i, :] = sim_i
        sim = 0.5 * (sim + sim.T)
        if verbose:
            print(f'dense sim done shape={sim.shape} min={sim.min():.4f} max={sim.max():.4f} mean={sim.mean():.4f}', flush=True)
    else:
        if verbose:
            print(f'compute_direction_similarity: sparse k={k_sparse} n={n}', flush=True)
        nbrs = NearestNeighbors(n_neighbors=min(k_sparse, n-1)).fit(X)
        _, indices = nbrs.kneighbors(X)
        for i in range(n):
            neigh = indices[i]  # indices of neighbors
            vecs = X[neigh] - X[i]  # (k, d)
            den = np.linalg.norm(D[i]) * np.linalg.norm(vecs, axis=1)
            cos_vals = np.zeros(neigh.shape[0])
            nz = den > 1e-8
            if np.any(nz):
                cos_vals[nz] = vecs[nz].dot(D[i]) / den[nz]
            cos_vals = np.clip(cos_vals, -1.0, 1.0)
            sim_vals = np.maximum(0.0, cos_vals)
            sim[i, neigh] = sim_vals
        sim = 0.5 * (sim + sim.T)
        if verbose:
            nzcount = np.count_nonzero(sim)
            print(f'sparse sim done nonzero={nzcount} density={nzcount/(n*n):.6f}', flush=True)

    return sim

def adjust_euclidean_with_direction(EuclideanMatrix, sim_dir, gamma=1.0, mode='div'):
    """
    Adjust euclidean distances by direction similarity.
    mode:
      - 'div': d' = d / (1 + gamma * sim)
      - 'exp': d' = d * exp(-gamma * sim)
    """
    if mode == 'div':
        denom = 1.0 + gamma * sim_dir
        Dprime = EuclideanMatrix / denom
        np.fill_diagonal(Dprime, 0.0)
        return Dprime
    else:
        Dprime = EuclideanMatrix * np.exp(-gamma * sim_dir)
        np.fill_diagonal(Dprime, 0.0)
        return Dprime

def run_rfkmeans(dataset_name, dataSetClass):
    """
    Main entrypoint called by scheduler. Same input/output format as other run_* functions.
    Returns: ("RFKMeans", dataset_name, list(average_estimate_result))
    """
    # config hyperparams (你可在此处调整超参或更改为从配置文件读取)
    k_dir = 10         # 计算方向向量的邻域
    gamma = 1.0        # 方向注入强度
    dir_mode = 'div'   # 'div' or 'exp'
    tau = 1.0          # distance temperature for softmax
    beta = 3.0         # direction weight in score
    m = 2.0            # fuzzy exponent for weighted medoid update
    max_iter = 200

    folder_path = './results/RFKMeans'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    filepath = './Dataset/' + dataSetClass + '/' + dataset_name + '.csv'
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    X_scaled = StandardScaler().fit_transform(X)

    # compute raw Euclidean distance
    EuclideanMatrix = cdist(X_scaled, X_scaled, 'euclidean')
    # get initial centroids from class file (保持与原来一致)
    K, centroIDs = getInitialCentroidsFromClasses(filepath)
    # compute direction vectors and similarity
    D, I = compute_direction_vectors(X_scaled, k=k_dir)
    
    # 若数据量较大，可以把 k_sparse 设置为较小值来稀疏计算 sim_dir
    sim_dir = compute_direction_similarity(X_scaled, D, k_sparse=None)
    
    # adjust Euclidean by direction similarity
    Euclid_dir = adjust_euclidean_with_direction(EuclideanMatrix, sim_dir, gamma=gamma, mode=dir_mode)
    print(Euclid_dir)
    # convert adjusted Euclidean to RMatrix via传递闭包（你已有函数）
    RelationMatrix = convertEu2R(Euclid_dir)

    # -------- RFKMeans iterative process (模糊隶属 + 加权 medoid 更新) --------
    # 初始化centroids (处理NaN)
    centroids = centroIDs.copy().astype(int)
    for i in range(len(centroids)):
        if np.isnan(centroids[i]):
            centroids[i] = np.random.randint(0, X_scaled.shape[0])
    labels = np.zeros(n, dtype=int)

    Centroid_history = []
    Cent_k_sortlist = []
    t = 0

    start_time_pro = datetime.now()
    for iteration in range(max_iter):
        start_time = datetime.now()
        # RMatrix 到当前centroid的距离 d_ic
        d_ic = RelationMatrix[:, centroids]  # n x K

        # direction score s_r (映射到 [0,1])
        centers_coords = X_scaled[centroids]
        s_r = np.zeros((n, K))
        D_norm = np.linalg.norm(D, axis=1)
        for kk in range(K):
            vecs_to_center = centers_coords[kk] - X_scaled
            den = D_norm * np.linalg.norm(vecs_to_center, axis=1)
            cosv = np.zeros(n)
            nonzero = den > 1e-8
            if np.any(nonzero):
                cosv[nonzero] = np.einsum('ij,ij->i', D[nonzero], vecs_to_center[nonzero]) / den[nonzero]
            cosv = np.clip(cosv, -1.0, 1.0)
            s_r[:, kk] = 0.5 * (1.0 + cosv)

        # compute scores and softmax -> mu
        scores = - (d_ic**2) / max(tau, 1e-8) + beta * s_r
        scores = np.clip(scores, -1e3, 1e3)
        maxs = np.max(scores, axis=1, keepdims=True)
        exps = np.exp(scores - maxs)
        mu = exps / np.sum(exps, axis=1, keepdims=True)

        # collect current freq values (兼容你原来逻辑)
        current_freq_values = [np.nan] * K
        for cent in range(K):
            select_k = np.where(np.argmax(mu, axis=1) == cent)[0]
            if select_k.size == 0:
                continue
            rel_vals = RelationMatrix[select_k, centroids[cent]]
            try:
                mode_val = stats.mode(rel_vals, keepdims=True).mode[0]
            except Exception:
                mode_val = np.nan
            current_freq_values[cent] = mode_val

        # 更新centroids：加权-medoid（候选集为簇高隶属点）
        new_centroids = centroids.copy()
        for kk in range(K):
            weights = mu[:, kk] ** m
            if np.sum(weights) < 1e-8:
                continue
            threshold_val = np.percentile(mu[:, kk], 50)
            candidates = np.where(mu[:, kk] >= threshold_val)[0]
            if candidates.size == 0:
                candidates = np.arange(n)
            best_cost = np.inf
            best_j = new_centroids[kk]
            for j in candidates:
                cost = np.sum(weights * RelationMatrix[:, j])
                if cost < best_cost:
                    best_cost = cost
                    best_j = int(j)
            new_centroids[kk] = best_j

        # 保存历史
        Centroid_history.append(new_centroids.copy())
        Cent_k_sortlist.append(current_freq_values.copy())

        if np.array_equal(new_centroids, centroids):
            t += 1
        else:
            t = 0
        centroids = new_centroids
        labels = np.argmax(mu, axis=1).astype(int)

        # 当质心连续10次不变则终止（与你原RKMeans一致）
        if t >= 10:
            break

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds() if 'start_time' in locals() else 0
    duration_pro = (end_time - start_time_pro).total_seconds()

    # 最后调用你已有的修正函数（保持行为一致）
    # 注意 identify_outliers_easy 期望 RMatrix[:, centroids] 之类输入，保持兼容
    labels = identify_outliers_easy(RelationMatrix[:, centroids], labels, EuclideanMatrix, centroids, rectification='')
    labels = correct_density_discrepancy(X_scaled, labels, RelationMatrix, RelationMatrix[:, centroids], centroids, rectification='')

    # 评估与保存（与 run_rkmeans 格式保持一致）
    estimate_result = cluster_estimate(Y, labels)
    ACC = clustering_accuracy(Y, labels, cluster_num)
    print_estimate_result = [n, cluster_num, ACC, duration, duration_pro] + estimate_result

    # 保存标签（与 RKMeans 保持一致路径格式）
    file_path = os.path.join(folder_path, f'RFKMeans_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(labels, columns=['label']).to_csv(file_path, index_label='index')

    # 汇总并保存平均结果（仿照 run_rkmeans）
    RKmeans_Experiment_result = pd.DataFrame()
    RKmeans_Experiment_result[dataset_name] = print_estimate_result
    RKmeans_Experiment_result.index = ['#sample','#class','ACC','Duration','Duration_pro','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    RKmeans_Experiment_result.T.to_csv('./'+folder_path+f'/RFKMeans_{dataSetClass}_result_average.csv')

    # 可视化（使用你现有 plotScatter）
    plotScatter("RFKMeans", dataset_name, pd.DataFrame(X_scaled), labels, cluster_num, dataSetClass)
    return ("RFKMeans", dataset_name, list(print_estimate_result))
