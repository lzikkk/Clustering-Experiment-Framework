# clustering/hiacsp.py
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Converted from original script (knn-means / HIACSP KNN version).
Main entry: run_hiacsp(dataset_name, dataSetClass, K=20, D_iter=5, T=1.0, p=4, visualization=True, verbose=False)
Returns: ("HIACSP", dataset_name, metrics_list) — compatible with save_metrics_to_csv_single.
Saves labels to ./results/HIACSP/ and result summary CSV.
"""

import os
import time
import warnings
from datetime import datetime

import numpy as np
from sklearn.neighbors import KDTree

from sklearn.cluster import KMeans, AgglomerativeClustering,DBSCAN
from sklearn.preprocessing import StandardScaler

# project utils (assumed available in your repo)
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter

# optional original helpers (may not exist in your repo)
try:
    from tools.HIACSP_tools.DPC import DPC
    from tools.HIACSP_tools.evaluate import calculate_metric
    from tools.HIACSP_tools.visualization import plotCluster
    _HAS_ORIG_UTILS = True
except Exception:
    DPC = None
    calculate_metric = None
    plotCluster = None
    _HAS_ORIG_UTILS = False
warnings.filterwarnings('ignore')


class HIACSP:
    """
    Ported HIACSP class based on the knn-version script you provided.
    """

    def __init__(self, X, Y=None, K=20, p=4, D_iter=5, T=1.0, visualization=True, verbose=True):
        self.K = int(K)
        self.p = p
        self.D_iter = int(D_iter)
        self.T = float(T)
        self.visualization = bool(visualization)
        self.verbose = bool(verbose)

        self.ori_data = X.copy()
        self.res_data = X.copy()
        self.label = Y.copy() if Y is not None else None
        self.Number = int(self.ori_data.shape[0])
        self.Dim = int(self.ori_data.shape[1])

        # precompute KDTree and density estimate as in original
        self.tree = KDTree(self.res_data)
        knn_euclidean_dis, _ = self.tree.query(self.res_data, max(self.K + 1, round(self.Number * 0.015) + 1))
        idx_radius = min(knn_euclidean_dis.shape[1] - 1, max(0, round(self.Number * 0.015)))
        area = float(np.mean(knn_euclidean_dis[:, idx_radius]))
        try:
            self.ori_density = self.tree.query_radius(self.res_data, area, count_only=True)
        except Exception:
            # fallback if sklearn older version
            inds = self.tree.query_radius(self.res_data, area)
            self.ori_density = np.array([len(a) for a in inds])

        # placeholders as original script used
        self.knn_graph = None
        self.knn_euclidean_dis = None
        self.knn_weight_graph = None
        self.knn = None
        self.influence_vec = None
        self.influence_norm = None
        self.co_neighbor = np.zeros((self.Number, self.K), dtype=int)
        self.mutual_neighbor = np.zeros((self.Number, self.K), dtype=int)
        self.over_influence_mean = []

    def generate_knn_graph(self):
        self.tree = KDTree(self.res_data)
        knn_euclidean_dis, knn_graph = self.tree.query(self.res_data, max(self.K + 1, round(self.Number * 0.015) + 1))
        # return neighbors excluding self
        return knn_graph[:, 1:], knn_euclidean_dis[:, 1:]

    def calculate_weight4graph(self):
        # compute co-neighbor ratio and mutual neighbor
        self.mutual_neighbor.fill(0)
        self.co_neighbor.fill(0)
        for item in range(self.Number):
            item_nn = self.knn_graph[item, :self.K]
            for idx, neighbor in enumerate(item_nn):
                neighbor_nn = self.knn_graph[neighbor, :self.K]
                neighbor_map = {}
                for i in range(self.K):
                    neighbor_map[item_nn[i]] = neighbor_map.get(item_nn[i], 0) + 1
                    neighbor_map[neighbor_nn[i]] = neighbor_map.get(neighbor_nn[i], 0) + 1
                vals = np.array(list(neighbor_map.values()))
                tmp_count = np.sum(vals > 1)
                denom = (2 * self.K - tmp_count) if (2 * self.K - tmp_count) != 0 else 1
                self.co_neighbor[item, idx] = tmp_count / denom
                if neighbor_map.get(item, 0) == 1 and neighbor_map.get(neighbor, 0) == 1:
                    self.mutual_neighbor[item, idx] = 1

        knn_weight_graph = np.zeros((self.Number, self.K), dtype=float)
        for item in range(self.Number):
            for idx in range(self.K):
                if self.mutual_neighbor[item, idx] == 0:
                    continue
                denom = (self.co_neighbor[item, idx] + 0.5) if (self.co_neighbor[item, idx] + 0.5) != 0 else 1e-8
                knn_weight_graph[item, idx] = self.knn_euclidean_dis[item, idx] / denom

        knn_weight_graph = np.power(knn_weight_graph, self.p)
        return knn_weight_graph

    def find_knn_by_graph(self):
        # Dijkstra-like per node (same as original)
        knn = -1 * np.ones((self.Number, self.K), dtype=int)
        for item in range(self.Number):
            mark = np.zeros((self.Number,), dtype=int)
            distances = {node: self.knn_weight_graph[item, t] for t, node in enumerate(self.knn_graph[item, :self.K])}
            distances[item] = 0.0
            mark[item] = 1
            count = 0
            while count < self.K:
                mini = np.inf
                node = -1
                for key, val in distances.items():
                    if mini > val and mark[key] == 0:
                        mini = val
                        node = key
                if node == -1:
                    break
                mark[node] = 1
                knn[item, count] = node
                count += 1
                for i, adj_node in enumerate(self.knn_graph[node, :self.K]):
                    if mark[adj_node] == 0:
                        dis = self.knn_weight_graph[node, i] + distances[node]
                        if distances.get(adj_node) is None:
                            distances[adj_node] = dis
                        elif distances[adj_node] > dis:
                            distances[adj_node] = dis
        return knn

    def calculate_influence(self):
        influence_vec = np.zeros((self.Number, self.Dim), dtype=float)
        for item in range(self.Number):
            j = 0
            while j < self.K and self.knn[item, j] != -1:
                vec = self.res_data[self.knn[item, j]] - self.res_data[item]
                vec_norm = np.linalg.norm(vec)
                if vec_norm == 0:
                    j += 1
                    continue
                unit_vec = vec / vec_norm
                influence_vec[item] += unit_vec
                j += 1
            influence_vec[item] /= max(1, self.K)
        influence_norm = np.linalg.norm(influence_vec, axis=1)
        return influence_vec, influence_norm

    def shrink(self, T=None):
        if T is None:
            T = self.T
        self.knn_graph, self.knn_euclidean_dis = self.generate_knn_graph()
        # for KNN-version, we set knn = knn_graph directly (no graph reweighting)
        self.knn = self.knn_graph.copy()
        self.influence_vec, self.influence_norm = self.calculate_influence()
        self.influence_norm = self.influence_norm.reshape(-1,)
        self.over_influence_mean = []

        idx_radius = max(0, round(self.Number * 0.015) - 1)
        if idx_radius >= self.knn_euclidean_dis.shape[1]:
            idx_radius = self.knn_euclidean_dis.shape[1] - 1
        area = float(np.mean(self.knn_euclidean_dis[:, idx_radius]))
        try:
            self.density = self.tree.query_radius(self.res_data, area, count_only=True)
        except Exception:
            inds = self.tree.query_radius(self.res_data, area)
            self.density = np.array([len(a) for a in inds])

        density_safe = np.maximum(self.density, 1)
        self.influence_norm = self.influence_norm / density_safe
        threshold = np.mean(self.influence_norm)

        beta_arr = self.res_data.copy()
        for i in range(self.Number):
            if self.influence_norm[i] <= threshold:
                continue
            self.over_influence_mean.append(i)
            displacement = np.zeros(self.res_data.shape[1], dtype=np.float32)
            max_dis = 0.0
            j = 0
            while j < self.K and self.knn[i, j] != -1:
                dis_2 = np.sum(np.square(self.res_data[self.knn[i, j]] - self.res_data[i]))
                if dis_2 == 0:
                    j += 1
                    continue
                ff = (self.res_data[self.knn[i, j]] - self.res_data[i])
                displacement += ff / np.linalg.norm(ff)
                if max_dis < np.sqrt(dis_2):
                    max_dis = np.sqrt(dis_2)
                j += 1
            tmp_dis = np.linalg.norm(displacement)
            if tmp_dis != 0:
                displacement = displacement * max_dis / tmp_dis
            beta_arr[i] = self.res_data[i] + displacement * T

        if self.visualization and _HAS_ORIG_UTILS and plotCluster is not None:
            
            try:
                plotCluster(self.res_data, self.label, 'test', './', self.over_influence_mean)

            except Exception:
                pass

        self.res_data = beta_arr.copy()
        self.tree = KDTree(self.res_data)  # update tree for next iter
        return self.res_data


def run_hiacsp(dataset_name, dataSetClass, K=20, D_iter=3, T=1.0, p=4, visualization=True, verbose=False):
    """
    Entrypoint for task_scheduler compatibility.
    Returns: ("HIACSP", dataset_name, print_estimate_result_list)
    Saves labels CSV to ./results/HIACSP/.
    """
    folder_path = './results/HIACSP'
    os.makedirs(folder_path, exist_ok=True)

    # Load data using shared loader (X np.array, Y labels, n, d, cluster_num)
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    # Normalize / scale similarly to original script (original normalized to [0,1]); here we scale to zero mean unit var
    X_scaled = StandardScaler().fit_transform(X)

    # instantiate core
    core = HIACSP(X_scaled, Y, K=K, p=p, D_iter=D_iter, T=T, visualization=visualization, verbose=verbose)
    print(core)
    start_time = time.time()
    # iterative shrink + intermediate evaluations (closest to original script)
    for i in range(D_iter):
        t0 = time.time()
        res = core.shrink(T=T)
        t1 = time.time()
        if verbose:
            print(f"[HIACSP] iter {i+1}/{D_iter} shrink time {t1-t0:.3f}s")
        if visualization and not _HAS_ORIG_UTILS:
            # fallback plotting: use project's plotScatter on 2D datasets
            
            try:
                if res.shape[1] >= 2:
                    plotScatter("HIACSP_iter", dataset_name, res if isinstance(res, np.ndarray) else np.array(res), np.zeros(n, dtype=int), cluster_num, dataSetClass)
            except Exception:
                pass

        # optionally you could run intermediate clusterings as in original - omitted to keep run fast

    # final clustering: use KMeans on transformed data as original script did
    try:
        #final_labels = DBSCAN(core.res_data,eps=0.1,min_samples=3).labels_
        final_labels = KMeans(n_clusters=cluster_num, random_state=0).fit_predict(core.res_data)
    except Exception:
        final_labels = np.zeros(n, dtype=int)

    end_time = time.time()
    duration = end_time - start_time

    # evaluation and save (consistent with other run_* functions)
    estimate_result = cluster_estimate(Y, final_labels)
    ACC = clustering_accuracy(Y, final_labels, cluster_num)
    print_estimate_result = [n, cluster_num, ACC, duration] + estimate_result

    # save labels and result CSV
    import pandas as pd
    pd.DataFrame(final_labels, columns=['label']).to_csv(os.path.join(folder_path, f'HIACSP_{dataSetClass}_{dataset_name}.csv'), index_label='index')
    res_df = pd.DataFrame({dataset_name: print_estimate_result})
    res_df.index = ['#sample','#class','ACC','Duration','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    res_df.T.to_csv(os.path.join(folder_path, f'HIACSP_{dataSetClass}_result_average.csv'))
    plotScatter("HIACSP", dataset_name, X, final_labels, cluster_num, dataSetClass)

    return ("HIACSP", dataset_name, list(print_estimate_result))
'''

"""
Converted from original script (knn-means / HIACSP KNN version).
Main entry: run_hiacsp(dataset_name, dataSetClass, K=20, D_iter=5, T=1.0, p=4, visualization=True, verbose=False)
Returns: ("HIACSP", dataset_name, metrics_list) — compatible with save_metrics_to_csv_single.
Saves labels to ./results/HIACSP/ and result summary CSV.
Saves plots to ./hiacsp_result/ (二维数据直接绘图，不依赖plotScatter)
"""

import os
import time
import warnings
from datetime import datetime

import numpy as np
from sklearn.neighbors import KDTree
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
# 新增：导入matplotlib用于绘图
import matplotlib.pyplot as plt

# project utils (assumed available in your repo)
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy

# optional original helpers (may not exist in your repo)
try:
    from tools.HIACSP_tools.DPC import DPC
    from tools.HIACSP_tools.evaluate import calculate_metric
    from tools.HIACSP_tools.visualization import plotCluster
    _HAS_ORIG_UTILS = True
except Exception:
    DPC = None
    calculate_metric = None
    plotCluster = None
    _HAS_ORIG_UTILS = False
warnings.filterwarnings('ignore')

# 新增：创建绘图保存目录（当前运行目录下的hiacsp_result）
PLOT_DIR = './hiacsp_result'
os.makedirs(PLOT_DIR, exist_ok=True)


class HIACSP:
    """
    Ported HIACSP class based on the knn-version script you provided.
    """

    def __init__(self, X, Y=None, K=20, p=4, D_iter=5, T=1.0, visualization=True, verbose=True):
        self.K = int(K)
        self.p = p
        self.D_iter = int(D_iter)
        self.T = float(T)
        self.visualization = bool(visualization)
        self.verbose = bool(verbose)

        self.ori_data = X.copy()
        self.res_data = X.copy()
        self.label = Y.copy() if Y is not None else None
        self.Number = int(self.ori_data.shape[0])
        self.Dim = int(self.ori_data.shape[1])
        # 新增：记录当前迭代次数（用于绘图命名）
        self.current_iter = 0

        # precompute KDTree and density estimate as in original
        self.tree = KDTree(self.res_data)
        knn_euclidean_dis, _ = self.tree.query(self.res_data, max(self.K + 1, round(self.Number * 0.015) + 1))
        idx_radius = min(knn_euclidean_dis.shape[1] - 1, max(0, round(self.Number * 0.015)))
        area = float(np.mean(knn_euclidean_dis[:, idx_radius]))
        try:
            self.ori_density = self.tree.query_radius(self.res_data, area, count_only=True)
        except Exception:
            # fallback if sklearn older version
            inds = self.tree.query_radius(self.res_data, area)
            self.ori_density = np.array([len(a) for a in inds])

        # placeholders as original script used
        self.knn_graph = None
        self.knn_euclidean_dis = None
        self.knn_weight_graph = None
        self.knn = None
        self.influence_vec = None
        self.influence_norm = None
        self.co_neighbor = np.zeros((self.Number, self.K), dtype=int)
        self.mutual_neighbor = np.zeros((self.Number, self.K), dtype=int)
        self.over_influence_mean = []

    # 新增：让print(core)更直观
    def __repr__(self):
        return f"HIACSP(样本数={self.Number}, 维度={self.Dim}, K={self.K}, 迭代次数={self.D_iter}, T={self.T})"

    def generate_knn_graph(self):
        self.tree = KDTree(self.res_data)
        knn_euclidean_dis, knn_graph = self.tree.query(self.res_data, max(self.K + 1, round(self.Number * 0.015) + 1))
        # return neighbors excluding self
        return knn_graph[:, 1:], knn_euclidean_dis[:, 1:]

    def calculate_weight4graph(self):
        # compute co-neighbor ratio and mutual neighbor
        self.mutual_neighbor.fill(0)
        self.co_neighbor.fill(0)
        for item in range(self.Number):
            item_nn = self.knn_graph[item, :self.K]
            for idx, neighbor in enumerate(item_nn):
                neighbor_nn = self.knn_graph[neighbor, :self.K]
                neighbor_map = {}
                for i in range(self.K):
                    neighbor_map[item_nn[i]] = neighbor_map.get(item_nn[i], 0) + 1
                    neighbor_map[neighbor_nn[i]] = neighbor_map.get(neighbor_nn[i], 0) + 1
                vals = np.array(list(neighbor_map.values()))
                tmp_count = np.sum(vals > 1)
                denom = (2 * self.K - tmp_count) if (2 * self.K - tmp_count) != 0 else 1
                self.co_neighbor[item, idx] = tmp_count / denom
                if neighbor_map.get(item, 0) == 1 and neighbor_map.get(neighbor, 0) == 1:
                    self.mutual_neighbor[item, idx] = 1

        knn_weight_graph = np.zeros((self.Number, self.K), dtype=float)
        for item in range(self.Number):
            for idx in range(self.K):
                if self.mutual_neighbor[item, idx] == 0:
                    continue
                denom = (self.co_neighbor[item, idx] + 0.5) if (self.co_neighbor[item, idx] + 0.5) != 0 else 1e-8
                knn_weight_graph[item, idx] = self.knn_euclidean_dis[item, idx] / denom

        knn_weight_graph = np.power(knn_weight_graph, self.p)
        return knn_weight_graph

    def find_knn_by_graph(self):
        # Dijkstra-like per node (same as original)
        knn = -1 * np.ones((self.Number, self.K), dtype=int)
        for item in range(self.Number):
            mark = np.zeros((self.Number,), dtype=int)
            distances = {node: self.knn_weight_graph[item, t] for t, node in enumerate(self.knn_graph[item, :self.K])}
            distances[item] = 0.0
            mark[item] = 1
            count = 0
            while count < self.K:
                mini = np.inf
                node = -1
                for key, val in distances.items():
                    if mini > val and mark[key] == 0:
                        mini = val
                        node = key
                if node == -1:
                    break
                mark[node] = 1
                knn[item, count] = node
                count += 1
                for i, adj_node in enumerate(self.knn_graph[node, :self.K]):
                    if mark[adj_node] == 0:
                        dis = self.knn_weight_graph[node, i] + distances[node]
                        if distances.get(adj_node) is None:
                            distances[adj_node] = dis
                        elif distances[adj_node] > dis:
                            distances[adj_node] = dis
        return knn

    def calculate_influence(self):
        influence_vec = np.zeros((self.Number, self.Dim), dtype=float)
        for item in range(self.Number):
            j = 0
            while j < self.K and self.knn[item, j] != -1:
                vec = self.res_data[self.knn[item, j]] - self.res_data[item]
                vec_norm = np.linalg.norm(vec)
                if vec_norm == 0:
                    j += 1
                    continue
                unit_vec = vec / vec_norm
                influence_vec[item] += unit_vec
                j += 1
            influence_vec[item] /= max(1, self.K)
        influence_norm = np.linalg.norm(influence_vec, axis=1)
        return influence_vec, influence_norm

    def shrink(self, T=None):
        if T is None:
            T = self.T
        self.knn_graph, self.knn_euclidean_dis = self.generate_knn_graph()
        # for KNN-version, we set knn = knn_graph directly (no graph reweighting)
        self.knn = self.knn_graph.copy()
        self.influence_vec, self.influence_norm = self.calculate_influence()
        self.influence_norm = self.influence_norm.reshape(-1,)
        self.over_influence_mean = []

        idx_radius = max(0, round(self.Number * 0.015) - 1)
        if idx_radius >= self.knn_euclidean_dis.shape[1]:
            idx_radius = self.knn_euclidean_dis.shape[1] - 1
        area = float(np.mean(self.knn_euclidean_dis[:, idx_radius]))
        try:
            self.density = self.tree.query_radius(self.res_data, area, count_only=True)
        except Exception:
            inds = self.tree.query_radius(self.res_data, area)
            self.density = np.array([len(a) for a in inds])

        density_safe = np.maximum(self.density, 1)
        self.influence_norm = self.influence_norm / density_safe
        threshold = np.mean(self.influence_norm)

        beta_arr = self.res_data.copy()
        for i in range(self.Number):
            if self.influence_norm[i] <= threshold:
                continue
            self.over_influence_mean.append(i)
            displacement = np.zeros(self.res_data.shape[1], dtype=np.float32)
            max_dis = 0.0
            j = 0
            while j < self.K and self.knn[i, j] != -1:
                dis_2 = np.sum(np.square(self.res_data[self.knn[i, j]] - self.res_data[i]))
                if dis_2 == 0:
                    j += 1
                    continue
                ff = (self.res_data[self.knn[i, j]] - self.res_data[i])
                displacement += ff / np.linalg.norm(ff)
                if max_dis < np.sqrt(dis_2):
                    max_dis = np.sqrt(dis_2)
                j += 1
            tmp_dis = np.linalg.norm(displacement)
            if tmp_dis != 0:
                displacement = displacement * max_dis / tmp_dis
            beta_arr[i] = self.res_data[i] + displacement * T

        # 原有plotCluster逻辑保留（可选）
        if self.visualization and _HAS_ORIG_UTILS and plotCluster is not None:
            try:
                plotCluster(self.res_data, self.label, 'test', './', self.over_influence_mean)
            except Exception:
                pass

        # 新增：迭代过程绘图（保存到hiacsp_result）
        if self.visualization and self.Dim == 2:  # 只对二维数据绘图
            try:
                plt.figure(figsize=(8, 6))
                # 用真实标签着色（无真实标签则用全1标签）
                plot_labels = self.label if self.label is not None else np.ones(self.Number, dtype=int)
                # 绘制所有点
                scatter = plt.scatter(
                    beta_arr[:, 0], beta_arr[:, 1], 
                    c=plot_labels, cmap='tab10', alpha=0.7, s=30
                )
                # 突出显示"过度影响点"（红色边框）
                if self.over_influence_mean:
                    over_points = beta_arr[self.over_influence_mean]
                    over_labels = plot_labels[self.over_influence_mean]
                    plt.scatter(
                        over_points[:, 0], over_points[:, 1], 
                        c=over_labels, cmap='tab10', alpha=0.9, s=50, 
                        edgecolors='red', linewidths=1.5
                    )
                # 图表美化
                plt.title(f'HIACSP_迭代{self.current_iter}_优化后数据', fontsize=12)
                plt.xlabel('特征1', fontsize=10)
                plt.ylabel('特征2', fontsize=10)
                plt.grid(alpha=0.3)
                plt.legend(*scatter.legend_elements(), title="聚类标签")
                # 保存图片（路径：./hiacsp_result/迭代x_数据集_优化后.png）
                save_path = os.path.join(
                    PLOT_DIR, 
                    f'迭代{self.current_iter}_优化后数据.png'
                )
                plt.tight_layout()
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()  # 关闭图避免内存占用
                if self.verbose:
                    print(f"[绘图成功] 迭代{self.current_iter}结果已保存至：{save_path}")
            except Exception as e:
                if self.verbose:
                    print(f"[绘图警告] 迭代{self.current_iter}绘图失败：{str(e)}")

        self.res_data = beta_arr.copy()
        self.tree = KDTree(self.res_data)  # update tree for next iter
        return self.res_data


def run_hiacsp(dataset_name, dataSetClass, K=20, D_iter=5, T=1.0, p=4, visualization=True, verbose=False):
    """
    Entrypoint for task_scheduler compatibility.
    Returns: ("HIACSP", dataset_name, print_estimate_result_list)
    Saves labels to ./results/HIACSP/.
    Saves plots to ./hiacsp_result/.
    """
    # 结果保存目录（原有逻辑保留）
    folder_path = './results/HIACSP'
    os.makedirs(folder_path, exist_ok=True)

    # 加载数据
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    X_scaled = StandardScaler().fit_transform(X)

    # 初始化HIACSP核心对象
    core = HIACSP(X_scaled, Y, K=K, p=p, D_iter=D_iter, T=T, visualization=visualization, verbose=verbose)
    print(core)  # 现在会输出直观信息

    start_time = time.time()
    # 迭代优化（更新当前迭代次数）
    for i in range(D_iter):
        t0 = time.time()
        core.current_iter = i + 1  # 关键：更新迭代次数（用于绘图命名）
        res = core.shrink(T=T)
        t1 = time.time()
        if verbose:
            print(f"[HIACSP] iter {i+1}/{D_iter} shrink time {t1-t0:.3f}s")

        # 移除原有plotScatter逻辑（已替换为自定义绘图）

    # 最终聚类
    try:
        final_labels = KMeans(n_clusters=cluster_num, random_state=0).fit_predict(core.res_data)
    except Exception:
        final_labels = np.zeros(n, dtype=int)

    end_time = time.time()
    duration = end_time - start_time

    # 评估指标（原有逻辑保留）
    estimate_result = cluster_estimate(Y, final_labels)
    ACC = clustering_accuracy(Y, final_labels, cluster_num)
    print_estimate_result = [n, cluster_num, ACC, duration] + estimate_result

    # 保存标签和指标CSV（原有逻辑保留）
    import pandas as pd
    pd.DataFrame(final_labels, columns=['label']).to_csv(
        os.path.join(folder_path, f'HIACSP_{dataSetClass}_{dataset_name}.csv'), 
        index_label='index'
    )
    res_df = pd.DataFrame({dataset_name: print_estimate_result})
    res_df.index = ['#sample','#class','ACC','Duration','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    res_df.T.to_csv(os.path.join(folder_path, f'HIACSP_{dataSetClass}_result_average.csv'))

    # 新增：最终结果对比绘图（保存到hiacsp_result）
    if visualization and d == 2:  # 只对二维数据绘图
        try:
            # 创建2x2子图：原始数据+真实标签、原始数据+预测标签、优化数据+真实标签、优化数据+预测标签
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            axes = axes.flatten()

            # 1. 原始标准化数据 + 真实标签
            if Y is not None:
                axes[0].scatter(X_scaled[:, 0], X_scaled[:, 1], c=Y, cmap='tab10', alpha=0.7, s=30)
                axes[0].set_title('原始数据 + 真实标签', fontsize=11)
            else:
                axes[0].scatter(X_scaled[:, 0], X_scaled[:, 1], c='gray', alpha=0.7, s=30)
                axes[0].set_title('原始数据（无真实标签）', fontsize=11)
            axes[0].set_xlabel('特征1')
            axes[0].set_ylabel('特征2')
            axes[0].grid(alpha=0.3)

            # 2. 原始标准化数据 + 预测标签
            scatter2 = axes[1].scatter(X_scaled[:, 0], X_scaled[:, 1], c=final_labels, cmap='tab10', alpha=0.7, s=30)
            axes[1].set_title('原始数据 + 聚类结果', fontsize=11)
            axes[1].set_xlabel('特征1')
            axes[1].set_ylabel('特征2')
            axes[1].grid(alpha=0.3)
            axes[1].legend(*scatter2.legend_elements(), title="聚类标签", loc='upper right')

            # 3. 优化后数据 + 真实标签
            if Y is not None:
                scatter3 = axes[2].scatter(core.res_data[:, 0], core.res_data[:, 1], c=Y, cmap='tab10', alpha=0.7, s=30)
                axes[2].set_title('优化后数据 + 真实标签', fontsize=11)
                axes[2].legend(*scatter3.legend_elements(), title="真实标签", loc='upper right')
            else:
                axes[2].scatter(core.res_data[:, 0], core.res_data[:, 1], c='gray', alpha=0.7, s=30)
                axes[2].set_title('优化后数据（无真实标签）', fontsize=11)
            axes[2].set_xlabel('特征1')
            axes[2].set_ylabel('特征2')
            axes[2].grid(alpha=0.3)

            # 4. 优化后数据 + 预测标签
            scatter4 = axes[3].scatter(core.res_data[:, 0], core.res_data[:, 1], c=final_labels, cmap='tab10', alpha=0.7, s=30)
            axes[3].set_title(f'优化后数据 + 聚类结果（ACC={ACC:.3f}）', fontsize=11)
            axes[3].set_xlabel('特征1')
            axes[3].set_ylabel('特征2')
            axes[3].grid(alpha=0.3)
            axes[3].legend(*scatter4.legend_elements(), title="聚类标签", loc='upper right')

            # 整体标题和保存
            fig.suptitle(f'HIACSP_最终结果对比_{dataset_name}', fontsize=14)
            plt.tight_layout()
            save_path = os.path.join(PLOT_DIR, f'最终结果对比_{dataset_name}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            if verbose:
                print(f"[绘图成功] 最终结果对比已保存至：{save_path}")
        except Exception as e:
            if verbose:
                print(f"[绘图警告] 最终结果对比绘图失败：{str(e)}")

    return ("HIACSP", dataset_name, list(print_estimate_result))

'''


