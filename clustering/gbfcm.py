# -*- coding: utf-8 -*-
"""
GB-FCM: 基于粒球连通性的模糊 C 均值聚类算法
集成到 exp/clustering 模块，调用方式与其他算法一致
"""

from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
from datetime import datetime
import numpy as np
from scipy.spatial.distance import cdist
from collections import deque


class GranularBall:
    """粒球类：基于粒计算原理的数据覆盖结构"""

    def __init__(self, data, indices=None):
        self.data = np.array(data)
        self.size = len(self.data)
        self.center = np.mean(self.data, axis=0)
        self.radius = np.max(np.linalg.norm(self.data - self.center, axis=1)) if self.size > 0 else 0
        self.indices = indices

    def distance_to(self, point):
        return np.linalg.norm(point - self.center)

    def merge(self, other):
        merged_data = np.vstack([self.data, other.data])
        merged_indices = np.concatenate([self.indices, other.indices]) if self.indices is not None else None
        return GranularBall(merged_data, merged_indices)


class GB_FCM:
    """
    基于粒球连通性的聚类算法

    参数:
        data: 输入数据 (n_samples, n_features)
        n_clusters: 期望的聚类数
        k_neighbors: k-近邻数
        max_iter: FCM 最大迭代次数
        granularity_threshold: 粒球构建的距离阈值，auto_granularity 非 False 时被覆盖
        tol: 收敛阈值
        edge_type: 边构建方式 ('knn'/'mutual_knn'/'snn')
        snn_threshold: SNN 模式下共享邻居的最小数量
        auto_k: k_neighbors 自动调整模式 (False/'cluster_count'/'ari')
        auto_k_range: k 搜索范围 (k_min, k_max)
        true_labels: 真实标签 (auto_k='ari'或 auto_granularity='search_ari'时需要)
        auto_granularity: granularity_threshold 自适应模式
            - False: 使用固定 granularity_threshold
            - 'kdist': 基于 k 近邻距离统计自动估计
            - 'search_ari': 搜索最优阈值 (基于 ARI，需 true_labels)
            - 'search_cluster': 搜索最优阈值 (基于簇数量匹配)
        granularity_range: 搜索模式下阈值的上下界 (min_ratio, max_ratio)
            相对于 k 距离估计的倍率，默认 (0.5, 3.0)
        granularity_candidates: 搜索模式下的候选阈值数量
    """

    def __init__(self, data, n_clusters=2, k_neighbors=2, max_iter=100,
                 granularity_threshold=0.1, tol=1e-4,
                 edge_type='mutual_knn', snn_threshold=2,
                 auto_k=False, auto_k_range=(2, 20), true_labels=None,
                 auto_granularity=False, granularity_range=(0.5, 3.0),
                 granularity_candidates=15):
        self.data = np.array(data, dtype=np.float64)
        self.n_clusters = n_clusters
        self.k_neighbors = k_neighbors
        self.max_iter = max_iter
        self.tol = tol
        self.edge_type = edge_type
        self.snn_threshold = snn_threshold
        self.auto_k = auto_k
        self.auto_k_range = auto_k_range
        self.true_labels = true_labels
        self.auto_granularity = auto_granularity
        self.granularity_range = granularity_range
        self.granularity_candidates = granularity_candidates
        self.n_samples, self.n_features = self.data.shape

        if auto_granularity:
            self._auto_adjust_granularity(granularity_threshold)
        else:
            self.granularity_threshold = granularity_threshold
            self.granular_balls = self._build_granular_balls(self.granularity_threshold)
            self.n_balls = len(self.granular_balls)
            print(f"构建了 {self.n_balls} 个粒球 (threshold={self.granularity_threshold:.4f})")

            if auto_k:
                self._auto_adjust_k()
            else:
                self._run_clustering(self.k_neighbors)

        self.labels = self._map_labels_to_data()

    @staticmethod
    def _estimate_kdist_threshold(data, k=2):
        """
        基于 k 近邻距离统计估计粒球阈值
        计算每个点到其第 k 近邻的距离，取中位数作为阈值估计
        k=2 时相当于最近邻距离的中位数
        """
        dist_matrix = cdist(data, data)
        np.fill_diagonal(dist_matrix, np.inf)
        knn_dists = np.sort(dist_matrix, axis=1)[:, k - 1]
        return np.median(knn_dists)

    def _generate_granularity_candidates(self, base_threshold):
        """
        生成候选粒球阈值列表
        以 base_threshold 为中心，按倍率展开
        """
        min_ratio, max_ratio = self.granularity_range
        ratios = np.linspace(min_ratio, max_ratio, self.granularity_candidates)
        candidates = base_threshold * ratios
        return sorted(set(candidates))

    def _auto_adjust_granularity(self, fallback_threshold):
        """
        自适应调整 granularity_threshold
        """
        base_threshold = self._estimate_kdist_threshold(self.data, k=2)
        print(f"k 距离估计阈值：{base_threshold:.4f}")

        if self.auto_granularity == 'kdist':
            self.granularity_threshold = base_threshold
            self.granular_balls = self._build_granular_balls(self.granularity_threshold)
            self.n_balls = len(self.granular_balls)
            print(f"构建了 {self.n_balls} 个粒球 (threshold={self.granularity_threshold:.4f})")

            if self.auto_k:
                self._auto_adjust_k()
            else:
                self._run_clustering(self.k_neighbors)

        elif self.auto_granularity in ('search_ari', 'search_cluster'):
            self._search_best_granularity(base_threshold)

        else:
            raise ValueError(f"不支持的 auto_granularity 模式：{self.auto_granularity}")

    def _search_best_granularity(self, base_threshold):
        """
        搜索最优粒球阈值
        对每个候选阈值：构建粒球 → 聚类 → 评估
        """
        candidates = self._generate_granularity_candidates(base_threshold)
        use_ari = (self.auto_granularity == 'search_ari')

        if use_ari and self.true_labels is None:
            raise ValueError("auto_granularity='search_ari' 需要提供 true_labels")

        if use_ari:
            from sklearn.metrics import adjusted_rand_score

        best_threshold = base_threshold
        best_score = -1
        best_result = None
        search_results = []

        for threshold in candidates:
            balls = self._build_granular_balls(threshold)
            n_balls = len(balls)

            if n_balls < self.n_clusters:
                search_results.append((threshold, -1, n_balls, 0))
                continue

            centers = np.array([b.center for b in balls])

            if self.auto_k:
                k_result = self._search_best_k(balls, centers)
                k_used, ball_labels, n_found, adj = k_result
            else:
                k_used = min(self.k_neighbors, n_balls - 1)
                adj = self._build_adjacency(centers, k_used)
                ball_labels, n_found = self._find_connected_components(adj)

            data_labels = self._map_ball_labels_for_balls(balls, ball_labels)

            if use_ari:
                score = adjusted_rand_score(self.true_labels, data_labels)
            else:
                score = -abs(n_found - self.n_clusters)

            search_results.append((threshold, score, n_balls, n_found))
            print(f"  threshold={threshold:.4f}: 粒球数={n_balls}, "
                  f"连通分量={n_found}, {'ARI' if use_ari else 'score'}={score:.4f}")

            if score > best_score:
                best_score = score
                best_threshold = threshold
                best_result = (balls, n_balls, ball_labels, n_found, adj, k_used)

        if best_result is not None:
            self.granularity_threshold = best_threshold
            self.granular_balls = best_result[0]
            self.n_balls = best_result[1]
            self.ball_labels = best_result[2]
            self.n_found_clusters = best_result[3]
            self.adj_matrix = best_result[4]
            self.k_neighbors = best_result[5]
        else:
            self.granularity_threshold = base_threshold
            self.granular_balls = self._build_granular_balls(base_threshold)
            self.n_balls = len(self.granular_balls)
            self._run_clustering(self.k_neighbors)

        self.auto_granularity_results = search_results
        mode_str = 'ARI' if use_ari else 'cluster_count'
        print(f"自适应粒球阈值 ({mode_str}): 选择 threshold={self.granularity_threshold:.4f}, "
              f"粒球数={self.n_balls}, 连通分量={self.n_found_clusters}")

    def _search_best_k(self, balls, centers):
        """
        在给定粒球下搜索最优 k
        返回 (best_k, ball_labels, n_found, adj)
        """
        n_balls = len(balls)
        k_min, k_max = self.auto_k_range
        k_min = max(k_min, 1)
        k_max = min(k_max, n_balls - 1)

        if self.auto_k == 'cluster_count':
            for k in range(k_min, k_max + 1):
                adj = self._build_adjacency(centers, k)
                ball_labels, n_found = self._find_connected_components(adj)
                if n_found <= self.n_clusters:
                    return (k, ball_labels, n_found, adj)
            adj = self._build_adjacency(centers, k_max)
            ball_labels, n_found = self._find_connected_components(adj)
            return (k_max, ball_labels, n_found, adj)

        elif self.auto_k == 'ari':
            if self.true_labels is None:
                raise ValueError("auto_k='ari' 需要提供 true_labels")
            from sklearn.metrics import adjusted_rand_score

            best_k = k_min
            best_ari = -1
            best_labels = None
            best_n_found = None
            best_adj = None

            for k in range(k_min, k_max + 1):
                adj = self._build_adjacency(centers, k)
                ball_labels, n_found = self._find_connected_components(adj)
                data_labels = self._map_ball_labels_for_balls(balls, ball_labels)
                ari = adjusted_rand_score(self.true_labels, data_labels)

                if ari > best_ari:
                    best_ari = ari
                    best_k = k
                    best_labels = ball_labels
                    best_n_found = n_found
                    best_adj = adj

            return (best_k, best_labels, best_n_found, best_adj)

    def _build_granular_balls(self, threshold):
        """构建粒球集合，保存原始数据索引"""
        balls = []
        remaining_data = self.data.copy()
        data_indices = np.arange(self.n_samples)

        while len(remaining_data) > 0:
            seed = remaining_data[0]
            distances = np.linalg.norm(remaining_data - seed, axis=1)
            mask = distances < threshold
            ball_points = remaining_data[mask]
            ball_indices = data_indices[mask]

            if len(ball_points) > 0:
                balls.append(GranularBall(ball_points, ball_indices))
                remaining_data = remaining_data[~mask]
                data_indices = data_indices[~mask]
            else:
                balls.append(GranularBall(remaining_data[0:1], data_indices[0:1]))
                remaining_data = remaining_data[1:]
                data_indices = data_indices[1:]

        return balls

    def _build_adjacency(self, centers, k):
        """根据 edge_type 构建邻接矩阵"""
        if self.edge_type == 'knn':
            return self._build_adjacency_knn(centers, k)
        elif self.edge_type == 'mutual_knn':
            return self._build_adjacency_mutual_knn(centers, k)
        elif self.edge_type == 'snn':
            return self._build_adjacency_snn(centers, k, self.snn_threshold)
        else:
            raise ValueError(f"不支持的 edge_type: {self.edge_type}")

    def _build_adjacency_knn(self, centers, k):
        """标准 k 近邻邻接矩阵"""
        n = len(centers)
        dist_matrix = cdist(centers, centers)
        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            sorted_idx = np.argsort(dist_matrix[i])
            neighbors = sorted_idx[1:k + 1]
            for j in neighbors:
                adj[i, j] = adj[j, i] = True
        return adj

    def _build_adjacency_mutual_knn(self, centers, k):
        """
        互 k 近邻邻接矩阵
        仅当 i 在 j 的 k 近邻中且 j 在 i 的 k 近邻中时才连边
        """
        n = len(centers)
        dist_matrix = cdist(centers, centers)
        knn_set = [set() for _ in range(n)]
        for i in range(n):
            sorted_idx = np.argsort(dist_matrix[i])
            knn_set[i] = set(sorted_idx[1:k + 1].tolist())

        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in knn_set[i]:
                if i in knn_set[j]:
                    adj[i, j] = adj[j, i] = True
        return adj

    def _build_adjacency_snn(self, centers, k, threshold):
        """
        共享近邻 (SNN) 邻接矩阵
        两个点共享的近邻数量超过阈值时才连边
        """
        n = len(centers)
        dist_matrix = cdist(centers, centers)
        knn_list = []
        for i in range(n):
            sorted_idx = np.argsort(dist_matrix[i])
            knn_list.append(set(sorted_idx[1:k + 1].tolist()))

        adj = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(i + 1, n):
                shared = len(knn_list[i] & knn_list[j])
                if shared >= threshold:
                    adj[i, j] = adj[j, i] = True
        return adj

    def _find_connected_components(self, adj):
        """BFS 查找连通分量"""
        n = adj.shape[0]
        visited = np.zeros(n, dtype=bool)
        labels = -np.ones(n, dtype=int)
        current_label = 0

        for i in range(n):
            if not visited[i]:
                queue = deque([i])
                visited[i] = True
                while queue:
                    cur = queue.popleft()
                    labels[cur] = current_label
                    for nb in range(n):
                        if adj[cur, nb] and not visited[nb]:
                            visited[nb] = True
                            queue.append(nb)
                current_label += 1

        return labels, current_label

    def _run_clustering(self, k):
        """执行基于连通性的聚类"""
        centers = np.array([b.center for b in self.granular_balls])
        adj = self._build_adjacency(centers, k)
        self.ball_labels, self.n_found_clusters = self._find_connected_components(adj)
        self.adj_matrix = adj
        self.k_neighbors = k
        print(f"k={k}, edge_type={self.edge_type}, 发现 {self.n_found_clusters} 个连通分量")

    def _auto_adjust_k(self):
        """自动调整 k_neighbors"""
        k_min, k_max = self.auto_k_range
        k_min = max(k_min, 1)
        k_max = min(k_max, self.n_balls - 1)

        if self.auto_k == 'cluster_count':
            self._auto_k_by_cluster_count(k_min, k_max)
        elif self.auto_k == 'ari':
            self._auto_k_by_ari(k_min, k_max)
        else:
            raise ValueError(f"不支持的 auto_k 模式：{self.auto_k}")

    def _auto_k_by_cluster_count(self, k_min, k_max):
        """基于簇数量的自动调整"""
        centers = np.array([b.center for b in self.granular_balls])

        for k in range(k_min, k_max + 1):
            adj = self._build_adjacency(centers, k)
            ball_labels, n_found = self._find_connected_components(adj)
            print(f"  k={k}: 发现 {n_found} 个连通分量 (期望 {self.n_clusters})")
            if n_found <= self.n_clusters:
                self.ball_labels = ball_labels
                self.n_found_clusters = n_found
                self.adj_matrix = adj
                self.k_neighbors = k
                print(f"自动调整 k: 选择 k={k}, 连通分量数={n_found}")
                return

        adj = self._build_adjacency(centers, k_max)
        ball_labels, n_found = self._find_connected_components(adj)
        self.ball_labels = ball_labels
        self.n_found_clusters = n_found
        self.adj_matrix = adj
        self.k_neighbors = k_max
        print(f"自动调整 k: 选择 k={k_max}, 连通分量数={n_found}")

    def _auto_k_by_ari(self, k_min, k_max):
        """基于 ARI 的自动调整"""
        if self.true_labels is None:
            raise ValueError("auto_k='ari' 模式需要提供 true_labels")
        from sklearn.metrics import adjusted_rand_score

        centers = np.array([b.center for b in self.granular_balls])
        best_k = k_min
        best_ari = -1
        best_labels = None
        best_n_clusters = None
        best_adj = None
        results = []

        for k in range(k_min, k_max + 1):
            adj = self._build_adjacency(centers, k)
            ball_labels, n_found = self._find_connected_components(adj)
            data_labels = self._map_ball_labels(ball_labels)
            ari = adjusted_rand_score(self.true_labels, data_labels)
            results.append((k, ari, n_found))
            print(f"  k={k}: ARI={ari:.4f}, 连通分量数={n_found}")

            if ari > best_ari:
                best_ari = ari
                best_k = k
                best_labels = ball_labels
                best_n_clusters = n_found
                best_adj = adj

        self.ball_labels = best_labels
        self.n_found_clusters = best_n_clusters
        self.adj_matrix = best_adj
        self.k_neighbors = best_k
        self.auto_k_results = results
        print(f"自动调整 k(ARI): 选择 k={best_k}, ARI={best_ari:.4f}, 连通分量数={best_n_clusters}")

    def _map_ball_labels_for_balls(self, balls, ball_labels):
        """将指定粒球的标签映射回原始数据点"""
        labels = np.zeros(self.n_samples, dtype=int)
        for ball_idx, ball in enumerate(balls):
            ball_label = ball_labels[ball_idx]
            for idx in ball.indices:
                labels[idx] = ball_label
        return labels

    def _map_ball_labels(self, ball_labels=None):
        """将粒球标签映射回原始数据点"""
        if ball_labels is None:
            ball_labels = self.ball_labels
        return self._map_ball_labels_for_balls(self.granular_balls, ball_labels)

    def _map_labels_to_data(self):
        return self._map_ball_labels()


def run_gbfcm(dataset_name, dataSetClass):
    """
    GB-FCM 聚类算法入口函数
    调用方式与其他算法一致
    返回：("GBFCM", dataset_name, list(metrics...))
    """
    folder_path = './results/GBFCM'
    os.makedirs(folder_path, exist_ok=True)

    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)

    start_time = datetime.now()
    
    clustering = GB_FCM(
        X,
        n_clusters=cluster_num,
        k_neighbors=4,
        granularity_threshold=0.5,
        edge_type='mutual_knn',
        auto_k='cluster_count',
        auto_k_range=(2, 15),
        auto_granularity='search_cluster',
        granularity_range=(0.3, 4.0),
        granularity_candidates=20
    )
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    labels = clustering.labels

    estimate_result = cluster_estimate(Y, labels)
    ACC = clustering_accuracy(Y, labels, cluster_num)
    print_estimate_result = [n, d, cluster_num, ACC, duration] + estimate_result

    file_path = os.path.join(folder_path, f'GBFCM_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(labels, columns=['label']).to_csv(file_path, index_label='index')

    plotScatter("GBFCM", dataset_name, X, labels, cluster_num, dataSetClass)

    GBFCM_Experiment_result = pd.DataFrame()
    GBFCM_Experiment_result[dataset_name] = list(print_estimate_result) + [duration]
    save_results(GBFCM_Experiment_result, folder_path, dataSetClass, "GBFCM")

    return ("GBFCM", dataset_name, list(print_estimate_result))
