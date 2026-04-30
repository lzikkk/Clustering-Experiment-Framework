import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.stats import gaussian_kde
from collections import defaultdict

class PyToMATo:
    def __init__(self, k=10, density_type='KDE', persistence_threshold=0.1):
        self.k = k
        self.density_type = density_type
        self.persistence_threshold = persistence_threshold
        self.labels_ = None
        self.n_clusters_ = None
        self.modes_ = None
        self.densities_ = None
        self.persistence_pairs_ = None

    def fit(self, X):
        X = np.asarray(X)
        n = X.shape[0]
        # 1. 密度估计
        if self.density_type == 'KDE':
            kde = gaussian_kde(X.T)
            densities = kde(X.T)
        elif self.density_type == 'KNN':
            nbrs = NearestNeighbors(n_neighbors=self.k+1).fit(X)
            dists, _ = nbrs.kneighbors(X)
            densities = 1.0 / (np.mean(dists[:, 1:], axis=1) + 1e-8)
        else:
            raise ValueError('Unknown density_type')
        self.densities_ = densities
        # 2. KNN图
        nbrs = NearestNeighbors(n_neighbors=self.k+1).fit(X)
        knn_graph = nbrs.kneighbors_graph(X, mode='connectivity').toarray()
        # 3. mode爬坡
        parents = np.arange(n)
        for i in range(n):
            neighbors = np.where(knn_graph[i])[0]
            higher = neighbors[densities[neighbors] > densities[i]]
            if len(higher) > 0:
                # 找密度最高的邻居
                parents[i] = higher[np.argmax(densities[higher])]
        # 跟踪每个点最终归属的mode
        def find_mode(i):
            path = []
            while parents[i] != i:
                path.append(i)
                i = parents[i]
            for j in path:
                parents[j] = i
            return i
        modes = np.array([find_mode(i) for i in range(n)])
        self.modes_ = modes
        # 4. 计算持久性对
        mode_set = np.unique(modes)
        mode_birth = {m: densities[m] for m in mode_set}
        # 每个点的mode的密度
        mode_points = defaultdict(list)
        for i, m in enumerate(modes):
            mode_points[m].append(i)
        # 合并mode，记录合并时的密度差
        pairs = []
        merged = set()
        for m in mode_set:
            if m in merged:
                continue
            # 找到与m最近的高密度mode
            dists, idxs = nbrs.kneighbors(X[m].reshape(1, -1), n_neighbors=self.k+1)
            for j in idxs[0][1:]:
                if densities[j] > densities[m]:
                    pairs.append((m, j, densities[m] - densities[j]))
                    merged.add(m)
                    break
        self.persistence_pairs_ = pairs
        # 5. 阈值分割聚类
        # 只保留持久性大于阈值的mode
        keep_modes = set()
        for m, j, pers in pairs:
            if abs(pers) >= self.persistence_threshold:
                keep_modes.add(m)
        # 重新分配标签
        mode_label = {m: idx for idx, m in enumerate(sorted(keep_modes))}
        labels = np.full(n, -1)
        for i in range(n):
            m = modes[i]
            if m in keep_modes:
                labels[i] = mode_label[m]
            else:
                # 合并到最近的高持久性mode
                dists, idxs = nbrs.kneighbors(X[i].reshape(1, -1), n_neighbors=self.k+1)
                for j in idxs[0][1:]:
                    if modes[j] in keep_modes:
                        labels[i] = mode_label[modes[j]]
                        break
        self.labels_ = labels
        self.n_clusters_ = len(np.unique(labels[labels >= 0]))
        return self 