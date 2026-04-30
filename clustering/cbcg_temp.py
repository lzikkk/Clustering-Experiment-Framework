# -*- coding: utf-8 -*-
"""
Created on Wed Jul 16 17:05:37 2025

@author: Administrator
"""

import numpy as np
from collections import defaultdict
from scipy.spatial.distance import pdist, squareform

# 输入信息系统 IS = (U, A, f, V)
# U: 对象集合，X 为 (n_samples, n_features) 数组
# A: 全部属性索引集合 {0, ..., m-1}
# B: 所选属性子集，|B| >= m//2
def compute_conical_granules(X, B):
    """
    计算每个对象的双向锥形信息粒度集合：CG↓ 和 CG↑
    CG_down[i] = { j | X[j][B] <= X[i][B] ∀B中属性 }
    CG_up[i]   = { j | X[j][B] >= X[i][B] ∀B中属性 }
    """
    n, m = X.shape
    CG_down = []
    CG_up = []
    for i in range(n):
        down = set()
        up = set()
        for j in range(n):
            if np.all(X[j, B] <= X[i, B]):
                down.add(j)
            if np.all(X[j, B] >= X[i, B]):
                up.add(j)
        CG_down.append(down)
        CG_up.append(up)
    return CG_down, CG_up
def select_cluster_centers(CG_down, CG_up, c):
    """
    选择聚类中心，严格遵照论文定义3.2~3.4
    - 输入：CG_down, CG_up（每个点的双向锥形粒度集合）
    - 输出：中心点索引列表 centers，长度为 c
    """
    n = len(CG_down)
    
    # Definition 3.2: 第一个聚类中心
    density_scores = [len(CG_down[i]) + len(CG_up[i]) for i in range(n)]
    cc1 = np.argmax(density_scores)
    centers = [cc1]

    # Definition 3.3 & 3.4: 后续聚类中心基于 FID 选择
    for _ in range(1, c):
        max_fid = -1
        next_center = -1
        for i in range(n):
            if i in centers:
                continue
            num = len(CG_down[i]) + len(CG_up[i])
            denom = 0
            for cj in centers:
                inter_d = CG_down[cj] & CG_down[i]
                inter_u = CG_up[cj] & CG_up[i]
                denom += len(inter_d) + len(inter_u)
            if denom == 0:
                fid = float('inf')  # 避免除0错误，视为最大值
            else:
                fid = num / denom
            if fid > max_fid:
                max_fid = fid
                next_center = i
        centers.append(next_center)
    return centers
def compute_kCG(CG_set, D, k):
    """
    构建 k-锥形粒度集合（k-CG↓ 或 k-CG↑）
    - CG_set: 原始粒度集合（每个点一个 set）
    - D: 欧氏距离矩阵 (n x n)
    - k: 最多保留的粒度邻居数
    """
    kCG = []
    n = len(CG_set)
    for i in range(n):
        candidates = list(CG_set[i])
        if len(candidates) <= k:
            kCG.append(set(candidates))
            continue
        # 根据与i的距离从小到大排序
        sorted_neighbors = sorted(candidates, key=lambda j: D[i, j])
        kCG.append(set(sorted_neighbors[:k]))
    return kCG
def fuzzy_similarity_pair(kCG_i, kCG_j):
    """
    计算模糊相似度 Sim↓ 和 Sim↑（Jaccard 相似度）
    """
    inter = len(kCG_i & kCG_j)
    union = len(kCG_i | kCG_j)
    return inter / union if union != 0 else 1.0
def assign_stable_region(kCG_down, kCG_up, centers):
    """
    分配稳定区域：满足 Sim↓ ≥ 0.5 且 Sim↑ ≥ 0.5 的对象直接分配
    - 返回 labels: -1 表示尚未分配
    """
    n = len(kCG_down)
    labels = -np.ones(n, dtype=int)
    for i in range(n):
        if i in centers:
            continue
        for idx, c in enumerate(centers):
            sim_d = fuzzy_similarity_pair(kCG_down[i], kCG_down[c])
            sim_u = fuzzy_similarity_pair(kCG_up[i], kCG_up[c])
            if sim_d >= 0.5 and sim_u >= 0.5:
                labels[i] = idx
                break
    for idx, c in enumerate(centers):
        labels[c] = idx
    return labels
def assign_active_region(labels, kCG_down, kCG_up):
    """
    对尚未分配的点，使用定义3.7（平均模糊相似度乘积）分配到最近簇
    """
    n = len(labels)
    unique_clusters = np.unique(labels[labels != -1])
    clusters = {cid: set(np.where(labels == cid)[0]) for cid in unique_clusters}

    for i in range(n):
        if labels[i] != -1:
            continue
        best_sim = -1
        best_label = -1
        for cid, members in clusters.items():
            avg_sd = sum(fuzzy_similarity_pair(kCG_down[i], kCG_down[j]) for j in members) / len(members)
            avg_su = sum(fuzzy_similarity_pair(kCG_up[i], kCG_up[j]) for j in members) / len(members)
            sim = avg_sd * avg_su

            if sim > best_sim:
                best_sim = sim
                best_label = cid
        labels[i] = best_label
    return labels
def CBCG_clustering(X, c, k, B=None):
    n, m = X.shape
    if B is None:
        B = list(range(m // 2))  # 默认选取前一半属性作为B

    # Step 1: 构建双向锥形粒度
    CG_down, CG_up = compute_conical_granules(X, B)

    # Step 2: 聚类中心选择
    centers = select_cluster_centers(CG_down, CG_up, c)

    # Step 3: 欧氏距离矩阵
    D = squareform(pdist(X, metric='euclidean'))

    # Step 4: 构建 k-CG
    kCG_down = compute_kCG(CG_down, D, k)
    kCG_up   = compute_kCG(CG_up, D, k)

    # Step 5: 稳定区分配
    labels = assign_stable_region(kCG_down, kCG_up, centers)

    # Step 6: 活动区分配
    labels = assign_active_region(labels, kCG_down, kCG_up)

    return labels
# demo.py
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

# 1. 载入数据
from sklearn.preprocessing import MinMaxScaler

# 加载数据
data = load_iris()
X = data.data
true_labels = data.target
n_clusters = len(np.unique(true_labels))
print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {n_clusters} classes.")

# 数据归一化（补充步骤，符合文档实验设置）
scaler = MinMaxScaler()
X_normalized = scaler.fit_transform(X)  # 将数据缩放到[0,1]区间

# 运行CBCG算法（使用归一化后的数据）
pred_labels = CBCG_clustering(X_normalized, c=n_clusters, k=10)  # 可调k值

tsne = TSNE(n_components=2, random_state=42)
X_embedded = tsne.fit_transform(X)  # 可视化可使用原始数据或归一化数据，不影响分布趋势

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("Ground Truth")
plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=true_labels, cmap='tab10', s=50)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("CBCG Clustering Result")
plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=pred_labels, cmap='tab10', s=50)
plt.axis('off')

plt.tight_layout()
plt.show()

ari = adjusted_rand_score(true_labels, pred_labels)
print(f"Adjusted Rand Index (ARI): {ari:.4f}")
