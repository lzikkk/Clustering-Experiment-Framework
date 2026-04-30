# clustering/dirfcm.py
# -*- coding: utf-8 -*-
"""
DirFCM: Directional Fuzzy C-Means
Uses local direction vectors + fuzzy membership for clustering (no relation/closure).
Interface: run_dirfcm(dataset_name, dataSetClass) -> ("DirFCM", dataset_name, metrics_list)
"""
from __future__ import annotations
import os
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from scipy import stats

from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_metrics_to_csv_single, save_metrics_to_excel

# optional: reuse initial-centroid helper if you want class-based init (keeps compatibility)
try:
    from clustering.rkmeans import getInitialCentroidsFromClasses
    _HAS_GETINIT = True
except Exception:
    _HAS_GETINIT = False

def compute_direction_vectors(X, k=10):
    """Compute local direction vectors D and intensities I for each sample.
       D returned NOT normalized; also return unit vectors DU (normalized) and I (norms).
    """
    n, d = X.shape
    nbrs = NearestNeighbors(n_neighbors=min(k, n-1)).fit(X)
    _, indices = nbrs.kneighbors(X)
    D = np.zeros((n, d), dtype=float)
    for i in range(n):
        neigh = indices[i]
        vecs = X[neigh] - X[i]
        distsq = np.sum(vecs**2, axis=1)
        distsq[distsq == 0] = 1e-8
        weights = 1.0 / distsq
        weighted = (vecs.T * weights).T
        D[i] = np.sum(weighted, axis=0)
    I = np.linalg.norm(D, axis=1)
    # normalized direction unit vectors (avoid div0)
    DU = np.zeros_like(D)
    nz = I > 1e-8
    DU[nz] = (D[nz].T / I[nz]).T
    return D, DU, I

def dirfcm_core(X, K, init_centers=None, k_dir=10, tau=1.0, beta=2.0, m=2.0, tol=1e-4, max_iter=200):
    """
    Core DirFCM algorithm.
    Inputs:
      - X: (n,d) data array (already scaled if desired)
      - K: number of clusters
      - init_centers: optional initial centers (K x d). If None, use KMeans-like random init.
      - k_dir: neighborhood for direction estimation
      - tau: temperature for distance term
      - beta: weight for direction term
      - m: fuzziness exponent (>1)
      - tol: tolerance for center change
      - max_iter: max iterations
    Returns:
      centers (K x d), labels (n,), mu (n x K)
    """
    n, d = X.shape
    # init centers
    if init_centers is None:
        # k-means++ style random initialization: pick K random samples
        rng = np.random.RandomState(0)
        init_idx = rng.choice(n, size=K, replace=False)
        centers = X[init_idx].astype(float)
    else:
        centers = np.array(init_centers, dtype=float)

    # compute direction vectors once (can also recompute adaptively if desired)
    D, DU, I = compute_direction_vectors(X, k=k_dir)  # DU are unit directions

    # main loop
    centers_old = centers.copy()
    mu = np.zeros((n, K), dtype=float)

    for it in range(max_iter):
        # distance matrix (n x K)
        dists = cdist(X, centers, metric='euclidean')  # shape (n,K)
        # direction score s_r: cos between DU[i] and (center - x_i)
        s_r = np.zeros((n, K), dtype=float)
        center_vecs = centers[None, :, :] - X[:, None, :]  # shape (n,K,d)
        center_norms = np.linalg.norm(center_vecs, axis=2)  # (n,K)
        DU_norm = np.linalg.norm(DU, axis=1)
        # safe compute cos: for each k, compute dot(DU, vec_to_center)/ (||DU|| * ||vec||)
        for k_idx in range(K):
            vecs_k = center_vecs[:, k_idx, :]           # (n, d)
            den = (DU_norm * np.linalg.norm(vecs_k, axis=1))
            cosv = np.zeros(n)
            nonzero = den > 1e-8
            if np.any(nonzero):
                cosv[nonzero] = np.einsum('ij,ij->i', DU[nonzero], vecs_k[nonzero]) / den[nonzero]
            cosv = np.clip(cosv, -1.0, 1.0)
            s_r[:, k_idx] = 0.5 * (1.0 + cosv)   # map to [0,1]

        # fused score -> softmax -> mu
        scores = - (dists**2) / max(tau, 1e-8) + beta * s_r
        # numerical stability
        scores = np.clip(scores, -1e3, 1e3)
        maxs = np.max(scores, axis=1, keepdims=True)
        exps = np.exp(scores - maxs)
        mu = exps / np.sum(exps, axis=1, keepdims=True)  # (n,K)

        # update centers using fuzzy weighted mean: centers_k = sum_i mu^m * x_i / sum_i mu^m
        centers_new = np.zeros_like(centers)
        for k_idx in range(K):
            w = mu[:, k_idx]**m
            denom = np.sum(w)
            if denom < 1e-12:
                # fallback: keep old center
                centers_new[k_idx] = centers[k_idx]
            else:
                centers_new[k_idx] = np.sum((w[:, None] * X), axis=0) / denom

        # check convergence
        shift = np.linalg.norm(centers_new - centers_old)
        centers_old = centers.copy()
        centers = centers_new
        if shift < tol:
            break

    labels = np.argmax(mu, axis=1).astype(int)
    return centers, labels, mu

def run_dirfcm(dataset_name, dataSetClass):
    """
    Wrapper compatible with task_scheduler.
    Returns same style output as other run_*: ("DirFCM", dataset_name, list(metrics...))
    """
    folder_path = './results/DirFCM'
    os.makedirs(folder_path, exist_ok=True)

    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    X_scaled = StandardScaler().fit_transform(X)

    # try to initialize centers via class-file if helper exists (keeps compatibility)
    init_centers = None
    if _HAS_GETINIT:
        filepath = './Dataset/' + dataSetClass + '/' + dataset_name + '.csv'
        try:
            K_fromfile, centroIDs = getInitialCentroidsFromClasses(filepath)
            if K_fromfile == cluster_num:
                # use these indices to build initial centers in scaled space
                idxs = np.array(centroIDs, dtype=int)
                init_centers = X_scaled[idxs]
        except Exception:
            init_centers = None

    # hyperparams — you can tune these per dataset
    K = cluster_num
    k_dir = 10
    tau = 0.8
    beta = 2.0
    m = 2.0
    tol = 1e-4
    max_iter = 200

    start_time = datetime.now()
    centers, labels, mu = dirfcm_core(X_scaled, K, init_centers=init_centers,
                                      k_dir=k_dir, tau=tau, beta=beta, m=m, tol=tol, max_iter=max_iter)
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # post-processing: (optional) you may still want identify_outliers/corrections — omitted here by design
    # evaluation
    estimate_result = cluster_estimate(Y, labels)
    ACC = clustering_accuracy(Y, labels, cluster_num)
    print_estimate_result = [n, cluster_num, ACC, duration] + estimate_result

    # save labels & results
    pd.DataFrame(labels, columns=['label']).to_csv(os.path.join(folder_path, f'DirFCM_{dataSetClass}_{dataset_name}.csv'), index_label='index')
    res_df = pd.DataFrame({dataset_name: print_estimate_result})
    res_df.index = ['#sample','#class','ACC','Duration','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    res_df.T.to_csv(os.path.join(folder_path, f'DirFCM_{dataSetClass}_result_average.csv'))

    # visualization (pass DataFrame to plotting util)
    try:
        plotScatter("DirFCM", dataset_name, pd.DataFrame(X_scaled), labels, cluster_num, dataSetClass)
    except Exception:
        pass

    return ("DirFCM", dataset_name, list(print_estimate_result))
