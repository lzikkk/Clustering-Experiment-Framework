# clustering/fcm.py
# -*- coding: utf-8 -*-
"""
Modern FCM for the project.
- Vectorized, correct FCM exponent (2/(m-1))
- Optional kmeans++ initialization or class-file based init
- run_fcm(dataset_name, dataSetClass) interface compatible with scheduler
"""
from __future__ import annotations
import os
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter

# optional: helper to get initial centroids by class file
try:
    from clustering.rkmeans import getInitialCentroidsFromClasses
    _HAS_GETINIT = True
except Exception:
    _HAS_GETINIT = False

def kmeans_plus_plus_init(X, K, random_state=None):
    """
    kmeans++ style initialization, returns K x d centers (numpy array).
    """
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    centers = np.empty((K, d), dtype=float)
    # pick first center uniformly
    first_idx = rng.integers(0, n)
    centers[0] = X[first_idx]
    # distances squared to nearest center
    closest_d2 = np.sum((X - centers[0])**2, axis=1)
    for k in range(1, K):
        probs = closest_d2 / np.sum(closest_d2)
        # choose next center index according to probs
        next_idx = rng.choice(n, p=probs)
        centers[k] = X[next_idx]
        # update closest distances squared
        d2_to_new = np.sum((X - centers[k])**2, axis=1)
        closest_d2 = np.minimum(closest_d2, d2_to_new)
    return centers

def fcm_core(X, K, m=2.0, eps=1e-5, max_iter=200, init_centers=None, random_state=None, verbose=False):
    """
    Vectorized FCM core.
    Inputs:
      - X: (n,d) data array
      - K: number of clusters
      - m: fuzziness exponent (>1)
      - eps: tolerance for center movement
      - max_iter: max iterations
      - init_centers: optional (K,d) array. If None, use kmeans++.
    Returns:
      - centers (K,d), labels (n,), U (n,K)
    """
    n, d = X.shape
    if init_centers is None:
        centers = kmeans_plus_plus_init(X, K, random_state=random_state)
    else:
        centers = np.array(init_centers, dtype=float)

    # initial membership U based on distances to initial centers
    # avoid zero distances by adding tiny eps only for ratio calculations
    tiny = 1e-12
    dist = cdist(X, centers, metric='euclidean')  # (n,K)
    dist = np.maximum(dist, tiny)

    power = 2.0 / (m - 1.0)
    # compute initial U (vectorized)
    # U_ik = 1 / sum_j (d_ik / d_ij)^{power}
    # compute (dist[:, :, None] / dist[:, None, :]) ** power  -> shape (n,K,K)
    with np.errstate(divide='ignore', invalid='ignore'):
        # to save memory, compute via broadcast without forming full (n,K,K) when possible
        # but for clarity, we do the straightforward computation here (works for moderate n)
        ratio = (dist[:, :, None] / dist[:, None, :]) ** power
        U = 1.0 / np.sum(ratio, axis=2)
    U = np.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)

    centers_old = centers.copy()
    for it in range(max_iter):
        # compute centers using U^m weights
        um = U ** m  # (n,K)
        denom = np.sum(um, axis=0)  # (K,)
        # protect denom
        denom_safe = np.where(denom < 1e-12, 1e-12, denom)
        centers_new = (um.T @ X) / denom_safe[:, None]  # (K,d)

        shift = np.linalg.norm(centers_new - centers_old)
        if verbose:
            print(f"[FCM] iter={it} shift={shift:.6g}")
        centers_old = centers.copy()
        centers = centers_new

        if shift < eps:
            break

        # update distance matrix
        dist = cdist(X, centers, metric='euclidean')
        # handle zero distances (point coincides with a center)
        zero_mask = dist < 1e-12

        # compute U_new
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = (dist[:, :, None] / dist[:, None, :]) ** power
            U_new = 1.0 / np.sum(ratio, axis=2)
        U_new = np.nan_to_num(U_new, nan=0.0, posinf=0.0, neginf=0.0)

        # enforce zero-distance rule
        if np.any(zero_mask):
            rows, cols = np.where(zero_mask)
            for i in np.unique(rows):
                ks = np.where(zero_mask[i])[0]
                u_row = np.zeros(K)
                u_row[ks] = 1.0 / len(ks)
                U_new[i] = u_row

        U = U_new

    labels = np.argmax(U, axis=1).astype(int)
    return centers, labels, U

def run_fcm(dataset_name, dataSetClass):
    """
    Wrapper compatible with task_scheduler.
    Returns: ("FCM", dataset_name, list(metrics...))
    """
    folder_path = './results/FCM'
    os.makedirs(folder_path, exist_ok=True)

    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    X_scaled = StandardScaler().fit_transform(X)

    # try class-file initialization if available
    init_centers = None
    if _HAS_GETINIT:
        filepath = './Dataset/' + dataSetClass + '/' + dataset_name + '.csv'
        try:
            Kfile, centroIDs = getInitialCentroidsFromClasses(filepath)
            if Kfile == cluster_num:
                idxs = np.array(centroIDs, dtype=int)
                init_centers = X_scaled[idxs]
        except Exception:
            init_centers = None

    # hyperparams (tune as needed)
    m = 2.0
    eps = 1e-5
    max_iter = 200
    random_state = 0

    start_time = datetime.now()
    centers, labels, U = fcm_core(X_scaled, cluster_num, m=m, eps=eps, max_iter=max_iter,
                                  init_centers=init_centers, random_state=random_state, verbose=False)
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # evaluation & save (consistent with other run_* modules)
    estimate_result = cluster_estimate(Y, labels)
    ACC = clustering_accuracy(Y, labels, cluster_num)
    print_estimate_result = [n, cluster_num, ACC, duration] + estimate_result

    # save labels and results
    pd.DataFrame(labels, columns=['label']).to_csv(os.path.join(folder_path, f'FCM_{dataSetClass}_{dataset_name}.csv'), index_label='index')
    res_df = pd.DataFrame({dataset_name: print_estimate_result})
    res_df.index = ['#sample','#class','ACC','Duration','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    res_df.T.to_csv(os.path.join(folder_path, f'FCM_{dataSetClass}_result_average.csv'))

    # visualization
    try:
        plotScatter("FCM", dataset_name, pd.DataFrame(X_scaled), labels, cluster_num, dataSetClass)
    except Exception:
        pass

    return ("FCM", dataset_name, list(print_estimate_result))
