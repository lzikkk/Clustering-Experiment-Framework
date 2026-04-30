# clustering/spfcm_gridsearch.py
# -*- coding: utf-8 -*-
"""
SP-FCM 网格搜索实现（粗/细粒度），用 ARI 评价并在 ARI==1 时提前停止。
提供主函数 run_spfcm_gridsearch(dataset_name, dataSetClass, ...) 与小工具。
依赖：scipy, sklearn, numpy, pandas
"""
from __future__ import annotations
import os
import itertools
import time
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter

# reuse helper if exists (optional)
try:
    from clustering.rkmeans import getInitialCentroidsFromClasses
    _HAS_GETINIT = True
except Exception:
    _HAS_GETINIT = False

# ---------- helpers from SP-FCM ----------
def compute_direction_unit_vectors(X, k_dir=10):
    n, d = X.shape
    nbrs = NearestNeighbors(n_neighbors=min(k_dir, n-1)).fit(X)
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
    norms = np.linalg.norm(D, axis=1)
    DU = np.zeros_like(D)
    nz = norms > 1e-8
    if np.any(nz):
        DU[nz] = (D[nz].T / norms[nz]).T
    return DU, norms

def build_knn_graph_sparse(X, k_graph=10, mode='euclid', DU=None, gamma=1.0):
    """
    Build symmetric kNN graph (CSR). mode: 'euclid' or 'dir' (needs DU).
    Edge weights are distances (or adjusted distances when mode='dir').
    """
    n = X.shape[0]
    nbrs = NearestNeighbors(n_neighbors=min(k_graph, n-1)).fit(X)
    dists, indices = nbrs.kneighbors(X)
    rows = []
    cols = []
    vals = []
    for i in range(n):
        neigh = indices[i]
        dist_row = dists[i]
        if mode == 'euclid':
            w_row = dist_row.copy()
        elif mode == 'dir' and DU is not None:
            vecs = X[neigh] - X[i]
            den = np.linalg.norm(vecs, axis=1)
            den[den == 0] = 1e-8
            cosvals = np.dot(vecs, DU[i]) / den
            cosvals = np.clip(cosvals, -1.0, 1.0)
            simvals = np.maximum(0.0, cosvals)
            # adjust: smaller weight if direction aligned (making path shorter)
            w_row = dist_row / (1.0 + gamma * simvals)
        else:
            w_row = dist_row.copy()
        for jj, j in enumerate(neigh):
            rows.append(i)
            cols.append(j)
            vals.append(w_row[jj])
    mat = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=float)
    mat_sym = (mat + mat.T) * 0.5
    return mat_sym

def spfcm_from_spdist(sp_dist, K, m=2.0, max_iter=200, init_centroids=None, early_stop_rounds=10):
    """
    Run SP-FCM iterations using a precomputed dense sp_dist (n x n numpy array).
    Centers are MEDOIDS (indices of data points). Returns (centroids_indices, labels, mu).
    """
    n = sp_dist.shape[0]
    if init_centroids is None:
        rng = np.random.RandomState(0)
        centroids = rng.choice(n, size=K, replace=False).astype(int)
    else:
        centroids = np.array(init_centroids, dtype=int)

    mu = np.zeros((n, K), dtype=float)
    t_stable = 0

    tiny = 1e-12
    power = 2.0 / (m - 1.0)
    for it in range(max_iter):
        # distances to centroids
        d_ic = sp_dist[:, centroids]  # (n,K)
        d_safe = np.maximum(d_ic, tiny)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = (d_safe[:, :, None] / d_safe[:, None, :]) ** power
            mu = 1.0 / np.sum(ratio, axis=2)
        mu = np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)

        # update medoid centers: choose candidate set (top percentile) for each cluster
        new_centroids = centroids.copy()
        for k_idx in range(K):
            w = mu[:, k_idx] ** m
            if np.sum(w) < 1e-12:
                continue
            threshold = np.percentile(mu[:, k_idx], 50)
            candidates = np.where(mu[:, k_idx] >= threshold)[0]
            if candidates.size == 0:
                candidates = np.arange(n)
            # compute costs vectorized for candidates: cost_j = sum_i w_i * sp_dist[i,j]
            costs = np.sum((w[:, None] * sp_dist[:, candidates]), axis=0)
            best_pos = int(np.argmin(costs))
            new_centroids[k_idx] = int(candidates[best_pos])

        if np.array_equal(new_centroids, centroids):
            t_stable += 1
        else:
            t_stable = 0
        centroids = new_centroids
        labels = np.argmax(mu, axis=1).astype(int)
        if t_stable >= early_stop_rounds:
            break

    return centroids, labels, mu

# ---------- main grid-search wrapper ----------
def run_spfcm(dataset_name, dataSetClass,
                         method='dirsp',
                         coarse_grid=None,
                         fine_radius=None,
                         max_n_for_full_sp=3000,
                         result_folder='./results/SPFCM_gridsearch',
                         save_history_csv=True):
    """
    Perform coarse->fine grid search for SP-FCM parameters using ARI.
    - method: 'sp' or 'dirsp' (direction-enhanced)
    - coarse_grid: dict of param lists, e.g.
        {
          'k_graph': [8,12,16],
          'k_dir': [6,10],
          'gamma': [0.0, 0.5, 1.0],
          'm': [1.5, 2.0],
        }
      If None, default coarse grid used.
    - fine_radius: dict specifying +/- radius around best for fine search (integers/floats)
      if None, default small radius used.
    - max_n_for_full_sp: if n > this, we warn that full sp_dist is expensive.
    Returns: dict with best_params, best_labels, best_ARI, history dataframe path (if saved)
    """
    os.makedirs(result_folder, exist_ok=True)

    # default coarse grid
    if coarse_grid is None:
        coarse_grid = {
            'k_graph': [4,8, 12, 16],
            'k_dir': [3,6, 10, 14],
            'gamma': [0.0, 0.5, 1.0],
            'm': [1.5, 2.0, 2.5]
        }
    if fine_radius is None:
        fine_radius = {'k_graph': 2, 'k_dir': 2, 'gamma': 0.5, 'm': 0.25}

    # load data
    X, Y, n, d, K = load_data(dataset_name, dataSetClass)
    print(f'K={K}')
    Xs = StandardScaler().fit_transform(X)

    if n > max_n_for_full_sp:
        warnings.warn(f"n={n} > {max_n_for_full_sp}: computing full n×n shortest-path arrays may be expensive. "
                      "Consider Isomap+FCM or sampling. Proceeding anyway if you continue.")

    # prepare possible k_graph values (unique)
    k_graph_vals = sorted(set(coarse_grid.get('k_graph', [8, 12, 16])))
    # We'll compute sp_dist per k_graph (and per method) and reuse.

    history = []
    best_entry = None
    best_ARI = -1.0
    best_result = None

    start_all = time.time()

    # Precompute direction DU once if needed (but DU depends on k_dir; for robustness we'll compute DU per k_dir when needed)
    # Loop over k_graph first (most expensive step)
    for k_graph in k_graph_vals:
        print(f"[GridSearch] k_graph={k_graph} building graph and computing sp_dist...")
        # For 'dirsp', we don't know k_dir yet; but we can build graph with base euclidean weights first or compute DU per k_dir later.
        # We'll compute DU per k_dir inside inner loops (cost is small relative to sp_dist).
        # Build basic euclidean kNN graph (we will rebuild if method='dirsp' with direction-adjusted weights)
        if method == 'dirsp':
            # For dirsp we'll need DU for each k_dir, and graph depends on gamma and DU.
            # To save recomputations, loop over k_dir values inside.
            k_dir_vals = sorted(set(coarse_grid.get('k_dir', [6, 10, 14])))
            for k_dir in k_dir_vals:
                print(f"  computing direction DU for k_dir={k_dir} ...")
                DU, _ = compute_direction_unit_vectors(Xs, k_dir=k_dir)
                # build direction-aware graph (weights adjusted by gamma when gamma>0)
                # But gamma varies; we will build base graph with sim info or rebuild weights for each gamma.
                # Simpler: build neighbor indices & distances once, then for each gamma adjust weights; below we rebuild sp_dist per gamma.
                # Build neighbor structure (indices & base dists)
                nbrs = NearestNeighbors(n_neighbors=min(k_graph, n-1)).fit(Xs)
                dists, indices = nbrs.kneighbors(Xs)
                # Precompute neighbor arrays for reuse
                # For each gamma value in coarse_grid['gamma'] we compute weights, symmetrize, shortest_path
                for gamma in sorted(set(coarse_grid.get('gamma', [0.0, 0.5, 1.0]))):
                    print(f"    building dir-graph and sp_dist for gamma={gamma} ...")
                    # compute edge weights for this gamma
                    rows = []
                    cols = []
                    vals = []
                    for i in range(n):
                        neigh = indices[i]
                        dist_row = dists[i]
                        vecs = Xs[neigh] - Xs[i]
                        den = np.linalg.norm(vecs, axis=1)
                        den[den == 0] = 1e-8
                        cosvals = np.dot(vecs, DU[i]) / den
                        cosvals = np.clip(cosvals, -1.0, 1.0)
                        simvals = np.maximum(0.0, cosvals)
                        w_row = dist_row / (1.0 + gamma * simvals)
                        for jj, j in enumerate(neigh):
                            rows.append(i); cols.append(j); vals.append(w_row[jj])
                    mat = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=float)
                    mat_sym = (mat + mat.T) * 0.5
                    # compute sp_dist
                    sp_dist = shortest_path(csgraph=mat_sym, directed=False, unweighted=False)
                    # now iterate other coarse params (m values) for this sp_dist
                    for m_val in sorted(set(coarse_grid.get('m', [1.5, 2.0, 2.5]))):
                        # run spfcm_from_spdist with this sp_dist, m_val
                        centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=m_val, max_iter=200)
                        ARI = adjusted_rand_score(Y, labels)
                        elapsed = time.time() - start_all
                        print(f"      coarse result k_graph={k_graph},k_dir={k_dir},gamma={gamma},m={m_val} => ARI={ARI:.4f}")
                        history.append({'k_graph':k_graph,'k_dir':k_dir,'gamma':gamma,'m':m_val,'ARI':ARI,'time':elapsed})
                        if ARI > best_ARI:
                            best_ARI = ARI
                            best_entry = history[-1].copy()
                            best_result = (centroids, labels, mu, sp_dist)
                        if ARI == 1.0:
                            print("Perfect ARI achieved in coarse search — early stop.")
                            # save history and return
                            hist_df = pd.DataFrame(history)
                            if save_history_csv:
                                hist_path = os.path.join(result_folder, f'{dataset_name}_grid_history_coarse.csv')
                                hist_df.to_csv(hist_path, index=False)
                            # ---------- normalize and return compatible triple ----------
                            # ensure best_result is not None
                            if best_result is None:
                                # fallback: run spfcm once with some default params to produce outputs
                                centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=coarse_grid.get('m',[2.0])[0], max_iter=200)
                                best_labels = labels
                            else:
                                best_labels = best_result[1]
                            
                            # compute evaluation metrics same as other run_* functions
                            estimate_result = cluster_estimate(Y, best_labels)
                            ACC = clustering_accuracy(Y, best_labels, K)
                            end_time_all = time.time()
                            total_duration = end_time_all - start_all
                            # Note: include best_ARI as extra field (we'll place it in position analogous to Duration_pro earlier)
                            print_estimate_result = [n, K, ACC, total_duration, best_ARI] + estimate_result
                            
                            # save labels and summary result csv
                            out_folder = result_folder if 'result_folder' in locals() else './results/SPFCM'
                            os.makedirs(out_folder, exist_ok=True)
                            pd.DataFrame(best_labels, columns=['label']).to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_{dataset_name}.csv'), index_label='index')
                            
                            res_df = pd.DataFrame({dataset_name: print_estimate_result})
                            res_df.index = ['#sample','#class','ACC','Duration','best_ARI','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
                            res_df.T.to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_result_average.csv'))
                            plotScatter("SPFCM", dataset_name, pd.DataFrame(X), labels, K, dataSetClass)
                            # return in the expected format
                            return ("SPFCM", dataset_name, list(print_estimate_result))

        else:
            # method == 'sp' : build plain euclidean graph and compute sp_dist once per k_graph
            graph = build_knn_graph_sparse(Xs, k_graph=k_graph, mode='euclid')
            sp_dist = shortest_path(csgraph=graph, directed=False, unweighted=False)
            for gamma in [0.0]:  # placeholder to keep same structure
                for m_val in sorted(set(coarse_grid.get('m', [1.5,2.0,2.5]))):
                    centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=m_val, max_iter=200)
                    ARI = adjusted_rand_score(Y, labels)
                    elapsed = time.time() - start_all
                    print(f"    coarse result k_graph={k_graph},m={m_val} => ARI={ARI:.4f}")
                    history.append({'k_graph':k_graph,'k_dir':None,'gamma':0.0,'m':m_val,'ARI':ARI,'time':elapsed})
                    if ARI > best_ARI:
                        best_ARI = ARI
                        best_entry = history[-1].copy()
                        best_result = (centroids, labels, mu, sp_dist)
                    if ARI == 1.0:
                        print("Perfect ARI achieved in coarse search — early stop.")
                        hist_df = pd.DataFrame(history)
                        if save_history_csv:
                            hist_path = os.path.join(result_folder, f'{dataset_name}_grid_history_coarse.csv')
                            hist_df.to_csv(hist_path, index=False)
                        # ---------- normalize and return compatible triple ----------
                        # ensure best_result is not None
                        if best_result is None:
                            # fallback: run spfcm once with some default params to produce outputs
                            centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=coarse_grid.get('m',[2.0])[0], max_iter=200)
                            best_labels = labels
                        else:
                            best_labels = best_result[1]
                        
                        # compute evaluation metrics same as other run_* functions
                        estimate_result = cluster_estimate(Y, best_labels)
                        ACC = clustering_accuracy(Y, best_labels, K)
                        end_time_all = time.time()
                        total_duration = end_time_all - start_all
                        # Note: include best_ARI as extra field (we'll place it in position analogous to Duration_pro earlier)
                        print_estimate_result = [n, K, ACC, total_duration, best_ARI] + estimate_result
                        
                        # save labels and summary result csv
                        out_folder = result_folder if 'result_folder' in locals() else './results/SPFCM'
                        os.makedirs(out_folder, exist_ok=True)
                        pd.DataFrame(best_labels, columns=['label']).to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_{dataset_name}.csv'), index_label='index')
                        
                        res_df = pd.DataFrame({dataset_name: print_estimate_result})
                        res_df.index = ['#sample','#class','ACC','Duration','best_ARI','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
                        res_df.T.to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_result_average.csv'))
                        plotScatter("SPFCM", dataset_name, pd.DataFrame(X), labels, K, dataSetClass)
                        # return in the expected format
                        return ("SPFCM", dataset_name, list(print_estimate_result))


    # ---------- coarse done. do fine search around best_entry ----------
    print("[GridSearch] Coarse search done. Best coarse entry:", best_entry)
    # build fine grid around best_entry values
    if best_entry is None:
        raise RuntimeError("Grid search failed to produce any result. Check data and coarse_grid.")
    # helper to build numeric ranges
    def build_fine_list(best_val, key):
        r = fine_radius.get(key, None)
        if r is None:
            return [best_val]
        if key in ['k_graph','k_dir']:
            vals = sorted(list(set([v for v in range(max(2, int(best_val - r)), int(best_val + r) + 1) if v >= 2])))
            return vals
        else:
            # float param
            step = r / 4.0
            vals = np.round(np.arange(best_val - r, best_val + r + 1e-9, step), 6)
            vals = sorted([float(v) for v in vals if v > 0])
            return vals

    fine_k_graphs = build_fine_list(int(best_entry['k_graph']), 'k_graph')
    fine_k_dirs = build_fine_list(int(best_entry['k_dir']) if best_entry['k_dir'] is not None else 10, 'k_dir')
    fine_gammas = build_fine_list(float(best_entry['gamma']), 'gamma')
    fine_ms = build_fine_list(float(best_entry['m']), 'm')

    # iterate fine grids; reuse precomputed sp_dist if possible: for 'dirsp', sp_dist depends on k_dir and gamma, so recompute per combo
    for k_graph in sorted(set(fine_k_graphs)):
        if method == 'dirsp':
            for k_dir in sorted(set(fine_k_dirs)):
                DU, _ = compute_direction_unit_vectors(Xs, k_dir=k_dir)
                nbrs = NearestNeighbors(n_neighbors=min(k_graph, n-1)).fit(Xs)
                dists, indices = nbrs.kneighbors(Xs)
                for gamma in sorted(set(fine_gammas)):
                    # build weighted graph
                    rows, cols, vals = [], [], []
                    for i in range(n):
                        neigh = indices[i]
                        dist_row = dists[i]
                        vecs = Xs[neigh] - Xs[i]
                        den = np.linalg.norm(vecs, axis=1)
                        den[den == 0] = 1e-8
                        cosvals = np.dot(vecs, DU[i]) / den
                        cosvals = np.clip(cosvals, -1.0, 1.0)
                        simvals = np.maximum(0.0, cosvals)
                        w_row = dist_row / (1.0 + gamma * simvals)
                        for jj, j in enumerate(neigh):
                            rows.append(i); cols.append(j); vals.append(w_row[jj])
                    mat = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=float)
                    mat_sym = (mat + mat.T) * 0.5
                    sp_dist = shortest_path(csgraph=mat_sym, directed=False, unweighted=False)
                    for m_val in sorted(set(fine_ms)):
                        centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=m_val, max_iter=200)
                        ARI = adjusted_rand_score(Y, labels)
                        history.append({'k_graph':k_graph,'k_dir':k_dir,'gamma':gamma,'m':m_val,'ARI':ARI,'time':time.time()-start_all})
                        print(f"[Fine] k_graph={k_graph},k_dir={k_dir},gamma={gamma},m={m_val} => ARI={ARI:.4f}")
                        if ARI > best_ARI:
                            best_ARI = ARI
                            best_entry = history[-1].copy()
                            best_result = (centroids, labels, mu, sp_dist)
                        if ARI == 1.0:
                            print("Perfect ARI achieved in fine search — early stop.")
                            hist_df = pd.DataFrame(history)
                            if save_history_csv:
                                hist_path = os.path.join(result_folder, f'{dataset_name}_grid_history_full.csv')
                                hist_df.to_csv(hist_path, index=False)
                            # ---------- normalize and return compatible triple ----------
                            # ensure best_result is not None
                            if best_result is None:
                                # fallback: run spfcm once with some default params to produce outputs
                                centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=coarse_grid.get('m',[2.0])[0], max_iter=200)
                                best_labels = labels
                            else:
                                best_labels = best_result[1]
                            
                            # compute evaluation metrics same as other run_* functions
                            estimate_result = cluster_estimate(Y, best_labels)
                            ACC = clustering_accuracy(Y, best_labels, K)
                            end_time_all = time.time()
                            total_duration = end_time_all - start_all
                            # Note: include best_ARI as extra field (we'll place it in position analogous to Duration_pro earlier)
                            print_estimate_result = [n, K, ACC, total_duration, best_ARI] + estimate_result
                            
                            # save labels and summary result csv
                            out_folder = result_folder if 'result_folder' in locals() else './results/SPFCM'
                            os.makedirs(out_folder, exist_ok=True)
                            pd.DataFrame(best_labels, columns=['label']).to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_{dataset_name}.csv'), index_label='index')
                            
                            res_df = pd.DataFrame({dataset_name: print_estimate_result})
                            res_df.index = ['#sample','#class','ACC','Duration','best_ARI','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
                            res_df.T.to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_result_average.csv'))
                            plotScatter("SPFCM", dataset_name, pd.DataFrame(X), labels, K, dataSetClass)
                            # return in the expected format
                            return ("SPFCM", dataset_name, list(print_estimate_result))

        else:
            # method 'sp'
            graph = build_knn_graph_sparse(Xs, k_graph=k_graph, mode='euclid')
            sp_dist = shortest_path(csgraph=graph, directed=False, unweighted=False)
            for m_val in sorted(set(fine_ms)):
                centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=m_val, max_iter=200)
                ARI = adjusted_rand_score(Y, labels)
                history.append({'k_graph':k_graph,'k_dir':None,'gamma':0.0,'m':m_val,'ARI':ARI,'time':time.time()-start_all})
                print(f"[Fine] k_graph={k_graph},m={m_val} => ARI={ARI:.4f}")
                if ARI > best_ARI:
                    best_ARI = ARI
                    best_entry = history[-1].copy()
                    best_result = (centroids, labels, mu, sp_dist)
                if ARI == 1.0:
                    print("Perfect ARI achieved in fine search — early stop.")
                    hist_df = pd.DataFrame(history)
                    if save_history_csv:
                        hist_path = os.path.join(result_folder, f'{dataset_name}_grid_history_full.csv')
                        hist_df.to_csv(hist_path, index=False)
                    # ---------- normalize and return compatible triple ----------
                    # ensure best_result is not None
                    if best_result is None:
                        # fallback: run spfcm once with some default params to produce outputs
                        centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=coarse_grid.get('m',[2.0])[0], max_iter=200)
                        best_labels = labels
                    else:
                        best_labels = best_result[1]
                    
                    # compute evaluation metrics same as other run_* functions
                    estimate_result = cluster_estimate(Y, best_labels)
                    ACC = clustering_accuracy(Y, best_labels, K)
                    end_time_all = time.time()
                    total_duration = end_time_all - start_all
                    # Note: include best_ARI as extra field (we'll place it in position analogous to Duration_pro earlier)
                    print_estimate_result = [n, K, ACC, total_duration, best_ARI] + estimate_result
                    
                    # save labels and summary result csv
                    out_folder = result_folder if 'result_folder' in locals() else './results/SPFCM'
                    os.makedirs(out_folder, exist_ok=True)
                    pd.DataFrame(best_labels, columns=['label']).to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_{dataset_name}.csv'), index_label='index')
                    
                    res_df = pd.DataFrame({dataset_name: print_estimate_result})
                    res_df.index = ['#sample','#class','ACC','Duration','best_ARI','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
                    res_df.T.to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_result_average.csv'))
                    plotScatter("SPFCM", dataset_name, pd.DataFrame(X), labels, K, dataSetClass)
                    # return in the expected format
                    return ("SPFCM", dataset_name, list(print_estimate_result))


    # finished all
    hist_df = pd.DataFrame(history)
    hist_path = None
    if save_history_csv:
        hist_path = os.path.join(result_folder, f'{dataset_name}_grid_history_full.csv')
        hist_df.to_csv(hist_path, index=False)

    total_time = time.time() - start_all
    print(f"[GridSearch] done total_time={total_time:.1f}s best_ARI={best_ARI:.4f} best_entry={best_entry}")

    # ---------- normalize and return compatible triple ----------
    # ensure best_result is not None
    if best_result is None:
        # fallback: run spfcm once with some default params to produce outputs
        centroids, labels, mu = spfcm_from_spdist(sp_dist, K, m=coarse_grid.get('m',[2.0])[0], max_iter=200)
        best_labels = labels
    else:
        best_labels = best_result[1]
    
    # compute evaluation metrics same as other run_* functions
    estimate_result = cluster_estimate(Y, best_labels)
    ACC = clustering_accuracy(Y, best_labels, K)
    end_time_all = time.time()
    total_duration = end_time_all - start_all
    # Note: include best_ARI as extra field (we'll place it in position analogous to Duration_pro earlier)
    print_estimate_result = [n, K, ACC, total_duration, best_ARI] + estimate_result
    
    # save labels and summary result csv
    out_folder = result_folder if 'result_folder' in locals() else './results/SPFCM'
    os.makedirs(out_folder, exist_ok=True)
    pd.DataFrame(best_labels, columns=['label']).to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_{dataset_name}.csv'), index_label='index')
    
    res_df = pd.DataFrame({dataset_name: print_estimate_result})
    res_df.index = ['#sample','#class','ACC','Duration','best_ARI','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    res_df.T.to_csv(os.path.join(out_folder, f'SPFCM_{dataSetClass}_result_average.csv'))
    plotScatter("SPFCM", dataset_name, pd.DataFrame(X), labels, K, dataSetClass)

    # return in the expected format
    return ("SPFCM", dataset_name, list(print_estimate_result))

