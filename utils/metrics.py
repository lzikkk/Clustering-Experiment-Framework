import numpy as np
import pandas as pd
from sklearn import metrics

def cluster_estimate(labels_true, labels_pred):
    AC = metrics.accuracy_score(labels_true, labels_pred)
    purity = Purity(labels_true, labels_pred)
    RI = metrics.rand_score(labels_true, labels_pred)
    ARI = metrics.adjusted_rand_score(labels_true, labels_pred)
    NI = metrics.mutual_info_score(labels_true, labels_pred)
    NMI = metrics.normalized_mutual_info_score(labels_true, labels_pred)
    AMI = metrics.adjusted_mutual_info_score(labels_true, labels_pred)
    homogeneity = metrics.homogeneity_score(labels_true, labels_pred)
    completeness = metrics.completeness_score(labels_true, labels_pred)
    V_measure = metrics.v_measure_score(labels_true, labels_pred)
    if len(np.unique(labels_pred)) == 1:
        si_score = 0
    else:
        si_score = metrics.silhouette_score(np.array(labels_true).reshape(-1, 1), np.array(labels_pred.reshape(-1, 1)).astype(int))
    FMI = metrics.fowlkes_mallows_score(labels_true, labels_pred)
    return [AC, purity, RI, ARI, NI, NMI, AMI, homogeneity, completeness, V_measure, si_score, FMI]

def clustering_accuracy(labels_true, labels_pred, cluster_num):
    unique_true = np.unique(labels_true)
    unique_pred = np.unique(labels_pred)
    cluster_num_true = len(unique_true)
    cluster_num_pred = len(unique_pred)
    overlap_matrix = pd.DataFrame(np.zeros((cluster_num_true, cluster_num_pred)))
    for i in range(cluster_num_true):
        for j in range(cluster_num_pred):
            overlap_matrix.iloc[i, j] = ((labels_true == unique_true[i]) & (labels_pred == unique_pred[j])).sum()
    n = np.shape(labels_true)[0]
    ACC = (overlap_matrix.max(axis=1)).sum() / n
    return ACC

def Purity(labels_true, labels_pred):
    unique_true = np.unique(labels_true)
    unique_pred = np.unique(labels_pred)
    num_true = np.size(unique_true)
    num_pred = np.size(unique_pred)
    overlap_matrix = pd.DataFrame(np.zeros((num_true, num_pred)), index=unique_true, columns=unique_pred)
    for i in unique_true:
        for j in unique_pred:
            overlap_matrix.loc[i][j] = len(set(np.where(labels_true == i)[0]) & set(np.where(labels_pred == j)[0]))
    n = np.shape(labels_true)[0]
    purity = (overlap_matrix.max(axis=0)).sum() / n
    return purity

def upper_tri_indexing(A):
    m = A.shape[0]
    r, c = np.triu_indices(m, 1)
    return A[r, c] 