from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn import metrics

def distance_metrix_function(df):
    dataset = df.iloc[:, :-1]
    distance_metrix = metrics.pairwise_distances(dataset)
    row, col = np.diag_indices_from(distance_metrix)
    distance_metrix[row, col] = 0
    return distance_metrix

def calculate_sparse_degree(distance_metrix, n, k):
    density_metrix = np.argsort(np.argsort(distance_metrix, axis=-1), axis=-1) + 1
    mean_density = density_metrix / np.power(distance_metrix, 2)
    row, col = np.diag_indices_from(mean_density)
    mean_density[row, col] = 0
    argmax_mean_density = mean_density.argmax(axis=1)
    best_dis = [distance_metrix[i, argmax_mean_density[i]] for i in range(n)]
    knn_dis = np.sort(distance_metrix)[:, k]
    sparse_degree = np.array(best_dis) + knn_dis
    return sparse_degree

def granulation(distance_metrix, k, sparse_degree):
    all_knn = np.argsort(distance_metrix)[:, :k]
    knn_sparse_degree = sparse_degree[all_knn]
    judge = (knn_sparse_degree == np.min(knn_sparse_degree, axis=1).reshape(-1, 1))
    granule_center = np.where(judge[:, 0] == True)[0]
    k_radius = np.sort(distance_metrix)[:, k]
    max_k_dis = np.max(k_radius[granule_center])
    mean_k_dis = np.mean(k_radius[granule_center])
    return all_knn, granule_center, k_radius, max_k_dis, mean_k_dis

def combine1_knn(granule_center, distance_metrix, k, n, all_knn):
    m = np.size(granule_center)
    granule_center_dis = distance_metrix[granule_center, :]
    granule_center_knn = np.argsort(granule_center_dis)[:, :k]
    cross_judge = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            cross_num = np.size(np.unique(np.hstack((granule_center_knn[i], granule_center_knn[j]))))
            if cross_num < 2 * k:
                cross_judge[i, j] = True
    No = 1
    j = 0
    initial_center_cluster = (-1) * np.ones(np.size(granule_center))
    for i in range(m):
        if initial_center_cluster[i] == -1:
            cross_granule_center = np.array([])
            cross_granule_center = np.append(cross_granule_center, i)
            cross_granule_center = cross_granule_center.astype(int)
            initial_center_cluster[i] = No
            while j < np.size(cross_granule_center):
                new_granule_center = np.where(cross_judge[cross_granule_center[j]] == True)[0]
                cross_granule_center = np.append(cross_granule_center, new_granule_center)
                unique, unique_index = np.unique(cross_granule_center, return_index=True)
                cross_granule_center = cross_granule_center[np.sort(unique_index)]
                j = j + 1
            initial_center_cluster[cross_granule_center] = No
            No = No + 1
            j = 0
    initial_cluster = (-1) * np.ones(n)
    cross_granule_num = np.size(np.unique(initial_center_cluster))
    for i in range(1, cross_granule_num + 1):
        granule_point = np.unique(all_knn[granule_center[np.where(initial_center_cluster == i)], :])
        initial_cluster[granule_point] = i
    return initial_cluster

def combine2_sim4(initial_cluster, distance_metrix, sparse_degree):
    granule_num = len(np.unique(initial_cluster)) - 1
    between_granule_min_dis = np.zeros([granule_num, granule_num])
    for i in range(1, granule_num + 1):
        for j in range(1, granule_num + 1):
            granule_dis_metrix = distance_metrix[np.where(initial_cluster == i)][:, np.where(initial_cluster == j)]
            between_granule_min_dis[i - 1, j - 1] = granule_dis_metrix.min()
    inter_granule_mean_sd = np.array([])
    for i in range(1, granule_num + 1):
        single_index = np.where(initial_cluster == i)
        granule_mean_sd = sparse_degree[single_index].mean()
        inter_granule_mean_sd = np.append(inter_granule_mean_sd, granule_mean_sd)
    between_granule_min_dis_copy = between_granule_min_dis * 1
    between_granule_min_dis_copy[between_granule_min_dis_copy == 0] = np.inf
    merge_judge = np.zeros([granule_num, granule_num])
    for i in range(granule_num):
        nearest_granule = np.argmin(between_granule_min_dis_copy[i, :])
        if inter_granule_mean_sd[nearest_granule] <= inter_granule_mean_sd[i]:
            merge_judge[i][nearest_granule] = True
    initial_center_cluster2 = np.array(range(granule_num)) + 1
    i = 0
    j = 0
    merge_granule = np.array([])
    for i in range(granule_num):
        while i not in merge_granule:
            merge_granule = np.array([])
            merge_granule = np.append(merge_granule, i)
            merge_granule = merge_granule.astype(int)
            now_No = i + 1
            while j < np.size(merge_granule):
                new_merge_granule = np.where(merge_judge[merge_granule[j]] == True)[0]
                merge_granule = np.append(merge_granule, new_merge_granule)
                unique, unique_index = np.unique(merge_granule, return_index=True)
                merge_granule = merge_granule[np.sort(unique_index)]
                j = j + 1
            initial_center_cluster2[merge_granule] = now_No
            j = 0
    for i in range(granule_num):
        initial_cluster = np.where(initial_cluster == i + 1, initial_center_cluster2[i], initial_cluster)
    return initial_cluster

def combine3_clu(initial_cluster, cluster_num, distance_metrix):
    now_granule_num = len(np.unique(initial_cluster)) - 1
    for t in range(now_granule_num - cluster_num):
        change_initial_cluster = initial_cluster * 1
        change_initial_cluster = pd.DataFrame(change_initial_cluster)
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        new_label = le.fit_transform(change_initial_cluster.iloc[np.where(initial_cluster != -1)[0]]).reshape(-1, 1) + 1
        change_initial_cluster.iloc[np.where(initial_cluster != -1)[0]] = new_label
        initial_cluster = np.array(change_initial_cluster).reshape(-1,)
        granule_num = len(np.unique(initial_cluster)) - 1
        between_granule_min_dis = np.zeros([granule_num, granule_num])
        for i in range(1, granule_num + 1):
            for j in range(1, granule_num + 1):
                granule_dis_metrix = distance_metrix[np.where(initial_cluster == i)][:, np.where(initial_cluster == j)]
                between_granule_min_dis[i - 1, j - 1] = granule_dis_metrix.min()
        a, b = np.diag_indices_from(between_granule_min_dis)
        between_granule_min_dis[a, b] = np.inf
        Gi, Gj = pd.DataFrame(between_granule_min_dis).stack().idxmin()
        initial_cluster[np.where(initial_cluster == Gj + 1)] = Gi + 1
    return initial_cluster

def run_gfdc(dataset_name, dataSetClass):
    folder_path = './results/GFDC'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    filepath = './Dataset/' + dataSetClass + '/' + dataset_name + '.csv'
    df = pd.read_csv(filepath)
    n = df.shape[0]
    d = df.shape[1] - 1
    X = df.iloc[:, :-1]
    Y = df.iloc[:, -1]
    k = int(np.ceil(np.log2(n)))
    cluster_num = np.size(np.unique(Y))
    distance_metrix = distance_metrix_function(df)
    count = 0
    total_estimate_result = pd.DataFrame()
    while count < 1:
        start_time = datetime.now()
        sparse_degree = calculate_sparse_degree(distance_metrix, n, k)
        all_knn, granule_center, k_radius, max_k_dis, mean_k_dis = granulation(distance_metrix, k, sparse_degree)
        initial_cluster1 = combine1_knn(granule_center, distance_metrix, k, n, all_knn)
        if len(np.unique(initial_cluster1)) - 1 == cluster_num:
            final_cluster = initial_cluster1
        elif len(np.unique(initial_cluster1)) - 1 < cluster_num:
            continue
        else:
            initial_cluster2 = combine2_sim4(initial_cluster1, distance_metrix, sparse_degree)
            if len(np.unique(initial_cluster2)) - 1 == cluster_num:
                final_cluster = initial_cluster2
            elif len(np.unique(initial_cluster2)) - 1 < cluster_num:
                continue
            else:
                initial_cluster3 = combine3_clu(initial_cluster2, cluster_num, distance_metrix)
                final_cluster = initial_cluster3
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        estimate_result = cluster_estimate(Y, final_cluster)
        ACC = clustering_accuracy(Y, final_cluster, cluster_num)
        print_estimate_result = [n, cluster_num, ACC, duration] + estimate_result
        total_estimate_result[count] = print_estimate_result
        count = count + 1
    average_estimate_result = total_estimate_result.mean(axis=1)
    file_path = os.path.join(folder_path, f'GFDC_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(final_cluster, columns=['label']).to_csv(file_path, index_label='index')
    plotScatter("GFDC", dataset_name, X, final_cluster, cluster_num, dataSetClass)
    GFDC_Experiment_result = pd.DataFrame()
    GFDC_Experiment_result[dataset_name] = print_estimate_result
    GFDC_Experiment_result.index = ['#sample', '#class', 'ACC', 'duration', 'purity', 'AC', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI']
    GFDC_Experiment_result.T.to_csv(os.path.join(folder_path, f'GFDC_{dataSetClass}_result_{dataset_name}.csv'))

    return ("GFDC", dataset_name, list(average_estimate_result))
