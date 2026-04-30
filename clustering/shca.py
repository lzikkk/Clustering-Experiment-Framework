# -*- coding: utf-8 -*-
"""
SHCA clustering algorithm implementation
"""
import numpy as np
import pandas as pd
import itertools
from operator import itemgetter
from sklearn import metrics
from datetime import datetime
import os

from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
from tools.Graph import Graph

def distance_metrix_function(df):
    """计算距离矩阵"""
    dataset = df.iloc[:, :-1]
    distance_metrix = metrics.pairwise_distances(dataset)
    row, col = np.diag_indices_from(distance_metrix)
    distance_metrix[row, col] = 0
    return distance_metrix


def getAvgShortEdge(matrix):
    """计算平均短边长度"""
    avgShortEdge = np.average([min(row[row != 0]) for row in matrix])
    return avgShortEdge


def GetEdgeDict(primList, avgShortEdge, alpha):
    """根据最小生成树和阈值划分边字典"""
    edgeDict = {}
    label = 0
    primArray = np.array(primList)

    for a, b, l in primArray[primArray[:, 2] <= np.abs(alpha) * avgShortEdge, :]:
        newFlag = 1
        for key in edgeDict:
            value = edgeDict[key]
            value_array = np.array(value)
            value_A_list = value_array[:, 0].tolist()
            value_B_list = value_array[:, 1].tolist()
            value_C_list = value_array[:, :2].tolist()
            if [a, b] in value_C_list or [b, a] in value_C_list:
                newFlag = 0
                break
            elif a in value_A_list or a in value_B_list or b in value_A_list or b in value_B_list:
                newFlag = 0
                value.append([a.astype(int), b.astype(int), l])
                break
        if newFlag:
            edgeDict[label] = [[a.astype(int), b.astype(int), l]]
            label += 1

    edges = []
    has_valid_component = any(len(edgeDict[key]) >= 2 for key in edgeDict)

    if has_valid_component:
        for key in list(edgeDict.keys()):
            if len(edgeDict[key]) < 2:
                del edgeDict[key]
            else:
                edges.extend(edgeDict[key])
    else:
        if not edgeDict:
            return {}, [], []
        else:
            key = list(edgeDict.keys())[0]
            edges.extend(edgeDict[key])

    edgeDict_Updated = {i: edgeDict[key] for i, key in enumerate(edgeDict, 0)}
    exist_points = set(np.unique(np.array(edges)[:, :2]).astype(int))
    all_points = set(np.unique(primArray[:, :2]).astype(int))
    outlier_points = list(all_points - exist_points)

    return edgeDict_Updated, outlier_points, list(exist_points)


def SigmaCombine(dataSet, edgeDict, EuclideanMatrix, beta):
    """合并边字典"""
    combineList = []
    for key1 in range(len(edgeDict)):
        points1 = np.unique(np.array(edgeDict[key1])[:, :2]).astype(int)
        for key2 in range(key1 + 1, len(edgeDict)):
            points2 = np.unique(np.array(edgeDict[key2])[:, :2]).astype(int)
            cross_index = np.array(list(itertools.product(points1, points2)))
            cross_index_row = cross_index[:, 0]
            cross_index_col = cross_index[:, 1]
            distances = EuclideanMatrix[cross_index_row, cross_index_col]
            minEdge_idx = np.argmin(distances)
            minEdge = distances[minEdge_idx]
            minPoint1, minPoint2 = cross_index[minEdge_idx]
            edges = np.concatenate((np.array(edgeDict[key1])[:, 2], np.array(edgeDict[key2])[:, 2]))
            edgesAvg = np.average(edges)
            edgeStd = np.std(edges)
            if minEdge < edgesAvg + beta * edgeStd:
                combineList.append([key1, key2, int(minPoint1), int(minPoint2), minEdge])

    for i in range(len(combineList)):
        e = combineList[i]
        if e[0] == e[1]:
            continue
        value1 = edgeDict[e[0]]
        value2 = edgeDict[e[1]]
        value1.append([e[2], e[3], e[4]])
        value1.extend(value2)
        del edgeDict[e[1]]
        for ex in combineList[i + 1:]:
            if ex[0] == e[1]:
                ex[0] = e[0]
            if ex[1] == e[1]:
                ex[1] = e[0]

    edgeDict_Updated = {i: edgeDict[key] for i, key in enumerate(edgeDict, 0)}
    return len(combineList), edgeDict_Updated


def Cluster(cluster_k, edgeDict, outlier_points, exist_points, EuclideanMatrix):
    """聚类处理"""
    edgeDict_len = len(edgeDict)
    if edgeDict_len > cluster_k:
        combineList = []
        for key1 in range(len(edgeDict) - 1):
            points1 = np.unique(np.array(edgeDict[key1])[:, :2]).astype(int)
            combineList_temp = []
            for key2 in range(key1 + 1, len(edgeDict)):
                points2 = np.unique(np.array(edgeDict[key2])[:, :2]).astype(int)
                cross_index = np.array(list(itertools.product(points1, points2)))
                cross_index_row = cross_index[:, 0]
                cross_index_col = cross_index[:, 1]
                distances = EuclideanMatrix[cross_index_row, cross_index_col]
                minEdge_idx = np.argmin(distances)
                minEdge = distances[minEdge_idx]
                minPoint1, minPoint2 = cross_index[minEdge_idx]
                combineList_temp.append([key1, key2, int(minPoint1), int(minPoint2), minEdge])
            sortList_temp = sorted(combineList_temp, key=itemgetter(4))
            combineList.append(sortList_temp[0])
        sortedCombineList = sorted(combineList, key=itemgetter(4))
        
        for i in range(edgeDict_len - cluster_k):
            key1, key2, minPoint1, minPoint2, minEdge = sortedCombineList[i]
            edgeDict[key1].append([minPoint1, minPoint2, minEdge])
            edgeDict[key1].extend(edgeDict[key2])
            del edgeDict[key2]
            for ex in sortedCombineList[i + 1:]:
                if ex[0] == key2:
                    ex[0] = key1
                if ex[1] == key2:
                    ex[1] = key1
        edgeDict = {i: edgeDict[key] for i, key in enumerate(edgeDict, 0)}
    
    if len(outlier_points) > 0:
        cross_index = np.array(list(itertools.product(outlier_points, exist_points)))
        cross_index_row = cross_index[:, 0]
        cross_index_col = cross_index[:, 1]
        distances = EuclideanMatrix[cross_index_row, cross_index_col].reshape(len(outlier_points), len(exist_points))
        minEdge_idx = np.argmin(distances, axis=1)
        for i in range(len(minEdge_idx)):
            outlier_point = outlier_points[i]
            exist_point = exist_points[minEdge_idx[i]]
            for key in edgeDict:
                if exist_point in set(np.unique(np.array(edgeDict[key])[:, :2]).astype(int)):
                    break
            edgeDict[key].append([exist_point, outlier_point, distances[i, minEdge_idx[i]]])
    
    return cluster_k, edgeDict


def convert_edge_dict_to_labels(edgeDict, n_samples):
    """将边字典转换为标签"""
    labels = [-1] * n_samples
    
    for cluster_label, edges in enumerate(edgeDict.values(), start=0):
        points = set()
        for edge in edges:
            points.add(edge[0])
            points.add(edge[1])
        
        for point in points:
            if point < len(labels):
                labels[point] = cluster_label

    return labels


def shca_clustering(X, cluster_k, alpha, beta):
    """SHCA算法的核心聚类逻辑"""
    # 计算距离矩阵
    df = pd.concat([X, pd.Series([0] * len(X))], axis=1)  # 临时添加标签列
    distance_metrix = distance_metrix_function(df)
    EuclideanMatrix = distance_metrix
    
    # 计算平均短边长度
    avgShortEdge = getAvgShortEdge(EuclideanMatrix)
    
    # 构建图并生成最小生成树
    graph = Graph(EuclideanMatrix)
    primList = graph.prim()
    
    # 划分边字典
    edgeDict, outlier_points, exist_points = GetEdgeDict(primList, avgShortEdge, alpha)
    
    # 合并边字典
    combineCount = 2
    while combineCount > 1:
        combineCount, edgeDict = SigmaCombine(X, edgeDict, EuclideanMatrix, beta)
    
    # 聚类处理
    result_K, edgeDict2 = Cluster(cluster_k, edgeDict, outlier_points, exist_points, EuclideanMatrix)
    
    # 转换为标签
    labels = convert_edge_dict_to_labels(edgeDict2, len(X))
    labels = np.array(labels).ravel()
    
    return labels


def run_shca(dataset_name, dataSetClass):
    """运行SHCA聚类算法"""
    folder_path = './results/SHCA'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    cluster_k = cluster_num
    
    # 1. 粗搜索
    alpha_range_coarse = np.arange(1, 3, 0.5)
    beta_range_coarse = np.arange(0, 5, 0.5)
    best_AMI = -1
    best_FMI = -1
    best_alpha = None
    best_beta = None
    best_labels = None
    best_duration = None
    best_ACC = None
    best_estimate_result = None
    start_time_pro = datetime.now()
    for alpha in alpha_range_coarse:
        for beta in beta_range_coarse:
            start_time = datetime.now()
            labels = shca_clustering(X, cluster_k, alpha, beta)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            estimate_result = cluster_estimate(Y, labels)
            ACC = clustering_accuracy(Y, labels, cluster_num)
            AMI = estimate_result[6]  # AMI索引
            FMI = estimate_result[11]  # FMI索引
            if AMI == 1.0 or FMI == 1.0:
                best_AMI = AMI
                best_FMI = FMI
                best_alpha = alpha
                best_beta = beta
                best_labels = labels
                best_duration = duration
                best_ACC = ACC
                best_estimate_result = estimate_result
                break
            if AMI > best_AMI and FMI > best_FMI:
                best_AMI = AMI
                best_FMI = FMI
                best_alpha = alpha
                best_beta = beta
                best_labels = labels
                best_duration = duration
                best_ACC = ACC
                best_estimate_result = estimate_result
    # 2. 细搜索
    alpha_range_fine = np.arange(best_alpha - 0.5, best_alpha + 0.5 + 1e-8, 0.1)
    beta_range_fine = np.arange(best_beta - 0.5, best_beta + 0.5 + 1e-8, 0.1)
    for alpha in alpha_range_fine:
        for beta in beta_range_fine:
            start_time = datetime.now()
            labels = shca_clustering(X, cluster_k, alpha, beta)
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            estimate_result = cluster_estimate(Y, labels)
            ACC = clustering_accuracy(Y, labels, cluster_num)
            AMI = estimate_result[6]  # AMI索引
            FMI = estimate_result[11]  # FMI索引
            if AMI == 1.0 or FMI == 1.0:
                best_AMI = AMI
                best_FMI = FMI
                best_alpha = alpha
                best_beta = beta
                best_labels = labels
                best_duration = duration
                best_ACC = ACC
                best_estimate_result = estimate_result
                break
            if AMI > best_AMI and FMI > best_FMI:
                best_AMI = AMI
                best_FMI = FMI
                best_alpha = alpha
                best_beta = beta
                best_labels = labels
                best_duration = duration
                best_ACC = ACC
                best_estimate_result = estimate_result
    end_time_pro = datetime.now()
    duration_pro = (end_time_pro - start_time_pro).total_seconds()
    # 保存结果
    file_path = os.path.join(folder_path, f'SHCA_{dataSetClass}_{dataset_name}.csv')
    result_df = pd.DataFrame({'label': best_labels, 'label_true': Y})
    result_df.to_csv(file_path)
    # 构建结果
    print_estimate_result = [n, d, cluster_num, best_ACC, best_duration, 
                           best_alpha, best_beta] + best_estimate_result + [duration_pro]
    SHCA_Experiment_result = pd.DataFrame()
    SHCA_Experiment_result[dataset_name] = print_estimate_result
    plotScatter("SHCA", dataset_name, X, best_labels, cluster_num, dataSetClass)
    # 设置索引名称以匹配save_results函数的要求
    SHCA_Experiment_result.index = ['#sample', '#dimension', '#class', 'ACC', 'Duration', 'best_alpha', 'best_beta', 'AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI', 'Duration_pro']
    SHCA_Experiment_result.T.to_csv(os.path.join(folder_path, f'SHCA_{dataSetClass}_result_average.csv'))
    return ("SHCA", dataset_name, print_estimate_result) 