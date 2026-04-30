from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from collections import Counter
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
from numba import jit
from scipy import stats

@jit
def convertEu2R(Euclidean):
    m = Euclidean.shape[0]
    RMatrix = Euclidean.copy()
    RMatrix_old = np.zeros((m, m))
    flag = True
    while flag:
        flag = False
        for i in range(m):
            for j in range(i + 1, m):
                values = np.min(np.maximum(RMatrix[i], RMatrix[j]))
                RMatrix[i][j] = RMatrix[j][i] = values
        if np.all(RMatrix == RMatrix_old) == False:
            RMatrix_old = RMatrix.copy()
            flag = True
    return RMatrix

def getInitialCentroidsFromClasses(filepath):
    df = pd.read_csv(filepath)
    class_counts = df.iloc[:, -1].value_counts()
    class_indices = {cls: df[df.iloc[:, -1] == cls].index.tolist() for cls in class_counts.index}
    K = len(class_counts)
    centroIDs = [np.random.choice(indices) if indices else np.nan for indices in class_indices.values()]
    centroIDs = np.array(centroIDs).astype(int)
    return K, centroIDs

def identify_outliers_easy(RMatrix, labels, EuclideanMatrix, centroids, rectification):
    if 'easy' not in rectification:
        return labels
    min_values = np.min(RMatrix, axis=1)
    min_values_broadcasted = np.expand_dims(min_values, axis=1)
    duplicates = np.sum(RMatrix == min_values_broadcasted, axis=1) > 1
    if np.any(duplicates):
        row_indices = np.where(duplicates)[0]
        mask = np.full_like(EuclideanMatrix, False)
        np.fill_diagonal(mask, True)
        for idx in row_indices:
            mask[idx, row_indices] = True
        tempMatrix = np.where(mask, np.inf, EuclideanMatrix)
        nearest_neighbors = np.argmin(tempMatrix[row_indices], axis=1)
        labels[row_indices] = labels[np.argmin(EuclideanMatrix[nearest_neighbors], axis=1)]
    return labels

def correct_density_discrepancy(dataSet, labels, RelationMatrix, RMatrix, centroids, rectification):
    if 'A' not in rectification:
        return labels
    dataSet = np.array(dataSet)
    RelationMatrix_Zscore = (RelationMatrix - np.mean(RelationMatrix)) / np.std(RelationMatrix)
    class_std = np.array([np.std(RelationMatrix_Zscore[labels == k][:, labels == k]) for k in range(len(np.unique(labels)))])
    least_std_class = np.argmin(class_std)
    least_std_indices = np.where(labels == least_std_class)[0]
    Virtualcenter = np.mean(dataSet[least_std_indices], axis=0)
    complex_positions = dataSet - Virtualcenter.reshape(1, -1)
    complex_positions = complex_positions[:, 0] + complex_positions[:, 1] * 1j
    Rcol = RMatrix[least_std_indices, labels[np.where(labels == least_std_class)]]

    mode = stats.mode(Rcol)[0][0]
    outlier_indices = least_std_indices[Rcol > mode * (1 + 3 * class_std[least_std_class])]
    filtered_least_std_indices = np.setdiff1d(least_std_indices, outlier_indices)
    modules = np.abs(complex_positions[filtered_least_std_indices])
    angles = np.angle(complex_positions[filtered_least_std_indices])
    modules_outlier = np.abs(complex_positions[outlier_indices])
    angles_outlier = np.angle(complex_positions[outlier_indices])
    angle_tolerance_radians = np.radians(5)
    angle_diffs = np.abs(np.subtract.outer(angles, angles_outlier.reshape(-1, 1)))
    within_angle = (angle_diffs <= angle_tolerance_radians).any(axis=1)
    closer_modules = modules < modules_outlier.reshape(-1, 1)
    combined_condition = within_angle & closer_modules.any(axis=1)
    count_outer_indices = [filtered_least_std_indices[combined_condition[:, i]] for i in range(outlier_indices.size)]
    outer_indices = [i for i, arr in enumerate(count_outer_indices) if arr.size > 0]
    if len(outer_indices) == 0:
        labels_rows = labels[least_std_indices]
        labels_rows[Rcol > mode * (1 + 3 * class_std[least_std_class])] = labels[np.argmax(least_std_class)]
        labels[least_std_indices] = labels_rows
    return labels

def RKMeans(dataSet, RelationMatrix, centroids, k, EuclideanMatrix, dataset_name,rectification=''):
    m = np.shape(RelationMatrix)[0]
    labels = np.zeros(m).astype(int)
    t=0
    Centroid=[]
    Cent_k_sortlist=[]
    current_freq_values = [np.nan] * k
    while True:
        RMatrix = RelationMatrix[:, centroids]
        newLabels = np.argmin(RMatrix, axis=1)
        if np.all(labels == newLabels):
            t+=1
            Centroid.append(centroids.copy())                
            # 新增：收集当前10次迭代中每个簇的最频繁关系值
            if 'current_freq_values' in locals():
                Cent_k_sortlist.append(current_freq_values.copy())
            
            if t == 10:
                # 1. 保存质心Centroid（同方案1）
                centroid_df = pd.DataFrame(
                    Centroid,
                    columns=[f'Centroid_{i}' for i in range(k)]
                )
                centroid_df.insert(0, 'Record_Time', range(1, len(centroid_df) + 1))
                save_path_centroid = f'./results/RKMeans/centroid_{dataset_name}.csv'
                save_dir = os.path.dirname(save_path_centroid)
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                centroid_df.to_csv(save_path_centroid, index=False, encoding='utf-8')
                
                # 2. 保存Cent_k_sortlist（修复后的数据，10行k列）
                if len(Cent_k_sortlist) >= 10:
                    Cent_df = pd.DataFrame(
                        Cent_k_sortlist[:10],  # 取前10次有效数据
                        columns=[f'Cluster_{i}_Freq_Relation' for i in range(k)]  # 列名：簇+最频繁关系值
                    )
                    Cent_df.insert(0, 'Record_Time', range(1, len(Cent_df) + 1))
                    save_path_cent = f'./results/RKMeans/cent_{dataset_name}.csv'
                    Cent_df.to_csv(save_path_cent, index=False, encoding='utf-8')
                break
        else:
            # 标签未稳定时，更新标签和质心，并收集每个簇的最频繁关系值
            labels = newLabels
            current_freq_values = [np.nan] * k  # 初始化当前迭代的k个簇结果（避免空值）
            for cent in range(k):
                select_k = np.where(labels == cent)[0]
                if len(select_k) == 0:
                    continue
                
                # 计算当前簇的关系值并排序
                cent_k_list = np.column_stack((select_k, RelationMatrix[select_k, centroids[labels[select_k]]]))
                cent_k_array = np.array(cent_k_list)
                cent_k_dic = dict(Counter(cent_k_array[:, 1]))
                cent_k_sortlist = sorted(cent_k_dic.items(), key=lambda x: x[1], reverse=True)
                
                # 记录当前簇的最频繁关系值
                current_freq_values[cent] = cent_k_sortlist[0][0] if cent_k_sortlist else np.nan
                
                # 更新质心（同方案1）
                AtArray_k = np.argwhere(cent_k_array[:, 1] == cent_k_sortlist[0][0])
                randAt_k_Array = np.random.randint(AtArray_k.shape[0])
                At = AtArray_k[randAt_k_Array][0]
                centroids[cent] = int(cent_k_array[At, 0])
    labels = identify_outliers_easy(RMatrix, labels, EuclideanMatrix, centroids, rectification)
    labels = correct_density_discrepancy(dataSet, labels, RelationMatrix, RMatrix, centroids, rectification)
    return centroids, labels

def run_rkmeans(dataset_name, dataSetClass):
    folder_path = './results/RKMeans'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    filepath = './Dataset/' + dataSetClass + '/' + dataset_name + '.csv'
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    X_scaled = StandardScaler().fit_transform(X)
    count = 0
    total_estimate_result = pd.DataFrame()
    while count < 1:
        distance_metrix = cdist(X_scaled, X_scaled, 'euclidean')
        EuclideanMatrix = distance_metrix
        K, centroIDs = getInitialCentroidsFromClasses(filepath)
        start_time_pro = datetime.now()
        RelationMatrix = convertEu2R(EuclideanMatrix)
        start_time = datetime.now()
        centroids, labels = RKMeans(X_scaled, RelationMatrix, centroIDs, K, EuclideanMatrix, dataset_name)
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        duration_pro = (end_time - start_time_pro).total_seconds()
        estimate_result = cluster_estimate(Y, labels)
        ACC = clustering_accuracy(Y, labels, cluster_num)
        print_estimate_result = [n, cluster_num, ACC, duration, duration_pro] + estimate_result
        total_estimate_result[count] = print_estimate_result
        count = count + 1
    file_path = os.path.join(folder_path, f'RKMeans_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(labels, columns=['label']).to_csv(file_path, index_label='index')
    average_estimate_result = total_estimate_result.mean(axis=1)
    RKmeans_Experiment_result = pd.DataFrame()
    RKmeans_Experiment_result[dataset_name] = average_estimate_result
    plotScatter("RKMeans", dataset_name, X, labels, cluster_num, dataSetClass)
    RKmeans_Experiment_result.index = ['#sample','#class','ACC','Duration','Duration_pro','AC','purity','RI','ARI','NI','NMI','AMI','homogeneity','completeness','V-measure','si-score','FMI']
    RKmeans_Experiment_result.T.to_csv('./'+folder_path+'/RKMeans_'+ dataSetClass +'_result_average.csv')
    return ("RKMeans", dataset_name, list(average_estimate_result)) 