from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
from datetime import datetime
from sklearn.cluster import KMeans

def run_kmeans(dataset_name, dataSetClass):
    folder_path = './results/KMeans'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    KMeans_result = pd.DataFrame()
    total_estimate_result = pd.DataFrame()
    start_time_pro = datetime.now()
    for i in range(10):
        start_time = datetime.now()
        KMeans_clustering = KMeans(n_clusters=cluster_num).fit_predict(X)
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        ACC = clustering_accuracy(Y, KMeans_clustering, cluster_num)
        estimate_result = cluster_estimate(Y, KMeans_clustering)
        print_estimate_result = [n, d, cluster_num, ACC, duration] + estimate_result
        total_estimate_result[i] = print_estimate_result
        KMeans_result[i] = KMeans_clustering
    end_time_pro = datetime.now()
    duration_pro = (end_time_pro - start_time_pro).total_seconds()
    file_path = os.path.join(folder_path, f'KMeans_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(KMeans_clustering, columns=['label']).to_csv(file_path, index_label='index')
    average_estimate_result = total_estimate_result.mean(axis=1)
    KMeans_Experiment_result = pd.DataFrame()
    KMeans_Experiment_result[dataset_name] = list(average_estimate_result) + [duration_pro]
    plotScatter("KMeans", dataset_name, X, KMeans_clustering, cluster_num, dataSetClass)
    save_results(KMeans_Experiment_result, folder_path, dataSetClass, "KMeans")
    return ("KMeans", dataset_name, list(average_estimate_result) + [duration_pro]) 