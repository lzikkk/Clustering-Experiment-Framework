from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
import time
from sklearn.cluster import SpectralClustering

class GB:
    def __init__(self, data, label):  # Data is labeled data, the penultimate column is label, and the last column is index
        self.data = data
        self.center = self.data.mean(0)# According to the calculation of row direction, the mean value of all the numbers in each column (that is, the center of the pellet) is obtained
        self.radius = self.get_radius()
        self.flag = 0
        self.label = label
        self.num = len(data)
        self.out = 0
        self.size = 1
        self.overlap = 0
        self.hardlapcount = 0 
        self.softlapcount = 0
    def get_radius(self):
        return max(((self.data - self.center) ** 2).sum(axis=1) ** 0.5)


def get_density_volume(gb):
    num = len(gb)
    center = gb.mean(0)
    diffMat = np.tile(center, (num, 1)) - gb
    sqDiffMat = diffMat ** 2
    sqDistances = sqDiffMat.sum(axis=1)
    distances = sqDistances ** 0.5
    sum_radius = 0
    #radius = max(distances)
    for i in distances:
        sum_radius = sum_radius + i
    mean_radius = sum_radius/num
    #dimension = len(gb[0])
    if mean_radius!=0:
        density_volume = num/(sum_radius)
    else:
        density_volume = num

    return density_volume

# 粒球生成核心函数
def division_2_2(gb_list,n):
    gb_list_new_2 = []
    for gb in gb_list:
        if(len(gb) >=8):
           ball_1,ball_2 = spilt_ball_2(gb)
           density_parent = get_density_volume(gb)
           density_child_1 = get_density_volume(ball_1)
           density_child_2 = get_density_volume(ball_2)
           w = len(ball_1)+len(ball_2)
           w1 = len(ball_1)/w
           w2 = len(ball_2)/w
           w_child = (w1*density_child_1+w2*density_child_2)
           #t1 = ((density_child_1 > density_parent)&(density_child_2 > density_parent))
           t2 = (w_child > density_parent)
           #t3 = ((len(ball_1) >4) & (len(ball_2) >4))
           if (t2):
               gb_list_new_2.extend([ball_1,ball_2])
           else:
               gb_list_new_2.append(gb)
        else:
          gb_list_new_2.append(gb)  
        
    return gb_list_new_2
    
def spilt_ball_2(data):
    ball1 = []
    ball2 = []
    n,m = data.shape
    X = data.T
    G = np.dot(X.T,X)
    H = np.tile(np.diag(G),(n,1))
    D = np.sqrt(H + H.T-G*2)
    r,c = np.where(D == np.max(D))
    r1 = r[1]
    c1 = c[1]
    for j in range(0,len(data)):
        if D[j,r1] < D[j,c1]:
            ball1.extend([data[j,:]])
        else:
            ball2.extend([data[j,:]])
    ball1 = np.array(ball1)
    ball2 = np.array(ball2)
    return [ball1, ball2]

def get_radius(gb):
    num = len(gb)
    center = gb.mean(0)
    diffMat = np.tile(center, (num, 1)) - gb
    sqDiffMat = diffMat ** 2
    sqDistances = sqDiffMat.sum(axis=1)
    distances = sqDistances ** 0.5
    radius = max(distances)
    return radius

def normalized_ball(gb_list,radius_detect):
    gb_list_temp = []
    for gb in gb_list:
        if (len(gb)<2):
            gb_list_temp.append(gb)
        else:
            ball_1,ball_2 = spilt_ball_2(gb)
            if(get_radius(gb) <= 2*radius_detect):
                gb_list_temp.append(gb)
            else:
                gb_list_temp.extend([ball_1,ball_2])
    
    return gb_list_temp

def run_gbsc(dataset_name, dataSetClass, ClusterMethod):
    if "GBSC" in ClusterMethod:
        #print("GBSC")
        folder_path = './results/GBSC'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        GBSC_Experiment_result = pd.DataFrame()
        
        # 根据数据集类型选择不同的处理函数
        if dataSetClass == "Synthetic":
            from tools.GranularBallSynthetic import getGranularBall
            #dataset=synthetic_dataset
        else:
            from tools.GranularBallUCI import getGranularBall
            #dataset=UCI_Dataset
    
        
        # 数据加载
        X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
        #print(f'数据集: {dataset_name}, 样本数: {n}, 类别数: {cluster_num}')
        total_estimate_result = pd.DataFrame()
        # 内存和计时
        #gc.collect()
        time1 = time.time()
        
        # 调用GBSC核心函数
        if dataSetClass == "Synthetic":
            data, gb_list, data_num = getGranularBall(dataset_name,X)
        else:
            target, data, gb_list, data_num = getGranularBall(dataset_name,X, Y)
        
        # 添加粒球中心
        gb_dist = {}
        for i, ball in enumerate(gb_list):
            gb_dist[i] = GB(ball, i)
        
        # 构建亲和矩阵
        X_centers = [gb.center for gb in gb_dist.values()]
        R = [gb.radius for gb in gb_dist.values()]
        affinity = []
        deta = 0.1  # 高斯核参数
        
        for x in range(len(gb_dist)):
            row = []
            for y in range(len(gb_dist)):
                if x == y:
                    row.append(0)
                else:
                    value = -1 * (np.linalg.norm(X_centers[x] - X_centers[y]) - R[x] - R[y])
                    row.append(np.exp(value / (2 * deta**2)))
            affinity.append(row)
        
        affinity = np.array(affinity)
        # 谱聚类
        clustering = SpectralClustering(
            n_clusters=cluster_num,
            affinity="precomputed",
            assign_labels="discretize"
        ).fit(affinity)
        
        # 分配标签
        for i in range(len(gb_dist)):
            gb_dist[i].label = clustering.labels_[i]
        
        labels = []
        for i in range(len(data)):
            for j in range(len(gb_dist)):
                if data[i] in gb_dist[j].data:
                    labels.append(gb_dist[j].label)
                    break
        
        # 评估和输出
        time2 = time.time()
        duration = time2 - time1
        
        # 聚类评估
        estimate_result = cluster_estimate(Y, np.array(labels))
        
        #print(f'耗时: {duration:.2f}s, 内存: {info_end-info_start:.2f}KB')
        
        # 保存结果
        file_path = os.path.join(folder_path, f'GBSC_{dataSetClass}_{dataset_name}.csv')
        pd.DataFrame(labels, columns=['label']).to_csv(file_path, index_label='index')
        
        ACC = clustering_accuracy(Y, labels, cluster_num)
        print_estimate_result = [n,d, cluster_num, ACC, duration] + estimate_result

        # 记录实验结果
        GBSC_Experiment_result[dataset_name] = list(print_estimate_result)+[duration]
        
        plotScatter("GBSC", dataset_name, X, labels, cluster_num,dataSetClass)
        # 保存所有实验结果
        save_results(GBSC_Experiment_result, folder_path, dataSetClass, "GBSC")
    return ("GBSC", dataset_name, list(print_estimate_result)) 