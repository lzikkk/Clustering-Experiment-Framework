# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 14:16:21 2025

@author: Administrator
"""

import colorsys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os 
import seaborn as sns
synthetic_dataset = ['Atom','Dartboard2']#['3MC','3-spiral','Cassini','Complex8','Complex9','Compound','Cure-t0-2000n-2D','Donut3','Lsun','Shapes','Sizes5','Smile1','spherical_6_2','Target','Triangle2','Wingnut','Zelnik3','Zelnik5']#,'Atom','Dartboard2'
#dataSetClass="Synthetic"
#dataSetClass="UCI"
#ClusterMethod=["KMeans","RKMeans","GFDC","DBSCAN","SC","DPC","DPCKNN","ECM"]
ClusterMethod=["GBSC"]

def plotScatter(clusterMethod, datasetName, X, label,cluster_num, dataSetClass="Synthetic"):
    if dataSetClass == "UCI":
        return
    
    plt.ioff()
    plt.axis("off")
    sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=label, palette='tab20', s=50, legend=False)

    directory = './ClusterResultPic/'
    os.makedirs(directory, exist_ok=True)
    
    filename = f'{directory}{clusterMethod}_{datasetName}_clusterResult.png'
    plt.savefig(filename)
    plt.close()
    
for Method in ClusterMethod:
    for dataset_name in synthetic_dataset:
        print(Method)
        data_filepath = '../Dataset/Synthetic/' + dataset_name + '.csv'
        label_filepath = 'D:\\lzk\\@PG\\04.G3S1\\论文修改\\科大学报\\修改\\exp\\results\\'+ Method +'\\'+ Method +'_Synthetic_' + dataset_name + '.csv'
        df_data = pd.read_csv(data_filepath)
        df_label = pd.read_csv(label_filepath)
        df = pd.concat([df_data.iloc[:,:-1], df_label.iloc[:,1]], axis=1)
        n = df.shape[0]
        d = df.shape[1]-1
        X = df.iloc[:,:-1]
        Y = df.iloc[:,-1]
        cluster_num = np.size(np.unique(Y))
        print('数据集：', dataset_name, '\n样本数为：', n, '\t类别数为：', cluster_num)
        plotScatter(Method,dataset_name,X,Y,cluster_num)
        print('wancheng')
        