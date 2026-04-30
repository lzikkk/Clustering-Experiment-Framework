# -*- coding: utf-8 -*-
"""
Created on Sat May 11 21:38:04 2024

@author: Administrator
"""

import operator
import numpy as np
import pandas as pd
from numba import jit
from collections import Counter
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

def load_dataset(dataset_name):
    filepath = '.\Dataset\\Synthetic\\' + dataset_name + '.csv'
    df = pd.read_csv(filepath)
    y = df.iloc[:,-1]
    n = df.shape[0]  # 样本数
    cluster_num = np.size(np.unique(df['Class']))  # 簇数
    print('数据集：', dataset_name, '\n样本数为：', n, '\t类别数为：', cluster_num)
    return y, df, n, cluster_num

@jit
def convertEu2R(Euclidean):
    m = Euclidean.shape[0]
    RMatrix = Euclidean.copy()    
    RMatrix_old = np.zeros((m,m))
    flag = True
    while flag:
        flag = False
        for i in range(m):
            for j in range(i + 1, m):
                values = np.min(np.maximum(RMatrix[i], RMatrix[j]))
                RMatrix[i][j] = RMatrix[j][i] = values
        if np.all(RMatrix==RMatrix_old)==False:
            RMatrix_old = RMatrix.copy()
            flag = True
    return RMatrix

def RKMeans(RelationMatrix, centroids, k, EuclideanMatrix):
    m = np.shape(RelationMatrix)[0]
    labels = np.zeros(m).astype(int)
    while True:
        RMatrix=RelationMatrix[:,centroids]
        newLabels = np.argmin(RMatrix, axis=1)
        if np.all(labels==newLabels):
            break
        labels=newLabels
        for cent in range(k):
           select_k=np.where(labels==cent)[0]
           cent_k_list=np.column_stack((select_k,RelationMatrix[select_k,centroids[labels[select_k]]]))
           cent_k_array=np.array(cent_k_list)
           cent_k_dic=dict(Counter(cent_k_array[:,1]))
           cent_k_sortlist=sorted(cent_k_dic.items(),key=operator.itemgetter(1),reverse=True) # 从最密集的区域随机抽取1个数据点
           AtArray_k=np.argwhere(cent_k_array[:,1]==cent_k_sortlist[0][0])
           randAt_k_Array=np.random.randint(AtArray_k.shape[0])
           At=AtArray_k[randAt_k_Array][0]
           centroids[cent]=int(cent_k_array[At,0])
           
    #离群点处理
    min_values = np.min(RMatrix, axis=1)
    min_values_broadcasted = np.expand_dims(min_values, axis=1)
    duplicates = np.sum(RMatrix == min_values_broadcasted,axis=1)>1
    if np.any(duplicates):
        row_indices = np.where(duplicates)[0]
        np.add.at(RMatrix,tuple([row_indices]), EuclideanMatrix[row_indices][:, centroids])
        labels[row_indices] = np.argmin(RMatrix[row_indices])

    return centroids,labels

def getInitialCentroidsFromClasses(dataset_name):
    filepath = '.\Dataset\\Synthetic\\' + dataset_name + '.csv'
    df = pd.read_csv(filepath)
    class_counts = df['Class'].value_counts()
    class_indices = {cls: df[df['Class'] == cls].index.tolist() for cls in class_counts.index}
    K = len(class_counts)
    centroIDs = [np.median(indices) if indices else np.nan for indices in class_indices.values()]
    centroIDs = np.array(centroIDs).astype(int)
    return K, centroIDs

def showResult(dataSet, labels):
    plt.figure()
    numSamples = dataSet.shape[0]
    color = ['#6e9ece','#e6928f','#4e9595','#8d6ab8','#84574d','#efdbb9','#76ba80']#
    for i in range(numSamples):
        plt.plot(dataSet[i, 0], dataSet[i, 1], marker='o', color = color[int(labels[i] % len(color))])
    plt.axis("equal")
    plt.show()
    
synthetic_dataset = ['3MC', '3-spiral']
for dataset_name in synthetic_dataset:
    y, df, n, cluster_num = load_dataset(dataset_name)
    EuclideanMatrix = cdist(df,df,'Euclidean')
    K, centroIDs = getInitialCentroidsFromClasses(dataset_name)
    RelationMatrix = convertEu2R(EuclideanMatrix)
    centroIDs,labels=RKMeans(RelationMatrix, centroIDs, K, EuclideanMatrix)
    showResult(np.array(df), labels)
