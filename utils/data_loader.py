import os
import pandas as pd
import numpy as np

def load_data(dataset_name, dataSetClass):
    folder_path = os.path.join('.', 'Dataset', dataSetClass)
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"'{folder_path}'路径不存在")
    filepath = os.path.join(folder_path, f'{dataset_name}.csv')
    
    df = pd.read_csv(filepath)
    n = df.shape[0]  # 样本数量
    d = df.shape[1] - 1  # 特征维度（最后一列为目标变量）
    X = df.iloc[:, :-1]  # 特征矩阵
    Y = df.iloc[:, -1]  # 标签向量
    cluster_num = np.size(np.unique(Y))  # 类别数

    return X, Y, n, d, cluster_num