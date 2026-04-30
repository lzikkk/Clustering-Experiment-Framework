'''
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
#from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn import metrics
import math
from math import fsum
#from collections import Counter
#import sys
#import os
#sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tools.FileOperator import FileOperator
from tools.FileOperatoruci import FileOperatoruci
from tools.PrintFigures import PrintFigures
from tools.Dempster import MassFunction
from utils.logger_config import logger
#.adjusted_rand_score
class BFCM:
    def __init__(self, K, r, m):
        self.fo = FileOperator()
        self.fouci = FileOperatoruci()
        self.pf = PrintFigures()
        self.max_iter = 100
        self.Eps = 10**(-6)
        # self.Eps = 0.15
        self.MAX = 10000000000
        self.size, self.dim = 0, 0
        self.k = K
        self.r1 = r
        self.m = m

    def distance(self, point, center):  # 计算欧式距离
        """
        该函数计算2点之间的距离（作为列表）。我们指欧几里德距离。        闵可夫斯基距离
        """
        if len(point) != len(center):
            return -1
        dummy = 0.0
        for i in range(0, len(point)):
            dummy += abs(point[i] - center[i]) ** 2
        return math.sqrt(dummy)

    # 获取两点间的距离矩阵
    def get_Distance(self):
        dist = np.zeros((self.size, self.size))
        for i in range(self.size):
            for j in range(i + 1, self.size):
                dd = np.linalg.norm(self.data[i] - self.data[j])
                dist[i, j] = dd
                dist[j, i] = dd
        return dist

    # 获取自然近邻值
    def get_K(self, dist):
        r = 1
        flag = 0
        size = len(dist)
        nb = np.zeros(size)
        KNN = []
        RNN = []
        dist_arg = np.argsort(dist, axis=1)
        for i in range(self.size):
            if i != dist_arg[i][0]:
                temp = int(np.where(dist_arg[i] == i)[0])
                dist_arg[i][temp] = dist_arg[i][0]
                dist_arg[i][0] = i
        for i in range(size):
            KNN.append([])
            RNN.append([])
        while flag == 0:  # 和原文一样，只不过加上了减掉了自己而已
            count2 = 0
            NN = []
            for i in range(size):
                k = dist_arg[i, r]
                KNN[i].append(k)
                RNN[k].append(i)
                nb[k] += 1
            for i in range(self.size):
                NN.append(list(set(KNN[i]) & set(RNN[i])))
                if nb[i] == 0:
                    count2 += 1
            r = r + 1
            if r == self.k + 1:
                break
        return KNN, RNN

    def NN_Search(self, dist):
        size = len(dist)
        r = 1
        flag = 0
        nb = np.zeros(size)
        count = 0
        count1 = 0
        count2 = 0
        KNN = []
        RNN = []
        for i in range(size):
            KNN.append([])
            RNN.append([])
        while flag == 0:  # 和原文一样，只不过加上了减掉了自己而已
            count2 = 0
            NN = []
            for i in range(size):
                k = dist[i, r]
                KNN[i].append(k)
                RNN[int(k)].append(i)
                nb[int(k)] += 1
            for i in range(size):
                NN.append(list(set(KNN[i]) & set(RNN[i])))
                if nb[i] == 0:
                    count2 += 1
            r = r + 1
            if count1 == count2:
                count += 1
            else:
                count = 1
            if count2 == 0 or count >= 2:
                logger.info(count)
                flag = 1
            count1 = count2
        neigh_bor_sum = r - 1
        logger.info(neigh_bor_sum)
        return neigh_bor_sum

    # 求分位数
    def quantile_exc(self, data, n):
        dic = {}
        a = 1
        data = list(data)
        for i in data:
            dic[a] = i
            a = a + 1
        value = ((a - 1) * n)
        return dic[math.ceil(value)]

    def get_gamma(self, dist, KNN):
        gamma = np.zeros(self.size)
        for i in range(self.size):
            gamma[i] = self.quantile_exc(dist[i, KNN[i]], 0.25)
        return gamma

    def get_phi(self, dist, KNN, RNN, gamma):
        phi = np.zeros((self.size, self.k))
        for i in range(self.size):
            for j in range(self.k):
                if i in KNN[KNN[i][j]]:
                    phi[i][j] = dist[i][KNN[i][j]] ** 2 / (gamma[i] ** 2)
                else:
                    phi[i][j] = dist[i][KNN[i][j]] ** 2 * (len(RNN[int(KNN[i][j])]) + 1) / (gamma[i] ** 2)
        return phi

    def get_M(self, phi):
        M = np.zeros((self.size, self.k, 2))
        for i in range(self.size):
            for j in range(self.k):
                M[i][j][0] = np.exp(-phi[i][j])
                M[i][j][1] = 1 - M[i][j][0]
        return M

    def get_Belief(self, M):
        Belief = np.zeros(self.size)
        for i in range(self.size):
            Mass = []
            Ed = []
            for j in range(self.k):
                m = MassFunction({'A': M[i][j][0], 'AB': M[i][j][1]})
                Mass.append(m)
            L = list(m)
            sum_w = fsum([m.get_Ed() for m in Mass])
            for j in range(self.k):
                Ed.append(Mass[j].get_Ed() / sum_w)
            m_all = MassFunction()
            for h in range(2):
                sum_h = fsum([Ed[j] * list(Mass[j].items())[h][1] for j in range(self.k)])
                m_all[L[h]] = sum_h
            m_com = m_all.copy()
            # for j in range(int((self.k-1)/2)):
            for j in range(int(np.sqrt(self.k))):
                m_com = m_com.combine_conjunctive(m_all)
            Belief[i] = list(m_com.items())[0][1]
        return Belief

    def get_Delta(self, belief, dist):
        delta_distance = np.zeros(self.size)
        max_belief = np.max(belief)
        for i in range(self.size):
            if belief[i] != max_belief:
                min_dis = np.inf
                for j in range(self.size):
                    if belief[j] > belief[i] and dist[i, j] < min_dis:
                        min_dis = dist[i, j]
                delta_distance[i] = min_dis
        delta_distance[np.where(belief == max_belief)[0]] = np.max(delta_distance)
        return delta_distance

    # 获取初始聚类中心
    def identifyCenters(self, belief, delta):
        thDelta = np.std(delta)
        thBelief = np.mean(belief)
        # centers = np.ones(self.size) * -1
        V_number = []
        cNum = 1
        for i in range(self.size):
            if belief[i] >= thBelief and delta[i] >= 2 * thDelta:  # 只有大于thDel和thRho的点才能看成是中心
                # centers[i] = cNum - 1
                V_number.append(i)
                cNum += 1
        # logger.info(V_number)
        return V_number

    def calculate_mean(self):
        data_mean = np.mean(self.data, axis=0)
        dis_mean = np.mean([np.linalg.norm(self.data[i] - data_mean) ** 2 for i in range(self.size)])
        return dis_mean

    def calculate_d_mean(self, KNN, dist):
        sum = 0
        for i in range(self.size):
            sum += np.sum(dist[i, KNN[i]])
        d = sum / self.size

        return d

    # 初始化算法的一些参数
    def initial(self, belief, delta):
        V_number = self.identifyCenters(belief, delta)
        V = self.data[V_number]
        V_ = list(set([tuple(t) for t in V]))
        V = np.array(V_)
        c = V.shape[0]
        A = []
        U = self.Initial_U(V, c)
        init_label = np.argmax(U, axis=1)
        # logger.info(c)
        # self.pf.logger.info_fcm_center(self.data, V, 0,self.name)
        for j in range(c):
            length = len(np.where(init_label == j)[0])
            A.append(length / self.size)

        r1 = self.r1
        r2 = 1
        return r1, r2, c, A, V, U

    def Initial_U(self, V, c):
        U = []
        dis_V = []
        flag = np.ones(self.size) * -1
        for i in range(self.size):
            temp = []
            for j in range(c):
                if np.linalg.norm(self.data[i] - V[j]) == 0:
                    flag[i] = j
                temp.append(np.linalg.norm(self.data[i] - V[j]))
            dis_V.append(temp)
        for i in range(self.size):
            temp = []
            if flag[i] != -1:
                for k in range(c):
                    if k != flag[i]:
                        temp.append(0)
                    else:
                        temp.append(1)
            else:
                for k in range(c):
                    fenmu = 0
                    for t in range(c):
                        fenmu += (dis_V[i][k] ** 2 / dis_V[i][t] ** 2) ** (1 / (self.m - 1))
                    temp.append(1 / fenmu)
            U.append(temp)
        return U

    # 更新过渡隶属度矩阵\隶属度矩阵
    def update_U(self, A, V, r1, c):
        U = []
        dis_V = []
        for i in range(self.size):
            temp = []
            for j in range(c):
                temp.append(np.linalg.norm(self.data[i] - V[j]) ** 2)
            dis_V.append(temp)
        if r1 == 0:
            U = self.Initial_U(V, c)
        else:
            for i in range(self.size):
                temp = []
                for k in range(c):
                    fenmu = 0
                    for t in range(c):
                        fenmu += ((dis_V[i][k] - r1 * math.log(A[k])) / (dis_V[i][t] - r1 * math.log(A[t]))) ** (1 / (self.m - 1))
                    temp.append(1 / fenmu)
                U.append(temp)
        return U

    # 获取过渡中心矩阵\中心矩阵
    def update_V(self, U, c):
        V = []
        for k in range(c):
            temp = []
            for s in range(self.dim):
                fenmu = 0
                fenzi = 0
                for i in range(self.size):
                    fenmu += U[i][k] ** self.m
                    fenzi += U[i][k] ** self.m * self.data[i][s]
                temp.append(fenzi / fenmu)
            V.append(temp)
        return V

    # 计算过渡中心矩阵和上一轮的中心矩阵之间的距离
    def calculate_VD(self, V_last, V, c):
        VD = []
        for i in range(c):
            VD.append(np.linalg.norm(V[i] - V_last[i]))
        return VD

    # 计算样本点和上一轮的中心矩阵之间的距离
    def calculate_XVD(self, V_last, c):
        XVD = []
        for i in range(self.size):
            temp = []
            for j in range(c):
                temp.append(np.linalg.norm(self.data[i] - V_last[j]))
            XVD.append(temp)
        return XVD

    # 计算样本点和上一轮的中心矩阵之间的Dit
    def calculate_D(self, A, XVD, c, r1):
        D = []
        for i in range(self.size):
            temp = []
            for t in range(c):
                temp.append(XVD[i][t] ** 2 - r1 * math.log(A[t]))
            D.append(temp)
        return D

    # D是样本点和上一轮的中心矩阵之间的D指标，VD是过渡中心矩阵和上一轮中心矩阵之间的距离，XVD是样本点和上一轮中心矩阵之间的距离
    def calculate_XQT(self,D,VD,XVD):
        D_argsort = np.argsort(D,axis=1)
        XQT = []
        VD_max = np.max(VD)#变化最大的中心矩阵距离
        D_min = [D_argsort[i][0] for i in range(self.size)]#样本点在上一轮隶属度最高的中心
        try:
            D_second = [D_argsort[i][1] for i in range(self.size)]#样本点在上一轮隶属度第二高的中心
        except Exception as e:
            logger.error(f"BFCM报错: {str(e)}", exc_info=True)
            return 1
        for i in range(self.size):
            D_min_i = D[i][D_min[i]]#Di(1)
            D_second_i = D[i][D_second[i]]#Di(2)
            VD_min_i = VD[D_min[i]]
            XVD_second_i = XVD[i][D_second[i]]
            XVD_min_i = XVD[i][D_min[i]]
            if (D_second_i - 2 * XVD_second_i * VD_max + VD_max ** 2) >= (D_min_i + 2 * XVD_min_i * VD_min_i + VD_min_i ** 2):
                XQT.append(i)
        return XQT
    # 根据XQT更新隶属度矩阵
    def update_U_XQT(self, D, U, XQT, c):
        min_center = np.argmin(D, axis=1)
        max_center = np.argmax(D, axis=1)
        D_min = [D[i][min_center[i]] for i in range(self.size)]
        D_max = [D[i][max_center[i]] for i in range(self.size)]
        for i in range(self.size):
            if i in XQT:
                Mi = 1 / (1 + (c - 1) * (D_min[i] / D_max[i]) ** (1 / (self.m - 1)))
                U_i_min = U[i][min_center[i]]
                for j in range(c):
                    if j == min_center[i]:
                        U[i][j] = Mi
                    else:
                        if U_i_min == 1:
                            U[i][j] = 0
                        else:
                            U[i][j] = U[i][j] * (1 - Mi) / (1 - U_i_min)
        return U

    # 根据U,A来更新新的概率矩阵
    def update_A(self, U, A, r1, r2, c):
        A_new = []
        sum_AlnA = 0
        fenmu = 0
        for t in range(c):
            sum_AlnA += A[t] * math.log(A[t])
        for i in range(self.size):
            for k in range(c):
                fenmu += U[i][k] ** self.m / self.size
        for k in range(c):
            temp_first = 0
            for i in range(self.size):
                temp_first += U[i][k] ** self.m
            temp_first = temp_first / self.size
            A_new.append((temp_first + r2 / r1 * A[k] * (math.log(A[k]) - sum_AlnA)) / fenmu)
        return A_new

    # 更新权重r2
    def update_r2(self, A_new, A, U, c, r1):
        n = min(1, 2 / (self.dim ** (int(self.dim / 2 - 1))))
        temp_r2 = 0
        for k in range(c):
            temp_r2 += np.exp(-n * self.size * abs(A_new[k] - A[k])) / c
        max_U = 0
        max_A = np.max(A)
        sum_U = 0
        for k in range(c):
            temp = 0
            for i in range(self.size):
                temp += U[i][k] ** self.m
                sum_U += U[i][k] ** self.m
            if temp / self.size > max_U:
                max_U = temp / self.size
        sum_U = sum_U / self.size
        A_temp = 0
        for t in range(c):
            A_temp += A[t] * math.log(A[t])
        temp = r1 * (sum_U - max_U) / (-A_temp * max_A)
        r2 = min(temp, temp_r2)
        return r2

    # 计算要舍弃的聚类
    def discard_class(self, A, c):
        DC = []  # discard class
        for i in range(c):
            if A[i] < 1 / self.size:
                DC.append(i)
        new_c = c - len(DC)
        return DC, new_c

    # 规范化概率矩阵和隶属度矩阵
    def normalize_A_U(self, A, U, DC, c, new_c):
        nor_A = []
        nor_U = []
        sum_A = 0
        for t in range(c):
            if t not in DC:
                sum_A += A[t]
        for k in range(c):
            if k not in DC:
                nor_A.append(A[k] / sum_A)
        for i in range(self.size):
            sum_Ui = 0
            temp = []
            for t in range(c):
                if t not in DC:
                    sum_Ui += U[i][t]
            if sum_Ui == 0:
                for k in range(c):
                    if k not in DC:
                        temp.append(1 / new_c)
            else:
                for k in range(c):
                    if k not in DC:
                        temp.append(U[i][k] / sum_Ui)
            nor_U.append(temp)
        return nor_A, nor_U

    def iteration(self, belief, delta):
        # V是上一轮的，V_是过渡矩阵
        r1, r2, c, A, V, U = self.initial(belief, delta)
        t = 0
        V_last = V.copy()
        flag = 0
        class_num = np.zeros(50)
        temp1 = r1
        temp2 = r2
        while True:
            U_ = self.update_U(A, V, r1, c)  # 过渡隶属度矩阵
            V_ = self.update_V(U_, c)  # 过渡中心矩阵
            XVD = self.calculate_XVD(V, c)  # 样本点和上一轮中心矩阵之间的距离
            VD = self.calculate_VD(V, V_, c)  # 过渡中心矩阵和上一轮中心矩阵的移动距离
            D = self.calculate_D(A, XVD, c, r1)  # 样本点和上一轮中心矩阵之间的基于U的距离Dit=|r1 * lnat| + XVD[i][t] ** 2
            XQT = self.calculate_XQT(D, VD, XVD)  # 返回XQT
            if XQT == 1:
                return None, None, None
            U = self.update_U_XQT(D, U_, XQT, c)  # 计算真正的隶属度矩阵
            if flag == 0:
                r1 = temp1 * np.exp(-t / 100)
                A_new = self.update_A(U, A, r1, r2, c)  # 计算概率矩阵
                r2 = temp2 * self.update_r2(A_new, A, U, c, r1)  # 如果还没稳定聚类数，则继续更新权重r3
                if t >= 50:
                    if class_num[(t + 1) % 50] == c:
                        r2 = 0  # 若稳定了聚类数，则把r2设置为0，并且回退到第一次的时候
                        r1 = 0
                        flag = 1
                    else:
                        class_num[t % 50] = c
                else:
                    class_num[t] = c
            if flag == 0:
                DC, new_c = self.discard_class(A_new, c)  # 获取要舍弃的类和剩余的类数目
                nor_A, nor_U = self.normalize_A_U(A_new, U, DC, c, new_c)  # 规范化后的概率矩阵和隶属度矩阵
                V = self.update_V(U, new_c)  # 真正的中心矩阵
                A = nor_A.copy()
                #logger.info(len(V))
                c = new_c
            else:
                V = self.update_V(U, c)  # 如果已经稳定了，则只需要更新V，不需要丢弃聚类了
                A = A_new.copy()
            V = np.array(V)
            t += 1
            dif = 0
            if flag == 1:  # 稳定后，再计算终止条件
                for i in range(c):
                    dif += np.linalg.norm(V[i] - V_last[i])
                if dif < self.Eps:
                    return U, V, c
            V_last = V.copy()
            # self.pf.logger.info_fcm_center(self.data, V, t,self.name)
            #result = np.argmax(U, axis=1)
            # self.pf.logger.infoScatter_Color(self.data, result, t,self.name)


    def Run(self, X, Y):
        
        self.data = np.array(X)
        self.label = np.array(Y)
        self.size, self.dim = self.data.shape
        dist = self.get_Distance()
        KNN, RNN = self.get_K(dist)
        self.dis_mean = self.calculate_mean()
        self.d = self.calculate_d_mean(KNN, dist)
        gamma = self.get_gamma(dist, KNN)
        phi = self.get_phi(dist, KNN, RNN, gamma)
        M = self.get_M(phi)
        belief = self.get_Belief(M)
        delta = self.get_Delta(belief, dist)
        # self.pf.logger.infoBPEC(belief,delta)
        try:
            U, V, c = self.iteration(belief, delta)
            if U is None or V is None:
                # 兜底：所有样本都分到簇 0
                return np.zeros(self.size, dtype=int)
            return np.argmax(U, axis=1)
        except Exception as e:
            logger.info(f"BFCM 运行异常：{e}，全部标记为 0")
            return np.zeros(self.size, dtype=int)
        result = np.argmax(U, axis=1)
        return result

def run_bfcm(dataset_name, dataSetClass, param_search=True, K_range=None, r_range=None, m_range=None,):
    folder_path = './results/BFCM'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    start_time = datetime.now()
    if K_range is None:
        K_range = [25,45]#[15, 25, 35, 45]  # 自然近邻数
    if r_range is None:
        r_range = [3,7] #[3, 5, 7, 9]      # 权重系数
    if m_range is None:
        m_range = [1.7,2.3]#[1.7, 2.0, 2.3, 2.6]  # 模糊系数
    
    best_ari = -1
    best_params = (25, 5, 2)  # 默认参数
    best_labels = None
    
    if param_search:
        #logger.info(f"开始参数搜索（基于ARI） - {dataset_name}")
        #logger.info(f"参数范围: K={K_range}, r={r_range}, m={m_range}")
        
        for K in K_range:
            for r in r_range:
                for m in m_range:
                    try:
                        bfcm = BFCM(K=K, r=r, m=m)
                        labels = bfcm.Run(X, Y)
                        current_ari = metrics.adjusted_rand_score(Y, labels)
                        
                        if current_ari > best_ari:
                            best_ari = current_ari
                            best_params = (K, r, m)
                            best_labels = labels
                        
                        #rint(f"参数: K={K}, r={r}, m={m} | ARI={current_ari:.4f} | 当前最优ARI={best_ari:.4f}")
                    except Exception as e:
                        logger.info(f"参数组合 (K={K}, r={r}, m={m}) 运行失败: {e}")
        
        #logger.info(f"参数搜索完成 - 最优参数: K={best_params[0]}, r={best_params[1]}, m={best_params[2]}, ARI={best_ari:.4f}")
    else:
        # 使用默认参数
        K, r, m = best_params
        bfcm = BFCM(K=K, r=r, m=m)
        best_labels = bfcm.Run(X, Y)
        best_ari = metrics.adjusted_rand_score(Y, best_labels)
        #logger.info(f"使用默认参数 - K={K}, r={r}, m={m}, ARI={best_ari:.4f}")
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    total_estimate_result = pd.DataFrame()
    estimate_result = cluster_estimate(Y, labels)
    ACC = clustering_accuracy(Y, labels, cluster_num)
    logger.info_estimate_result = [n, d, cluster_num, ACC, duration] + estimate_result
    total_estimate_result[0] = logger.info_estimate_result
    average_estimate_result = total_estimate_result.mean(axis=1)
    file_path = os.path.join(folder_path, f'BFCM_{dataSetClass}_{dataset_name}.csv')
    pd.DataFrame(labels, columns=['label']).to_csv(file_path, index_label='index')
    plotScatter("BFCM", dataset_name, X, labels, cluster_num, dataSetClass)
    BFCM_Experiment_result = pd.DataFrame()
    BFCM_Experiment_result[dataset_name] = logger.info_estimate_result
    BFCM_Experiment_result.index = ['#sample', '#d', '#class', 'ACC', 'duration', 'purity', 'AC', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI']
    BFCM_Experiment_result.T.to_csv(os.path.join(folder_path, f'BFCM_{dataSetClass}_result_{dataset_name}.csv'))

    return ("BFCM", dataset_name, list(average_estimate_result))
'''
from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn import metrics
import math
from math import fsum
from tools.FileOperator import FileOperator
from tools.FileOperatoruci import FileOperatoruci
from tools.PrintFigures import PrintFigures
from tools.Dempster import MassFunction
from utils.logger_config import logger

class BFCM:
    def __init__(self, K, r, m):
        self.fo = FileOperator()
        self.fouci = FileOperatoruci()
        self.pf = PrintFigures()
        self.max_iter = 100
        self.Eps = 10**(-6)
        self.MAX = 10000000000
        self.size, self.dim = 0, 0
        self.k = K
        self.r1 = r
        self.m = m

    def distance(self, point, center):  # 欧式距离计算
        if len(point) != len(center):
            return -1
        dummy = 0.0
        for i in range(len(point)):
            dummy += abs(point[i] - center[i]) ** 2
        return math.sqrt(dummy)

    def get_Distance(self):  # 距离矩阵
        dist = np.zeros((self.size, self.size))
        for i in range(self.size):
            for j in range(i + 1, self.size):
                dd = np.linalg.norm(self.data[i] - self.data[j])
                dist[i, j] = dd
                dist[j, i] = dd
        return dist

    def get_K(self, dist):  # 获取自然近邻（KNN/RNN）
        r = 1
        size = self.size
        nb = np.zeros(size)
        KNN = [[] for _ in range(size)]
        RNN = [[] for _ in range(size)]
        dist_arg = np.argsort(dist, axis=1)
        # 确保自身是第一个近邻
        for i in range(size):
            if i != dist_arg[i][0]:
                temp = int(np.where(dist_arg[i] == i)[0])
                dist_arg[i][temp], dist_arg[i][0] = dist_arg[i][0], i
        # 迭代获取近邻
        while r <= self.k:
            for i in range(size):
                k = dist_arg[i, r]
                KNN[i].append(k)
                RNN[int(k)].append(i)
                nb[int(k)] += 1
            r += 1
        return KNN, RNN

    def quantile_exc(self, data, n):  # 分位数计算（用于gamma）
        dic = {a: i for a, i in enumerate(list(data), 1)}
        value = ((len(dic)) * n)
        return dic[math.ceil(value)]

    def get_gamma(self, dist, KNN):  # gamma值（近邻分位数）
        gamma = np.zeros(self.size)
        for i in range(self.size):
            gamma[i] = self.quantile_exc(dist[i, KNN[i]], 0.25)
        return gamma

    def get_phi(self, dist, KNN, RNN, gamma):  # phi矩阵（近邻权重）
        phi = np.zeros((self.size, self.k))
        for i in range(self.size):
            for j in range(self.k):
                knn_j = KNN[i][j]
                if i in KNN[int(knn_j)]:
                    phi[i][j] = dist[i][knn_j] ** 2 / (gamma[i] ** 2)
                else:
                    phi[i][j] = dist[i][knn_j] ** 2 * (len(RNN[int(knn_j)]) + 1) / (gamma[i] ** 2)
        return phi

    def get_M(self, phi):  # 基本概率分配（Mass函数输入）
        M = np.zeros((self.size, self.k, 2))
        for i in range(self.size):
            for j in range(self.k):
                M[i][j][0] = np.exp(-phi[i][j])
                M[i][j][1] = 1 - M[i][j][0]
        return M

    def get_Belief(self, M):  # 信任度计算（Dempster组合规则）
        Belief = np.zeros(self.size)
        for i in range(self.size):
            Mass = [MassFunction({'A': M[i][j][0], 'AB': M[i][j][1]}) for j in range(self.k)]
            L = list(Mass[0]) if self.k > 0 else []
            if not L:
                Belief[i] = 0
                continue
            # 权重归一化
            sum_w = fsum([m.get_Ed() for m in Mass])
            Ed = [m.get_Ed() / sum_w for m in Mass]
            # 合并Mass函数
            m_all = MassFunction()
            for h in range(2):
                sum_h = fsum([Ed[j] * list(Mass[j].items())[h][1] for j in range(self.k)])
                m_all[L[h]] = sum_h
            # 多次合取
            m_com = m_all.copy()
            for _ in range(int(np.sqrt(self.k))):
                m_com = m_com.combine_conjunctive(m_all)
            Belief[i] = list(m_com.items())[0][1] if m_com.items() else 0
        return Belief

    def get_Delta(self, belief, dist):  # Delta距离（信任度密度）
        delta_distance = np.zeros(self.size)
        max_belief = np.max(belief)
        for i in range(self.size):
            if belief[i] != max_belief:
                min_dis = np.inf
                for j in range(self.size):
                    if belief[j] > belief[i] and dist[i, j] < min_dis:
                        min_dis = dist[i, j]
                delta_distance[i] = min_dis
        # 最大信任度样本的Delta设为全局最大
        max_delta = np.max(delta_distance[delta_distance > 0]) if np.any(delta_distance > 0) else 1
        delta_distance[np.where(belief == max_belief)[0]] = max_delta
        return delta_distance

    def identifyCenters(self, belief, delta):  # 初始聚类中心识别
        thDelta = np.std(delta)
        thBelief = np.mean(belief)
        V_number = [i for i in range(self.size) if belief[i] >= thBelief and delta[i] >= 2 * thDelta]
        return V_number

    def calculate_mean(self):  # 数据均值距离
        data_mean = np.mean(self.data, axis=0)
        return np.mean([np.linalg.norm(self.data[i] - data_mean) ** 2 for i in range(self.size)])

    def calculate_d_mean(self, KNN, dist):  # 近邻平均距离
        sum_dist = fsum([np.sum(dist[i, KNN[i]]) for i in range(self.size)])
        return sum_dist / self.size

    def Initial_U(self, V, c):  # 初始隶属度矩阵
        U = []
        dis_V = []
        flag = np.ones(self.size) * -1  # 标记与中心重合的样本
        for i in range(self.size):
            temp = [np.linalg.norm(self.data[i] - v) for v in V]
            dis_V.append(temp)
            # 若样本与某中心重合，直接设隶属度为1
            if 0 in temp:
                flag[i] = temp.index(0)
        # 计算隶属度
        for i in range(self.size):
            if flag[i] != -1:
                u = [0 if j != flag[i] else 1 for j in range(c)]
            else:
                u = []
                for k in range(c):
                    fenmu = fsum([(dis_V[i][k] ** 2 / dis_V[i][t] ** 2) ** (1 / (self.m - 1)) for t in range(c)])
                    u.append(1 / fenmu)
            U.append(u)
        return U

    def initial(self, belief, delta):  # 算法初始化（中心、隶属度、概率）
        V_number = self.identifyCenters(belief, delta)
        if not V_number:  # 若无初始中心，默认取前k个样本
            V_number = list(range(min(self.k, self.size)))
        V = self.data[V_number]
        # 去重中心
        V = np.unique(V, axis=0)
        c = V.shape[0]
        # 初始隶属度与概率
        U = self.Initial_U(V, c)
        init_label = np.argmax(U, axis=1)
        A = [len(np.where(init_label == j)[0]) / self.size for j in range(c)]
        return self.r1, 1, c, A, V, U

    def update_U(self, A, V, r1, c):  # 更新过渡隶属度矩阵
        dis_V = [[np.linalg.norm(self.data[i] - v) ** 2 for v in V] for i in range(self.size)]
        if r1 == 0:
            return self.Initial_U(V, c)
        # 带概率权重的隶属度计算
        U = []
        for i in range(self.size):
            u = []
            for k in range(c):
                # 避免分母为0（添加极小值）
                denom_k = dis_V[i][k] - r1 * math.log(A[k]) + 1e-10
                fenmu = fsum([(denom_k / (dis_V[i][t] - r1 * math.log(A[t]) + 1e-10)) ** (1 / (self.m - 1)) for t in range(c)])
                u.append(1 / fenmu)
            U.append(u)
        return U

    def update_V(self, U, c):  # 更新聚类中心
        V = []
        for k in range(c):
            # 分子：样本加权和；分母：权重和
            fenmu = fsum([U[i][k] ** self.m for i in range(self.size)]) + 1e-10
            fenzi = [fsum([U[i][k] ** self.m * self.data[i][s] for i in range(self.size)]) for s in range(self.dim)]
            V.append([fz / fenmu for fz in fenzi])
        return V

    def calculate_VD(self, V_last, V):  # 中心移动距离
        return [np.linalg.norm(V[i] - V_last[i]) for i in range(len(V))]

    def calculate_XVD(self, V):  # 样本到中心的距离
        return [[np.linalg.norm(self.data[i] - v) for v in V] for i in range(self.size)]

    def calculate_D(self, A, XVD, r1):  # 带概率的距离指标D
        return [[XVD[i][t] ** 2 - r1 * math.log(A[t]) + 1e-10 for t in range(len(A))] for i in range(self.size)]

    def calculate_XQT(self, D, VD, XVD):  # 计算XQT（不稳定样本集合）
        if len(D[0]) < 2:  # 若只有1个簇，无XQT
            return []
        D_argsort = np.argsort(D, axis=1)
        VD_max = np.max(VD) if VD else 0
        D_min_idx = [d[0] for d in D_argsort]  # 隶属度最高的簇
        D_second_idx = [d[1] for d in D_argsort]  # 隶属度第二高的簇
        XQT = []
        for i in range(self.size):
            D_min = D[i][D_min_idx[i]]
            D_second = D[i][D_second_idx[i]]
            VD_min = VD[D_min_idx[i]] if D_min_idx[i] < len(VD) else 0
            XVD_min = XVD[i][D_min_idx[i]]
            XVD_second = XVD[i][D_second_idx[i]]
            # 判断是否为不稳定样本
            if (D_second - 2 * XVD_second * VD_max + VD_max ** 2) >= (D_min + 2 * XVD_min * VD_min + VD_min ** 2):
                XQT.append(i)
        return XQT

    def update_U_XQT(self, D, U_, XQT, c):  # 基于XQT调整隶属度
        if not XQT:
            return U_
        min_center = np.argmin(D, axis=1)
        max_center = np.argmax(D, axis=1)
        D_min = [D[i][min_center[i]] for i in range(self.size)]
        D_max = [D[i][max_center[i]] for i in range(self.size)]
        # 调整不稳定样本的隶属度
        for i in XQT:
            Mi = 1 / (1 + (c - 1) * (D_min[i] / D_max[i]) ** (1 / (self.m - 1)))
            U_i_min = U_[i][min_center[i]]
            # 归一化其他簇的隶属度
            for j in range(c):
                if j == min_center[i]:
                    U_[i][j] = Mi
                else:
                    if U_i_min == 1:
                        U_[i][j] = 0
                    else:
                        U_[i][j] = U_[i][j] * (1 - Mi) / (1 - U_i_min + 1e-10)
        return U_

    def update_A(self, U, A, r1, r2):  # 更新概率矩阵A
        c = len(A)
        sum_AlnA = fsum([A[t] * math.log(A[t] + 1e-10) for t in range(c)])
        # 分母：总权重
        fenmu = fsum([U[i][k] ** self.m for i in range(self.size) for k in range(c)]) / self.size + 1e-10
        # 分子：样本权重 + 正则项
        A_new = []
        for k in range(c):
            temp_first = fsum([U[i][k] ** self.m for i in range(self.size)]) / self.size
            reg_term = (r2 / r1) * A[k] * (math.log(A[k] + 1e-10) - sum_AlnA) if r1 != 0 else 0
            A_new.append((temp_first + reg_term) / fenmu)
        return A_new

    def update_r2(self, A_new, A, U, r1):  # 更新权重r2
        c = len(A)
        if c == 0:
            return 0
        # 约束1：基于概率变化的指数衰减
        n = min(1, 2 / (self.dim ** (int(self.dim / 2 - 1)) + 1e-10))
        temp_r2 = fsum([np.exp(-n * self.size * abs(A_new[k] - A[k])) for k in range(c)]) / c
        # 约束2：基于隶属度分布的上限
        sum_U = fsum([U[i][k] ** self.m for i in range(self.size) for k in range(c)]) / self.size
        max_U = max([fsum([U[i][k] ** self.m for i in range(self.size)]) / self.size for k in range(c)])
        sum_AlnA = fsum([A[t] * math.log(A[t] + 1e-10) for t in range(c)])
        max_A = max(A)
        temp = r1 * (sum_U - max_U) / (-sum_AlnA * max_A + 1e-10) if sum_AlnA != 0 else 0
        return min(temp, temp_r2)

    def discard_class(self, A):  # 舍弃过小簇（概率<1/样本数）
        DC = [i for i, a in enumerate(A) if a < 1 / self.size]
        return DC, len(A) - len(DC)

    def normalize_A_U(self, A, U, DC):  # 规范化A和U（移除小簇后）
        # 筛选有效簇（非舍弃簇）
        valid_idx = [i for i in range(len(A)) if i not in DC]
        new_c = len(valid_idx)
        if new_c == 0:  # 极端情况：所有簇都被舍弃，默认均分
            return [1 / len(A)] * len(A), [[1 / len(A)] * len(A) for _ in range(self.size)]
        # 规范化A
        sum_A = fsum([A[i] for i in valid_idx])
        nor_A = [A[i] / sum_A for i in valid_idx]
        # 规范化U
        nor_U = []
        for i in range(self.size):
            sum_Ui = fsum([U[i][j] for j in valid_idx]) + 1e-10
            if sum_Ui == 0:  # 样本无隶属度，均分
                nor_U.append([1 / new_c] * new_c)
            else:
                nor_U.append([U[i][j] / sum_Ui for j in valid_idx])
        return nor_A, nor_U

    def iteration(self, belief, delta):  # 迭代优化（核心逻辑）
        try:
            r1, r2, c, A, V, U = self.initial(belief, delta)
        except Exception as e:
            logger.error(f"BFCM初始化失败: {str(e)}")
            return None, None, None
        t = 0
        V_last = V.copy()
        flag = 0  # 标记聚类数是否稳定
        class_num = np.zeros(50)  # 记录最近50轮的聚类数
        temp1, temp2 = r1, r2  # 初始权重备份

        while t < self.max_iter:
            # 1. 计算过渡隶属度和中心
            U_ = self.update_U(A, V, r1, c)
            V_ = self.update_V(U_, c)
            # 2. 计算距离指标与XQT
            XVD = self.calculate_XVD(V)
            VD = self.calculate_VD(V, V_)
            D = self.calculate_D(A, XVD, r1)
            XQT = self.calculate_XQT(D, VD, XVD)
            # 3. 调整隶属度矩阵
            U = self.update_U_XQT(D, U_, XQT, c)
            # 4. 动态更新权重r1/r2（聚类数未稳定时）
            if flag == 0:
                r1 = temp1 * np.exp(-t / 100)  # r1指数衰减
                A_new = self.update_A(U, A, r1, r2)
                r2 = temp2 * self.update_r2(A_new, A, U, r1)
                # 检查聚类数是否稳定（最近2轮相同）
                if t >= 50:
                    if class_num[(t + 1) % 50] == c:
                        flag = 1  # 稳定，停止更新r1/r2
                        r1, r2 = 0, 0
                    else:
                        class_num[t % 50] = c
                else:
                    class_num[t] = c
            # 5. 舍弃小簇并规范化（聚类数未稳定时）
            if flag == 0:
                DC, new_c = self.discard_class(A_new if 'A_new' in locals() else A)
                nor_A, nor_U = self.normalize_A_U(A_new if 'A_new' in locals() else A, U, DC)
                V = self.update_V(nor_U, new_c)
                A, U, c = nor_A, nor_U, new_c
            else:
                # 聚类数稳定，仅更新中心
                V = self.update_V(U, c)
                A = A_new if 'A_new' in locals() else A
            # 6. 检查终止条件（稳定后中心移动小于阈值）
            V = np.array(V)
            if flag == 1:
                dif = fsum([np.linalg.norm(V[i] - V_last[i]) for i in range(c)])
                if dif < self.Eps:
                    return U, V, c
            # 7. 迭代更新
            V_last = V.copy()
            t += 1
        # 迭代上限未收敛，返回当前结果
        return U, V, c

    def Run(self, X, Y):  # 算法入口（数据预处理+迭代）
        self.data = np.array(X)
        self.label = np.array(Y)
        self.size, self.dim = self.data.shape
        if self.size == 0 or self.dim == 0:
            logger.error("输入数据为空")
            return np.zeros(self.size, dtype=int)
        # 1. 计算基础指标（距离矩阵、近邻、信任度）
        try:
            dist = self.get_Distance()
            KNN, RNN = self.get_K(dist)
            gamma = self.get_gamma(dist, KNN)
            phi = self.get_phi(dist, KNN, RNN, gamma)
            M = self.get_M(phi)
            belief = self.get_Belief(M)
            delta = self.get_Delta(belief, dist)
        except Exception as e:
            logger.error(f"BFCM基础指标计算失败: {str(e)}")
            return np.zeros(self.size, dtype=int)
        # 2. 迭代优化
        try:
            U, V, c = self.iteration(belief, delta)
            if U is None or V is None or c == 0:
                return np.zeros(self.size, dtype=int)
            return np.argmax(U, axis=1)
        except Exception as e:
            logger.error(f"BFCM迭代失败: {str(e)}")
            return np.zeros(self.size, dtype=int)


def run_bfcm(
    dataset_name, 
    dataSetClass, 
    param_search=True, 
    # 粗搜索参数（宽范围+大步长）
    coarse_K_range=np.arange(10, 51, 10),    # K: 10,20,30,40,50
    coarse_r_range=np.arange(2, 11, 2),      # r: 2,4,6,8,10
    coarse_m_range=np.arange(1.2, 2.7, 0.5), # m: 1.2,1.7,2.2,2.7
    # 细搜索参数（步长）
    fine_step_K=2,    # K细搜步长
    fine_step_r=0.5,  # r细搜步长
    fine_step_m=0.1,  # m细搜步长
    top_n=3           # 粗搜索取Top-N个较优区间
):
    """
    BFCM算法（粗细两阶段参数搜索）
    :param coarse_*_range: 粗搜索参数范围（np.arange格式，大步长）
    :param fine_step_*: 细搜索步长
    :param top_n: 粗搜索后保留的较优参数组合数量
    :return: 算法名称、数据集名、平均评估结果
    """
    # 1. 初始化路径与数据
    folder_path = './results/BFCM'
    os.makedirs(folder_path, exist_ok=True)
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    start_time = datetime.now()
    best_ari = -1
    best_params = (25, 5, 2)  # 默认参数（兜底）
    best_labels = None

    if param_search:
        ###########################################################################
        # 阶段1：粗搜索（大步长遍历宽范围，筛选Top-N较优参数）
        ###########################################################################
        logger.info(f"=== 粗搜索开始 - {dataset_name} ===")
        coarse_results = []
        # 遍历粗搜索参数
        for K in coarse_K_range:
            for r in coarse_r_range:
                for m in coarse_m_range:
                    if m <= 1:  # 模糊系数m必须>1（否则隶属度无意义）
                        continue
                    try:
                        bfcm = BFCM(K=int(K), r=r, m=m)
                        labels = bfcm.Run(X, Y)
                        ari = metrics.adjusted_rand_score(Y, labels)
                        coarse_results.append((ari, K, r, m, labels))
                        logger.info(f"粗搜参数: K={K}, r={r}, m={m:.1f} | ARI={ari:.4f}")
                    except Exception as e:
                        logger.info(f"粗搜参数 (K={K}, r={r}, m={m:.1f}) 失败: {str(e)[:50]}")
        # 按ARI排序，取Top-N较优组合（避免单一最优的偶然性）
        coarse_results.sort(reverse=True, key=lambda x: x[0])
        top_coarse = coarse_results[:min(top_n, len(coarse_results))]
        if not top_coarse:  # 粗搜索全部失败，用默认参数
            logger.info("粗搜索无有效结果，使用默认参数")
            K, r, m = best_params
            bfcm = BFCM(K=K, r=r, m=m)
            best_labels = bfcm.Run(X, Y)
            best_ari = metrics.adjusted_rand_score(Y, best_labels)
        else:
            logger.info(f"粗搜索完成，Top-{len(top_coarse)} 较优参数: {[(round(x[0],4),x[1],x[2],round(x[3],1)) for x in top_coarse]}")

            ###########################################################################
            # 阶段2：细搜索（在Top-N区间内小步长遍历）
            ###########################################################################
            logger.info(f"\n=== 细搜索开始 - {dataset_name} ===")
            fine_results = []
            # 对每个Top-N粗搜结果，构建细搜区间
            for _, K_coarse, r_coarse, m_coarse, _ in top_coarse:
                # 细搜区间：粗搜值±步长*2（确保覆盖周围区域）
                fine_K = np.arange(
                    max(coarse_K_range.min(), K_coarse - fine_step_K * 2),
                    min(coarse_K_range.max(), K_coarse + fine_step_K * 2 + 1),
                    fine_step_K
                ).astype(int)
                fine_r = np.arange(
                    max(coarse_r_range.min(), r_coarse - fine_step_r * 2),
                    min(coarse_r_range.max(), r_coarse + fine_step_r * 2 + 0.1),
                    fine_step_r
                )
                fine_m = np.arange(
                    max(1.1, m_coarse - fine_step_m * 2),  # m>1.1（避免极端值）
                    min(coarse_m_range.max(), m_coarse + fine_step_m * 2 + 0.01),
                    fine_step_m
                )
                # 遍历细搜参数
                for K in fine_K:
                    for r in fine_r:
                        for m in fine_m:
                            try:
                                bfcm = BFCM(K=K, r=r, m=m)
                                labels = bfcm.Run(X, Y)
                                ari = metrics.adjusted_rand_score(Y, labels)
                                fine_results.append((ari, K, r, m, labels))
                                logger.info(f"细搜参数: K={K}, r={r:.1f}, m={m:.2f} | ARI={ari:.4f}")
                            except Exception as e:
                                logger.info(f"细搜参数 (K={K}, r={r:.1f}, m={m:.2f}) 失败: {str(e)[:50]}")
            # 筛选细搜索最优结果
            if fine_results:
                fine_results.sort(reverse=True, key=lambda x: x[0])
                best_ari, best_K, best_r, best_m, best_labels = fine_results[0]
                best_params = (best_K, best_r, best_m)
                logger.info(f"细搜索完成，最优参数: K={best_K}, r={best_r:.1f}, m={best_m:.2f} | 最优ARI={best_ari:.4f}")
            else:
                # 细搜索失败，用粗搜索最优结果
                best_ari, best_K, best_r, best_m, best_labels = top_coarse[0]
                best_params = (best_K, best_r, best_m)
                logger.info(f"细搜索无有效结果，使用粗搜索最优参数: K={best_K}, r={best_r}, m={best_m:.1f} | ARI={best_ari:.4f}")
    else:
        # 不启用参数搜索，用默认参数
        K, r, m = best_params
        bfcm = BFCM(K=K, r=r, m=m)
        best_labels = bfcm.Run(X, Y)
        best_ari = metrics.adjusted_rand_score(Y, best_labels)
        logger.info(f"未启用参数搜索，使用默认参数: K={K}, r={r}, m={m} | ARI={best_ari:.4f}")

    ###########################################################################
    # 结果保存与可视化
    ###########################################################################
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    # 计算评估指标
    estimate_result = cluster_estimate(Y, best_labels)
    ACC = clustering_accuracy(Y, best_labels, cluster_num)
    logger.info_estimate_result = [n, d, cluster_num, best_params,ACC, duration] + estimate_result
    # 保存标签与评估结果
    pd.DataFrame(best_labels, columns=['label']).to_csv(
        os.path.join(folder_path, f'BFCM_{dataSetClass}_{dataset_name}.csv'), 
        index_label='index'
    )
    # 可视化聚类结果
    plotScatter("BFCM", dataset_name, X, best_labels, cluster_num, dataSetClass)
    # 保存评估指标表
    result_df = pd.DataFrame(
        [logger.info_estimate_result],
        columns=['#sample', '#d', '#class', 'best_params','ACC', 'duration', 'purity', 'AC', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI'],
        index=[dataset_name]
    )
    result_df.to_csv(
        os.path.join(folder_path, f'BFCM_{dataSetClass}_result_{dataset_name}.csv')
    )
    # 计算平均评估结果（单轮实验，均值即自身）
    average_estimate_result = pd.Series(logger.info_estimate_result)

    return ("BFCM", dataset_name, list(average_estimate_result))