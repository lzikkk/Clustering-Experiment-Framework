from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy, Purity
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import numpy as np
from datetime import datetime
from sklearn import metrics
import itertools

try:
    import tools.evidential_basics_py as evi
except ImportError:
    evi = None

def ECM(dataset, c, version=0, alpha=1, beta=2, delta=10):
    # --------------- controls and default values --------------------
    x = np.array(dataset)[:, :-1]  # dataset为"特征+标签"格式，最后一列为标签
    n, d = x.shape

    # ----------------------------------------------------------------
    delta2 = delta ** 2
    # ---------------  construction of the focal set matrix  ---------
    omiga = list(range(c))
    A = []
    for r in range(1, len(omiga)+1):
        A.extend(itertools.combinations(omiga, r))
    
    # 生成假设空间的组合矩阵（0-1型）
    ii = np.array(range(1, 2**c+1))
    F = np.zeros((len(ii), c))
    for i in range(2**c-1):
        F[i+1, A[i]] = 1

    if version == 0:
        nbFoc = 2**c
    # 限制焦元基数≤2 + 全集（version=1）
    if version == 1:  
        if c > 3:
            truc = np.sum(F, 1)
            judge = (truc <= 2) | (truc == c)   
            F = F[judge, :]
        nbFoc = int(c + c*(c-1)/2 + 2) if c != 2 else 4  # 空集+单簇+双簇+全集

    card = np.sum(F[1:, :], 1)  # 焦元基数（排除空集）

    #---------------------- initialisations --------------------------------------
    g = np.random.randn(c, d)  # 随机初始化簇中心
    histJ = []  # 目标函数值记录
    pasfini = 1
    Jold = float("inf")  # 初始目标函数值（无穷大）

    #------------------------ iterations--------------------------------
    while pasfini:
        # 计算焦元中心（加权平均）
        truc = np.sum(F, 1)
        gplus = (np.dot(F[1:, :], g).T / truc[1:]).T  # 排除空集

        # 计算样本到各焦元中心的距离平方
        D = np.ones((n, nbFoc-1))  
        for j in range(nbFoc-1):
            A_dist = x - gplus[j, :]
            D[:, j] = np.diagonal(np.dot(A_dist, A_dist.T))  # 距离平方

        # 迭代更新mass函数
        m = np.zeros((n, nbFoc-1))
        for i in range(n):
            vect0 = D[i, :]
            for j in range(nbFoc-1):
                if vect0[j] == 0:
                    vect1 = np.zeros_like(vect0)
                else:
                    vect1 = ((D[i,j] * np.ones(nbFoc-1)) / vect0) ** (1/(beta-1))
                vect2 = (card[j] ** (alpha/(beta-1)) * np.ones(nbFoc-1)) / (card ** (alpha/(beta-1)))
                vect3 = vect1 * vect2
                denom = sum(vect3) + (card[j]**alpha * D[i,j] / delta2) ** (1/(beta-1))
                m[i,j] = 1 / denom if denom != 0 else 0

        # 迭代更新簇中心
        A_mat = np.zeros((c, c))
        for k in range(c):
            for l in range(c):
                truc = np.zeros(c)
                truc[[k, l]] = 1 
                indices = np.sum((F - truc) - np.abs(F - truc), 1) == 0  # 匹配焦元
                A_mat[l, k] = np.sum(np.sum(m[:, indices[1:]]**beta, 0) * (card[indices[1:]] ** (alpha-2)))

        B_mat = np.zeros((c, d))
        for l in range(c):
            truc = np.zeros(c)
            truc[l] = 1
            indices = np.sum((F - truc) - np.abs(F - truc), 1) == 0
            s = np.sum((card[indices[1:]] ** (alpha-1)) * (m[:, indices[1:]]**beta), 1)
            xim = (x.T * s).T
            B_mat[l, :] = np.sum(xim, 0)

        # 求解逆矩阵更新簇中心（避免奇异矩阵）
        try:
            g = np.dot(np.linalg.inv(A_mat), B_mat)
        except np.linalg.LinAlgError:
            g += np.random.randn(c, d) * 1e-3  # 微小扰动避免崩溃

        # 计算空集mass值
        mvide = np.ones(n) - np.sum(m, 1)
        mvide = np.clip(mvide, 0, 1)  # 确保mass非负

        # 计算目标函数
        J = np.sum((m**beta) * D * (card**alpha)) + delta2 * np.sum(mvide**beta)
        histJ.append(J)

        # 迭代停止条件
        pasfini = np.abs(J - Jold) > 1e-3
        Jold = J

    #--------------------------- end of iterations ----------------------------
    # 合并空集mass（第一列）与其他焦元mass
    m0 = mvide.reshape((n, 1))
    m = np.concatenate((m0, m), axis=1)

    # 重构完整mass矩阵（适配2^c个焦元）
    M = np.zeros((n, 2**c))
    if version == 1 and c > 3:
        judge = np.sum(F, 1) <= 2 or np.sum(F, 1) == c  # 还原焦元筛选逻辑
        M[:, judge] = m
    else:
        M = m

    # 计算证据理论指标
    bel = evi.belief_function(M)
    pl = evi.plausibility_function(M)
    BetP = evi.pignistic_probability(M)

    return M, g, F, bel, pl, BetP, J


# -------------------------- 重构后的run_ecm函数（统一接口+参数记录） --------------------------
def run_ecm(dataset_name, dataSetClass, random_state=42):
    """
    执行ECM聚类并记录所有α对应的ARI（与其他算法接口一致）
    :param dataset_name: 数据集名称
    :param dataSetClass: 数据集类别（如'synthetic'/'real'）
    :param random_state: 随机种子（确保可重现）
    :return: ("ECM", dataset_name, print_estimate_result)
    """
    if evi is None:
        raise ImportError("ECM算法需要 evidential_basics_py 模块，请确保 tools/evidential_basics_py.py 存在")

    result_root = './results/ECM'
    param_record_path = os.path.join(result_root, 'param_records')  # 保存α-ARI记录
    os.makedirs(result_root, exist_ok=True)
    os.makedirs(param_record_path, exist_ok=True)
    print(1235)
    try:
        # 1. 统一数据加载方式（使用utils.data_loader.load_data）
        X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
        # 构造ECM函数所需的"特征+标签"数据集（最后一列为标签）
        df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(d)])
        df['label'] = Y  # 标签列名统一为'label'

        # 2. 初始化参数记录与最佳结果容器
        param_search_results = []  # 记录每个α的指标
        best_ARI = -1  # ARI范围[-1,1]，初始值设为-1
        best_alpha = 1.0
        best_labels = np.zeros(n, dtype=int)  # 最佳聚类标签
        best_duration = 0.0
        best_purity = 0.0
        print_estimate_result = []  # 最终输出结果

        # 3. 遍历α参数（与原代码一致：1.0-3.0，5个点）
        start_time_total = datetime.now()
        alpha_values = np.linspace(1.0, 3.0, 5)  # ECM核心参数α的搜索范围
        print(dataset_name)
        for alpha in alpha_values:
            # 记录当前α的聚类耗时
            start_time = datetime.now()
            # 调用ECM函数（version=1，限制焦元基数，β=2、δ=10为原代码默认值）
            M, g, F, bel, pl, BetP, J = ECM(
                dataset=df, 
                c=cluster_num, 
                version=1, 
                alpha=alpha, 
                beta=2, 
                delta=10
            )
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            # 确定聚类标签（基于pignistic概率BetP取最大值）
            final_cluster = np.argmax(BetP, axis=1).astype(int)

            # 计算评估指标
            ARI = metrics.adjusted_rand_score(Y, final_cluster)
            purity = Purity(Y, final_cluster)

            # 记录当前α的参数-指标关系
            param_search_results.append({
                'dataset_name': dataset_name,
                'dataSetClass': dataSetClass,
                'alpha': alpha,
                'ARI': ARI,
                'purity': purity,
                'duration(s)': duration,
                'objective_J': J,  # ECM目标函数值
                'timestamp': start_time_total.strftime("%Y-%m-%d %H:%M:%S")
            })

            # 更新最佳结果
            if ARI > best_ARI:
                best_ARI = ARI
                best_alpha = alpha
                best_labels = final_cluster.copy()
                best_duration = duration
                best_purity = purity
                # 计算最终评估指标（仅更新最佳结果时计算）
                estimate_result = cluster_estimate(Y, best_labels)
                ACC = clustering_accuracy(Y, best_labels, cluster_num)
                print_estimate_result = [n, cluster_num, best_alpha, ACC, best_duration] + estimate_result

        # 4. 保存所有α的参数记录（敏感性分析数据源）
        param_df = pd.DataFrame(param_search_results)
        param_save_path = os.path.join(
            param_record_path,
            f'ECM_param_record_{dataSetClass}_{dataset_name}_{start_time_total.strftime("%Y%m%d_%H%M%S")}.csv'
        )
        param_df.to_csv(param_save_path, index=False, encoding='utf-8')
        print(f"ECM参数记录已保存至：{param_save_path}")

        # 5. 保存最佳结果（与其他算法格式一致）
        # 保存最佳聚类标签
        label_save_path = os.path.join(result_root, f'ECM_{dataSetClass}_{dataset_name}.csv')
        pd.DataFrame(best_labels, columns=['label']).to_csv(label_save_path, index_label='index')

        # 保存实验结果表格
        result_df = pd.DataFrame({dataset_name: print_estimate_result}, index=[
            '#sample', '#class', 'alpha', 'ACC', 'Duration', 'AC', 'purity', 'RI', 'ARI', 
            'NI', 'NMI', 'AMI', 'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI'
        ])
        result_save_path = os.path.join(result_root, f'ECM_{dataSetClass}_result_{dataset_name}.csv')
        result_df.T.to_csv(result_save_path)

        # 可视化聚类结果
        plotScatter("ECM", dataset_name, X, best_labels, cluster_num, dataSetClass)
        print(f"ECM完成：{dataset_name} 最佳α={best_alpha:.2f}，最佳ARI={best_ARI:.4f}")
        return ("ECM", dataset_name, print_estimate_result)
    
    except Exception as e:
        print(f"处理数据集 {dataset_name} 时出错：{str(e)}")
        return None