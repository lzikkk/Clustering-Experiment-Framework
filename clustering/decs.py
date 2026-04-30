from utils.data_loader import load_data
from utils.metrics import cluster_estimate, clustering_accuracy
from utils.plotting import plotScatter
from utils.result_saver import save_results
import pandas as pd
import os
import sys
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from utils.logger_config import logger


try:
    from tools.DECS_tools.data_loader import load_csv_data
    from tools.DECS_tools.model_builder import build_model
    from tools.DECS_tools.trainer import train_model
except ImportError as e:
    load_csv_data = None
    build_model = None
    train_model = None

def run_decs(dataset_name, dataSetClass, method='FcDEC', pretrain_epochs=50, maxiter=200):
    """
    DECS聚类算法接口函数
    
    参数:
        dataset_name: 数据集名称
        dataSetClass: 数据集类别 ('UCI' 或 'Synthetic')
        method: 聚类方法 ('DECS' 或 'FcDEC')
        pretrain_epochs: 预训练轮数
        maxiter: 最大迭代次数
    
    返回:
        tuple: (算法名, 数据集名, 结果列表)
    """
    folder_path = './results/DECS'
    if load_csv_data is None or build_model is None:
        raise ImportError("DECS算法需要 tools/DECS_tools 模块，请确保相关文件存在（data_loader.py, model_builder.py, trainer.py）")

    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    # 加载数据
    X, Y, n, d, cluster_num = load_data(dataset_name, dataSetClass)
    
    # 创建临时文件路径
    temp_input = os.path.join(folder_path, f'temp_{dataset_name}_input.csv')
    temp_output = os.path.join(folder_path, f'temp_{dataset_name}_output.csv')
    
    # 保存数据为CSV格式供DECS使用
    data_df = pd.DataFrame(X)
    if Y is not None:
        data_df['label'] = Y
    data_df.to_csv(temp_input, index=False)
    
    logger.info(f"运行DECS算法: {method}")
    logger.info(f"数据集: {dataset_name} ({dataSetClass})")
    logger.info(f"数据形状: {X.shape}, 聚类数: {cluster_num}")
        
    try:
        # 记录开始时间
        start_time_pro = datetime.now()
        
        # 调用DECS核心算法
        x, y, feature_names = load_csv_data(temp_input)
        model, x_for_model = build_model(method, x, cluster_num)
        
        # 训练模型
        start_time = datetime.now()
        y_pred, training_info = train_model(
            model, x_for_model, y,
            pretrain_epochs=pretrain_epochs,
            maxiter=maxiter,
            batch_size=min(256, len(X)),
            update_interval=max(1, len(X) // 10),
            save_dir=os.path.join(folder_path, 'models'),
            verbose=0  # 减少输出
        )
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        end_time_pro = datetime.now()
        duration_pro = (end_time_pro - start_time_pro).total_seconds()
        
        # 评估结果
        if y is not None:
            from tools.DECS_tools.evaluator import evaluate_results
            evaluation_results = evaluate_results(y, y_pred, x)
            
            # 提取评估指标
            supervised_metrics = evaluation_results.get('有监督指标', {})
            unsupervised_metrics = evaluation_results.get('无监督指标', {})
            
            # 计算聚类评估指标
            estimate_result = cluster_estimate(Y, y_pred)
            
            # 构建结果列表
            result_list = [
                n, d, cluster_num, duration, duration_pro
            ] + estimate_result
            
            # 保存聚类结果
            result_df = pd.DataFrame({'label': y_pred})
            result_file = os.path.join(folder_path, f'DECS_{dataSetClass}_{dataset_name}.csv')
            result_df.to_csv(result_file, index_label='index')
            
            # 绘图
            plotScatter("DECS", dataset_name, X, y_pred, cluster_num, dataSetClass)
            
            # 保存实验结果
            DECS_Experiment_result = pd.DataFrame()
            DECS_Experiment_result[dataset_name] = result_list
            
            # 设置索引标签
            index_labels = [
                '#sample', '#dimension', '#class', 'Duration', 'Duration_pro',
                'AC', 'purity', 'RI', 'ARI', 'NI', 'NMI', 'AMI', 
                'homogeneity', 'completeness', 'V-measure', 'si-score', 'FMI'
            ]
            DECS_Experiment_result.index = index_labels[:len(result_list)]
            
            # 保存详细结果
            detailed_result_file = os.path.join(
                folder_path, f'DECS_{dataSetClass}_result_{dataset_name}.csv'
            )
            DECS_Experiment_result.T.to_csv(detailed_result_file)
            
            logger.info(f"DECS算法完成: ACC={estimate_result[0]:.4f}, NMI={estimate_result[4]:.4f}")
            
            # 清理临时文件
            if os.path.exists(temp_input):
                os.remove(temp_input)
            
            return ("DECS", dataset_name, result_list)
            
        else:
            # 无标签情况
            result_list = [n, d, cluster_num, duration, duration_pro, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            
            result_df = pd.DataFrame({'label': y_pred})
            result_file = os.path.join(folder_path, f'DECS_{dataSetClass}_{dataset_name}.csv')
            result_df.to_csv(result_file, index_label='index')
            
            plotScatter("DECS", dataset_name, X, y_pred, cluster_num, dataSetClass)
            
            # 清理临时文件
            if os.path.exists(temp_input):
                os.remove(temp_input)
            
            return ("DECS", dataset_name, result_list)
    
    except Exception as e:
        logger.info(f"DECS算法运行失败: {e}")

        
        # 清理临时文件
        if os.path.exists(temp_input):
            os.remove(temp_input)
        
        # 返回失败结果
        return ("DECS", dataset_name, [n, d, cluster_num, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

# 兼容旧版本接口
def run_FcDEC(dataset_name, dataSetClass):
    """FcDEC接口 - 使用全连接网络"""
    return run_decs(dataset_name, dataSetClass, method='FcDEC')

def run_DECS(dataset_name, dataSetClass):
    """DECS接口 - 使用卷积网络"""
    return run_decs(dataset_name, dataSetClass, method='DECS')