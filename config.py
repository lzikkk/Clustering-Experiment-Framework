# -*- coding: utf-8 -*-
"""
项目全局配置

集中管理所有实验参数：聚类算法选择、数据集列表、并行度等。
在 main.py 中修改此配置即可控制实验流程。
"""

from multiprocessing import cpu_count

# ============================================================
# 聚类算法配置
# ============================================================
# 当前激活的聚类算法列表
CLUSTER_METHODS = [
    'GBFCM',
    # 'KMeans', 'DBSCAN', 'DPC', 'DPCKNN', 'SC', 'GFDC',
    # 'RKMeans', 'ECM', 'CBCG', 'GBSC', 'BFCM', 'RL_FCM',
    # 'AuToMATo', 'AG-CPC', 'RFKMeans', 'DirFCM', 'FCM',
    # 'SPFCM', 'HIACSP', 'DECS', 'SHCA',
]

# 所有支持的聚类算法（含论文出处）
ALGORITHM_INFO = {
    'AG-CPC':    ('2025', 'Knowledge-Based Systems'),
    'GBSC':      ('2023', 'IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING'),
    'BFCM':      ('2023', 'IEEE TRANSACTIONS ON FUZZY SYSTEMS'),
    'CBCG':      ('2024', 'IEEE TRANSACTIONS ON FUZZY SYSTEMS'),
    'RL_FCM':    ('2017', 'Pattern Recognition'),
    'GFDC':      ('2024', 'International Journal of Approximate Reasoning'),
    'SC':        ('',     '经典谱聚类'),
    'DPCKNN':    ('2016', '密度峰值聚类-KNN变体'),
    'KMeans':    ('',     '经典K均值聚类'),
    'DBSCAN':    ('',     '经典密度聚类'),
    'DPC':       ('2014', '密度峰值聚类'),
    'ECM':       ('',     '证据C均值聚类'),
    'RKMeans':   ('',     '关系K均值聚类'),
    'RFKMeans':  ('',     '鲁棒模糊K均值聚类'),
    'DirFCM':    ('',     '方向模糊C均值聚类'),
    'FCM':       ('',     '模糊C均值聚类'),
    'SPFCM':     ('',     '半监督模糊C均值聚类'),
    'HIACSP':    ('',     '层次自适应聚类'),
    'DECS':      ('',     '深度嵌入聚类'),
    'FcDEC':     ('',     '全连接深度嵌入聚类'),
    'AuToMATo':  ('',     '自动拓扑数据分析聚类'),
    'GBFCM':     ('',     '粒球模糊C均值聚类'),
    'SHCA':      ('',     '谱层次聚类'),
}

# ============================================================
# 数据集配置
# ============================================================

# 数据集类型: 'Synthetic' 或 'UCI'
DATASET_CLASS = "Synthetic"

# 合成数据集列表
SYNTHETIC_DATASETS = [
    '2spiral', 'Cassini', 'Cure-t0-2000n-2D', 'Dartboard1',
    'Donut2', 'Donut3', 'Jain', 'Smile1', 'Zelnik5',
]

# UCI 真实数据集列表
UCI_DATASETS = [
    'arrhythmia', 'Banknote', 'Dermatology', 'ecoli',
    'EEG Eye State', 'glass', 'German', 'Haberman',
    'magic', 'Mammographic-mass', 'Newthyroid', 'pendigits',
    'page-blocks', 'satimage', 'Seeds', 'segment',
    'Statlog(Image Segmentation)', 'Teaching', 'Thytoid',
    'vehicle', 'Waveform', 'WDBC', 'Wine', 'yeast', 'Zoo',
]

# 根据 DATASET_CLASS 自动选择
DATASET_LIST = SYNTHETIC_DATASETS if DATASET_CLASS == "Synthetic" else UCI_DATASETS

# ============================================================
# 并行与性能配置
# ============================================================

MAX_WORKERS = min(cpu_count() - 1, len(CLUSTER_METHODS) * len(DATASET_LIST))

# ============================================================
# 路径配置
# ============================================================

RESULTS_DIR = "./results"
DATASET_DIR = "./Dataset"
LOGS_DIR = "./results/logs"

# ============================================================
# 企业微信通知配置
# ============================================================

# 企业微信群机器人 Webhook 地址（留空则不发送通知）
WECOM_WEBHOOK_URL = "6fcd16b0-b104-40f2-bb94-523320344ca2"

WECOM_ENABLE = True

# 通知触发条件
WECOM_NOTIFY_ON_START = True   # 实验开始时通知
WECOM_NOTIFY_ON_DONE = False   # 每个任务完成时通知（频繁时不建议开启）
WECOM_NOTIFY_ON_FAIL = True    # 任务失败时通知
WECOM_NOTIFY_ON_FINISH = True  # 实验全部完成时通知

# 完成时是否 @所有人
WECOM_MENTION_ALL = False
