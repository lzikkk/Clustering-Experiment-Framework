# 聚类算法对比实验平台

本项目集成了 23 种经典与前沿的聚类算法，支持在合成数据集和 UCI 真实数据集上进行批量对比实验与评测。所有算法均为 Python 实现，采用多进程并行调度，便于扩展和二次开发。

提供两种运行方式：
- **命令行版**: `python main.py` — 适合脚本化批量实验
- **GUI 图形界面版**: `python main_gui.py` — 可视化配置、实时进度、结果表格

## 目录结构

```
exp/
├── main.py                  # 主程序入口（命令行版）
├── main_gui.py              # 主程序入口（GUI图形界面版）
├── config.py                # 全局实验配置（算法选择、数据集、并行度等）
├── requirements.txt         # Python 依赖
├── README.md                # 项目说明文档
│
├── core/                    # 核心调度引擎
│   ├── __init__.py
│   └── scheduler.py         # 任务调度器（多进程并行、进度追踪、结果汇总）
│
├── gui/                     # GUI 图形界面
│   ├── __init__.py
│   ├── app.py               # 主窗口：配置/运行/结果三个Tab
│   └── worker.py            # 后台任务线程（GUI安全的实验调度）
│
├── clustering/              # 聚类算法实现（每个算法一个模块）
│   ├── __init__.py          # 算法统一注册表 AVAILABLE_ALGORITHMS
│   ├── kmeans.py            # K-Means 经典聚类
│   ├── dbscan.py            # DBSCAN 密度聚类（含参数搜索）
│   ├── dpc.py               # DPC 密度峰值聚类
│   ├── dpcknn.py            # DPC-KNN 密度峰值聚类变体
│   ├── sc.py                # SC 谱聚类（含自动参数调优）
│   ├── gfdc.py              # GFDC XXX粒球快速密度聚类
│   ├── rkmeans.py           # RKMeans 关系K均值聚类
│   ├── rfkmeans.py          # RFKMeans 鲁棒模糊K均值聚类
│   ├── ecm.py               # ECM 证据C均值聚类
│   ├── cbcg.py              # CBCG 锥形双向粒度聚类
│   ├── gbsc.py              # GBSC 粒球谱聚类
│   ├── bfcm.py              # BFCM 信念模糊C均值聚类
│   ├── rlfcm.py             # RL_FCM 重标度学习模糊C均值聚类
│   ├── automato.py          # AuToMATo 自动拓扑数据分析聚类
│   ├── agcpc.py             # AG-CPC 锚图连通性增强聚类
│   ├── dirfcm.py            # DirFCM 方向模糊C均值聚类
│   ├── fcm.py               # FCM 经典模糊C均值聚类
│   ├── spfcm.py             # SPFCM 半监督模糊C均值聚类
│   ├── hiacsp.py            # HIACSP 层次自适应聚类
│   ├── decs.py              # DECS 深度嵌入聚类
│   ├── gbfcm.py             # GBFCM 粒球模糊C均值聚类
│   └── shca.py              # SHCA 谱层次聚类
│
├── utils/                   # 通用工具模块
│   ├── __init__.py          # 统一导出
│   ├── data_loader.py       # 数据集加载器
│   ├── metrics.py           # 聚类评估指标（ACC、ARI、NMI、Purity等）
│   ├── plotting.py          # 可视化绘图工具
│   ├── result_saver.py      # 结果保存（CSV/Excel）
│   ├── logger_config.py     # 日志配置（loguru）
│   └── overlap_analysis.py  # 数据集重叠率分析工具
│
├── tools/                   # 外部工具与算法依赖库
│   ├── Dempster.py          # Dempster-Shafer 证据理论框架
│   ├── FileOperator.py      # 文件读写操作
│   ├── GranularBallSynthetic.py  # 合成数据粒球生成
│   ├── GranularBallUCI.py   # UCI数据粒球生成
│   ├── Graph.py             # 图结构与算法
│   ├── compute.py           # 通用计算工具
│   ├── evidential_basics_py.py  # 证据理论基础函数
│   ├── PrintFigures.py      # 图表输出
│   ├── decs_tools/          # DECS 深度学习聚类工具包
│   ├── hiacsp_tools/        # HIACSP 层次聚类工具包
│   ├── automato/            # 拓扑数据分析工具
│   ├── eval/                # 外部评估工具
│   ├── dataset_utils/       # 数据集采样与可视化
│   ├── persistence_plotting/ # 持久化圈绘制
│   └── ...
│
├── Dataset/                 # 实验数据集
│   ├── Synthetic/           # 合成数据集（2D人工数据集）
│   ├── UCI/                 # UCI 真实数据集
│   └── Cross/               # 交叉验证数据集
│
├── results/                 # 实验结果输出
│   ├── logs/                # 运行日志
│   ├── Fig/                 # 聚类可视化图表
│   ├── [Algorithm]/         # 各算法结果CSV
│   └── all_results_*.xlsx   # 汇总结果Excel
│
├── scripts/                 # 独立运行脚本
│   ├── rkmeans_standalone.py    # RKMeans 原始版本
│   ├── rkmeans_optimized.py     # RKMeans 优化并行版本
│   └── plot_cluster_results.py  # 聚类结果可视化脚本
│
├── analysis/                # 数据分析文件
│   ├── Structure_Overlap_Analysis.xlsx
│   └── dataset_overlap_analysis.xlsx
│
├── archive/                 # 历史备份归档
│   └── *.rar
│
└── .vscode/                 # VS Code 调试配置
    └── launch.json
```

## 模块依赖关系

```
config.py ─────────────────────────────────────────┐
                                                    │
main.py ──────────> core/scheduler.py ───> clustering/__init__.py
                        │    │                       │
                        │    └──> utils/logger       │
                        │         utils/result_saver │
                        │                            │
                        └──> 各算法模块 ───> utils/data_loader
                                     └──> utils/metrics
                                     └──> utils/plotting
                                     └──> utils/result_saver
                                     └──> tools/*    （部分算法依赖）

main_gui.py ──────> gui/app.py ──────> gui/worker.py ───> 各算法模块
       (tkinter)         │                  │
                         └─ UI 三大标签页    └─ threading.Thread + multiprocessing.Process
```

- **config.py**：纯配置模块，无外部依赖
- **core/scheduler.py**：命令行版调度引擎，依赖 `clustering` 和 `utils`
- **gui/**：GUI 图形界面，依赖 `tkinter`（Python 内置），通过独立线程安全调度
- **gui/worker.py**：后台任务执行器，在线程中运行多进程调度，通过 `queue.Queue` 安全通信
- **clustering/**：每个算法模块依赖 `utils`，部分算法依赖 `tools`
- **utils/**：通用工具，仅依赖 `sklearn`、`numpy`、`pandas` 等标准库
- **tools/**：外部算法依赖库，供特定算法调用

## 算法列表与论文出处

| 算法 | 年份 | 出处 |
|------|------|------|
| AG-CPC | 2025 | Knowledge-Based Systems |
| GBSC | 2023 | IEEE TKDE |
| BFCM | 2023 | IEEE TFS |
| CBCG | 2024 | IEEE TFS |
| RL_FCM | 2017 | Pattern Recognition |
| GFDC | 2024 | International Journal of Approximate Reasoning |
| SC | — | 经典谱聚类 |
| DPC-KNN | 2016 | 密度峰值聚类变体 |
| KMeans | — | 经典方法 |
| DBSCAN | — | 经典方法 |
| DPC | 2014 | 密度峰值聚类 |
| ECM | — | 证据C均值聚类 |
| RKMeans | — | 关系K均值聚类 |
| DECS | — | 深度嵌入聚类 |
| AuToMATo | — | 拓扑数据分析聚类 |
| GBFCM | — | 粒球模糊C均值聚类 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置实验参数

编辑 `config.py`，设置需要运行的算法和数据集：

```python
# 选择要运行的算法
CLUSTER_METHODS = ['GBFCM', 'KMeans', 'DBSCAN', 'SC']

# 选择数据集类型：'Synthetic' 或 'UCI'
DATASET_CLASS = "Synthetic"

# 选择具体数据集
SYNTHETIC_DATASETS = ['2spiral', 'Cassini', 'Jain', 'Lsun']
```

### 3. 运行实验

**命令行版**（适合脚本化批量实验）：
```bash
python main.py
```

**GUI 图形界面版**（推荐，可视化操作）：
```bash
python main_gui.py
```

### GUI 界面功能

| 标签页 | 功能 |
|--------|------|
| **实验配置** | 分类勾选算法（23种算法按类别分组）、选择合成/UCI 数据集（支持搜索和全选/反选）、设置并行进程数和实验批次 |
| **运行控制** | 一键启动/停止实验、实时进度条 + 百分比、当前运行任务列表（显示 CPU 核心分配）、滚动运行日志 |
| **结果查看** | 结果表格展示（算法、数据集、ACC、ARI、NMI 等13项指标）、双击查看详情、导出 Excel/CSV |

**快捷键**:
| 快捷键 | 功能 |
|--------|------|
| `F5` | 开始运行 |
| `Esc` | 停止运行 |
| `Ctrl+E` | 导出 Excel |
| `Ctrl+S` | 导出 CSV |
| `Ctrl+Q` | 退出程序 |

### 4. 查看结果

- 各算法结果：`results/[Algorithm]/[Algorithm]_[timestamp].csv`
- 汇总结果：`results/all_results_[timestamp].xlsx`
- 可视化图表：`results/Fig/[Algorithm]_[timestamp]/`
- 运行日志：`results/logs/clustering_logs.jsonl`
- GUI 版可在「结果查看」标签页直接浏览和导出结果

## 添加新算法

1. 在 `clustering/` 创建新算法文件，实现 `run_xxx(dataset_name, dataSetClass)` 函数
2. 函数返回 `(algorithm_name, dataset_name, metrics_list)` 元组
3. 在 `clustering/__init__.py` 注册新算法
4. 在 `core/scheduler.py` 的 `ALGORITHM_REGISTRY` 中添加映射
5. 在 `config.py` 的 `ALGORITHM_INFO` 中添加算法信息

## 依赖环境

- Python 3.7+
- 详见 `requirements.txt`

## 输出指标说明

每次实验输出以下聚类评估指标：
- **ACC**：聚类准确率
- **Purity**：纯度
- **RI / ARI**：Rand指数 / 调整Rand指数
- **NMI / AMI**：标准化互信息 / 调整互信息
- **Homogeneity / Completeness / V-measure**
- **Silhouette Score**：轮廓系数
- **FMI**：Fowlkes-Mallows指数
- **Duration**：运行时间（秒）
