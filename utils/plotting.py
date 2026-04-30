import matplotlib
matplotlib.use('Agg')  # 'Agg' 是专门用于文件输出（如 PNG、PDF），不会用到 GUI，不会有 KeyboardModifier 问题
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import time
def generate_colors(num_colors=100):
    import colorsys
    colors = []
    for _ in range(num_colors):
        h = random.uniform(0, 1)
        s = random.uniform(0.6, 1.0)
        v = random.uniform(0.6, 1.0)
        rgb = colorsys.hsv_to_rgb(h, s, v)
        hex_color = '#{:02x}{:02x}{:02x}'.format(int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255))
        colors.append(hex_color)
    return colors

# 默认色板
Color = generate_colors(100)
color = ['#6e9ece','#e6928f','#4e9595','#8d6ab8','#84574d','#efdbb9','#76ba80']
colors = color + Color

def plotScatter(clusterMethod, datasetName, X, label_pred, cluster_num, dataSetClass="Synthetic", save_path=True):
    if dataSetClass == "UCI":
        return
    
    timestamp = os.environ.get("CLUSTERING_EXP_TIMESTAMP", time.strftime("%Y%m%d%H%M"))
    plt.ioff()
    plt.figure(figsize=(6, 6))
    plt.tight_layout()
    plt.axis('equal')
    plt.xticks([])
    plt.yticks([])
    Y = np.unique(label_pred)
    for i, label in enumerate(Y):
        x = X.iloc[label_pred == label, 0]
        y = X.iloc[label_pred == label, 1]
        color_index = i % len(colors)
        plt.scatter(x, y, c=colors[color_index])
    plt.tight_layout()
    if save_path:
        save_path=f'./results/Fig/{clusterMethod}_{timestamp}/{clusterMethod}_{datasetName}'#f'./results/Fig/{clusterMethod}_{datasetName}_Fig'#f'./results/{clusterMethod}/Fig/{clusterMethod}_{datasetName}_Fig'
        parent_dir = os.path.dirname(save_path)
        if not os.path.exists(parent_dir):
            os.makedirs(parent_dir)
        plt.savefig(save_path)
