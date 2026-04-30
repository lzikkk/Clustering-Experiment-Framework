import numpy as np
from gudhi import bottleneck_distance


# 构造两个简单的持久性图
pd1 = np.array([[0.0, 1.0], [2.0, 3.0]])
pd2 = np.array([[0.0, 1.1], [2.1, 3.0]])

try:
    dist = bottleneck_distance(pd1, pd2)
    print(f"bottleneck_distance 计算结果: {dist}")
except Exception as e:
    print(f"bottleneck_distance 计算异常: {e}") 