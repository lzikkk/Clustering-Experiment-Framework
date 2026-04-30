#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import math
import itertools


# In[2]:


import warnings
warnings.filterwarnings('ignore')


# 根据M矩阵获取基本信息：

# In[6]:


# 分析M矩阵的情况
def M_description(M):
    """
    INPUT:
    M: mass值矩阵
    OUTPUT:
    n: 对象数
    c: 假设空间的假设个数
    K: 假设空间组合数
    omiga: 假设空间
    A: 假设空间的组合情况
    """
    n, K = M.shape  # 对象数和假设空间组合数
    c = int(math.log(K, 2))  # 假设空间的假设个数
    omiga = list(range(c))  # 假设空间
    
    # 假设空间的组合情况
    A = []
    for r in range(1,c+1):
        A.extend(itertools.combinations(omiga, r))

#     print('对象数为', n, ',\n假设空间为', omiga, ',\n假设空间的组合情况为', A, '.')
    return n, c, K, A


# 计算包含关系矩阵和相交关系矩阵：

# In[8]:


def B_IN_A(M):
    """
    INPUT:
    M: mass值矩阵
    OUTPUT:
    BinA: B in A的关系矩阵
    """
    n, c, K, A = M_description(M)
    # 建立B in A的关系矩阵
    BinA = np.zeros((len(A), len(A)))
    for a in range(len(A)):
        for b in range(len(A)):
            if len(set(A[a]) & set(A[b])) == len(set(A[b])):
                BinA[b, a] = 1
#     print('B in A的关系矩阵：\n', BinA)
    return BinA


# In[11]:


def B_CROSS_A(M):
    """
    INPUT:
    M: mass值矩阵
    OUTPUT:
    BcrossA: B cross A的关系矩阵
    """
    n, c, K, A = M_description(M)
    # 建立B cross A的关系矩阵
    BcrossA = pd.DataFrame(np.zeros((len(A), len(A))))
    for a in range(len(A)):
        for b in range(len(A)):
            if len(set(A[a]) & set(A[b])) != 0:
                BcrossA[b][a] = set(A[a]) & set(A[b])
#     print('B cross A的关系矩阵：\n', BcrossA)
    return BcrossA


# belief function计算函数：

# In[13]:


def belief_function(M):
    """
    INPUT:
    M: mass值矩阵
    OUTPUT:
    bel: belief值矩阵
    """
    # 建立B in A的关系矩阵
    BinA = B_IN_A(M)
    # 计算bel
    bel = np.dot(M[:,1:], BinA)
    return bel


# plausibility function计算函数:

# In[15]:


def plausibility_function(M):
    """
    INPUT:
    M: mass值矩阵
    OUTPUT:
    bel: plausibility值矩阵
    """
    # 建立B cross A的关系矩阵
    BcrossA = B_CROSS_A(M)
    # 转成array做矩阵计算
    BcrossA01 = BcrossA.copy(deep=True) 
    BcrossA01 = np.array(BcrossA01 != 0) + 0
    # 计算pl
    pl = np.dot(M[:,1:], BcrossA01)
    return pl


# Dempster's rule of combination:

# In[17]:


# 计算冲突度degree of conflict
def degree_of_conflict(M, x1, x2):
    """
    M：mass值矩阵(n×K)
    x1、x2：参与冲突度运算的两个对象，直接用索引值输入
    """
    # 建立B cross A的关系矩阵
    BcrossA = B_CROSS_A(M)
    # 1表示A cross B为空集
    BcrossA0 = BcrossA.copy(deep=True) 
    BcrossA0 = np.array(BcrossA0 == 0) + 0
    # 计算冲突度
    # BcrossA0 * M[0,1:] 对应x1的mass值
    # (BcrossA0 * M[1,1:]).T 对应x2的mass值
    conflict = sum(sum((BcrossA0 * M[x1,1:]) * ((BcrossA0 * M[x2,1:]).T)))
    return conflict


# In[19]:


# Dempster's rule of combination合成公式
def Dempster_combination(M, x1, x2, a):
    """
    M：mass值矩阵(n×K)
    x1、x2：参与冲突度运算的两个对象，直接用索引值输入
    a：簇集合，直接根据A，输入索引值
    """
    n, c, K, A = M_description(M)
    # 建立B cross A的关系矩阵
    BcrossA = B_CROSS_A(M)
    # 1表示A cross B为a
    BcrossA_temp = (BcrossA.values == set(A[a])) + 0
    # 计算分子部分
    conjunctive_sum = sum(sum((BcrossA_temp * M[x1,1:]) * ((BcrossA_temp * M[x2,1:]).T)))
    # 合成结果
    combination = conjunctive_sum / (1 - degree_of_conflict(M, x1, x2))
    return combination


# In[ ]:


# 冲突度矩阵
def conflict_matrix(M):
    """
    INPUT:
    M：mass值矩阵(n×K)
    OUTPUT:
    conflict_matrix: 冲突度矩阵
    """
    # 建立B cross A的关系矩阵
    BcrossA = B_CROSS_A(M)
    # 1表示A cross B为空集
    BcrossA0 = BcrossA.copy(deep=True) 
    BcrossA0 = np.array(BcrossA0 == 0) + 0
    conflict_m = np.dot(np.dot(M[:, 1:], BcrossA0), M[:, 1:].T)
    return conflict_m


# pignistic probability计算函数:

# In[21]:


# 组合数计算函数
import math
def combination_number(n, m):
    return (math.factorial(n)//(math.factorial(m)*math.factorial(n-m)))


# In[22]:


def pignistic_probability(M):
    """
    INPUT:
    M: mass值矩阵(n×K)
    OUTPUT:
    pig: pignistic probability概率矩阵
    """
    n, c, K, A = M_description(M)
    # 建立B in A的关系矩阵
    BinA = B_IN_A(M)
    # 计算簇集合的基数，作为分母
    A_len = []
    for i in range(1,c+1):
        A_len = A_len + list(i*np.ones(combination_number(c, i)))
    A_len = np.array(A_len)
    # 计算概率
    pig = np.dot(M[:, 1:], (BinA[:c,:] / A_len).T)
    return pig


# In[ ]:




