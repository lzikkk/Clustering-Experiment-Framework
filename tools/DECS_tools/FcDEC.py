from time import time
import numpy as np
import platform
import tensorflow.keras.backend as K
from tensorflow.keras.layers import Layer, InputSpec, Input, Dense
from tensorflow.keras.models import Model
from tensorflow.keras import callbacks
from tensorflow.keras.initializers import VarianceScaling
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.cluster import KMeans,DBSCAN
from tools.DECS_tools.stability import stability
from tools.DECS_tools import metrics 
import tensorflow as tf
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE
from tensorflow.keras.callbacks import LambdaCallback
import datetime
from utils.logger_config import logger

def autoencoder(dims, act='relu'):
    """
    构建全连接的自编码器模型，编码器和解码器结构对称
    参数:
        dims: 编码器每层神经元数量的列表。dims[0]是输入维度，dims[-1]是隐藏层(特征提取层)的神经元数量
        act: 激活函数，不应用于输入层、隐藏层和输出层
    返回:
        (ae_model, encoder_model): 自编码器模型和编码器模型的元组
    """
    # 计算编码器层数
    n_stacks = len(dims) - 1
    logger.info(f'网络结构参数: {dims}')
    # 初始化权重缩放因子
    init = VarianceScaling(scale=1. / 3., mode='fan_in', distribution='uniform')

    # 定义输入层
    x = Input(shape=(dims[0],), name='input')
    h = x

    # 构建编码器的内部层
    for i in range(n_stacks-1):
        h = Dense(dims[i + 1], activation=act, kernel_initializer=init, name='encoder_%d' % i)(h)

    # 构建隐藏层(特征提取层)
    h = Dense(dims[-1], kernel_initializer=init, name='encoder_%d' % (n_stacks - 1))(h)

    y = h
    # 构建解码器的内部层(与编码器对称)
    for i in range(n_stacks-1, 0, -1):
        y = Dense(dims[i], activation=act, kernel_initializer=init, name='decoder_%d' % i)(y)

    # 构建输出层
    y = Dense(dims[0], kernel_initializer=init, name='decoder_0')(y)

    # 返回完整的自编码器模型和仅包含编码器部分的模型
    return Model(inputs=x, outputs=y, name='AE'), Model(inputs=x, outputs=h, name='encoder')


class ClusteringLayer(Layer):
    """
    聚类层，将输入样本(特征)转换为软标签，即一个表示样本属于每个聚类概率的向量。
    概率使用学生t分布计算。

    # 示例
    ```
        model.add(ClusteringLayer(n_clusters=10))
    ```
    # 参数
        n_clusters: 聚类数量
        weights: 形状为`(n_clusters, n_features)`的Numpy数组，表示初始聚类中心
        alpha: 学生t分布中的参数，默认为1.0
    # 输入形状
        2D张量，形状为: `(n_samples, n_features)`
    # 输出形状
        2D张量，形状为: `(n_samples, n_clusters)`
    """

    def __init__(self, n_clusters, weights=None, alpha=0.5, **kwargs):
        # 处理输入形状参数
        if 'input_shape' not in kwargs and 'input_dim' in kwargs:
            kwargs['input_shape'] = (kwargs.pop('input_dim'),)
        super(ClusteringLayer, self).__init__(**kwargs)
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.initial_weights = weights
        # 指定输入为2D张量
        self.input_spec = InputSpec(ndim=2)

    def build(self, input_shape):
        # 确保输入是2D张量
        assert len(input_shape) == 2
        input_dim = input_shape.as_list()[1]
        self.input_spec = InputSpec(dtype=K.floatx(), shape=(None, input_dim))
        # 创建可训练的聚类中心权重
        self.clusters = self.add_weight(shape=(self.n_clusters, input_dim), initializer='glorot_uniform', name='clusters')
        # 如果提供了初始权重，则设置初始聚类中心
        if self.initial_weights is not None:
            self.set_weights(self.initial_weights)
            del self.initial_weights
        self.built = True

    def call(self, inputs, **kwargs):
        """ 学生t分布，与t-SNE算法中使用的相同
                 q_ij = 1/(1+dist(x_i, u_j)^2)，然后进行归一化
        参数:
            inputs: 包含数据的变量，形状为(n_samples, n_features)
        返回:
            q: 学生t分布，或每个样本的软标签，形状为(n_samples, n_clusters)
        """
        # 计算样本与聚类中心之间的距离，并应用学生t分布公式
        q = 1.0 / (1.0 + (K.sum(K.square(K.expand_dims(inputs, axis=1) - self.clusters), axis=2) / self.alpha))
        # 对分布进行调整
        q **= (self.alpha + 1.0) / 2.0
        # 归一化，确保每个样本属于所有聚类的概率之和为1
        q = K.transpose(K.transpose(q) / K.sum(q, axis=1))
        return q

    def compute_output_shape(self, input_shape):
        # 计算输出形状
        assert input_shape and len(input_shape) == 2
        return input_shape[0], self.n_clusters

    def get_config(self):
        # 获取层配置信息
        config = {'n_clusters': self.n_clusters}
        base_config = super(ClusteringLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


class FcDEC(object):
    @staticmethod
    def _search_best_network_structure(x, n_clusters, max_trials=10):
        """
        粗细搜索最佳网络结构
        参数:
            x: 输入数据
            n_clusters: 聚类数量
            max_trials: 最大尝试次数
        返回:
            best_dims: 最佳网络结构
        """
        logger.info("开始搜索最佳网络结构...")
        
        input_dim = x.shape[1]
        logger.info(f"输入维度: {input_dim}")
        
        # 定义隐藏层维度的搜索范围
        hidden_dim_candidates = []
        
        # 基于输入维度的比例
        hidden_dim_candidates.extend([
            max(10, input_dim // 4),    # 1/4
            max(10, input_dim // 3),    # 1/3
            max(10, input_dim // 2),    # 1/2 (原来的默认值)
            max(10, int(input_dim * 0.6)),  # 0.6
            max(10, int(input_dim * 0.7)),  # 0.7
        ])
        
        # 添加一些固定值
        hidden_dim_candidates.extend([16, 32, 64, 128])
        
        # 去重并排序
        hidden_dim_candidates = sorted(list(set(hidden_dim_candidates)))
        logger.info(f"隐藏层维度候选: {hidden_dim_candidates}")
        
        best_score = -1
        best_dims = None
        
        for hidden_dim in hidden_dim_candidates:
            if hidden_dim >= input_dim:
                continue  # 跳过隐藏层大于等于输入层的情况
                
            try:
                # 构建网络结构
                dims = [input_dim, hidden_dim, n_clusters]
                logger.info(f"测试网络结构: {dims}")
                
                # 创建临时模型进行测试
                temp_autoencoder, temp_encoder = autoencoder(dims)
                
                # 编译模型
                temp_autoencoder.compile(optimizer='adam', loss='mse')
                
                # 快速预训练几个epoch来评估结构
                temp_autoencoder.fit(x, x, epochs=5, batch_size=min(256, len(x)), verbose=0)
                
                # 提取特征
                features = temp_encoder.predict(x)
                
                # 使用K-means快速评估聚类效果
                from sklearn.cluster import KMeans
                kmeans = KMeans(n_clusters=n_clusters, n_init=5, max_iter=100)
                y_pred = kmeans.fit_predict(features)
                
                # 计算聚类质量指标
                from sklearn.metrics import silhouette_score, calinski_harabasz_score
                try:
                    silhouette = silhouette_score(features, y_pred)
                except:
                    silhouette = -1
                
                try:
                    calinski = calinski_harabasz_score(features, y_pred)
                except:
                    calinski = 0
                
                # 计算重构误差
                reconstructed = temp_autoencoder.predict(x)
                mse = np.mean((x - reconstructed) ** 2)
                
                # 综合评分 (归一化到0-1范围)
                # 轮廓系数越高越好，重构误差越低越好
                silhouette_norm = max(0, silhouette)  # 轮廓系数可能为负
                mse_norm = max(0, 1 - mse / np.var(x))  # 重构误差归一化
                
                # 综合得分
                total_score = silhouette_norm * 0.4 + mse_norm * 0.4 + (calinski / 1000) * 0.2
                
                logger.info(f"  隐藏层维度: {hidden_dim}, 轮廓系数: {silhouette:.4f}, "
                      f"重构误差: {mse:.4f}, 综合得分: {total_score:.4f}")
                
                if total_score > best_score:
                    best_score = total_score
                    best_dims = dims
                    
            except Exception as e:
                logger.info(f"  隐藏层维度 {hidden_dim} 测试失败: {e}")
                continue
        
        if best_dims is None:
            logger.info("网络结构搜索失败，使用默认结构")
            best_dims = [input_dim, max(10, input_dim // 2), n_clusters]
        
        logger.info(f"最佳网络结构: {best_dims}, 得分: {best_score:.4f}")
        return best_dims
    
    def __init__(self,
                 dims,
                 n_clusters=10,
                 alpha=1.0):
        """
        初始化FcDEC模型
        参数:
            dims: 自编码器每层神经元数量的列表
            n_clusters: 聚类数量
            alpha: ClusteringLayer中的参数
        """
        super(FcDEC, self).__init__()

        self.dims = dims
        self.input_dim = dims[0]
        self.n_stacks = len(self.dims) - 1

        self.n_clusters = n_clusters
        self.alpha = alpha
        self.pretrained = False
        # 数据增强器，用于图像数据的变换
        self.datagen = ImageDataGenerator(width_shift_range=0.1, height_shift_range=0.1, rotation_range=10)
        # 构建自编码器和编码器
        self.autoencoder, self.encoder = autoencoder(self.dims)

        # 构建FcDEC模型: 在编码器基础上添加聚类层
        clustering_layer = ClusteringLayer(self.n_clusters, name='clustering')(self.encoder.output)
        self.model = Model(inputs=self.encoder.input, outputs=clustering_layer)

    def pretrain(self, x, y=None, optimizer='adam', epochs=200, batch_size=256,
                 save_dir='results/temp', verbose=0, aug_pretrain=False):
        """
        预训练自编码器
        参数:
            x: 训练数据
            y: 真实标签(可选)
            optimizer: 优化器
            epochs: 训练轮数
            batch_size: 批次大小
            save_dir: 模型保存目录
            verbose: 是否打印训练过程
            aug_pretrain: 是否使用数据增强进行预训练
        """
        logger.info('开始预训练: ', '-' * 60)
        #self.autoencoder.summary()
        # 编译自编码器，使用均方误差作为损失函数
        self.autoencoder.compile(optimizer=optimizer, loss='mse')
        
        # 可视化回调函数(当前被注释)
        visualization_callback = LambdaCallback(on_epoch_end=lambda epoch, logs: self.visualize_clusters(self.predict(x), y, 'p'))
        # CSV日志回调函数
        csv_logger = callbacks.CSVLogger(save_dir + '/pretrain_log.csv')
        cb = [csv_logger]
        
        # 如果提供了真实标签且需要打印详细信息，则添加准确率计算回调函数
        if y is not None and verbose > 0:
            class PrintACC(callbacks.Callback):
                def __init__(self, x, y):
                    self.x = x
                    self.y = y
                    super(PrintACC, self).__init__()

                def on_epoch_end(self, epoch, logs=None):
                    # 每10%的epochs计算一次准确率
                    if int(epochs / 10) != 0 and epoch % int(epochs/10) != 0:
                        return
                    # 提取特征
                    feature_model = Model(self.model.input,
                                          self.model.get_layer(index=int(len(self.model.layers) / 2)).output)
                    features = feature_model.predict(self.x)
                    # 使用KMeans进行聚类
                    km = KMeans(n_clusters=len(np.unique(self.y)), n_init=20)
                    y_pred = km.fit_predict(features)
                    # 计算评估指标
                    acc = np.round(metrics.acc(y, y_pred), 5)
                    nmi = np.round(metrics.nmi(y, y_pred), 5)
                    ari = np.round(metrics.ari(y, y_pred), 5)
                    logger.info(' '*8 + '|==>  acc: %.4f,  nmi: %.4f,  ari: %.4f  <==|'
                          % (acc, nmi, ari))
            cb.append(PrintACC(x, y))

        # 开始预训练
        t0 = time()
        if not aug_pretrain:
            # 不使用数据增强的标准训练
            self.autoencoder.fit(x, x, batch_size=batch_size, epochs=epochs, callbacks=cb, verbose=verbose)
        else:
            # 检查是否可以使用数据增强
            can_use_augmentation = True
            if len(x.shape) <= 2:  # 表格数据
                if x.shape[1] < 4:  # 特征太少，无法重塑为合理图像
                    logger.info('-=*'*20)
                    logger.info('警告: 数据特征维度太少，禁用数据增强')
                    logger.info(f'数据形状: {x.shape}, 需要至少4个特征才能使用数据增强')
                    logger.info('-=*'*20)
                    can_use_augmentation = False
                else:
                    # 检查是否可以重塑为正方形图像
                    width = int(np.sqrt(x.shape[-1]))
                    if width * width != x.shape[-1]:
                        # 尝试RGB格式
                        width = int(np.sqrt(x.shape[-1] / 3.0))
                        if width * width * 3 != x.shape[-1]:
                            logger.info('-=*'*20)
                            logger.info('警告: 数据无法重塑为正方形图像，禁用数据增强')
                            logger.info(f'数据形状: {x.shape}')
                            logger.info('-=*'*20)
                            can_use_augmentation = False
            
            if can_use_augmentation:
                logger.info('-=*'*20)
                logger.info('使用数据增强进行预训练')
                logger.info('-=*'*20)
                # 数据增强生成器
                def gen(x, batch_size):
                    if len(x.shape) > 2:  # 图像数据
                        gen0 = self.datagen.flow(x, shuffle=True, batch_size=batch_size)
                        while True:
                            batch_x = gen0.next()
                            yield (batch_x, batch_x)
                    else:
                        # 表格数据需要重塑为图像格式
                        width = int(np.sqrt(x.shape[-1]))
                        if width * width == x.shape[-1]:  # 灰度图
                            im_shape = [-1, width, width, 1]
                        else:  # RGB图
                            width = int(np.sqrt(x.shape[-1] / 3.0))
                            im_shape = [-1, width, width, 3]
                        gen0 = self.datagen.flow(np.reshape(x, im_shape), shuffle=True, batch_size=batch_size)
                        while True:
                            batch_x = gen0.next()
                            batch_x = np.reshape(batch_x, [batch_x.shape[0], x.shape[-1]])
                            yield (batch_x, batch_x)
                # 使用数据增强进行训练
                self.autoencoder.fit_generator(gen(x, batch_size), steps_per_epoch=int(x.shape[0]/batch_size),
                                               epochs=epochs, callbacks=cb, verbose=verbose,
                                               workers=1, use_multiprocessing=True if platform.system() != "Windows" else False)
            else:
                # 禁用数据增强，使用标准训练
                logger.info('使用标准训练（无数据增强）')
                self.autoencoder.fit(x, x, batch_size=batch_size, epochs=epochs, callbacks=cb, verbose=verbose)
        logger.info('预训练时间: ', time() - t0)
        # 保存预训练权重
        self.autoencoder.save_weights(save_dir + '/ae_weights.h5')
        logger.info('预训练权重已保存到 %s/ae_weights.h5' % save_dir)
        self.pretrained = True
        logger.info('预训练结束: ', '-' * 60)

    def load_weights(self, weights):
        """加载FcDEC模型权重"""
        self.model.load_weights(weights)

    def extract_features(self, x):
        """提取输入数据的特征表示"""
        return self.encoder.predict(x)

    def predict(self, x):
        """对输入数据进行预测，返回软标签"""
        q = self.model.predict(x, verbose=0)
        return q

    def predict_labels(self, x):
        """预测聚类标签(硬标签)"""
        return np.argmax(self.predict(x), 1)

    @staticmethod
    def target_distribution(q):
        """计算目标分布，用于深度聚类的优化"""
        weight = q ** 2 / q.sum(0)
        return (weight.T / weight.sum(1)).T

    def random_transform(self, x):
        """对输入数据进行随机变换(数据增强)"""
        if len(x.shape) > 2:  # 图像数据
            return self.datagen.flow(x, shuffle=False, batch_size=x.shape[0]).next()

        # 检查是否可以使用数据增强
        if x.shape[1] < 4:  # 特征太少，无法重塑为合理图像
            logger.info(f'警告: 数据特征维度太少 ({x.shape[1]})，跳过数据增强')
            return x  # 返回原始数据，不进行变换

        # 将扁平向量重塑为图像格式再进行变换
        width = int(np.sqrt(x.shape[-1]))
        if width * width == x.shape[-1]:  # 灰度图
            im_shape = [-1, width, width, 1]
        else:  # RGB图
            width = int(np.sqrt(x.shape[-1] / 3.0))
            if width * width * 3 != x.shape[-1]:
                logger.info(f'警告: 数据无法重塑为正方形图像，跳过数据增强')
                return x  # 返回原始数据，不进行变换
            im_shape = [-1, width, width, 3]
        
        try:
            gen = self.datagen.flow(np.reshape(x, im_shape), shuffle=False, batch_size=x.shape[0])
            return np.reshape(gen.next(), x.shape)
        except Exception as e:
            logger.info(f'警告: 数据增强失败，返回原始数据: {str(e)}')
            return x  # 返回原始数据，不进行变换

    def compile(self, optimizer='sgd', loss='kld'):
        """编译模型"""
        self.model.compile(optimizer=optimizer, loss=loss)

    def OTSU(self, tensor):
        """使用OTSU算法计算阈值"""
        # 检查并清理NaN值
        tensor = tf.where(tf.math.is_nan(tensor), tf.zeros_like(tensor), tensor)
        tensor = tf.where(tf.math.is_inf(tensor), tf.zeros_like(tensor), tensor)
        
        # 确保值在[0,1]范围内
        tensor = tf.clip_by_value(tensor, 0.0, 1.0)
        
        # 计算张量的直方图
        hist = tf.histogram_fixed_width(tensor, [0.0, 1.0], nbins=1000)
        # 计算每个强度级别的概率
        total_pixels = tf.reduce_prod(tf.shape(tensor))
        probs = tf.cast(hist, tf.float32) / tf.cast(total_pixels, tf.float32)
        # 计算概率和强度级别的累积和
        cum_probs = tf.cumsum(probs)
        cum_intensities = tf.cumsum(tf.range(1000, dtype=tf.float32) * probs)
        # 计算全局平均强度级别
        global_mean = cum_intensities[-1]
        # 计算每个可能阈值的类间方差
        threshold_values = tf.range(1000, dtype=tf.float32)
        between_class_variances = ((global_mean * cum_probs - cum_intensities) ** 2 /
                                   (cum_probs * (1.0 - cum_probs) + 1e-6))
        # 找到最大化类间方差的阈值
        threshold = tf.argmax(between_class_variances)
        # 将阈值归一化到[0, 1]范围
        threshold = tf.cast(threshold, tf.float32) / 1000.0
        return threshold

    def train_on_batch(self, x, model, optimizer, loss_fn, t):
        """在单个批次上训练模型"""
        # 打印模型的可训练变量以进行调试
        #logger.info("模型的可训练变量:")
        #for var in model.trainable_variables:
            #logger.info(f"  {var.name}: {var.shape}")
        
        with tf.GradientTape() as tape:
            q = model(x, training=True)
            loss = loss_fn(q, t)
        # 计算梯度并应用优化器
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    def fit(self, x, y=None, maxiter=2e4, batch_size=256, tol=1e-5,
            update_interval=30, save_dir='./results/temp', aug_cluster=False,
            optimizer=tf.keras.optimizers.Adam(), loss_fn=stability()):
        """
        训练FcDEC模型进行深度聚类
        参数:
            x: 训练数据
            y: 真实标签(可选)
            maxiter: 最大迭代次数
            batch_size: 批次大小
            tol: 停止训练的容忍度
            update_interval: 更新间隔
            save_dir: 模型保存目录
            aug_cluster: 是否在聚类时使用数据增强
            optimizer: 优化器
            loss_fn: 损失函数
        """
        logger.info('开始聚类:', '-' * 60)
        logger.info('更新间隔', update_interval)
        save_interval = int(maxiter)  # 只保存初始和最终模型
        logger.info('保存间隔', save_interval)
        logger.info(f'批次大小:{batch_size}')

        # 第1步: 使用K-means初始化聚类中心/DBSCAN
        '''
        t1 = time()
        logger.info('使用K-means初始化聚类中心.')
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=20)
        # 提取特征并进行K-means聚类
        features = self.encoder.predict(x)
        y_pred = kmeans.fit_predict(features)
        y_pred_last = np.copy(y_pred)
        # 设置聚类层的权重(聚类中心)
        self.model.get_layer(name='clustering').set_weights([kmeans.cluster_centers_])
        '''
        # 第1步: DBSCAN粗细搜索
        t1 = time()
        logger.info('使用DBSCAN粗细搜索最佳参数...')
        
        features = self.encoder.predict(x,verbose=0)
        logger.info(f'features={features}')
        
        # 粗细搜索DBSCAN参数
        best_params = self._grid_search_dbscan(features)
        logger.info(f'最佳DBSCAN参数: eps={best_params["eps"]}, min_samples={best_params["min_samples"]}')
        
        # 使用最佳参数进行DBSCAN聚类
        dbscan = DBSCAN(eps=best_params["eps"], min_samples=best_params["min_samples"])
        y_pred = dbscan.fit_predict(features)
        y_pred_last = np.copy(y_pred)
        
        # 手动计算聚类中心，确保数量正确
        unique_labels = set(y_pred)
        if -1 in unique_labels:  # 移除噪声标签
            unique_labels.remove(-1)
        
        cluster_centers = []
        for label in unique_labels:
            mask = y_pred == label
            cluster_points = features[mask]
            if len(cluster_points) > 0:
                center = np.mean(cluster_points, axis=0)
                cluster_centers.append(center)
        
        # 关键：确保聚类中心数量等于n_clusters
        if len(cluster_centers) < self.n_clusters:
            # 如果聚类数量不足，添加随机中心
            while len(cluster_centers) < self.n_clusters:
                # 使用现有特征的平均值加上随机噪声
                random_center = np.mean(features, axis=0) + np.random.randn(features.shape[1]) * 0.1
                cluster_centers.append(random_center)
        elif len(cluster_centers) > self.n_clusters:
            # 如果聚类数量过多，只取前n_clusters个
            cluster_centers = cluster_centers[:self.n_clusters]
        
        # 转换为numpy数组，确保形状为(n_clusters, input_dim)
        cluster_centers = np.array(cluster_centers)
        logger.info(f"聚类中心形状: {cluster_centers.shape}, 期望形状: ({self.n_clusters}, {features.shape[1]})")
        
        # 设置聚类层的权重(聚类中心)
        self.model.get_layer(name='clustering').set_weights([cluster_centers])
        
        # 构建优化器以包含所有模型变量
        optimizer.build(self.model.trainable_variables)

        # 第2步: 深度聚类
        # 日志文件
        acc_best = 0.0
        nmi_best = 0.0
        ari_best = 0.0
        import csv, os
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        logfile = open(save_dir + '/log.csv', 'w')
        logwriter = csv.DictWriter(logfile, fieldnames=['iter', 'acc', 'nmi', 'ari', 'loss'])###
        logwriter.writeheader()

        loss = 0
        index = 0
        index_array = np.arange(x.shape[0])

        t=0
        # 主训练循环
        for ite in range(int(maxiter)):
            # 每隔update_interval次迭代更新一次
            if ite % update_interval == 0:
                q = self.predict(x)
                # 评估聚类性能
                y_pred = q.argmax(1)
                avg_loss = loss / update_interval
                loss = 0.0

                if y is not None:
                    # 计算评估指标
                    acc = np.round(metrics.acc(y, y_pred), 5)
                    nmi = np.round(metrics.nmi(y, y_pred), 5)
                    ari = np.round(metrics.ari(y, y_pred), 5)
                    logdict = dict(iter=ite, acc=acc, nmi=nmi, ari=ari, loss=tf.reduce_sum(avg_loss).numpy())
                    logwriter.writerow(logdict)
                    logfile.flush()
                    logger.info('迭代 %d: acc=%.5f, nmi=%.5f, ari=%.5f; loss=%.5f' % (ite, acc, nmi, ari, avg_loss))
                    # 更新最佳指标
                    if acc > acc_best:
                        acc_best = acc
                        nmi_best = nmi
                        ari_best = ari

                # 检查停止条件
                delta_label = np.sum(y_pred != y_pred_last).astype(np.float32) / y_pred.shape[0]
                y_pred_last = np.copy(y_pred)

            # 保存中间模型
            if ite % save_interval == 0:
                logger.info('保存模型到:', save_dir + '/model_' + str(ite) + '.h5')
                self.model.save_weights(save_dir + '/model_' + str(ite) + '.h5')

            # 在批次上训练
            idx = index_array[index * batch_size: min((index+1) * batch_size, x.shape[0])]
            # 如果启用数据增强，则对数据进行变换
            x_batch = self.random_transform(x[idx]) if aug_cluster else x[idx]

            q = self.model(x_batch)
            t = self.OTSU(q)

            # 在批次上训练并累积损失
            loss += self.train_on_batch(x=x_batch, model=self.model, optimizer=optimizer, loss_fn=loss_fn, t=t)
            index = index + 1 if (index + 1) * batch_size <= x.shape[0] else 0
            ite += 1

        # 保存训练好的模型
        logfile.close()
        logger.info('保存模型到:', save_dir + '/model_final.h5')
        self.model.save_weights(save_dir + '/model_final.h5')
        logger.info('聚类时间: %ds' % (time() - t1))
        logger.info('聚类结束:', '-' * 60)
        logger.info('最佳结果: Best_acc=%.5f, Best_nmi=%.5f, Best_ari=%.5f' % (acc_best, nmi_best, ari_best))

        return y_pred

    def _grid_search_dbscan(self, features):
        """
        粗细搜索DBSCAN的最佳参数
        参数:
            features: 编码后的特征
        返回:
            best_params: 最佳参数字典
        """
        logger.info("开始DBSCAN参数粗细搜索...")
        
        # 计算特征之间的距离统计信息，用于确定eps范围
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=2).fit(features)
        distances, indices = nbrs.kneighbors(features)
        distances = distances[:, 1]  # 最近邻距离
        distances = np.sort(distances)
        
        # 根据距离分布确定eps范围
        eps_range = [
            np.percentile(distances, 25),  # 25%分位数
            np.percentile(distances, 50),  # 50%分位数
            np.percentile(distances, 75),  # 75%分位数
            np.percentile(distances, 90),  # 90%分位数
        ]
        
        # min_samples范围
        min_samples_range = [3, 5, 10, 15]
        
        best_score = -1
        best_params = None
        best_n_clusters = 0
        
        logger.info(f"搜索eps范围: {eps_range}")
        logger.info(f"搜索min_samples范围: {min_samples_range}")
        
        for eps in eps_range:
            for min_samples in min_samples_range:
                try:
                    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                    labels = dbscan.fit_predict(features)
                    
                    # 计算聚类数量（排除噪声点-1）
                    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                    n_noise = list(labels).count(-1)
                    
                    # 评分标准：优先选择聚类数量接近目标数量的参数
                    # 同时考虑噪声点比例
                    if n_clusters > 0:
                        # 聚类数量接近目标的得分
                        cluster_score = 1.0 / (1.0 + abs(n_clusters - self.n_clusters))
                        # 噪声点比例得分（噪声点越少越好）
                        noise_score = 1.0 / (1.0 + n_noise / len(features))
                        # 综合得分
                        total_score = cluster_score * 0.7 + noise_score * 0.3
                        
                        if total_score > best_score:
                            best_score = total_score
                            best_params = {"eps": eps, "min_samples": min_samples}
                            best_n_clusters = n_clusters
                            
                        logger.info(f"eps={eps:.4f}, min_samples={min_samples}, "
                              f"n_clusters={n_clusters}, n_noise={n_noise}, "
                              f"score={total_score:.4f}")
                            
                except Exception as e:
                    logger.info(f"参数eps={eps}, min_samples={min_samples}失败: {e}")
                    continue
        
        if best_params is None:
            logger.info("粗细搜索失败，使用默认参数")
            best_params = {"eps": np.percentile(distances, 50), "min_samples": 5}
        
        logger.info(f"最佳参数: eps={best_params['eps']:.4f}, min_samples={best_params['min_samples']}")
        logger.info(f"预期聚类数量: {self.n_clusters}, 实际聚类数量: {best_n_clusters}")
        
        return best_params

