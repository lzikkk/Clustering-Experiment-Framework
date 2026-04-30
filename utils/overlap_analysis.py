import os
import numpy as np
import pandas as pd
from glob import glob
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial import KDTree

# =========================================================
# 1. 基础依赖类 (补全逻辑)
# =========================================================

class AdaptiveParameterManager:
    """
    自适应参数管理器：根据数据集大小自动推荐超参数
    """
    def __init__(self, data):
        self.n_samples = data.shape[0]

    def get_adaptive_min_points(self):
        # 根据样本量自适应调整最小点数
        if self.n_samples < 200:
            return 4
        elif self.n_samples < 1000:
            return 6
        else:
            return int(np.log(self.n_samples)) + 4

    def get_adaptive_max_iterations(self):
        return 20

    def get_adaptive_alpha(self):
        return 0.5

class DirectionalGB:
    """
    方向粒球类：存储粒球数据并计算方向
    """
    def __init__(self, data, label=None, ball_id=0):
        self.data = data
        self.label = label
        self.id = ball_id
        self.center = np.mean(data, axis=0) if len(data) > 0 else None
        self.direction = None

    def compute_hybrid_direction(self, gbs, alpha=0.5):
        """
        计算主方向 (PCA)。
        虽然计算重叠率只用到粒球的覆盖范围，但为了保证代码不报错，这里保留基础实现。
        """
        if len(self.data) < 2:
            self.direction = np.zeros(self.data.shape[1]) if len(self.data)>0 else None
            return

        try:
            # 简单的 PCA 主方向计算
            data_centered = self.data - self.center
            cov_matrix = np.dot(data_centered.T, data_centered) / (len(self.data) - 1)
            vals, vecs = np.linalg.eigh(cov_matrix)
            self.direction = vecs[:, np.argmax(vals)]
        except:
            self.direction = np.zeros(self.data.shape[1])

# =========================================================
# 2. 核心生成器类 (你的源代码)
# =========================================================

class AdaptiveGranularBallGenerator:
    """自适应粒球生成器"""
    
    def __init__(self, data, adaptive_mode=True, **kwargs):
        self.data = data
        self.adaptive_mode = adaptive_mode
        
        if adaptive_mode:
            self.param_manager = AdaptiveParameterManager(data)
            self.min_points = kwargs.get('min_points', self.param_manager.get_adaptive_min_points())
            self.max_iterations = kwargs.get('max_iterations', self.param_manager.get_adaptive_max_iterations())
            self.alpha = kwargs.get('alpha', self.param_manager.get_adaptive_alpha())
        else:
            self.min_points = kwargs.get('min_points', 10)
            self.max_iterations = kwargs.get('max_iterations', 20)
            self.alpha = kwargs.get('alpha', 0.6)
    
    def get_radius(self, gb):
        if len(gb) == 0:
            return 0
        center = gb.mean(axis=0)
        distances = np.linalg.norm(gb - center, axis=1)
        return np.max(distances)
    
    def get_density_volume(self, gb):
        num = len(gb)
        if num == 0:
            return 0
        
        center = gb.mean(axis=0)
        distances = np.linalg.norm(gb - center, axis=1)
        sum_radius = np.sum(distances)
        
        if sum_radius != 0:
            density_volume = num / sum_radius
        else:
            density_volume = num
        
        return density_volume
    
    def spilt_ball_2(self, data):
        ball1 = []
        ball2 = []
        n, m = data.shape
        # 使用矩阵运算加速距离计算
        X = data.T
        G = np.dot(X.T, X)
        H = np.tile(np.diag(G), (n, 1))
        D = np.sqrt(np.maximum(H + H.T - G * 2, 0)) # 加 maximum 防止负根号
        
        # 找到距离最远的两个点
        r, c = np.where(D == np.max(D))
        r1 = r[1] if len(r) > 1 else r[0]
        c1 = c[1] if len(c) > 1 else c[0]
        
        # 根据到两个极点的距离进行分配
        dist_r1 = D[:, r1]
        dist_c1 = D[:, c1]
        
        mask = dist_r1 < dist_c1
        ball1 = data[mask]
        ball2 = data[~mask]
        
        return ball1, ball2
    
    def division_2_2(self, gb_list, iteration):
        gb_list_new = []
        
        for gb_data in gb_list:
            if len(gb_data) >= 2 * self.min_points:
                ball1, ball2 = self.spilt_ball_2(gb_data)
                
                density_parent = self.get_density_volume(gb_data)
                density_child_1 = self.get_density_volume(ball1)
                density_child_2 = self.get_density_volume(ball2)
                
                w = len(ball1) + len(ball2)
                if w == 0: 
                    gb_list_new.append(gb_data)
                    continue

                w1 = len(ball1) / w
                w2 = len(ball2) / w
                w_child = (w1 * density_child_1 + w2 * density_child_2)
                
                # 分裂准则：子代加权密度 >= 父代密度 * 0.7 且 子代点数足够
                t2 = (w_child >= density_parent * 0.7)
                t3 = ((len(ball1) > self.min_points//2) and (len(ball2) > self.min_points//2))
                
                if t2 and t3:
                    gb_list_new.extend([ball1, ball2])
                else:
                    gb_list_new.append(gb_data)
            else:
                gb_list_new.append(gb_data)
        
        # 处理过小的粒球，合并到最近的大粒球
        small_gbs = []
        large_gbs = []
        for gb in gb_list_new:
            if len(gb) < self.min_points//2:
                small_gbs.append(gb)
            else:
                large_gbs.append(gb)
        
        if small_gbs and large_gbs:
            # 简单的合并策略：将小球合并到最近的大球
            # 为了简化，这里直接用中心距离
            large_centers = np.array([lg.mean(axis=0) for lg in large_gbs])
            
            for small_gb in small_gbs:
                small_center = small_gb.mean(axis=0)
                dists = np.linalg.norm(large_centers - small_center, axis=1)
                nearest_idx = np.argmin(dists)
                large_gbs[nearest_idx] = np.vstack([large_gbs[nearest_idx], small_gb])
                # 更新中心以供后续计算（可选，此处省略以保持高效）
        
        # 如果没有大球，则保留原状（虽然很少见）
        return large_gbs if large_gbs else gb_list_new
    
    def normalized_ball(self, gb_list, radius_detect):
        gb_list_temp = []
        for gb_data in gb_list:
            if len(gb_data) < 2:
                gb_list_temp.append(gb_data)
            else:
                if self.get_radius(gb_data) <= 2 * radius_detect:
                    gb_list_temp.append(gb_data)
                else:
                    ball1, ball2 = self.spilt_ball_2(gb_data)
                    gb_list_temp.extend([ball1, ball2])
        return gb_list_temp
    
    def generate_directional_granular_balls(self, labels=None):
        scaler = MinMaxScaler(feature_range=(0, 1))
        data_normalized = scaler.fit_transform(self.data)
        
        gb_list_temp = [data_normalized]
        
        iteration = 0
        while iteration < self.max_iterations:
            ball_number_old = len(gb_list_temp)
            gb_list_temp = self.division_2_2(gb_list_temp, iteration)
            ball_number_new = len(gb_list_temp)
            
            if ball_number_new == ball_number_old:
                break
            iteration += 1
        
        radii = []
        for gb_data in gb_list_temp:
            if len(gb_data) >= 2:
                radii.append(self.get_radius(gb_data))
        
        if radii:
            radius_median = np.median(radii)
            radius_mean = np.mean(radii)
            radius_detect = max(radius_median, radius_mean)
            
            iteration_norm = 0
            while iteration_norm < self.max_iterations:
                ball_number_old = len(gb_list_temp)
                gb_list_temp = self.normalized_ball(gb_list_temp, radius_detect)
                ball_number_new = len(gb_list_temp)
                
                if ball_number_new == ball_number_old:
                    break
                iteration_norm += 1
        
        directional_gbs = []
        for i, gb_data in enumerate(gb_list_temp):
            # 注意：这里的 label 是不准确的，因为分裂过程中顺序乱了，无法直接对应
            # 我们将在外部使用 KDTree 重新找回真实标签，所以这里传 None 即可
            directional_gb = DirectionalGB(gb_data, label=None, ball_id=i)
            directional_gbs.append(directional_gb)
        
        # 计算方向
        for gb in directional_gbs:
            gb.compute_hybrid_direction(directional_gbs, alpha=self.alpha)
        
        return directional_gbs, data_normalized

# =========================================================
# 3. 计算重叠率的功能函数
# =========================================================

def calculate_RG_overlap(data, labels):
    """
    计算基于方向粒球的结构混叠率 R_G-Overlap
    """
    try:
        # 1. 初始化生成器
        generator = AdaptiveGranularBallGenerator(data, adaptive_mode=True)
        
        # 2. 生成粒球 (获取归一化后的数据和粒球对象)
        directional_gbs, data_norm = generator.generate_directional_granular_balls(labels=labels)
        
        # 3. 建立 KDTree 索引映射
        # 因为生成器内部打乱了数据顺序，且只存储了坐标，
        # 我们需要通过坐标匹配找回原始标签。
        tree = KDTree(data_norm)
        
        n_samples = len(labels)
        mixed_samples_count = 0
        
        for gb in directional_gbs:
            if len(gb.data) == 0:
                continue
            
            # 查找粒球内数据在原数据集中的索引 (k=1, 精确匹配)
            # distance_upper_bound 防止极小概率的匹配错误
            dists, indices = tree.query(gb.data, k=1, workers=-1)
            
            # 获取对应的真实标签
            local_labels = labels[indices]
            
            # 4. 计算纯度
            unique_classes, counts = np.unique(local_labels, return_counts=True)
            max_count = np.max(counts)
            purity = max_count / len(local_labels)
            
            # 5. 判定混叠
            # 阈值设为 0.999 表示只要有一点杂质就算混叠
            # 如果数据噪声很大，可适当放宽到 0.95
            if purity < 0.999:
                mixed_samples_count += len(local_labels)
        
        if n_samples == 0:
            return 0.0
            
        overlap_rate = mixed_samples_count / n_samples
        return overlap_rate

    except Exception as e:
        print(f"Error calculating overlap: {e}")
        return np.nan

# =========================================================
# 4. 主程序：批量处理
# =========================================================

def load_dataset(filepath):
    try:
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath, header=0)
        else:
            # 尝试处理空格分隔
            df = pd.read_csv(filepath, header=0, sep=r'\s+', engine='python')
        
        # 假设最后一列是标签
        data = df.iloc[:, :-1].values
        labels = df.iloc[:, -1].values.astype(int)
        return data, labels
    except Exception as e:
        return None, None

def main():
    # ================= 配置路径 =================
    # 请修改为你的真实数据路径
    dataset_dir = r'Dataset\UCI' 
    # ============================================
    '''
    target_datasets = [
        "A1", "A3", "Aggregation", "D31", "Flame", 
        "overlap1", "overlap2", "S1", "Unbalance2", "Unbalance3"
    ]
    '''
    target_datasets = [
        "A1", "A3", "Aggregation", "D31", "Flame", 
        "overlap1", "overlap2", "S1", "Unbalance2", "Unbalance3"
    ]
    target_datasets = ["abalone",'arrhythmia','Banknote','breast-cancer-wisconsin','Breastw','Crowdsourced',
                   'Dermatology',"ecoli",'EEG Eye State','Forest',"glass",'German','Haberman','HAPT','ImageSegmentation','internet-ad',
                   'Iris',
                   
                   'magic','Mammographic-mass','Newthyroid',"pendigits","page-blocks","poker-hand",
                   'Raisin',"satimage",'Seeds',"segment",'Semeion','Statlog(Image Segmentation)','Teaching',
                   'Thytoid','Urbanland','Usps',"vehicle",'Waveform','WDBC','Wine','Winnpeg',"yeast",'Zoo']

    results = []
    
    print("="*60)
    print(f"{'Dataset':<15} | {'Samples':<8} | {'R_G Overlap':<15}")
    print("="*60)

    for name in target_datasets:
        # 模糊匹配文件后缀
        search_path = os.path.join(dataset_dir, f"{name}.*")
        files = glob(search_path)
        
        if not files:
            print(f"{name:<15} | {'N/A':<8} | File Not Found")
            continue
        
        filepath = files[0]
        data, labels = load_dataset(filepath)
        
        if data is not None:
            rate = calculate_RG_overlap(data, labels)
            
            # 格式化输出
            if not np.isnan(rate):
                print(f"{name:<15} | {len(labels):<8} | {rate:.4f}")
                results.append({
                    'Dataset': name,
                    'Samples': len(labels),
                    'Features': data.shape[1],
                    'R_G_Overlap': rate
                })
            else:
                print(f"{name:<15} | {len(labels):<8} | Calculation Error")
        else:
            print(f"{name:<15} | {'Error':<8} | Load Failed")

    print("="*60)
    
    # 保存结果
    if results:
        df_res = pd.DataFrame(results)
        output_file = "Structure_Overlap_Analysis.xlsx"
        df_res.to_excel(output_file, index=False)
        print(f"\n[Success] 结果已保存至: {output_file}")

if __name__ == "__main__":
    main()