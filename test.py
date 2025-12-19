import pandas as pd
import numpy as np
from pathlib import Path

# 核心修改：适配你D盘raw文件夹的实际文件
DATA_DIR = Path("D:/raw")  # D盘raw文件夹路径
MAIN_DATA_FILE = "main_data_advanced.csv"  # 主数据文件名
# 只保留你实际存在的5个年度OD矩阵（移除od_matrix.csv，避免维度错误）
OD_MATRIX_FILES = [
    "od_matrix_2019.csv",
    "od_matrix_2020.csv",
    "od_matrix_2021.csv",
    "od_matrix_2022.csv",
    "od_matrix_2023.csv"
]
OD_YEARS = [2019, 2020, 2021, 2022, 2023]  # 对应5个文件的年份


def load_main_data():
    """加载主数据集（修复year列不存在的问题）"""
    file_path = DATA_DIR / MAIN_DATA_FILE
    if not file_path.exists():
        raise FileNotFoundError(f"主数据集不存在：{file_path}")
    # 删掉parse_dates=["year"]，避免列名报错
    df = pd.read_csv(file_path, index_col=0)
    print(f"✅ 主数据加载完成 → 路径：{file_path}，形状：{df.shape}")
    return df


def load_od_matrices():
    """加载OD矩阵（移除错误文件，仅加载5个年度矩阵）"""
    od_matrices = {}
    for year, file_name in zip(OD_YEARS, OD_MATRIX_FILES):
        file_path = DATA_DIR / file_name
        # 先检查文件是否存在
        if not file_path.exists():
            print(f"⚠️ {year}年OD矩阵文件不存在：{file_path}，跳过该文件")
            continue
        # 读取矩阵
        matrix = pd.read_csv(file_path, index_col=0)
        # 维度验证（如果你的矩阵不是11×11，直接注释掉下面3行）
        if matrix.shape != (11, 11):
            print(f"⚠️ {year}年OD矩阵维度异常：应为11×11，实际是{matrix.shape}，跳过该文件")
            continue
        od_matrices[year] = matrix
    
    # 输出加载结果
    if od_matrices:
        print(f"✅ OD矩阵加载完成 → 成功加载的年份：{list(od_matrices.keys())}")
    else:
        print("❌ 未加载到任何有效OD矩阵")
    return od_matrices
if __name__ == "__main__":
    # 加载主数据
    try:
        main_df = load_main_data()
    except Exception as e:
        print(f"主数据加载失败：{e}")
    
    # 加载OD矩阵
od_matrices = load_od_matrices()

DATA_DIR = "D:/raw"
CITIES = ["城市1","城市2","城市3","城市4","城市5","城市6","城市7","城市8","城市9","城市10","城市11"]

# 1. 加载所有数据
def load_all_data():
    main_df = pd.read_csv(f"{DATA_DIR}/main_data_advanced.csv", index_col=0)
    print(f"✅ 主数据加载完成 → 形状：{main_df.shape}")
    
    od_matrices = {}
    for year in [2019,2020,2021,2022,2023]:
        od_df = pd.read_csv(f"{DATA_DIR}/od_matrix_{year}.csv", index_col=0)
        od_matrices[year] = od_df
    print(f"✅ OD矩阵加载完成 → 年份：{list(od_matrices.keys())}")
    
    return main_df, od_matrices

# 2. 修复主数据维度分类（解决作用域问题）
def classify_main_data(main_df):
    # 直接在筛选逻辑中定义维度，避免作用域冲突
    dim_data = {
        "数据流动": main_df[[c for c in ["跨境数据传输量","数据中心数量","API调用量"] if c in main_df.columns]],
        "经济发展": main_df[[c for c in ["GDP","人均GDP","数字经济规模"] if c in main_df.columns]],
        "创新能力": main_df[[c for c in ["R&D投入","专利授权量"] if c in main_df.columns]],
        "信息基建": main_df[[c for c in ["5G基站密度","算力规模"] if c in main_df.columns]]
    }
    # 过滤空维度
    dim_data = {k:v for k,v in dim_data.items() if not v.empty}
    print("✅ 主数据维度分类完成 → 各维度列数：", {k:len(v.columns) for k,v in dim_data.items()})
    return dim_data

# 3. OD矩阵分析
def analyze_od(od_matrices):
    # 流量趋势
    trend = pd.DataFrame({
        "年份": od_matrices.keys(),
        "总流量": [m.values.sum() for m in od_matrices.values()]
    })
    plt.plot(trend["年份"], trend["总流量"], "o-")
    plt.title("2019-2023数据流动总流量趋势")
    plt.savefig(f"{DATA_DIR}/od_trend.png", dpi=300)
    plt.close()
    
    # 2023核心城市
    mat_2023 = od_matrices[2023]
    print("\n2023年核心城市：")
    print(f"流出Top3：{mat_2023.sum(axis=1).nlargest(3).to_dict()}")
    print(f"流入Top3：{mat_2023.sum(axis=0).nlargest(3).to_dict()}")

# 运行
if __name__ == "__main__":
    main_df, od_matrices = load_all_data()
    classify_main_data(main_df)
    analyze_od(od_matrices)
print("\n✅ 分析完成！趋势图已保存至D:/raw/od_trend.png")

# 核心配置
DATA_DIR = "D:/raw"
plt.rcParams['font.sans-serif'] = ['SimHei']

# 1. 加载并筛选数值列
df = pd.read_csv(f"{DATA_DIR}/main_data_advanced.csv", index_col=0)
df_num = df.select_dtypes(include=[np.number]).copy()

# 2. 缺失值处理（仅用KNN插补，避免复杂对比）
df_imputed = pd.DataFrame(
    KNNImputer(n_neighbors=5).fit_transform(df_num),
    columns=df_num.columns, index=df_num.index
)

# 3. 异常值检测（仅用IsolationForest）
iso = IsolationForest(contamination=0.05, random_state=42)
df_clean = df_imputed[iso.fit_predict(df_imputed) == 1]

# 4. 数据变换（Yeo-Johnson）
pt = PowerTransformer(method='yeo-johnson')
df_trans = pd.DataFrame(pt.fit_transform(df_clean), columns=df_clean.columns)

# 5. VIF检验
vif = pd.DataFrame()
vif["列名"] = df_trans.columns[:10]
vif["VIF"] = [variance_inflation_factor(df_trans.iloc[:, :10].values, i) for i in range(10)]
df_final = df_trans.drop(columns=vif[vif["VIF"]>10]["列名"])

# 输出结果
df_final.to_csv(f"{DATA_DIR}/preprocessed_data.csv", index=False)
with open(f"{DATA_DIR}/报告.txt", 'w') as f:
    f.write(f"预处理完成：\n原始形状：{df_num.shape}\n最终形状：{df_final.shape}")

print("✅ 预处理完成！无维度错误")

DATA_DIR = "D:/raw"
plt.rcParams['font.sans-serif'] = ['SimHei']

# ====================== 1. 加载数据（仅保留基础读取） ======================
# 加载主数据（只取前10列数值列）
df_main = pd.read_csv(f"{DATA_DIR}/main_data_advanced.csv", index_col=0)
numeric_cols = df_main.select_dtypes(include=[np.number]).columns[:10]  # 只取前10列
df_num = df_main[numeric_cols].dropna()

# 加载2023年OD矩阵（只分析单一年份）
od_2023 = pd.read_csv(f"{DATA_DIR}/od_matrix_2023.csv", index_col=0)
cities = od_2023.index.tolist()

# ====================== 2. 描述性统计（仅基础指标） ======================
# 五数概括+均值/标准差
desc_stats = df_num.describe()
# 正态性检验（仅Shapiro）
norm_test = pd.DataFrame(
    [stats.shapiro(df_num[col])[1] for col in numeric_cols],
    index=numeric_cols, columns=['Shapiro-p值']
)
norm_test['是否正态'] = norm_test['Shapiro-p值'] > 0.05

# ====================== 3. 可视化（仅基础图表） ======================
# 1) OD矩阵热力图
plt.figure(figsize=(8,6))
plt.imshow(od_2023.values, cmap='Reds')
plt.xticks(range(len(cities)), cities, rotation=45)
plt.yticks(range(len(cities)), cities)
plt.colorbar(label='数据流动量')
plt.title('2023年城市数据流动热力图')
plt.savefig(f"{DATA_DIR}/od_heatmap.png", dpi=300)
plt.close()

# 2) 某指标直方图（取第一列）
plt.figure(figsize=(6,4))
plt.hist(df_num.iloc[:,0], bins=10, edgecolor='black')
plt.title(f"{numeric_cols[0]}分布")
plt.savefig(f"{DATA_DIR}/histogram.png", dpi=300)
plt.close()

# ====================== 4. 相关性分析（仅Pearson） ======================
pearson_corr = df_num.corr(method='pearson')

# ====================== 5. 输出结果（仅基础文件） ======================
desc_stats.to_csv(f"{DATA_DIR}/desc_stats.csv")
norm_test.to_csv(f"{DATA_DIR}/norm_test.csv")
pearson_corr.to_csv(f"{DATA_DIR}/pearson_corr.csv")

# 报告（极简）
with open(f"{DATA_DIR}/simple_report.txt", 'w', encoding='utf-8') as f:
    f.write(f"""
极简探索性分析报告
1. 数据基本信息：
   - 分析指标数：{len(numeric_cols)}
   - 有效样本数：{len(df_num)}
2. 正态分布指标数：{sum(norm_test['是否正态'])}
3. 输出文件：
   - 描述性统计：desc_stats.csv
   - 相关性矩阵：pearson_corr.csv
   - 图表：od_heatmap.png、histogram.png
""")

print("✅ 极简分析完成！")

DATA_DIR = "D:/raw"
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ====================== 1. 数据准备 ======================
# 加载并预处理数据（只取数值列，删除缺失值）
df_main = pd.read_csv(f"{DATA_DIR}/main_data_advanced.csv", index_col=0)
numeric_cols = df_main.select_dtypes(include=[np.number]).columns
df_num = df_main[numeric_cols].dropna()

# 标准化数据（PCA必需）
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_num)
df_scaled = pd.DataFrame(df_scaled, columns=numeric_cols, index=df_num.index)

# ====================== 2. 基础检验（KMO + Bartlett） ======================
# 2.1 KMO检验（简化版）
def kmo_test(data):
    corr = np.corrcoef(data.T)
    inv_corr = np.linalg.inv(corr)
    diag_inv = np.diag(inv_corr)
    kmo = (np.sum(corr**2) - len(corr)) / (np.sum(corr**2) + np.sum(diag_inv) - len(corr))
    return kmo

kmo = kmo_test(df_scaled)
print(f"KMO检验值：{kmo:.4f} → {'适合PCA' if kmo>0.6 else '不适合PCA'}")

# 2.2 Bartlett球形检验
def bartlett_test(data):
    corr = np.corrcoef(data.T)
    n = len(data)
    chi2_stat = -(n-1 - (2*data.shape[1]+5)/6) * np.log(np.linalg.det(corr))
    p_value = 1 - chi2.cdf(chi2_stat, df=data.shape[1]*(data.shape[1]-1)/2)
    return chi2_stat, p_value

bartlett_chi2, bartlett_p = bartlett_test(df_scaled)
print(f"Bartlett球形检验：χ²={bartlett_chi2:.4f}, p值={bartlett_p:.4f} → {'显著' if bartlett_p<0.05 else '不显著'}")

# ====================== 3. PCA核心分析 ======================
# 3.1 执行PCA
pca = PCA()
pca_result = pca.fit_transform(df_scaled)
explained_variance = pca.explained_variance_ratio_
eigenvalues = pca.explained_variance_

# 3.2 确定主成分数量（4种方法）
# 方法1：特征值>1
n1 = sum(eigenvalues > 1)
# 方法2：累计方差≥85%
cum_var = np.cumsum(explained_variance)
n2 = next(i+1 for i, v in enumerate(cum_var) if v >= 0.85)
# 方法3：碎石图（可视化）
plt.figure(figsize=(8,4))
plt.plot(range(1, len(eigenvalues)+1), eigenvalues, 'o-', label='特征值')
plt.axhline(y=1, color='r', linestyle='--', label='特征值=1')
plt.xlabel('主成分序号'); plt.ylabel('特征值'); plt.title('PCA碎石图')
plt.legend(); plt.grid(True); plt.savefig(f"{DATA_DIR}/scree_plot.png", dpi=300)
plt.close()
# 方法4：平行分析（简化版，取前10个特征值对比）
np.random.seed(42)
random_data = np.random.normal(size=df_scaled.shape)
random_pca = PCA().fit(random_data)
random_eigen = random_pca.explained_variance_
n4 = sum(eigenvalues[:10] > random_eigen[:10])

# 输出主成分数量结果
n_final = min(n1, n2, n4)  # 取保守值
print(f"\n主成分数量确定：")
print(f"  1. 特征值>1：{n1}个")
print(f"  2. 累计方差≥85%：{n2}个")
print(f"  3. 碎石图拐点：需手动查看scree_plot.png")
print(f"  4. 平行分析：{n4}个")
print(f"最终选择：{n_final}个主成分")

# 3.3 因子载荷矩阵
loadings = pca.components_[:n_final].T
loadings_df = pd.DataFrame(
    loadings, 
    index=numeric_cols,
    columns=[f'主成分{i+1}' for i in range(n_final)]
)
# 载荷热力图
plt.figure(figsize=(10,6))
plt.imshow(loadings_df, cmap='RdBu_r', vmin=-1, vmax=1)
plt.colorbar(label='载荷系数')
plt.xticks(range(n_final), loadings_df.columns)
plt.yticks(range(len(numeric_cols)), numeric_cols)
plt.title('因子载荷矩阵热力图'); plt.savefig(f"{DATA_DIR}/loadings_heatmap.png", dpi=300)
plt.close()

# 3.4 主成分得分及城市排名
scores = pca_result[:, :n_final]
scores_df = pd.DataFrame(
    scores,
    index=df_num.index,
    columns=[f'主成分{i+1}得分' for i in range(n_final)]
)
# 综合得分（按方差贡献率加权）
weights = explained_variance[:n_final] / sum(explained_variance[:n_final])
scores_df['综合得分'] = np.dot(scores, weights)
scores_df['排名'] = scores_df['综合得分'].rank(ascending=False)

# 3.5 双标图（简化版）
plt.figure(figsize=(10,8))
# 绘制样本点
plt.scatter(pca_result[:,0], pca_result[:,1], alpha=0.6)
# 绘制变量箭头
for i, var in enumerate(numeric_cols[:10]):  # 只画前10个变量避免拥挤
    plt.arrow(0, 0, loadings[i,0]*3, loadings[i,1]*3, 
              head_width=0.1, head_length=0.1, fc='red', ec='red')
    plt.text(loadings[i,0]*3.2, loadings[i,1]*3.2, var, fontsize=8)
plt.xlabel(f'主成分1（{explained_variance[0]*100:.1f}%）')
plt.ylabel(f'主成分2（{explained_variance[1]*100:.1f}%）')
plt.title('PCA双标图（样本+变量）'); plt.grid(True)
plt.savefig(f"{DATA_DIR}/biplot.png", dpi=300); plt.close()

# ====================== 4. 输出结果 ======================
# 保存核心结果
loadings_df.to_csv(f"{DATA_DIR}/loadings_matrix.csv")
scores_df.to_csv(f"{DATA_DIR}/pca_scores.csv")

# 生成分析报告
report = f"""
PCA主成分分析报告
=================
1. 适用性检验：
   - KMO检验值：{kmo:.4f} {'(适合PCA)' if kmo>0.6 else '(不适合PCA)'}
   - Bartlett球形检验：χ²={bartlett_chi2:.4f}, p={bartlett_p:.4f} {'(显著)' if bartlett_p<0.05 else '(不显著)'}

2. 主成分数量：
   - 特征值>1：{n1}个
   - 累计方差≥85%：{n2}个
   - 平行分析：{n4}个
   - 最终选择：{n_final}个

3. 方差解释：
   - 前{n_final}个主成分累计方差贡献率：{cum_var[n_final-1]*100:.2f}%

4. 主成分解释（参考）：
   主成分1：主要由{loadings_df['主成分1'].abs().nlargest(3).index.tolist()}等指标驱动
   主成分2：主要由{loadings_df['主成分2'].abs().nlargest(3).index.tolist()}等指标驱动

5. 输出文件：
   - 碎石图：scree_plot.png
   - 载荷热力图：loadings_heatmap.png
   - 双标图：biplot.png
   - 载荷矩阵：loadings_matrix.csv
   - 得分及排名：pca_scores.csv
"""

with open(f"{DATA_DIR}/pca_report.txt", 'w', encoding='utf-8') as f:
    f.write(report)

print("\n✅ PCA分析完成！所有结果已保存至：", DATA_DIR)
print("生成文件：3张图表 + 2个CSV + 1个报告")
