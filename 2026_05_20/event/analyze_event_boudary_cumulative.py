import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from matplotlib.collections import LineCollection
from matplotlib import cm
import os
import umap
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

# 假设 X 是神经元活动矩阵 (n_samples × n_neurons)
# y 是每个样本对应的任务条件标签
   # Env_event2

# 全局字体：Times New Roman
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Arial"]
plt.rcParams["mathtext.fontset"] = "stix"



peri_square = 0.3
w_corridor = 0.08
l_corridor = 0.2

event2_r_object = 0.05 / 2
event2_center_object = [0.6, 0.08]

peri_insert_s = 0.08
start_s_x = 0.65
start_s_y = 0.15


# the circular open field 
field_left_r = peri_square / 2
field_left_center = [field_left_r,field_left_r]
x_field_left_end = field_left_r+np.sqrt(field_left_r * field_left_r - 0.25*peri_insert_s*peri_insert_s)
#x_field_left_end = 0.3
pca = PCA(n_components=2)

data_name = "adata_Event2_1_new"  # 用这个变量代替文件夹名
save_dir = f"./{data_name}/dimension_reduction_results11"
os.makedirs(save_dir, exist_ok=True)

positions_history_full = np.load(f"./{data_name}/positions_history.npy", allow_pickle=False)
cc_firing_history_full= np.load(f"./{data_name}/cc_firing_history.npy", allow_pickle=False)
print(cc_firing_history_full.shape)
bvc_firing_history_full= np.load(f"./{data_name}/bvc_firing_history.npy", allow_pickle=False)
print(bvc_firing_history_full.shape)

ac_firing_history_full= np.load(f"./{data_name}/ac_firing_history.npy", allow_pickle=False)
cc_params = pd.read_csv(f"./{data_name}/cc_params.csv")





# 每隔10个点取一次
step = 1
cc_firing_history = cc_firing_history_full[::step, :]
bvc_firing_history = bvc_firing_history_full[::step, :]
ac_firing_history = ac_firing_history_full[::step, :]
positions_history = positions_history_full[::step, :]

# 比例参数（例如：CC : BVC = 1 : 3）
ratio_cc = 1
ratio_bvc = 1
ratio_ac = 1

w_cc = 10
w_bvc = 1
w_ac = 10
# 构建 X，按比例重复
#



X1 = np.hstack([cc_firing_history * w_cc , bvc_firing_history * w_bvc])


T, N = X1.shape


a = 0.9 #0.1 object detection
# 衰减系数
# 初始化结果矩阵：存储每一步的平均向量

X_decay_avg = np.zeros_like(X1, dtype=float)
# 初始化累积向量与归一化因子
weighted_sum = np.zeros(N)
weight_total = 0.0

for t in range(T):
    weight_total = a * weight_total + 1        # 权重总和累积
    weighted_sum = a * weighted_sum + X1[t]     # 向量累积
    X_decay_avg[t] = weighted_sum #/ weight_total


# Step 1. 计算每个时间点的向量范数
X =  X_decay_avg
norms = np.linalg.norm(X, axis=1, keepdims=True)
safe_norms = np.where(norms == 0, 1.0, norms)  # 防止除零
# Step 2. 单位化
Xn = X / safe_norms

# Step 3. 计算相邻时间点的余弦相似度
# 即 cos(X_t, X_{t+1}) = X_t · X_{t+1} / (||X_t|| * ||X_{t+1}||)
step = 1
diffs = np.sum(Xn[:-step] * Xn[step:], axis=1)
distances = diffs




# ========= 6) 绘制折线图 =========
plt.figure(figsize=(8, 4))
plt.plot(np.arange(1, len(distances) + 1), distances, color='royalblue', linewidth=1.2)
plt.xlabel("Sample Index (t)")
plt.ylabel("Euclidean Distance between consecutive points")
plt.title("u-map1d — Consecutive Point Distances")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

plt.show()
# ========= 阈值设置 =========
low_th = 0.95
high_th = 0.95

# 要不然写的时候 就直接说基线环境，给的百分位数值
# 要不然 到时候就直接写0.9
low_th = np.percentile(distances, 0.20)
#print(low_th)
low_th = 0.89407
#low_th = 0.66769

print(f"low_th (1 percentile) = {low_th:.5f}")
high_th = low_th

# ========= 索引分类 =========
low_idx = np.where(distances <= low_th)[0]
mid_idx = np.where((distances > low_th) & (distances <= high_th))[0]
high_idx = np.where(distances > high_th)[0]

print(f"≤ {low_th} 的点数量: {len(low_idx)}")
print(f"{low_th} - {high_th} 的点数量: {len(mid_idx)}")
print(f"> {high_th} 的点数量: {len(high_idx)}")

# ========= 可视化：带轨迹线 + 仅红色 low 点 =========

plt.figure(figsize=(4, 2))

# ---- 1. 全轨迹线 ----
plt.plot(
    positions_history[:-1][:, 0],
    positions_history[:-1][:, 1],
    color='black',
    linewidth=0.2,
    alpha=0.8,
    zorder=1
)

# ---- 2. 低距离点（红色） ----
plt.scatter(
    positions_history[:-1][low_idx, 0],
    positions_history[:-1][low_idx, 1],
    s=10,
    color='red',
    alpha=0.9,
    zorder=10
)

plt.title("Doorway", fontsize=16)

# ---- 去掉坐标轴、刻度、边框 ----
ax = plt.gca()

# 去掉四条轴线
for spine in ax.spines.values():
    spine.set_visible(False)

# 去掉刻度
ax.set_xticks([])
ax.set_yticks([])

# 去掉坐标轴本体（比隐藏刻度更彻底）
ax.set_axis_off()

plt.tight_layout()

# ---- 保存 ----
# ---- 保存 PNG ----
out_path = os.path.join(save_dir, "positions_distance_groups_dynamic_threshold0.9_title.png")
plt.savefig(out_path, dpi=300, transparent=True)

# ---- 保存 SVG（矢量可编辑） ----
out_path_svg = os.path.join(save_dir, "positions_distance_groups_dynamic_threshold0.9_title.svg")
plt.savefig(out_path_svg, format="svg", transparent=True)

plt.show()

print(f"✅ PNG saved: {out_path}")
print(f"✅ SVG saved: {out_path_svg}") 