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
x_field_left_end2 = field_left_r+np.sqrt(field_left_r * field_left_r - 0.25*peri_insert_s*peri_insert_s)

x_field_left_end2_1 = field_left_r


# Env_event1


peri_square = 0.3
w_corridor = 0.08
l_corridor = 0

event1_r_object = 0.05 / 2
event1_center_object = [0.6, 0.08]

peri_insert_s = 0.08
start_s_x = 0.65
start_s_y = 0.15
x_field_left_end1 = peri_square


x_field_left_end = x_field_left_end2_1





data_name = "adata_Event2_0_new"  # 用这个变量代替文件夹名
save_dir = f"./{data_name}/sne100"
os.makedirs(save_dir, exist_ok=True)

positions_history_full = np.load(f"./{data_name}/positions_history.npy", allow_pickle=False)#[2:,:]
cc_firing_history_full = np.load(f"./{data_name}/cc_firing_history.npy", allow_pickle=False)#[2:,:]
bvc_firing_history_full = np.load(f"./{data_name}/bvc_firing_history.npy", allow_pickle=False)#[2:,:]
ac_firing_history_full = np.load(f"./{data_name}/ac_firing_history.npy", allow_pickle=False)



pc_firing_history_full = np.load(f"./{data_name}/pc_firing_history.npy", allow_pickle=True)

# 1) 加载（注意：必须 allow_pickle=True，因为是 object 结构）
pc_raw = np.load(f"./{data_name}/pc_firing_history.npy", allow_pickle=True)
if getattr(pc_raw, "ndim", 0) == 0:
    pc_raw = pc_raw.item()
times_full = np.array([row[0] for row in pc_raw], dtype=float)

# 把中间那列 list_of_floats 取出来
vals_list = [np.asarray(row[1], dtype=float) for row in pc_raw]
pc_firing_history_full = np.vstack(vals_list)  

#ac_firing_history = np.load(f"./{data_name}/ac_firing_history.npy", allow_pickle=False)
# 如果 pc_firing_history_full 是 0维的 object array（即 list）
if pc_firing_history_full.ndim == 0:
    pc_firing_history_full = np.array(pc_firing_history_full.item())

# 每隔10个点取一次
step = 1

positions_history = positions_history_full[::step, :]
cc_firing_history = cc_firing_history_full[::step, :]
bvc_firing_history = bvc_firing_history_full[::step, :]
pc_firing_history = pc_firing_history_full[::step, :]
ac_firing_history = pc_firing_history_full[::step, :]

# === 3. 定义位置标签 ===
x_coords = positions_history[:, 0]  # 提取 x 坐标
y_label = np.zeros_like(x_coords, dtype=int)


y_label[x_coords < x_field_left_end] = 1
#y_label[(x_coords >= x_field_left_end) & (x_coords <= x_field_left_end+l_corridor)] = 2
y_label[x_coords > x_field_left_end+l_corridor] = 3



# 比例参数（例如：CC : BVC = 1 : 3）
ratio_cc = 1
ratio_bvc = 1
ratio_pc = 0
ratio_ac = 0

# 构建 X，按比例重复
X = np.hstack([np.tile(cc_firing_history*10, (1, ratio_cc)),
               np.tile(bvc_firing_history, (1, ratio_bvc))])



T = X.shape[0]

# ========= 4) PCA (2D) =========
# ========= 4) PCA (3D) =========
from sklearn.manifold import TSNE

# ===== t-SNE（无任何预处理，直接用原始 X）=====
# ===== t-SNE（无预处理，兼容旧版 sklearn）=====
n_samples = X.shape[0]
perp = 100# max(5, min(30, (n_samples - 1) // 3))
print(f"[t-SNE] 使用 perplexity={perp}（样本数={n_samples}，无预处理）")

# -- 2D --
tsne2d = TSNE(
    n_components=2,
    perplexity=perp,
    random_state=42
)
X_tsne2d = tsne2d.fit_transform(X)


# Nature high-contrast colors
colors_map = {
    3: '#D55E00',   # Orange
    1: '#0072B2',   # Blue
    2: '#F0E442'    # Yellow
}

plt.figure(figsize=(2.8,2.3))
for i, color in colors_map.items():
    mask = (y_label == i)
    if np.any(mask):
        plt.scatter(X_tsne2d[mask, 0], X_tsne2d[mask, 1],
                    s=0.05, alpha=0.2, color=color, label=f'Zone {i}')


plt.xlabel('t-SNE1')
plt.ylabel('t-SNE2')

# ---- 去掉上方和左侧坐标轴（Nature 风格） ----
ax = plt.gca()
ax.spines['top'].set_visible(False)     # 去掉上边框
ax.spines['right'].set_visible(False)    # 去掉左边框

# 可选：让右边 & 下边框更明显一些（更 Nature）
ax.spines['left'].set_linewidth(1.2)
ax.spines['bottom'].set_linewidth(1.2)

# 去掉左轴的刻度
ax.yaxis.set_ticks_position('left')   # 只显示右侧 ticks
ax.tick_params(axis='y', direction='out', width=1.2)

# 你若想去掉左侧标签也可以加这行：
# ax.set_ylabel('')

plt.tight_layout()

# ---- 保存 PNG ----
plt.savefig(os.path.join(save_dir, "tsne_2d_no_preproc.png"), dpi=300, transparent=True)

# ---- 保存 SVG ----
plt.savefig(os.path.join(save_dir, "tsne_2d_no_preproc.svg"), format="svg", transparent=True)

plt.show()

print("Saved PNG and SVG.")




# 保存为 .csv（含 Zone 标签，方便人工查看）
tsne2d_df = pd.DataFrame(X_tsne2d, columns=['tSNE1', 'tSNE2'])
tsne2d_df['Zone'] = y_label
tsne2d_df.to_csv(os.path.join(save_dir, "X_tsne2d_with_zone.csv"), index=False)


