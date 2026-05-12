import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib import cm

# ========= 全局字体 & 风格 =========
plt.rcParams["font.family"] = "Arial"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

# ========= 路径 =========
data_name = "adata_EBC_object"
save_dir = f"./{data_name}/rate_maps_ego"
os.makedirs(save_dir, exist_ok=True)

# ========= 加载数据 =========
positions_history_full = np.load(f"./{data_name}/positions_history.npy")
bvc_firing_history_full = np.load(f"./{data_name}/bvc_firing_history.npy")
head_bearing_history_full = np.load(f"./{data_name}/head_bearing_history.npy")

step = 1
positions_history = positions_history_full[::step]
bvc_firing_history = bvc_firing_history_full[::step]
head_bearing_history = head_bearing_history_full[::step]

# ---- wrap bearing 到 [0, 2pi) ----
head_bearing = np.mod(head_bearing_history, 2 * np.pi)

# ========= colormap =========
cmap = plt.cm.hsv
norm = plt.Normalize(0, 2 * np.pi)

n_bvc = bvc_firing_history.shape[1]

# ========= 每个 BVC 一张图 =========
for bvc_id in range(n_bvc):

    rates = bvc_firing_history[:, bvc_id]
    if np.all(rates == 0):
        continue

    # ---- firing rate → alpha ----
    rates_norm = rates / (rates.max() + 1e-8)
    alpha_min = 0.05
    alphas = alpha_min + (1 - alpha_min) * rates_norm

    # ---- bearing → RGBA ----
    colors = cmap(norm(head_bearing))
    colors[:, 3] = alphas

    fig, ax = plt.subplots(figsize=(2, 2), facecolor="white")

    # ---- 轨迹 ----
    ax.plot(
        positions_history[:, 0],
        positions_history[:, 1],
        color="black",
        linewidth=0.2,
        alpha=0.4,
        zorder=1
    )

    ax.set_xlim(-0.02, 0.32)
    ax.set_ylim(-0.02, 0.32)

    # ---- 放电点 ----
    sc = ax.scatter(
        positions_history[:, 0],
        positions_history[:, 1],
        c=colors,
        s=3,
        zorder=10
    )

    # ========= 环状 head-bearing colorbar（无标签） =========
    '''cb_ax = inset_axes(
        ax,
        width="25%",     # 环大小（可调）
        height="25%",
        loc="upper right",
        borderpad=0.6,
        axes_class=plt.Axes,
        axes_kwargs=dict(polar=True)
    )

    # 构造角度
    theta = np.linspace(0, 2 * np.pi, 360)
    r = np.ones_like(theta)

    # 用 scatter 画一圈颜色
    cb_ax.scatter(
        theta,
        r,
        c=theta,
        cmap=cmap,
        norm=norm,
        s=8
    )

    # 去掉所有轴元素
    cb_ax.set_axis_off()
    cb_ax.set_ylim(0.8, 1.0)   # 控制环的粗细'''

    # ---- 去坐标轴 ----
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()

    # ========= colorbar（head bearing） =========
    '''bar = plt.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        fraction=0.05,
        pad=0.02
    )
    cbar.set_ticks([0, np.pi, 2 * np.pi])
    cbar.set_ticklabels(["0", "π", "2π"])
    cbar.set_label("Head bearing (rad)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)'''

    plt.tight_layout()

    # ---- 保存（白底）----
    out_png = os.path.join(
        save_dir,
        f"bvc_{bvc_id:03d}_bearing_alpha_rate.png"
    )
    out_svg = out_png.replace(".png", ".svg")

    plt.savefig(out_png, dpi=300, transparent=True)
    plt.savefig(out_svg, format="svg", transparent=True)
    plt.close()

print("✅ All BVC plots saved (white background, bearing colorbar).")
