import os
import numpy as np
import matplotlib.pyplot as plt

# 全局字体：Arial
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Arial"]
plt.rcParams["mathtext.fontset"] = "stix"



# ================== 参数 ==================
data_name = "adata_EBC"
save_dir = f"./{data_name}/rate_maps_cc_egocentric_polar_head_0.15"
os.makedirs(save_dir, exist_ok=True)

dx = 0.01
r_limit = 0.15  # 只统计 vector 端点 <= r_limit 的情况

# ================== 数据加载 ==================
bvc_firing_history = np.load(
    f"./{data_name}/bvc_firing_history.npy", allow_pickle=False
)  # (T, N_cells)

border_inds_history = np.load(
    f"./{data_name}/border_inds_history.npy", allow_pickle=False
)  # (T, n_angles)

head_bearing_history = np.load(
    f"./{data_name}/head_bearing_history.npy", allow_pickle=False
).squeeze()  # (T,)

print("bvc_firing_history:", bvc_firing_history.shape)
print("border_inds_history:", border_inds_history.shape)
print("head_bearing_history:", head_bearing_history.shape)

T, n_angles = border_inds_history.shape
N_cells = bvc_firing_history.shape[1]

# ================== egocentric 基础角度 ==================
dtheta = 10  # deg
test_angles_h = [0.0]
for i in range(1, int(360 / dtheta)):
    test_angles_h.append(np.pi * i * dtheta / 180)
test_angles_h = np.array(test_angles_h)

assert len(test_angles_h) == n_angles, "角度数量与 border_inds_history 不一致"

# ================== 距离（米） ==================
r_history = border_inds_history * 0.01  # (T, n_angles)

# ================== firing rate ==================
def extract_nth_firing_rate_thre(firing_rate_data, n, threshold=0):
    fr = firing_rate_data[:, n]
    return np.maximum(fr - threshold, 0)

# ================== 极坐标 rate map（endpoint-only, head-aligned） ==================
def generate_polar_rate_map_head_aligned(
    r_history,              # (T, n_angles)
    firing_rate_history,    # (T, N_cells)
    head_bearing,           # (T,)
    n,                      # cell index
    test_angles_h,          # (n_angles,)
    dx=0.01,
    r_limit=0.15
):
    T, n_theta = r_history.shape

    # ---------- r bins ----------
    r_edges = np.arange(0, r_limit + dx, dx)
    n_r = len(r_edges) - 1



    # ---------- theta bins: [0, 2π) ----------
    theta_edges = np.linspace(0, 2 * np.pi, n_theta + 1)

    rate_sum = np.zeros((n_r, n_theta))
    rate_count = np.zeros((n_r, n_theta))

    firing = extract_nth_firing_rate_thre(firing_rate_history, n)

    # ================== 核心逻辑 ==================
    for t in range(T):
        fr_t = firing[t]
        hb = head_bearing[t]

        for j in range(n_theta):
            r = r_history[t, j]

            # endpoint-only
            if r <= 0 or r > r_limit:
                continue

            # r bin
            r_bin = int(r / dx)
            if r_bin < 0 or r_bin >= n_r:
                continue

            # θ: rotate then wrap to [0, 2π)
            theta_rot = (test_angles_h[j] - hb) % (2 * np.pi)

            theta_bin = int(theta_rot / (2 * np.pi) * n_theta)
            theta_bin = min(theta_bin, n_theta - 1)

            rate_sum[r_bin, theta_bin] += fr_t
            rate_count[r_bin, theta_bin] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        rate_map = rate_sum / rate_count

    rate_map[rate_count == 0] = np.nan

    return rate_map, r_edges, theta_edges

# ================== 主循环 ==================
for n in range(131):

    rate_map, r_edges, theta_edges = generate_polar_rate_map_head_aligned(
        r_history=r_history,
        firing_rate_history=bvc_firing_history,
        head_bearing=head_bearing_history,
        n=n,
        test_angles_h=test_angles_h,
        dx=dx,
        r_limit=r_limit
    )

    Theta, R = np.meshgrid(theta_edges, r_edges)

    fig = plt.figure(figsize=(3, 3))
    ax = plt.subplot(111, projection="polar")

    pcm = ax.pcolormesh(
        Theta,
        R,
        rate_map,
        cmap="jet",
        shading="auto",
        vmin=0,
        vmax=np.nanmax(rate_map)
    )

    # ====== 样式（与你的角度定义严格一致） ======
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_theta_zero_location("E")   # 0 = East
    ax.set_theta_direction(1)         # 逆时针：π/2 = North
    ax.spines["polar"].set_visible(False)
    ax.set_rmin(0.01)
    ax.set_theta_offset(np.pi / 2)
   

    # colorbar：只标 min / max
    vmin = 0
    vmax = np.nanmax(rate_map)

    cbar = fig.colorbar(pcm, ax=ax, pad=0.08)
    cbar.set_ticks([vmin, vmax])
    cbar.set_ticklabels([f"{vmin:.2f}", f"{vmax:.2f}"])
    cbar.set_label("Firing rate")

    plt.tight_layout()

    out_base = os.path.join(
        save_dir, f"egocentric_endpoint_ratemap_cell_{n:04d}"
    )
    plt.savefig(out_base + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(out_base + ".svg", bbox_inches="tight")
    plt.close(fig)

print("✅ Endpoint-only egocentric polar receptive fields 已全部生成")
