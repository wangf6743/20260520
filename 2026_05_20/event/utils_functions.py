import ratinabox
import numpy as np
import pandas as pd
import os
from ratinabox.Environment import Environment
from ratinabox.Agent import Agent
from ratinabox import utils
from ratinabox.utils import distribution_sampler
from shapely.geometry import LineString  


def barrier_wall_segments(csv_file=f"./data_nature/contours_maxZ_2d/boundary_points.csv"):
    # 读取 CSV，不依赖列名
    bin_size = 0.05
    eps = 0.01
    threshold = bin_size + eps #np.sqrt(bin_size * bin_size + bin_size * bin_size) + eps
    df = pd.read_csv(csv_file, header=None)
    # 尝试整表转浮点；若首行是 'k,y' 这类表头则跳过
    try:
        pts = df.values.astype(float)
    except ValueError:
        pts = df.iloc[1:].values.astype(float)

    N = len(pts)
    segs = []

    # 遍历所有二对二组合（不含自配对与重复对）
    for i in range(N):
        ai = pts[i]
        for j in range(i + 1, N):
            bj = pts[j]
            if np.linalg.norm(ai - bj) < threshold:
                segs.append([ai.tolist(), bj.tolist()])
    return segs

def circular_split_upper_lower(center, radius, x_forbid_min, x_forbid_max, n_per_arc=360):
    """
    返回 [seg1, seg2]
      seg1: 上半圆，从 (x_forbid_min, y_up_min) 走到 (x_forbid_max, y_up_max)
      seg2: 下半圆，从 (x_forbid_max, y_dn_max) 走到 (x_forbid_min, y_dn_min)
    端点的 x 分别精确为 x_forbid_min / x_forbid_max。
    """
    cx, cy = center
    if x_forbid_min > x_forbid_max:
        x_forbid_min, x_forbid_max = x_forbid_max, x_forbid_min  # 纠正顺序

    # 与两条竖线的几何关系检查
    dx_min = x_forbid_min - cx
    dx_max = x_forbid_max - cx
    if abs(dx_min) > radius + 1e-14 or abs(dx_max) > radius + 1e-14:
        # 某条竖线不与圆相交，无法构造所需弧段
        return [[], []]

    # 计算四个交点的角度
    # 对上半圆，角度 θ ∈ [0, π]，用 arccos 确定：
    theta_min_up = float(np.arccos(np.clip(dx_min / radius, -1.0, 1.0)))  # 对应 (x_forbid_min, y_up)
    theta_max_up = float(np.arccos(np.clip(dx_max / radius, -1.0, 1.0)))  # 对应 (x_forbid_max, y_up)

    # 下半圆的两个角：2π - 上半圆对应角
    theta_min_dn = (2*np.pi - theta_min_up) % (2*np.pi)  # (x_forbid_min, y_dn)
    theta_max_dn = (2*np.pi - theta_max_up) % (2*np.pi)  # (x_forbid_max, y_dn)

    # 构造角度序列
    # seg1: 上半圆，从 x_min(上) -> x_max(上)。注意一般 theta_min_up >= theta_max_up，linspace 支持递减。
    ts1 = np.linspace(theta_min_up, theta_max_up, max(2, int(n_per_arc)), endpoint=True)

    # seg2: 下半圆，从 x_max(下) -> x_min(下)
    ts2 = np.linspace(theta_max_dn, theta_min_dn, max(2, int(n_per_arc)), endpoint=True)

    # 由角度生成点
    def pts_from_t(ts):
        xs = cx + radius * np.cos(ts)
        ys = cy + radius * np.sin(ts)
        return [[float(x), float(y)] for x, y in zip(xs, ys)]

    seg1 = pts_from_t(ts1)
    seg2 = pts_from_t(ts2)

    # 把端点的 x 精确设为对应竖线值（消除数值误差）
    # seg1: 起点 x_min，上端；终点 x_max，上端
    if seg1:
        # 端点 y 用半圆解析值保证精确
        y_up_min = cy + np.sqrt(max(radius**2 - dx_min**2, 0.0))
        y_up_max = cy + np.sqrt(max(radius**2 - dx_max**2, 0.0))
        seg1[0]  = [float(x_forbid_min), float(y_up_min)]
        seg1[-1] = [float(x_forbid_max), float(y_up_max)]

    # seg2: 起点 x_max，下端；终点 x_min，下端
    if seg2:
        y_dn_max = cy - np.sqrt(max(radius**2 - dx_max**2, 0.0))
        y_dn_min = cy - np.sqrt(max(radius**2 - dx_min**2, 0.0))
        seg2[0]  = [float(x_forbid_max), float(y_dn_max)]
        seg2[-1] = [float(x_forbid_min), float(y_dn_min)]

    return seg1, seg2

def circular_wall_segments_open(center, radius, x_forbid_min, x_forbid_max, n=360, eps=1e-12):

    cx, cy = center
    ts = np.linspace(0, 2*np.pi, n, endpoint=False)
    xs = cx + radius * np.cos(ts)
    ys = cy + radius * np.sin(ts)

    # 判定点是否在“允许区域”
    # 允许：x 不在 [x_forbid_min, x_forbid_max]
    allowed = ~((xs >= x_forbid_min - eps) & (xs <= x_forbid_max + eps))

    segs = []
    for i in range(n):
        j = (i + 1) % n
        # 只有当两个端点都在允许区域时才保留该线段
        if allowed[i] and allowed[j]:
            segs.append([[float(xs[i]), float(ys[i])],
                         [float(xs[j]), float(ys[j])]])
    return segs

def circular_wall_segments(center, radius, n=100):
    cx, cy = center
    ts = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.c_[cx + radius * np.cos(ts), cy + radius * np.sin(ts)]
    segs = []
    for i in range(n):
        a = pts[i].tolist()
        b = pts[(i + 1) % n].tolist()
        segs.append([a, b])
    return segs

def polygon_wall_segments(vertices):
    """把多边形顶点转成墙线段；若已首尾相同，会自动去掉重复尾点。"""
    pts = [list(p) for p in vertices]
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    segs = []
    for i in range(len(pts)):
        a = pts[i]
        b = pts[(i + 1) % len(pts)]
        segs.append([a, b])
    return segs

def angle_and_length(v):
    """返回 v 的角度(0~2π)与长度"""
    v = np.asarray(v, dtype=float).reshape(-1)
    if v.size < 2:
        raise ValueError("v_diff 必须至少二维 (x, y)")
    length = np.linalg.norm(v)
    angle = np.arctan2(v[1], v[0])   # [-π, π]
    if angle < 0:
        angle += 2 * np.pi           # 归一化到 [0, 2π)
    return angle, length

def create_AC_assembly(dtheta_bvc=6, max_tuning_dis=10,
                        save_path: str = None,
                        sigma_angle_distribution: str = "uniform",
                        sigma_angle: tuple = (10, 30),
                        sigma_distance_distribution: str = "diverging",
                        sigma_distance: tuple = (0.03,10),#(0.03, 10),
                        **kwargs):

    def BB_subr_radscaling(maxR):
        RFinc = 0.1 * np.arange(1, maxR + 1)
        polarDist = np.zeros(maxR)

        for rr in range(maxR):
            if rr == 0:
                polarDist[rr] = rr + 1  # MATLAB 从1开始，Python从0开始
            else:
                polarDist[rr] = polarDist[rr - 1] + RFinc[rr]

        polarDist = polarDist / np.max(polarDist) * (maxR - 0.5)
        return polarDist

    tuning_distance_range = 0.01 * BB_subr_radscaling(max_tuning_dis)  # 0.03shape: (10,)
    tuning_angle_range = [i * dtheta_bvc for i in range(int(360 / dtheta_bvc))]  # shape: (60,)
    angle_grid, distance_grid = np.meshgrid(tuning_angle_range, tuning_distance_range)
    tuning_angles = angle_grid.flatten()  # shape: (600,)
    tuning_distances = distance_grid.flatten()  # shape: (600,)


    N_BVCs = tuning_angles.shape[0]


    if sigma_distance_distribution == "diverging":
        xi, beta = sigma_distance
        sigma_distance = xi + tuning_distances / beta
    else:
        sigma_distance = distribution_sampler(
            distribution_name=sigma_distance_distribution,
            distribution_parameters=sigma_distance,
            shape=(N_BVCs ,)
        )

    sigma_angle = distribution_sampler(
        distribution_name=sigma_angle_distribution,
        distribution_parameters=sigma_angle,
        shape=(N_BVCs,)
    )

    tuning_angles = tuning_angles.astype(float) * (np.pi / 180)
    sigma_angle *= np.pi / 180


    df = pd.DataFrame({
        'tuning_distance': tuning_distances,
        'tuning_angle_rad': tuning_angles,
        'sigma_distance': sigma_distance,
        'sigma_angle_rad': sigma_angle
    })
    df.to_csv(save_path, index=False)

    return N_BVCs, tuning_distances, tuning_angles, sigma_distance, sigma_angle



def zero_vec_to_nan(vec, atol=1e-12):

    v = np.asarray(vec, dtype=float).ravel()  # 展平并确保 float 类型
    mask = ~np.isnan(v)                       # 忽略 NaN 的分量
    if mask.any() and np.all(np.abs(v[mask]) <= atol):  # 所有非 NaN 分量都接近 0
        return np.full_like(v, np.nan)
    return v

def compute_amp_cc(a, b):

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float) 
    dot = np.dot(a, b)
    amp_cc = -dot+1
    amp_cc = np.clip(amp_cc, 0, 2)

    return amp_cc


def compute_amp_bvc(a, b):

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    dot = np.dot(a, b)
    amp_cc = -dot+1
    amp_cc = np.clip(amp_cc, 0, 2)

    return amp_cc



def cross_with_direction(curr_vec, next_vec):
    """
    计算两个向量的叉积，并返回方向的最后一个元素 (标量)
    """
    cross = np.cross(curr_vec, next_vec)
    length = np.linalg.norm(cross)
    if length > 1e-12:
        direction = cross / length
    else:
        direction = np.zeros_like(cross)
    return int(direction[-1]) 


def check_discontinuity(left_limit, right_limit, f_a):
    """
    Input:
        left_limit: scalar, list, or array
        right_limit: scalar, list, or array
        f_a: scalar, list, or array

    Output (int):
        0 -> Continuous
        1 -> Removable discontinuity
        2 -> Jump discontinuity
        3 -> Discontinuity of the second kind
        -1 双侧发散点
    """
    left_limit = np.atleast_1d(np.array(left_limit, dtype=float))
    right_limit = np.atleast_1d(np.array(right_limit, dtype=float))
    f_a = np.atleast_1d(np.array(f_a, dtype=float))

    # Case 1: at least one side limit does not exist (all NaN in array)
    if np.isnan(left_limit).all() and np.isnan(right_limit).all():
        return 3
    
    if np.isnan(left_limit).all() :
        return 3
    
    if np.isnan(right_limit).all():
        return 3

    # Case 2: left and right limits are not equal
    if not np.allclose(left_limit, right_limit, atol=1e-8, equal_nan=True):
        return 2

    # Case 3: limits equal, denote L
    L = left_limit

    # If f(a) exists and equals L -> continuous
    if not np.isnan(f_a).all() and np.allclose(f_a, L, atol=1e-8, equal_nan=False):
        return 0

    # Otherwise: removable discontinuity
    return 1


def check_discontinuity_nature(left_limit, right_limit, f_a):
    """
    Input:
        left_limit: scalar, list, or array
        right_limit: scalar, list, or array
        f_a: scalar, list, or array

    Output (int):
        0 -> Continuous
        1 -> Removable discontinuity
        2 -> Jump discontinuity
        3 -> Discontinuity of the second kind
        -1 双侧发散点
    """
    left_limit = np.atleast_1d(np.array(left_limit, dtype=float))
    right_limit = np.atleast_1d(np.array(right_limit, dtype=float))
    f_a = np.atleast_1d(np.array(f_a, dtype=float))

    # Case 1: at least one side limit does not exist (all NaN in array)
    if np.isnan(left_limit).all() and np.isnan(right_limit).all():
        return -1
    
    if np.isnan(left_limit).all() :
        return 3
    
    if np.isnan(right_limit).all():
        return 3

    # Case 2: left and right limits are not equal
    if not np.allclose(left_limit, right_limit, atol=1e-8, equal_nan=True):
        return 2

    # Case 3: limits equal, denote L
    L = left_limit

    # If f(a) exists and equals L -> continuous
    if not np.isnan(f_a).all() and np.allclose(f_a, L, atol=1e-8, equal_nan=False):
        return 0

    # Otherwise: removable discontinuity
    return 1


def check_discontinuity_sep2(left_limit, right_limit, f_a, geo_vectors):
    """
    Input:
        left_limit: scalar, list, or array
        right_limit: scalar, list, or array
        f_a: scalar, list, or array

    Output (int):
        0 -> Continuous
        1 -> Removable discontinuity
        2 -> Jump discontinuity
        3 -> Discontinuity of the second kind
    """

    def vec_close(u, v, tol=1e-2):
        u = np.asarray(u, float).ravel()
        v = np.asarray(v, float).ravel()
        if u.size != v.size:  # 尺寸不一致直接不相等
            return False
        # 忽略 NaN 的位置：只在两边都不是 NaN 的分量上比较
        mask = ~(np.isnan(u) | np.isnan(v))
        if not mask.any():
            return False
        return np.linalg.norm(u[mask] - v[mask]) <= tol

    vec1  = geo_vectors['barrier1_right']
    vec2  = geo_vectors['barrier2_right']

    vec3  = geo_vectors['barrier1_left']
    vec4  = geo_vectors['barrier2_left']

    left_limit = np.atleast_1d(np.array(left_limit, dtype=float))
    right_limit = np.atleast_1d(np.array(right_limit, dtype=float))
    f_a = np.atleast_1d(np.array(f_a, dtype=float))

    # Case 1: at least one side limit does not exist (all NaN in array)
    if np.isnan(left_limit).all() or np.isnan(right_limit).all():
        return 3
    
    # Case 2: left and right limits are not equal
    if not np.allclose(left_limit, right_limit, atol=1e-8, equal_nan=True):
        # 如果是 (v1, v2) 或 (v2, v1) 或 (v3, v4) 或 (v4, v3)
        combos = [
            (np.array(vec1), np.array(vec2)),
            (np.array(vec2), np.array(vec1)),
            (np.array(vec3), np.array(vec4)),
            (np.array(vec4), np.array(vec3))
        ]
        for a, b in combos:
            if vec_close(left_limit, a, tol=1e-2) and vec_close(right_limit, b, tol=1e-2):
                return 0
        return 2

    # Case 3: limits equal, denote L
    L = left_limit

    # If f(a) exists and equals L -> continuous
    if not np.isnan(f_a).all() and np.allclose(f_a, L, atol=1e-8, equal_nan=False):
        return 0

    # Otherwise: removable discontinuity
    return 1






def transform_intersect(inserted_line, x_1, x_2):
    p1, p2 = inserted_line
    q1, q2 = x_1, x_2

    def cross(p, q, r):
        """Cross product (pq × pr)"""
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return (cross(p1, p2, q1) * cross(p1, p2, q2) <= 0 and
            cross(q1, q2, p1) * cross(q1, q2, p2) <= 0)


def check_ray_length1(arr):
    """
    arr: shape (D,) or (D, C)
    Returns: indices where adjacent elements change (aligned with the original arr)
    """
    a = np.asarray(arr)
    # If it's a 1D scalar sequence, reshape to (D, 1); if it's already (D, C), keep it as is
    print(a.shape)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    diffs = np.diff(a, axis=0)           # Shape (D-1, C)
    changed = np.any(diffs != 0, axis=1) # Consider any channel change as a change
    idx = np.where(changed)[0] + 1


    return idx

def check_ray_length(arr):
    """
    Return: array of shape (1,) containing idx,
            or empty array if not found.
    """
    a = np.asarray(arr)

    # Ensure 2D
    if a.ndim == 1:
        a = a.reshape(-1, 1)

    D = a.shape[0]

    # 找所有非零行
    non_zero_idxs = [i for i in range(D) if not np.all(a[i] == 0)]

    if len(non_zero_idxs) == 0:
        return np.array([], dtype=int)

    # 找前后不相等的位置
    for idx in non_zero_idxs:
        if idx - 1 >= 0 and not np.array_equal(a[idx - 1], a[idx]):
            return np.array([idx], dtype=int)
        if idx + 1 < D and not np.array_equal(a[idx + 1], a[idx]):
            return np.array([idx], dtype=int)

    return np.array([], dtype=int)

def create_BVC_assembly(dtheta_bvc=6, max_tuning_dis=10,
                        save_path: str = None,
                        sigma_angle_distribution: str = "uniform",
                        sigma_angle: tuple = (10, 30),
                        sigma_distance_distribution: str = "diverging",
                        sigma_distance: tuple = (0.03, 10),
                        **kwargs):

    def BB_subr_radscaling(maxR):
        RFinc = 0.1 * np.arange(1, maxR + 1)
        polarDist = np.zeros(maxR)

        for rr in range(maxR):
            if rr == 0:
                polarDist[rr] = rr + 1
            else:
                polarDist[rr] = polarDist[rr - 1] + RFinc[rr]

        polarDist = polarDist / np.max(polarDist) * (maxR - 0.5)
        return polarDist

    tuning_distance_range = 0.02 * BB_subr_radscaling(max_tuning_dis)  # shape: (10,)
    tuning_angle_range = [i * dtheta_bvc for i in range(int(360 / dtheta_bvc))]  # shape: (60,)
    angle_grid, distance_grid = np.meshgrid(tuning_angle_range, tuning_distance_range)
    tuning_angles = angle_grid.flatten()  # shape: (600,)
    tuning_distances = distance_grid.flatten()  # shape: (600,)


    N_BVCs = tuning_angles.shape[0]


    if sigma_distance_distribution == "diverging":
        xi, beta = sigma_distance
        sigma_distance = xi + tuning_distances / beta
    else:
        sigma_distance = distribution_sampler(
            distribution_name=sigma_distance_distribution,
            distribution_parameters=sigma_distance,
            shape=(N_BVCs ,)
        )

    sigma_angle = distribution_sampler(
        distribution_name=sigma_angle_distribution,
        distribution_parameters=sigma_angle,
        shape=(N_BVCs,)
    )

    tuning_angles = tuning_angles.astype(float) * (np.pi / 180)
    sigma_angle *= np.pi / 180


    if save_path is None:
        save_path = f"bvc_params.csv"

    df = pd.DataFrame({
        'tuning_distance': tuning_distances,
        'tuning_angle_rad': tuning_angles,
        'sigma_distance': sigma_distance,
        'sigma_angle_rad': sigma_angle
    })
    df.to_csv(save_path, index=False)

    return N_BVCs, tuning_distances, tuning_angles, sigma_distance, sigma_angle


def create_CC_assembly(dtheta_cc=6, max_tuning_dis=30,
                        save_path: str = None,
                        sigma_angle_distribution: str = "uniform",
                        sigma_angle: tuple = (10, 30),
                        sigma_distance_distribution: str = "diverging",
                        sigma_distance: tuple = (0.03, 10),
                        **kwargs):

    def BB_subr_radscaling(maxR):
        RFinc = 0.1 * np.arange(1, maxR + 1)
        polarDist = np.zeros(maxR)

        for rr in range(maxR):
            if rr == 0:
                polarDist[rr] = rr + 1  # MATLAB 从1开始，Python从0开始
            else:
                polarDist[rr] = polarDist[rr - 1] + RFinc[rr]

        polarDist = polarDist / np.max(polarDist) * (maxR - 0.5)
        return polarDist

    tuning_distance_range = 0.01 * BB_subr_radscaling(max_tuning_dis)  # shape: (10,)
    tuning_angle_range = [i * dtheta_cc for i in range(int(360 / dtheta_cc))]  # shape: (60,)
    angle_grid, distance_grid = np.meshgrid(tuning_angle_range, tuning_distance_range)
    tuning_angles = angle_grid.flatten().astype(float)  # shape: (600,)
    tuning_distances = distance_grid.flatten().astype(float)  # shape: (600,)

    # 🔹 按 angle 从小到大排序
    sort_idx = np.lexsort((tuning_distances, tuning_angles))
    tuning_angles = tuning_angles[sort_idx]
    tuning_distances = tuning_distances[sort_idx]


    N_CCs = tuning_angles.shape[0]


    if sigma_distance_distribution == "diverging":
        xi, beta = sigma_distance
        sigma_distance = xi + tuning_distances / beta
    else:
        sigma_distance = distribution_sampler(
            distribution_name=sigma_distance_distribution,
            distribution_parameters=sigma_distance,
            shape=(N_CCs ,)
        )

    sigma_angle = distribution_sampler(
        distribution_name=sigma_angle_distribution,
        distribution_parameters=sigma_angle,
        shape=(N_CCs,)
    )

    tuning_angles = tuning_angles.astype(float) * (np.pi / 180)
    sigma_angle *= np.pi / 180


    if save_path is None:
        save_path = f"cc_params.csv"

    df = pd.DataFrame({
        'tuning_distance': tuning_distances,
        'tuning_angle_rad': tuning_angles,
        'sigma_distance': sigma_distance,
        'sigma_angle_rad': sigma_angle
    })
    df.to_csv(save_path, index=False)

    return N_CCs, tuning_distances, tuning_angles, sigma_distance, sigma_angle
