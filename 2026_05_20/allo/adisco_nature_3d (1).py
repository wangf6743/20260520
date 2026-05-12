import ratinabox
import numpy as np
import pandas as pd
import os
import time


from ratinabox.Environment import Environment
from ratinabox.Agent import Agent
from ratinabox import utils
from ratinabox.utils import distribution_sampler
from shapely.geometry import LineString  

from matplotlib.path import Path
from joblib import Parallel, delayed
import importlib
import utils_functions

importlib.reload(utils_functions)
from utils_functions import *
from scipy.spatial import cKDTree


#from discontinuity.analyze_neuron import peri_length


# For this code, I aim to write codes that let me do nature

def reshape_firing_history(arr, name):
    """将 firing history 从 (n_batch, n_cells, n_time) -> (n_batch*n_time, n_cells)"""
    arr = np.array(arr)
    print(f"\n{name}.shape (raw):", arr.shape)

    if arr.ndim == 3:
        # 转换维度顺序 -> (n_batch, n_time, n_cells)
        arr_t = np.transpose(arr, (0, 2, 1))
        arr_reshaped = arr_t.reshape(-1, arr_t.shape[-1])
    elif arr.ndim == 2:
        arr_reshaped = arr
    else:
        raise ValueError(f"{name} has unsupported shape: {arr.shape}")

    print(f"{name}_reshaped.shape:", arr_reshaped.shape)
    print(f"{name}_reshaped dtype:", arr_reshaped.dtype)
    print(f"{name}_reshaped sample:\n", arr_reshaped[:3, :5])
    return arr_reshaped

def main():

    save_dir = os.path.join(os.getcwd(), "adata_nature_example1216_0.05")
    os.makedirs(save_dir, exist_ok=True)
    seed = 42  # For square and inserted and circle
    np.random.seed(seed)
    ratinabox.stylize_plots();
    ratinabox.autosave_plots = True;
    ratinabox.figure_directory = save_dir
    # Define the simulation detail

    # Define the limitation of our nature environment to save computing time
    file_position_normals = "./data_nature/points_with_normals.csv"
    df = pd.read_csv(file_position_normals)
    positions_xyz = df[["X", "Y","Z"]].to_numpy()  # shape (N,3)
    min_xyz = positions_xyz.min(axis=0)  # array([min_x, min_y, min_z])
    max_xyz = positions_xyz.max(axis=0)  # array([max_x, max_y, max_z])
    range_pos_xyz = np.array([min_xyz, max_xyz])  # shape (2,3)

    # Import the corresponding normals.
    normals_xyz = df[["Nx", "Ny", "Nz"]].to_numpy()  # shape (N,3)
    normal_vector_types = {
        "nature_env": {
            'floor': [0, 0, 1],
            'none': [0, 0, 0],
        }
    }

    # Define the boundary by using the preprocessed data

    file_boundary = "./data_nature/boundary/boundary_xy.csv"  # 修改为你的真实路径
    df = pd.read_csv(file_boundary)
    boundary_xy = df[["X", "Y"]].to_numpy()  # shape (N,2)
    boundary_list = boundary_xy.tolist()  # [[x,y], ...]
    segs = barrier_wall_segments()
    Env_nature = Environment(params={"boundary": boundary_list, "walls": segs})


    # Define the agent
    dt = 1
    simtime = 40 * 60  # 40 mins
    agent_params = {
        "dt": dt,  # (s)
        "thigmotaxis": 0,
        "wall_repel_distance": 0.1  # 0.1
    }

    Env_name = Env_nature
    agent = Agent(Env_name, params=agent_params)



    # Define the subicular detection
    field_width = 0.3 # 30 cm
    subiculum_type = {
    "nature_env": SubicularNeurons(params={
        "range_pos_xyz": range_pos_xyz,
        "normals_xyz": normals_xyz,
        "positions_xyz":positions_xyz,
        "field_width": field_width,
        "dt": dt,
        "save_dir": save_dir
    }) }



    geo_normal_vectors = normal_vector_types["nature_env"]
    subiculum = subiculum_type["nature_env"]
    firing_history_BVC = []
    firing_history_CC = []
    positions_history = []
    
    
    # The data needed for axis cell
    firing_history_AC = []
    velocity_history = []  # 新增：用于保存位置历史
    velocity_prev = np.nan
    positions_history_2d = []

    pos_prev_2d = positions_xyz[0][:2]

    batch_size = 47
    num_points =   407*batch_size #len(positions_xyz)
    #num_points = 256*2
  
    print(num_points)

    # 一次性所有 idx
    all_idx = np.arange(num_points, dtype=np.int32)

    # 建议分批（比如 256 一批），避免一次性占太多内存
    
    start_time_all = time.time()
    total_batches = (num_points + batch_size - 1) // batch_size

    for batch_i, start in enumerate(range(0, num_points-1, batch_size), start=1):
        end = min(start + batch_size, num_points)
        idx_batch = all_idx[start:end]

        # ---- 打印进度 ----
        elapsed = time.time() - start_time_all
        progress = end / num_points * 100
        est_total = elapsed / (progress / 100 + 1e-6)
        est_remaining = est_total - elapsed
        print(f"[批 {batch_i}/{total_batches}] "
            f"已处理 {end}/{num_points} ({progress:.1f}%)，"
            f"耗时 {elapsed/60:.2f} 分钟，预计剩余 {est_remaining/60:.2f} 分钟...")


        # 1) 一次性拿到这一批的边界/角点索引
        geo_border_inds, corner_inds, color_border_inds, geo_corner_amp, geo_border_amp = subiculum.get_common_features(idx_batch, geo_normal_vectors)
    # 形状：(B, N_test_h), (B, N_test_corner)
        pos = positions_xyz[idx_batch]  # 当前使用的点坐标 (x,y,z)
        #normals = normals_xyz[idx]  # 对应法向量
        #positions_history.append(pos.copy())

        positions_history.append(pos[:, :2].T)

        #fr_CC = subiculum.compute_CC_fr(corner_inds, corner_amp, pos)
        fr_CC = subiculum.compute_CC_fr_without_amp(corner_inds, pos)
        firing_history_CC.append(fr_CC)

        fr_BVC_g = subiculum.compute_BVC_fr(geo_border_inds, pos)
        #fr_BVC_g = subiculum.compute_BVC_fr_amp( geo_border_inds, geo_border_amp, pos)
        firing_history_BVC.append(fr_BVC_g)



     
   
   # ====== CC firing history ======
    # ====== CC firing history ======
    cc_firing_history_reshaped = reshape_firing_history(firing_history_CC, "cc_firing_history")
    np.save(os.path.join(save_dir, "cc_firing_history.npy"), cc_firing_history_reshaped)
    np.savetxt(os.path.join(save_dir, "cc_firing_history.csv"), cc_firing_history_reshaped, delimiter=",")


    # ====== BVC firing history ======
    bvc_firing_history_reshaped = reshape_firing_history(firing_history_BVC, "bvc_firing_history")
    np.save(os.path.join(save_dir, "bvc_firing_history.npy"), bvc_firing_history_reshaped)
    np.savetxt(os.path.join(save_dir, "bvc_firing_history.csv"), bvc_firing_history_reshaped, delimiter=",")


    # ====== positions history ======
    positions_history = np.array(positions_history)
    print("\npositions_history.shape (raw):", positions_history.shape)
    positions_history_reshaped =  reshape_firing_history(positions_history, "positions_history")
    print("positions_history_reshaped.shape:", positions_history_reshaped.shape)
    print("positions_history_reshaped sample:\n", positions_history_reshaped[:3])

    np.save(os.path.join(save_dir, "positions_history.npy"), positions_history_reshaped)
    np.savetxt(os.path.join(save_dir, "positions_history.csv"), positions_history_reshaped, delimiter=",")


    # ====== positions_history_ac ======
    positions_history_2d = np.array(positions_history_2d)
    print("\npositions_history_ac.shape (raw):", positions_history_2d.shape)
    positions_history_ac_reshaped = np.squeeze(positions_history_2d)
    print("positions_history_ac_reshaped.shape:", positions_history_ac_reshaped.shape)
    print("positions_history_ac_reshaped sample:\n", positions_history_ac_reshaped[:3])

    np.save(os.path.join(save_dir, "positions_history_ac.npy"), positions_history_ac_reshaped)
    np.savetxt(os.path.join(save_dir, "positions_history_ac.csv"), positions_history_ac_reshaped, delimiter=",")



            

class SubicularNeurons:

    def __init__(self, params={}):
        for key, value in params.items():
            setattr(self, key, value)


        test_dis = [0]
        self.dx = 0.05#0.01 #  这里的采样细节等下要根据求的真实环境的positions的采样点调节一下
        self.n_test_distances = int(self.field_width / self.dx)
        for i in range(1, self.n_test_distances):
            test_dis.append(i * self.dx)
        self.test_dis = np.array(test_dis)

        # Horizontal receptive fields
        test_angles_h = [0]
        self.dtheta = 10#10#2
        self.n_test_angles_h = int(360 / self.dtheta)
        for i in range(1, self.n_test_angles_h):
            test_angles_h.append(np.pi * i * self.dtheta / 180)
        self.test_angles_h = np.array(test_angles_h)

        # Vertical receptive fields for detect the the feature
        test_angles_v = [-np.pi * 0.5]
        self.dtheta = 2
        self.n_test_angles_v = int(180 / self.dtheta)
        for i in range(1, self.n_test_angles_v):
            test_angles_v.append(np.pi * (i * self.dtheta - 90) / 180)
        self.test_angles_v = np.array(test_angles_v)


        # Vertical receptive fields for the tuning function of corner cell
        test_angles_corner = [0]
        self.dtheta = 2
        self.n_test_angles_corner = int(360 / self.dtheta)
        for i in range(1, self.n_test_angles_corner):
            test_angles_corner.append(np.pi * i * self.dtheta / 180)
        self.test_angles_corner = np.array(test_angles_corner)


        # Define the BVCs
        dtheta_bvc = 6
        max_tuning_dis = 10
        (
            self.n_BVC,
            self.tuning_distance,
            self.tuning_angle,
            self.sigma_distance,
            self.sigma_angle
        ) = create_BVC_assembly(
            dtheta_bvc,
            max_tuning_dis,
            save_path=os.path.join(self.save_dir, "bvc_params.csv")
          
        )
        self.max_fr = 1
        self.min_fr = 0

        # Define the CCs

        dtheta_CC = 6  # degree
        max_tuning_dis_CC = 15  # 15cm,0.15m
        (
            self.n_CC,
            self.tuning_distance_CC,
            self.tuning_angle_CC,
            self.sigma_distance_CC,
            self.sigma_angle_CC
        ) = create_CC_assembly(
            dtheta_CC,
            max_tuning_dis_CC,
            save_path=os.path.join(self.save_dir, "cc_params.csv")
        )

        self.max_fr_CC = 1
        self.min_fr_CC = 0


         # Define the ACs neurons


        # Horizontal receptive fields for AC
        test_angles_h_ac = [0]
        self.dtheta_ac = 2
        self.n_test_angles_h_ac = int(360 / self.dtheta_ac)
        for i in range(1, self.n_test_angles_h_ac):
            test_angles_h_ac.append(np.pi * i * self.dtheta_ac / 180)
        self.test_angles_h_ac = np.array(test_angles_h_ac)


        dtheta_AC = 6  # degree
        max_tuning_dis_AC = 10  # 15cm,0.15m
        (
            self.n_AC,
            self.tuning_distance_AC,
            self.tuning_angle_AC,
            self.sigma_distance_AC,
            self.sigma_angle_AC
        ) = create_AC_assembly(
            dtheta_AC,
            max_tuning_dis_AC,
            save_path = os.path.join(self.save_dir, "ac_params.csv")
        )

        self.max_fr_AC = 1
        self.min_fr_AC = 0
        self.kdtree = cKDTree(self.positions_xyz.astype(np.float32))


    def detect_discontinuity_border(self, pos, length_border_idx, feature_matrix):

        N_pos = pos.shape[0]
        N_test_v = self.n_test_angles_v
        N_test_h = self.n_test_angles_h
        border_inds = -np.ones((N_pos, N_test_h), dtype=np.int32)
        border_amp = -np.ones((N_pos, N_test_h), dtype=np.float32)



        for p_idx, p in enumerate(pos):
            for a_idx in range(N_test_h):
                all_d_idx = 100000000 * np.ones(N_test_v, dtype=np.int32)
                all_amp = 100000000 * np.ones( N_test_v, dtype=np.float32)
                for a_idx_v in range(1, N_test_v-1):
                    prev_d_idx1 = length_border_idx[p_idx, a_idx_v-1, a_idx]
                    next_d_idx1 = length_border_idx[p_idx, a_idx_v+1, a_idx]
                    curr_d_idx = length_border_idx[p_idx, a_idx_v, a_idx]

                    if curr_d_idx==0: # Indicate that there is no boundary in this direction, such as air, or underground.
                        continue
                    if prev_d_idx1 == 0 or abs(curr_d_idx-prev_d_idx1)>3:
                        prev_d_idx = curr_d_idx
                    else:
                        prev_d_idx = prev_d_idx1

                    if next_d_idx1 == 0 or abs(curr_d_idx-next_d_idx1)>3:
                        next_d_idx = curr_d_idx
                    else:
                        next_d_idx = next_d_idx1

                    prev_vec = feature_matrix[p_idx, a_idx_v-1, a_idx, prev_d_idx]
                    next_vec = feature_matrix[p_idx, a_idx_v+1, a_idx, next_d_idx]
                    curr_vec = feature_matrix[p_idx, a_idx_v, a_idx, curr_d_idx]

                    eps_dis = 0.347

                    last_normals = np.array(prev_vec, dtype=float)
                    current_normals = np.array(curr_vec, dtype=float)
                    next_normals = np.array(next_vec, dtype=float)

                    if np.linalg.norm(last_normals - current_normals) < eps_dis:
                        prev_vec = curr_vec                      
                    if np.linalg.norm(next_normals - current_normals) < eps_dis:
                        next_vec = curr_vec 

                    # 把 0 替换成 nan
                    prev_vec = zero_vec_to_nan(prev_vec)
                    next_vec = zero_vec_to_nan(next_vec)
                    curr_vec = zero_vec_to_nan(curr_vec)
                    test_discontinuity = check_discontinuity(prev_vec, next_vec, curr_vec)

                    if test_discontinuity ==2 : # Left limit does not equal right limit
                        all_d_idx[a_idx_v] = curr_d_idx
                        if test_discontinuity ==2:
                            fr_amp = compute_amp_bvc(prev_vec.squeeze(), next_vec.squeeze())
                            all_amp[a_idx_v] = fr_amp

                            # 对于corner cell是0-20，bvc是0-10
                        else:
                            fr_amp = 1 # 也就是中间的值
                            all_amp[a_idx_v] = fr_amp

                '''mask = all_d_idx < 100000000
                if np.any(all_d_idx < 100000000):


                    min_idx = np.argmin(all_d_idx)
                    border_inds[p_idx, a_idx] = all_d_idx[min_idx] # For bowl it is different

                    # 或者这里取个平均值
                    amp = float(all_amp[min_idx])

                    border_amp[p_idx, a_idx] = amp #'''

                mask = all_d_idx < 100000000

                if np.any(mask):
                    # 满足条件的索引
                    valid_indices = np.where(mask)[0]
                    # 求索引平均 # 这里还需要改一下
                    avg_idx = np.mean(all_d_idx[valid_indices])

                    # 求对应 amp 的平均值
                    avg_amp = np.mean(all_amp[valid_indices])

                    # 存入
                    border_inds[p_idx, a_idx] = avg_idx
                    border_amp[p_idx, a_idx] = avg_amp # 或者你求一下加权平均

        return border_inds, border_amp
    
    def detect_discontinuity_corner(self, pos, length_border_idx, feature_matrix):

        N_pos = pos.shape[0]
        N_test_v = self.n_test_angles_v
        N_test_h = self.n_test_angles_h
        
        N_test_v_corner = self.n_test_angles_corner   
        corner_inds_360 = -np.ones((N_pos, N_test_v_corner), dtype=np.int32)
        corner_amp_360 = -np.ones((N_pos, N_test_v_corner), dtype=np.float32) 
        # note: the zero degree here is the downward(south), 180 is the upward
        # But when draw the vector plot, the zero is the east


        for p_idx, p in enumerate(pos):

            for a_idx_v in range(N_test_v):
                all_d_idx = 100000000 * np.ones(N_test_h, dtype=np.int32)
                all_amp = 100000000 * np.ones(N_test_h, dtype=np.float32)

                for a_idx in range(N_test_h):
                    # Transform the horizontal angle in the period form
                    prev_a_idx = a_idx-1
                    next_a_idx = (a_idx + 1) % N_test_h
                    
                    # Test whether the two neignbouring rays are continous 
                    prev_d_idx1 = length_border_idx[p_idx, a_idx_v, prev_a_idx]
                    next_d_idx1 = length_border_idx[p_idx, a_idx_v, next_a_idx]
                    curr_d_idx = length_border_idx[p_idx, a_idx_v, a_idx]

                    if curr_d_idx==0: # Indicate that there is no boundary in this direction, such as air, or underground.
                        continue
                    if prev_d_idx1 == 0 or abs(curr_d_idx-prev_d_idx1)>3:
                        prev_d_idx = curr_d_idx
                    else:
                        prev_d_idx = prev_d_idx1

                    if next_d_idx1 == 0 or abs(curr_d_idx-next_d_idx1)>3:
                        next_d_idx = curr_d_idx
                    else:
                        next_d_idx = next_d_idx1
                    
                    # Extract the vector
                    prev_vec = feature_matrix[p_idx, a_idx_v, prev_a_idx, prev_d_idx]
                    next_vec = feature_matrix[p_idx, a_idx_v, next_a_idx, next_d_idx]
                    curr_vec = feature_matrix[p_idx, a_idx_v, a_idx, curr_d_idx]

                    eps_dis = 0.347

                    last_normals = np.array(prev_vec, dtype=float)
                    current_normals = np.array(curr_vec, dtype=float)
                    next_normals = np.array(next_vec, dtype=float)

                    if np.linalg.norm(last_normals - current_normals) < eps_dis:
                        prev_vec = curr_vec                      
                    if np.linalg.norm(next_normals - current_normals) < eps_dis:
                        next_vec = curr_vec 




                    # 把 0 替换成 nan
                    prev_vec1 = zero_vec_to_nan(prev_vec)
                    next_vec1 = zero_vec_to_nan(next_vec)
                    curr_vec1 = zero_vec_to_nan(curr_vec)
                    test_discontinuity = check_discontinuity(prev_vec1, next_vec1, curr_vec1)

                    if test_discontinuity ==2 : # Corner is compised

                        all_d_idx[a_idx] = curr_d_idx
                        #print(prev_vec.squeeze(), next_vec.squeeze())
                        fr_amp = compute_amp_cc(prev_vec.squeeze(), next_vec.squeeze())
                        fr_convexity = cross_with_direction(prev_vec.squeeze(), next_vec.squeeze())
                        all_amp[a_idx] = fr_amp*fr_convexity 
                      

                if np.any(all_d_idx < 100000000):
                    min_idx = np.argmin(all_d_idx)

                    d_idx = int(all_d_idx[min_idx])           # 你要存到 inds 的索引
                    amp   = float(all_amp[min_idx])           # 对应幅值，可以为正也可以为负
                    # 计算对向(+180°)的索引：半圈偏移并取模
                    half_turn = N_test_v_corner // 2          # 一般是 90
                    opp_idx = (a_idx_v + half_turn) % N_test_v_corner
                
                    if amp>=0:
                        corner_inds_360[p_idx, a_idx_v] = d_idx
                        corner_amp_360[p_idx, a_idx_v]  = amp
                    else:
                        corner_inds_360[p_idx, opp_idx] = d_idx
                        corner_amp_360[p_idx, opp_idx]  = -amp  # 变回了原来的正数

        return corner_inds_360, corner_amp_360


    def find_closest_idx1(self, sample_point, threshold=0.02):
        positions_xyz = self.positions_xyz
        dists = np.linalg.norm(positions_xyz - sample_point, axis=1)
        idx = np.argmin(dists)
        min_dist = dists[idx]

        if min_dist > threshold:
            return -1  # 找不到有效点
        return idx
    
    def find_closest_idx(self, sample_point, threshold=0.02):
        dist, idx = self.kdtree.query(sample_point, k=1)
        return int(idx) if dist <= threshold else -1
    
    def _process_one_pos(self, p0, geo_vectors, has_color):
        """
        处理单个位置 p0，沿所有 (水平角, 俯仰角) 的射线前进，返回：
          geo_features_p: (N_test_v, N_test_h, N_test_d, 3)
          geo_length_p:   (N_test_v, N_test_h, 1)
          color_features_p, color_length_p （若用颜色，否则返回 None, None）
        """
        N_test_h = self.n_test_angles_h
        N_test_v = self.n_test_angles_v
        N_test_d = self.n_test_distances
        range_pos_xyz = self.range_pos_xyz

        geo_features_p = np.zeros((N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)
        geo_length_p   = np.zeros((N_test_v, N_test_h, 1), dtype=np.int32)

        if has_color:
            color_features_p = np.zeros((N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)
            color_length_p   = np.zeros((N_test_v, N_test_h, 1), dtype=np.int32)
        else:
            color_features_p, color_length_p = None, None

        normals_xyz = self.normals_xyz
        eps_dis = 0.347

        for a_idx_h, angle_h in enumerate(self.test_angles_h):
            cos_h = np.cos(angle_h)
            sin_h = np.sin(angle_h)
            for a_idx_v, angle_v in enumerate(self.test_angles_v):
                tan_v = np.tan(angle_v)

                geo_done = False
                last_normals = None

                # d_idx 从 1 开始（0 表示起点）
                for d_idx, dis in enumerate(self.test_dis[1:], start=1):
                    dz = dis * tan_v
                    dx = dis * cos_h
                    dy = dis * sin_h
                    sample_point = p0 + np.array([dx, dy, dz], dtype=np.float32)
                    x, y, z = sample_point

                    # 越界就停
                    if (x < range_pos_xyz[0][0] or x > range_pos_xyz[1][0] or
                        y < range_pos_xyz[0][1] or y > range_pos_xyz[1][1] or
                        z < range_pos_xyz[0][2] or z > range_pos_xyz[1][2]):
                        break

                    normals_idx = self.find_closest_idx(sample_point)
                    if d_idx == 1:
                        last_normals = normals_xyz[normals_idx] if normals_idx >= 0 else np.array(geo_vectors['none'], dtype=np.float32)
                        continue

                    if not geo_done:
                        current_normals = normals_xyz[normals_idx] if normals_idx >= 0 else np.array(geo_vectors['none'], dtype=np.float32)
                        if np.linalg.norm(last_normals - current_normals) < eps_dis:
                            current_normals = last_normals
                            geo_features_p[a_idx_v, a_idx_h, d_idx] = current_normals
                        else:
                            geo_features_p[a_idx_v, a_idx_h, d_idx] = current_normals
                            geo_done = True
                        last_normals = current_normals

                # 计算该方向的“射线终止距离”索引
                geo_arr = geo_features_p[a_idx_v, a_idx_h, :]  # (N_test_d, 3)
                geo_d_border = check_ray_length(geo_arr[1:]) + 1
                if geo_d_border.size > 0:
                    geo_length_p[a_idx_v, a_idx_h, 0] = int(geo_d_border[0])

                if has_color:
                    color_arr = color_features_p[a_idx_v, a_idx_h, :]
                    color_d_border = check_ray_length(color_arr[1:]) + 1
                    if color_d_border.size > 0:
                        color_length_p[a_idx_v, a_idx_h, 0] = int(color_d_border[0])

        return geo_features_p, geo_length_p, color_features_p, color_length_p
    
    def get_common_features(self, idx, geo_vectors, color_vectors=None, n_jobs=-1):
        """
        支持单个 idx 或批量 idx（array-like）。
        用 joblib 多进程并行在位置维度上处理。
        """



        pos_all = self.positions_xyz[idx]
        if pos_all.ndim == 1:
            pos_all = pos_all[None, :]
        N_pos = pos_all.shape[0]

        has_color = color_vectors is not None

        # 并行处理每个位置
        results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(self._process_one_pos)(pos_all[p_idx], geo_vectors, has_color)
            for p_idx in range(N_pos)
        )

        # 汇总
        N_test_v = self.n_test_angles_v
        N_test_h = self.n_test_angles_h
        N_test_d = self.n_test_distances

        geo_features = np.zeros((N_pos, N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)
        geo_length   = np.zeros((N_pos, N_test_v, N_test_h, 1), dtype=np.int32)

        if has_color:
            color_features = np.zeros((N_pos, N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)
            color_length   = np.zeros((N_pos, N_test_v, N_test_h, 1), dtype=np.int32)
        else:
            color_features, color_length = None, None

        for p_idx, (gf, gl, cf, cl) in enumerate(results):
            geo_features[p_idx] = gf
            geo_length[p_idx]   = gl
            if has_color:
                color_features[p_idx] = cf
                color_length[p_idx]   = cl

        # 检测不连续（保持你原有的检测函数和形状）
        # 注意：你的 detect_* 目前用的是 geo_length[..., 0] 取索引（因为最后一维是 1）
        geo_border_inds, geo_border_amp = self.detect_discontinuity_border(pos_all, geo_length, geo_features)
        geo_corner_inds, geo_corner_amp = self.detect_discontinuity_corner(pos_all, geo_length, geo_features)

        if has_color:
            color_border_inds = self.detect_discontinuity_border(pos_all, color_length, color_features)
        else:
            color_border_inds = None

        return geo_border_inds, geo_corner_inds, color_border_inds, geo_corner_amp, geo_border_amp


    def get_common_features1(self, idx, geo_vectors,color_vectors=None):

        positions_xyz = self.positions_xyz
        normals_xyz = self.normals_xyz

        pos = positions_xyz[idx]  # 当前使用的点坐标 (x,y,z)
        #pos = np.array([pos])


        N_pos = pos.shape[0]
        N_test_h = self.n_test_angles_h
        N_test_v = self.n_test_angles_v
        N_test_d = self.n_test_distances
        range_pos_xyz = self.range_pos_xyz
        eps = 0.00001
        
        geo_features = np.zeros((N_pos, N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)  
        geo_length = np.zeros((N_pos, N_test_v, N_test_h, 1), dtype=np.int32)

        color_features = np.zeros((N_pos, N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)
        color_length = np.zeros((N_pos, N_test_v, N_test_h, 1), dtype=np.int32)

        has_color = color_vectors is not None

        for p_idx, p in enumerate(pos):
            

            for a_idx_h, angle_h in enumerate(self.test_angles_h):
                for a_idx_v, angle_v in enumerate(self.test_angles_v):
                    geo_done = False
                    color_done = not has_color
                    for d_idx, dis in enumerate(self.test_dis[1:], start=1):
                        dz = dis * np.tan(angle_v)
                        dx = dis * np.cos(angle_h)
                        dy = dis * np.sin(angle_h)
                        p = np.array(p)
                        
                        sample_point = p + np.array([dx, dy, dz])
                        x, y, z = sample_point

                        if (x < range_pos_xyz[0][0] or x > range_pos_xyz[1][0] or
                                y < range_pos_xyz[0][1] or y > range_pos_xyz[1][1] or
                                z < range_pos_xyz[0][2] or z > range_pos_xyz[1][2]):
                            break

                        normals_idx = self.find_closest_idx(sample_point)
                        if d_idx==1:
                            if normals_idx >= 0:
                                last_normals = normals_xyz[normals_idx]
                            else:
                                last_normals = geo_vectors['none'] # 这个就是和正常的一样，刚开始是空气然后detect到了
                            continue
                        else:
                            # 这里可以从2开始循环
                            # ---------- geo_features ----------
                            if not geo_done:
                                if normals_idx>=0:
                                    current_normals = normals_xyz[normals_idx]
                                else:
                                    current_normals = geo_vectors['none']
                                eps_dis = 0.347

                                last_normals = np.array(last_normals, dtype=float)
                                current_normals = np.array(current_normals, dtype=float)

                                if np.linalg.norm(last_normals - current_normals) < eps_dis:
                                    # 这里这个geo_features其实只是我只会保存一个
                                    # 我这里其实是代表的是不是detect到了不同的平面，因为有的时候会有不同的平面
                                    # 例如直立行走的时候
                                    current_normals = last_normals # 这里只是编码方式是这样的，但是其实写文章的时候应该是一样的
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = current_normals
                                    #geo_features[p_idx, a_idx_v, a_idx_h, d_idx - 1] = last_normals
                                else:
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = current_normals
                                    geo_done = True

                            last_normals = current_normals



                    # Detecting the l quantity, l is determined by the horiozental and elevation angle
                    # The ray stops at the position where the feature value suddenly changes in this direction.
                    # ---------- geo_length ----------
                    geo_arr = geo_features[p_idx, a_idx_v, a_idx_h, :]  
                    geo_d_border = check_ray_length(geo_arr[1:]) + 1
                    if geo_d_border.size > 0:
                        geo_length[p_idx, a_idx_v, a_idx_h] = geo_d_border[0]

                    # ---------- color_length ----------
                    if has_color:  
                        color_arr = color_features[p_idx, a_idx_v, a_idx_h, :]
                        color_d_border = check_ray_length(color_arr[1:]) + 1
                        if color_d_border.size > 0:
                            color_length[p_idx, a_idx_v, a_idx_h] = color_d_border[0]

        geo_border_inds, geo_border_amp = self.detect_discontinuity_border(pos, geo_length, geo_features)
        #geo_corner_inds,_ = self.detect_discontinuity_corner(pos, geo_length, geo_features)
        geo_corner_inds,geo_corner_amp = self.detect_discontinuity_corner(pos, geo_length, geo_features)

        if has_color: 
            color_border_inds = self.detect_discontinuity_border(pos, color_length, color_features)
        else:
            color_border_inds = None

        return geo_border_inds, geo_corner_inds, color_border_inds,geo_corner_amp, geo_border_amp


    def compute_BVC_fr(self, border_inds, pos):
        tuning_distance = self.tuning_distance
        tuning_angle = self.tuning_angle
        sigma_distance = self.sigma_distance
        sigma_angle= self.sigma_angle

        pos = np.array([pos])
        N_pos = pos.shape[0]
        N_test = self.test_angles_h.shape[0]
        N_cells = self.n_BVC

        dist_to_first_wall = np.where(border_inds >= 0, border_inds * self.dx, np.nan)  # shape: (N_pos, N_test)
        test_angles = np.tile(
            np.expand_dims(np.expand_dims(self.test_angles_h, axis=0), axis=0),
            reps=(N_cells, N_pos, 1),
        )  # (N_cell,N_pos,N_test)，reps是复制的意思，这里就是说每个细胞和位置都享受一个test_angles

        tuning_angles = np.tile(
            np.expand_dims(np.expand_dims(tuning_angle, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test) 这说的每个细胞是不一样的，但是每个位置和测试的点都享受一个test_angle
        sigma_angles = np.tile(
            np.expand_dims(
                np.expand_dims(np.array(sigma_angle), axis=-1),
                axis=-1,
            ),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        tuning_distances = np.tile(
            np.expand_dims(np.expand_dims(tuning_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        sigma_distances = np.tile(
            np.expand_dims(np.expand_dims(sigma_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        dist_to_first_wall = np.tile(
            np.expand_dims(dist_to_first_wall, axis=0), reps=(N_cells, 1, 1)
        )  # (N_cell,N_pos,N_test)
        #  dist_to_first_wall.shape == (N_cells, N_pos, N_test)

        g = utils.gaussian(
            dist_to_first_wall, tuning_distances, sigma_distances, norm=1
        ) * utils.von_mises(
            test_angles, tuning_angles, sigma_angles, norm=1
        )  # (N_cell,N_pos,N_test) 可能要half一下

        sigma_angles_simple = np.expand_dims(np.array(sigma_angle), axis=-1)  # (N_cell, 1)
        thetas = self.test_angles_h.reshape(1, -1)  # (1, N_test)


        cell_fr_norm = utils.von_mises(
            theta=thetas,
            mu=0,
            sigma=sigma_angles_simple,
            norm=1,
        ).sum(axis=1)  # (N_cell,)

        # broadcasting OK
        g = np.nan_to_num(g, nan=0.0)
        firingrate = g.sum(axis=-1)  # (N_cell, N_pos)
        firingrate = firingrate / np.expand_dims(cell_fr_norm, axis=-1)
        firingrate = (
                firingrate * (self.max_fr - self.min_fr) + self.min_fr
        )
        '''print("dist_to_first_wall:\n", dist_to_first_wall)
        print("Any NaN in dist_to_first_wall:", np.isnan(dist_to_first_wall).any())

        print("g.sum(axis=-1):\n", g.sum(axis=-1))
        print("cell_fr_norm:\n", cell_fr_norm)
        print("Any 0 or NaN in cell_fr_norm:", np.any(cell_fr_norm == 0), np.isnan(cell_fr_norm).any())'''

        return firingrate


    def compute_BVC_fr_amp(self, border_inds, border_amp, pos):
        tuning_distance = self.tuning_distance
        tuning_angle = self.tuning_angle
        sigma_distance = self.sigma_distance
        sigma_angle= self.sigma_angle

        pos = np.array([pos])
        N_pos = pos.shape[0]
        N_test = self.test_angles_h.shape[0]
        N_cells = self.n_BVC

        dist_to_first_wall = np.where(border_inds >= 0, border_inds * self.dx, np.nan)  # shape: (N_pos, N_test)
        amp_contribute = np.where(border_amp >= 0, border_amp, np.nan)  # shape: (N_pos, N_test)



        test_angles = np.tile(
            np.expand_dims(np.expand_dims(self.test_angles_h, axis=0), axis=0),
            reps=(N_cells, N_pos, 1),
        )  # (N_cell,N_pos,N_test)，reps是复制的意思，这里就是说每个细胞和位置都享受一个test_angles

        tuning_angles = np.tile(
            np.expand_dims(np.expand_dims(tuning_angle, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test) 这说的每个细胞是不一样的，但是每个位置和测试的点都享受一个test_angle
        sigma_angles = np.tile(
            np.expand_dims(
                np.expand_dims(np.array(sigma_angle), axis=-1),
                axis=-1,
            ),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        tuning_distances = np.tile(
            np.expand_dims(np.expand_dims(tuning_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        sigma_distances = np.tile(
            np.expand_dims(np.expand_dims(sigma_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        dist_to_first_wall = np.tile(
            np.expand_dims(dist_to_first_wall, axis=0), reps=(N_cells, 1, 1)
        )  # (N_cell,N_pos,N_test)
        #  dist_to_first_wall.shape == (N_cells, N_pos, N_test)

        amp_contribute = np.tile(
            np.expand_dims(amp_contribute, axis=0), reps=(N_cells, 1, 1)
        )

        g = amp_contribute * utils.gaussian(
            dist_to_first_wall, tuning_distances, sigma_distances, norm=1
        ) * utils.von_mises(
            test_angles, tuning_angles, sigma_angles, norm=1
        )  # (N_cell,N_pos,N_test) 可能要half一下

        sigma_angles_simple = np.expand_dims(np.array(sigma_angle), axis=-1)  # (N_cell, 1)
        thetas = self.test_angles_h.reshape(1, -1)  # (1, N_test)


        cell_fr_norm = utils.von_mises(
            theta=thetas,
            mu=0,
            sigma=sigma_angles_simple,
            norm=1,
        ).sum(axis=1)  # (N_cell,)

        # broadcasting OK
        g = np.nan_to_num(g, nan=0.0)
        firingrate = g.sum(axis=-1)  # (N_cell, N_pos)
        firingrate = firingrate / np.expand_dims(cell_fr_norm, axis=-1)
        firingrate = (
                firingrate * (self.max_fr - self.min_fr) + self.min_fr
        )
        '''print("dist_to_first_wall:\n", dist_to_first_wall)
        print("Any NaN in dist_to_first_wall:", np.isnan(dist_to_first_wall).any())

        print("g.sum(axis=-1):\n", g.sum(axis=-1))
        print("cell_fr_norm:\n", cell_fr_norm)
        print("Any 0 or NaN in cell_fr_norm:", np.any(cell_fr_norm == 0), np.isnan(cell_fr_norm).any())'''

        return firingrate
    

    def compute_CC_fr(self, corner_inds, corner_amp, pos):
        tuning_distance = self.tuning_distance_CC
        tuning_angle = self.tuning_angle_CC
        sigma_distance = self.sigma_distance_CC
        sigma_angle= self.sigma_angle_CC

        pos = np.array([pos])
        N_pos = pos.shape[0]
        N_test = self.test_angles_corner.shape[0]
        N_cells = self.n_CC

        dist_to_first_wall = np.where(corner_inds >= 0, corner_inds * self.dx, np.nan)  # shape: (N_pos, N_test)
        amp_contribute = np.where(corner_amp >= 0, corner_amp, np.nan)  # shape: (N_pos, N_test)



        test_angles = np.tile(
            np.expand_dims(np.expand_dims(self.test_angles_corner, axis=0), axis=0),
            reps=(N_cells, N_pos, 1),
        )  # (N_cell,N_pos,N_test)，reps是复制的意思，这里就是说每个细胞和位置都享受一个test_angles

        tuning_angles = np.tile(
            np.expand_dims(np.expand_dims(tuning_angle, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test) 这说的每个细胞是不一样的，但是每个位置和测试的点都享受一个test_angle
        sigma_angles = np.tile(
            np.expand_dims(
                np.expand_dims(np.array(sigma_angle), axis=-1),
                axis=-1,
            ),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        tuning_distances = np.tile(
            np.expand_dims(np.expand_dims(tuning_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        sigma_distances = np.tile(
            np.expand_dims(np.expand_dims(sigma_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        dist_to_first_wall = np.tile(
            np.expand_dims(dist_to_first_wall, axis=0), reps=(N_cells, 1, 1)
        )  # (N_cell,N_pos,N_test)
        #  dist_to_first_wall.shape == (N_cells, N_pos, N_test)
        amp_contribute = np.tile(
            np.expand_dims(amp_contribute, axis=0), reps=(N_cells, 1, 1)
        ) 

        g = amp_contribute *utils.gaussian(
            dist_to_first_wall, tuning_distances, sigma_distances, norm=1
        ) * utils.von_mises(
            test_angles, tuning_angles, sigma_angles, norm=1
        )  # (N_cell,N_pos,N_test) 可能要half一下


        sigma_angles_simple = np.expand_dims(np.array(sigma_angle), axis=-1)  # (N_cell, 1)
        thetas = self.test_angles_corner.reshape(1, -1)  # (1, N_test)


        cell_fr_norm = utils.von_mises(
            theta=thetas,
            mu=0,
            sigma=sigma_angles_simple,
            norm=1,
        ).sum(axis=1)  # (N_cell,)

        # broadcasting OK
        g = np.nan_to_num(g, nan=0.0)
        firingrate = g.sum(axis=-1)  # (N_cell, N_pos)
        firingrate = firingrate / np.expand_dims(cell_fr_norm, axis=-1)
        firingrate = (
                firingrate * (self.max_fr_CC - self.min_fr_CC ) + self.min_fr_CC
        )

        return firingrate
    
    def compute_CC_fr_without_amp(self, corner_inds, pos):
        tuning_distance = self.tuning_distance_CC
        tuning_angle = self.tuning_angle_CC
        sigma_distance = self.sigma_distance_CC
        sigma_angle= self.sigma_angle_CC

        pos = np.array([pos])
        N_pos = pos.shape[0]
        N_test = self.test_angles_corner.shape[0]
        N_cells = self.n_CC

        dist_to_first_wall = np.where(corner_inds >= 0, corner_inds * self.dx, np.nan)  # shape: (N_pos, N_test)
        test_angles = np.tile(
            np.expand_dims(np.expand_dims(self.test_angles_corner, axis=0), axis=0),
            reps=(N_cells, N_pos, 1),
        )  # (N_cell,N_pos,N_test)，reps是复制的意思，这里就是说每个细胞和位置都享受一个test_angles

        tuning_angles = np.tile(
            np.expand_dims(np.expand_dims(tuning_angle, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test) 这说的每个细胞是不一样的，但是每个位置和测试的点都享受一个test_angle
        sigma_angles = np.tile(
            np.expand_dims(
                np.expand_dims(np.array(sigma_angle), axis=-1),
                axis=-1,
            ),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        tuning_distances = np.tile(
            np.expand_dims(np.expand_dims(tuning_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        sigma_distances = np.tile(
            np.expand_dims(np.expand_dims(sigma_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        dist_to_first_wall = np.tile(
            np.expand_dims(dist_to_first_wall, axis=0), reps=(N_cells, 1, 1)
        )  # (N_cell,N_pos,N_test)
        #  dist_to_first_wall.shape == (N_cells, N_pos, N_test)
  

        g = utils.gaussian(
            dist_to_first_wall, tuning_distances, sigma_distances, norm=1
        ) * utils.von_mises(
            test_angles, tuning_angles, sigma_angles, norm=1
        )  # (N_cell,N_pos,N_test) 可能要half一

        sigma_angles_simple = np.expand_dims(np.array(sigma_angle), axis=-1)  # (N_cell, 1)
        thetas = self.test_angles_corner.reshape(1, -1)  # (1, N_test)
        cell_fr_norm = utils.von_mises(
            theta=thetas,
            mu=0,
            sigma=sigma_angles_simple,
            norm=1,
        ).sum(axis=1)  # (N_cell,)

        # broadcasting OK
        g = np.nan_to_num(g, nan=0.0)

         # 获取中点索引
        mid = g.shape[-1] // 2

        # 分别对前半段和后半段求和
        firingrate_firsthalf = g[..., :mid].sum(axis=-1)   # (N_cell, N_pos)
        firingrate_secondhalf = g[..., mid:].sum(axis=-1)  # (N_cell, N_pos)

  

        # 归一化处理（统一方式）
        firingrate_firsthalf = firingrate_firsthalf / np.expand_dims(cell_fr_norm, axis=-1)
        firingrate_secondhalf = firingrate_secondhalf / np.expand_dims(cell_fr_norm, axis=-1)


        # 调整到 min-max firing rate 范围
        firingrate_firsthalf = (
            firingrate_firsthalf * (self.max_fr_CC - self.min_fr_CC) + self.min_fr_CC
        )
        firingrate_secondhalf = (
            firingrate_secondhalf * (self.max_fr_CC - self.min_fr_CC) + self.min_fr_CC
        )
  
      

        n = firingrate_firsthalf.shape[0] // 2
        firingrate2 = np.concatenate(
            [firingrate_firsthalf[:n, :], firingrate_secondhalf[n:, :]], axis=0
        )

        return firingrate2


    def detect_discontinuity_velocity(self, pos, v_diff):
        def nearest_angle_index(angle, test_angles):
            """在 test_angles 中找与 angle 最接近的索引（考虑圆周距离）"""
            # 圆周差的标准写法：把差值映射到 [-π, π] 再取绝对值
            diffs = np.abs((angle - test_angles + np.pi) % (2 * np.pi) - np.pi)
            return int(np.argmin(diffs))

        pos = pos.reshape(1, -1)
        N_pos = pos.shape[0]
        N_test_h = self.n_test_angles_h_ac
        axis_inds = -np.ones((N_pos, N_test_h), dtype=np.float32)

        for p_idx in range(N_pos):
            if np.any(np.abs(v_diff) > 1e-12):
                angle, length = angle_and_length(v_diff)
                idx = nearest_angle_index(angle, self.test_angles_h_ac)
                axis_inds[p_idx, idx] = length/self.dt  # 更推荐：axis_length 定义为 float 数组
            
        return axis_inds



    def compute_AC_fr(self, acceleration_inds, pos):
        tuning_distance = self.tuning_distance_AC
        tuning_angle = self.tuning_angle_AC
        sigma_distance = self.sigma_distance_AC
        sigma_angle = self.sigma_angle_AC

        pos = np.array([pos])
        N_pos = pos.shape[0]
        N_test = self.test_angles_h_ac.shape[0]
        N_cells = self.n_AC

        dist_to_first_wall = np.where(acceleration_inds >= 0, acceleration_inds, np.nan)  # shape: (N_pos, N_test)
        test_angles = np.tile(
            np.expand_dims(np.expand_dims(self.test_angles_h_ac, axis=0), axis=0),
            reps=(N_cells, N_pos, 1),
        )  # (N_cell,N_pos,N_test)，reps是复制的意思，这里就是说每个细胞和位置都享受一个test_angles

        tuning_angles = np.tile(
            np.expand_dims(np.expand_dims(tuning_angle, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test) 这说的每个细胞是不一样的，但是每个位置和测试的点都享受一个test_angle
        sigma_angles = np.tile(
            np.expand_dims(
                np.expand_dims(np.array(sigma_angle), axis=-1),
                axis=-1,
            ),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        tuning_distances = np.tile(
            np.expand_dims(np.expand_dims(tuning_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        sigma_distances = np.tile(
            np.expand_dims(np.expand_dims(sigma_distance, axis=-1), axis=-1),
            reps=(1, N_pos, N_test),
        )  # (N_cell,N_pos,N_test)
        dist_to_first_wall = np.tile(
            np.expand_dims(dist_to_first_wall, axis=0), reps=(N_cells, 1, 1)
        )  # (N_cell,N_pos,N_test)
        #  dist_to_first_wall.shape == (N_cells, N_pos, N_test)

        g = utils.gaussian(
            dist_to_first_wall, tuning_distances, sigma_distances, norm=1
        ) * utils.von_mises(
            test_angles, tuning_angles, sigma_angles, norm=1
        )  # (N_cell,N_pos,N_test) 可能要half一下

        sigma_angles_simple = np.expand_dims(np.array(sigma_angle), axis=-1)  # (N_cell, 1)
        thetas = self.test_angles_h_ac.reshape(1, -1)  # (1, N_test)

        cell_fr_norm = utils.von_mises(
            theta=thetas,
            mu=0,
            sigma=sigma_angles_simple,
            norm=1,
        ).sum(axis=1)  # (N_cell,)

        # broadcasting OK
        g = np.nan_to_num(g, nan=0.0)
        firingrate = g.sum(axis=-1)  # (N_cell, N_pos)
        firingrate = 10 * firingrate / np.expand_dims(cell_fr_norm, axis=-1)
        firingrate = (
                firingrate * (self.max_fr_AC - self.min_fr_AC) + self.min_fr_AC
        )


        return firingrate






if __name__ == "__main__":
    main()





































