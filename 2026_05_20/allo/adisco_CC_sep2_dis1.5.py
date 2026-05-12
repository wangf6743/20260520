import ratinabox
import numpy as np
import pandas as pd
import os
from ratinabox.Environment import Environment
from ratinabox.Agent import Agent
from ratinabox import utils
from ratinabox.utils import distribution_sampler
from shapely.geometry import LineString  
from ratinabox.Neurons import *
import math

from matplotlib.path import Path

import importlib
import utils_functions
importlib.reload(utils_functions)
from utils_functions import *


#from discontinuity.analyze_neuron import peri_length
# This is the event with blank circle and square open field


# For this code, I aim to write a code that applied to any condition




def main():
    
    save_dir = os.path.join(os.getcwd(), "adata_cc_spe2_dis6_new")
    os.makedirs(save_dir, exist_ok=True)
   
    # Define the environment 
    peri_length = 0.3
    wall_height = 0.3#0.3
    field_width = 0.3
    ENV_EPS = 0
    #  Squre Open field
    Env_square = Environment(params={"aspect": 1, "scale": peri_length - 2 * ENV_EPS})   
    #  Squre Open field with an inserted barrier in the center
    Env_square_inserted = Environment(params={"aspect": 1, "scale": peri_length - 2 * ENV_EPS})
    Env_square_inserted.add_wall([[0.1, peri_length / 2], [0.2, peri_length / 2]])
    inserted_barrier = [[0.1, peri_length / 2], [0.2, peri_length / 2]]
    # Circular Open field
    circle_radius = 0.175
    circle_center = [0,0]
    Env_circle = Environment(params={
        'boundary': [[circle_radius * np.cos(t), circle_radius * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 100)],
    })

    # Env with object
    # Object（Radis 2.5 cm）
    r_object = 0.05 / 2
    center_object = [0.12, 0.23]
    def circular_wall_segments(center, radius, n=100):
        cx, cy = center
        ts = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts = np.c_[cx + radius * np.cos(ts), cy + radius * np.sin(ts)]
        segs = []
        for i in range(n):
            a = pts[i]
            b = pts[(i + 1) % n]
            segs.append([a.tolist(), b.tolist()])
        return segs

    # 外边界（矩形，逆时针）
    boundary = [
        [0.0, 0.0],
        [peri_length, 0.0],
        [peri_length, peri_length],
        [0.0, peri_length]
    ]
    # 生成两组圆形墙段
    walls = []
    walls += circular_wall_segments(center_object, r_object, n=100)  # 细一点更圆滑

    Env_object = Environment(params={
        "boundary": boundary,
        "walls": walls
    })

    # Env with white stripe
    Env_color = Environment(params={"aspect": 1, "scale": peri_length - 2 * ENV_EPS})  
    inserted_barrier_color = inserted_barrier

    # Env with 2 spereted walls
    peri_length_sep2 = 0.4
    Env_spereted = Environment(params={"aspect": 1, "scale": peri_length_sep2 - 2 * ENV_EPS})

    barrier_len = 0.15
    moving_dis = 0.06#0.015#0, 0.03, 0.06

    inserted_barrier1 = [[0.16-moving_dis, 0.125],
                         [0.16-moving_dis, 0.125 + barrier_len]]
    Env_spereted.add_wall(inserted_barrier1)

    inserted_barrier2 = [[0.16, 0.125],
                         [0.16 + barrier_len * np.cos(np.pi / 6),
                          0.125 + barrier_len * np.sin(np.pi / 6)]]
    Env_spereted.add_wall(inserted_barrier2)


    # Env with 2 objects
    # ========== the size of the field ==========
    W = 0.46  # 30 cm
    H = 0.30  # 30 cm

    # two objects
    r_big = 0.09 / 2
    r_small = 0.03 / 2
    center_big = np.array([0.12, 0.15])
    center_small = np.array([0.3, 0.15])

    def circular_wall_segments(center, radius, n=100):
        cx, cy = center
        ts = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts = np.c_[cx + radius * np.cos(ts), cy + radius * np.sin(ts)]
        segs = []
        for i in range(n):
            a = pts[i]
            b = pts[(i + 1) % n]
            segs.append([a.tolist(), b.tolist()])
        return segs
    boundary = [
        [0.0, 0.0],
        [W, 0.0],
        [W, H],
        [0.0, H]
    ]

    # 生成两组圆形墙段
    walls = []
    walls += circular_wall_segments(center_big, r_big, n=140)  # 细一点更圆滑
    walls += circular_wall_segments(center_small, r_small, n=100)

    Env_2object = Environment(params={
        "boundary": boundary,
        "walls": walls
    })

    # Env_convex1
    peri_len = 0.40  # 宽度 = 40cm
    indent = 0.08 # 凸起部分的深度（可调）
    

    convex1_vertices = [
        [indent, 0],
        [peri_len-indent, 0],
        [peri_len-indent, indent],
        [peri_len, indent],
        [peri_len, peri_len - indent],
        [peri_len - indent, peri_len - indent],
        [peri_len - indent, peri_len],
        [indent, peri_len],
        [indent, peri_len - indent],
        [0, peri_len - indent],
        [0, indent],
        [indent, indent]
    ]

    Env_convex1 = Environment(params={
    "boundary": convex1_vertices
    })

    # Env_event1

    peri_square = 0.3
    w_corridor = 0.08
    l_corridor = 0.2

    event1_r_object = 0.05 / 2
    event1_center_object = [0.6, 0.08]

    peri_insert_s = 0.08
    start_s_x = 0.65
    start_s_y = 0.15

    # ---- 环境边界（多边形顶点）----
    event1_vertics = [
        [0, 0],
        [0, peri_square],
        [peri_square, peri_square],
        [peri_square, 0.5 * peri_square + 0.5 * w_corridor],
        [peri_square + l_corridor, 0.5 * peri_square + 0.5 * w_corridor],
        [peri_square + l_corridor, peri_square],
        [2 * peri_square + l_corridor, peri_square],
        [2 * peri_square + l_corridor, 0],
        [peri_square + l_corridor, 0],
        [peri_square + l_corridor, 0.5 * peri_square - 0.5 * w_corridor],
        [peri_square, 0.5 * peri_square - 0.5 * w_corridor],
        [peri_square, 0]  # 不必重复起点，库会闭合边界
    ]

    # ---- 圆形障碍 + 方形嵌入障碍 ----

    insert_square = [
        [start_s_x, start_s_y],
        [start_s_x + peri_insert_s, start_s_y],
        [start_s_x + peri_insert_s, start_s_y + peri_insert_s],
        [start_s_x, start_s_y + peri_insert_s],
        [start_s_x, start_s_y]  # 这里已闭合，polygon_wall_segments 会自动去尾
    ]

    walls = []
    walls += circular_wall_segments(event1_center_object, event1_r_object, n=100)
    walls += polygon_wall_segments(insert_square)

    # ---- 代理参数与环境 ----
    
    Env_event1 = Environment(params={
        "boundary": event1_vertics,
        "walls": walls
    })


     # Env_event2

    peri_square = 0.3
    w_corridor = 0.08
    l_corridor = 0



    peri_insert_s = 0.08
    start_s_x = 0.65
    start_s_y = 0.15


    # the circular open field 
    field_left_r = peri_square / 2
    field_left_center = [field_left_r,field_left_r]
    x_field_left_end = field_left_r+np.sqrt(field_left_r * field_left_r - 0.25*w_corridor*w_corridor)

    upper, lower = circular_split_upper_lower(
    center=field_left_center,
    radius=field_left_r,
    x_forbid_min=0,
    x_forbid_max=x_field_left_end,
    n_per_arc=50
    )

    event2_vertics_right =[
        upper[-1],
        [x_field_left_end + l_corridor, 0.5 * peri_square + 0.5 * w_corridor],
        [x_field_left_end + l_corridor, peri_square],
        [x_field_left_end +  peri_square + l_corridor, peri_square],
        [x_field_left_end + peri_square + l_corridor, 0],
        [x_field_left_end + l_corridor, 0],
        [x_field_left_end + l_corridor, 0.5 * peri_square - 0.5 * w_corridor],
        lower[0]

    ]

    event2_vertics = []
    event2_vertics += upper                       # 上弧左->右
    event2_vertics += event2_vertics_right            # 已经在上弧末端接近TL了，因此只加 TR,BR,BL（避免 TL 与 upper[-1] 重复）
    event2_vertics += lower       # 下弧右->左
    event2_vertics.append(upper[0])               # 闭合回起点



    # ---- 圆形障碍 + 方形嵌入障碍 ----

    insert_square = [
        [start_s_x, start_s_y],
        [start_s_x + peri_insert_s, start_s_y],
        [start_s_x + peri_insert_s, start_s_y + peri_insert_s],
        [start_s_x, start_s_y + peri_insert_s],
        [start_s_x, start_s_y]  # 这里已闭合，polygon_wall_segments 会自动去尾
    ]

    walls2 = []


    # ---- 代理参数与环境 ----
    
    Env_event2 = Environment(params={
        "boundary": event2_vertics,
        "walls": walls2
    })

        # oval env
    # 半长轴和半短轴 (单位: 米)
    oval_len = 0.18  # 半长轴 = 36/2 cm
    oval_hei = 0.115  # 半短轴 = 23/2 cm
    n_points = 50
    ellipse_boundary = [[oval_len * np.cos(t), oval_hei * np.sin(t)] for t in np.linspace(0, 2 * np.pi, n_points)]

    # 创建椭圆环境
    Env_oval = Environment(params={
        "boundary": ellipse_boundary

    })


    peri_triangle = peri_length
    tri_height = 0.5 * peri_triangle * math.sqrt(3)
    Env_triangle = Environment(params={
        'boundary': [
            [0.5 * peri_triangle, 0],
            [peri_triangle, tri_height],
            [0, tri_height]
        ]
    })
    


    # 六边形的六个顶点（逆时针）
    hex_edge = 0.185
    hex_height = 2 * np.sin(np.pi / 3) * hex_edge 
    hexagon_vertices = [
        [0.5 * hex_edge, 0],
        [1.5*hex_edge, 0],
        [2*hex_edge, 0.5*hex_height],
        [1.5*hex_edge, hex_height],
        [0.5*hex_edge, hex_height],
        [0, 0.5*hex_height]
    ]

    Env_hexagon = Environment(params={
        "boundary": hexagon_vertices
    })


    



    # Define the simulation features
    seed = 11 # For square and inserted and circle
    np.random.seed(seed)
    ratinabox.stylize_plots();
    ratinabox.autosave_plots = True;
    ratinabox.figure_directory = save_dir

    simtime = 15*60 # 10 * 60  # 1 mins

    dt = 0.1
    agent_params_square = {
        "dt": dt,  # (s)
        "thigmotaxis": 0,
    } # for square and insterted

    agent_params_circle = {
        "dt": dt,  # (s)
        "thigmotaxis": 0,
        "wall_repel_distance": 0.01
    }
    agent_params_object = {
        "dt": dt,  # (s)
        "thigmotaxis": 0,
        "wall_repel_distance": 0.01
    }
    agent_params_sep2 = {
        "dt": dt,  # (s)
        "thigmotaxis": 0.3,
    }
    agent_params_2object = {
        "dt": dt,  # (s)
        "thigmotaxis": 0,
        "wall_repel_distance": 0.01
    }
    agent_params_convex1 = {
        "dt": dt,  # (s)
        "thigmotaxis": 0.3,
    }

    agent_params_event1 = {
            "dt": dt,
            "thigmotaxis": 0,
            "wall_repel_distance": 0.01,
            "speed_mean": 0.1,  # 单位是跑道长度的比例/秒，后面要注意scale
            "speed_std": 0.08
        }
    
    agent_params_event2 = {
            "dt": dt,
            "thigmotaxis": 0,
            "wall_repel_distance": 0.01,
            "speed_mean": 0.1,  # 单位是跑道长度的比例/秒，后面要注意scale
            "speed_std": 0.08
        }
    agent_params_oval = {
        "dt": dt,  # (s)
        "thigmotaxis": 0,
        "wall_repel_distance": 0.01
    }

    agent_params_triangle= {
        "dt": dt,  # (s)
        "thigmotaxis": 0,
    }





    # 定义所有 normal vector 类型
    normal_vector_types = {
        "open_square_inserted": {
            'floor': [0, 0, 1],
            'north': [0, -1, 0],
            'south': [0, 1, 0],
            'east': [-1, 0, 0],
            'west': [1, 0, 0],
            'barrier_north': [0, 1, 0],
            'barrier_south': [0, -1, 0],
            'none': [0, 0, 0],
        },
        "open_square": {
            'floor': [0, 0, 1],
            'north': [0, -1, 0],
            'south': [0, 1, 0],
            'east': [-1, 0, 0],
            'west': [1, 0, 0],
            'none': [0, 0, 0],
        },
        "open_circle": {
            'floor': [0, 0, 1],
            'none': [0, 0, 0],
        },
        "open_square_object": {
            'floor': [0, 0, 1],
            'north': [0, -1, 0],
            'south': [0, 1, 0],
            'east': [-1, 0, 0],
            'west': [1, 0, 0],
            'none': [0, 0, 0],
        },
        "color_normal_vectors":{
        'white': [1],
        'gray': [0.5]
        },
        "seperated2walls" :{
        'floor': [0, 0, 1],
        'north': [0, -1, 0],
        'south': [0, 1, 0],
        'east': [-1, 0, 0],
        'west': [1, 0, 0],
        'barrier2_left':[ -0.5, 0.8660254 ,0.       ],
        'barrier2_right': [ 0.5, -0.8660254 ,0.       ],
        'barrier1_left': [-1, 0, 0],
        'barrier1_right': [1, 0, 0],
        'none': [0, 0, 0]
        },
        "convex1":{
        "edge6":      [0, -1, 0],# Top
        "edge8":      [0, -1, 0],
        "edge7": [1,  0, 0],
        "edge11": [1,  0, 0],
        "edge10":   [0,  1, 0],
        "edge0":   [0,  1, 0], # Bottom
        "edge1":    [-1, 0, 0],
        "edge5":    [-1, 0, 0],
        "edge4":  [0, -1, 0],
        "edge3":        [-1, 0, 0], # right
        "edge2":         [0,  1, 0],
        "edge9":       [1,  0, 0],# left
        "floor":        [0,  0, 0]
    },
        "event1": {
            'floor': [0, 0, 1],
            'north': [0, -1, 0],
            'south': [0, 1, 0],
            'east': [-1, 0, 0],
            'west': [1, 0, 0],
            'square_S': [0, -1, 0],
            'square_N': [0, 1, 0],
            'square_W': [-1, 0, 0],
            'square_E': [1, 0, 0],
            'none': [0, 0, 0],
        },
        "event2": {
            'floor': [0, 0, 1],
            'north': [0, -1, 0],
            'south': [0, 1, 0],
            'east': [-1, 0, 0],
            'west': [1, 0, 0],
            'square_S': [0, -1, 0],
            'square_N': [0, 1, 0],
            'square_W': [-1, 0, 0],
            'square_E': [1, 0, 0],
            'none': [0, 0, 0],
        },
        "triangle" :{
        "floor": [0, 0, 1],
        "top":   [0, -1, 0],
        "left":  [ np.cos(np.pi / 6),  np.sin(np.pi / 6), 0],
        "right": [-np.cos(np.pi / 6),  np.sin(np.pi / 6), 0],
        "none":  [0, 0, 0]
    },

    "hexagon": {
        "edge0": [ 0.0, 1.0, 0],                     # bottom
        "edge1": [ -np.sin(np.pi/3), np.cos(np.pi/3), 0],         # bottom-right
        "edge2": [ -np.sin(np.pi/3),  -np.cos(np.pi/3), 0],       # top-right
        "edge3": [ 0.0, -1.0,  0],                        # top
        "edge4": [np.sin(np.pi/3), -np.cos(np.pi/3), 0],             # top-left
        "edge5": [np.sin(np.pi/3), np.cos(np.pi/3), 0],             # bottom-left
        "floor": [0, 0, 1],
        "none":  [0, 0, 0]
    }



    }
 
    subiculum_type = {

    "square": SubicularNeurons(params={
        "peri_length": peri_length,
        "field_width": field_width,
        "wall_length": wall_height,
        "save_dir": save_dir,
        "dt": dt  # (s)
    }),

    "circle": SubicularNeurons(params={
        "circle_radius": circle_radius,
        "circle_center": circle_center,
        "field_width": field_width,
        "wall_length": wall_height,
        "save_dir": save_dir,
        "dt": dt  # (s)
    }),

    "square_inserted": SubicularNeurons(params={
        "peri_length": peri_length,
        "field_width": field_width,
        "wall_length": wall_height,
        "inserted_barrier": inserted_barrier,
        "save_dir": save_dir
    }),

    "square_object": SubicularNeurons(params={
        "peri_length": peri_length,
        "field_width": field_width,
        "wall_length": wall_height,
        "center_object":center_object,
        "r_object":r_object,
        "save_dir": save_dir
    }),

    "square_color": SubicularNeurons(params={
        "peri_length": peri_length,
        "field_width": field_width,
        "wall_length": wall_height,
        "inserted_barrier_color": inserted_barrier_color,
        "save_dir": save_dir
    })
    ,

    "sep2": SubicularNeurons(params={
        "peri_length": peri_length_sep2,
        "field_width": field_width,
        "wall_length": wall_height,
        "inserted_barrier_color": inserted_barrier_color,
        "barrier1":inserted_barrier1,
        "barrier2":inserted_barrier2,
        "save_dir": save_dir,
        "dt":dt
    }),

    "2object": SubicularNeurons(params={"peri_length": W, 
                                         "field_width": field_width,
                                         "wall_length": wall_height,
                                         "peri_height": H,
                                         "center_big":center_big,
                                         "center_small":center_small,
                                         "r_big":r_big,
                                         "r_small":r_small,
                                         "save_dir": save_dir,
                                         "dt":dt
                                         }),

    "convex1":  SubicularNeurons(params={"peri_length": peri_len, 
                                         "field_width": field_width,
                                         "wall_length": wall_height,
                                         "indent":indent,
                                         "convex1_vertices":convex1_vertices,
                                         "dt": dt,
                                         "save_dir": save_dir
                                         })
                                         ,

    "event1":  SubicularNeurons(params={"peri_square": peri_square, 
                                         "field_width": field_width,
                                         "wall_length": wall_height,
                                         "w_corridor":w_corridor,
                                         "l_corridor":l_corridor,
                                         "peri_insert_s":peri_insert_s,
                                         "start_s_x":start_s_x,
                                         "start_s_y":start_s_y,
                                         "event1_r_object": event1_r_object,
                                         "event1_center_object": event1_center_object,
                                         "event1_vertices": event1_vertics,
                                         "dt": dt,
                                         "save_dir": save_dir
                                         }),

    "event2":  SubicularNeurons(params={"peri_square": peri_square, 
                                         "field_width": field_width,
                                         "wall_length": wall_height,
                                         "w_corridor":w_corridor,
                                         "l_corridor":l_corridor,
                                         "event2_vertices": event2_vertics,
                                         "field_left_r": field_left_r,
                                         "field_left_center": field_left_center,
                                         "x_field_left_end": x_field_left_end,
                                         "dt": dt,
                                         "save_dir": save_dir
                                         }),

    "oval": SubicularNeurons(params={
                                    "peri_length": oval_len,
                                    "field_width": field_width,
                                    "wall_length": wall_height,
                                    "peri_height":oval_hei,
                                    "save_dir": save_dir,
                                    "dt":dt
                                    }),

    "triangle": SubicularNeurons(params={
                                    "peri_length": peri_length,
                                    "field_width": field_width,
                                    "wall_length": wall_height,
                                    "save_dir": save_dir,
                                    "dt":dt
                                 }),

    "hexagon": SubicularNeurons(params={
                                    "peri_length": hex_edge,
                                    "field_width": field_width,
                                    "wall_length": wall_height,
                                    "save_dir": save_dir,
                                    "dt":dt
                                 })

                                                        

    }
    
    Env_name = Env_spereted
    agent_params = agent_params_sep2
    agent = Agent(Env_name, params=agent_params)


    geo_normal_vectors = normal_vector_types["seperated2walls"]
    color_normal_vectors = normal_vector_types["color_normal_vectors"]
    subiculum = subiculum_type["sep2"]
    firing_history_CC_amp = []
    firing_history_CC = []
    positions_history = []




    
    
    # The data needed for axis cell
    firing_history_AC = []
    velocity_history = []  # 新增：用于保存位置历史
    velocity_prev = np.nan
    positions_history_2d = []
    pos_prev_2d = agent.pos.copy()



    '''n_side = 10
    peri_length_sep = 0.3
    xs = np.linspace(0.09, peri_length_sep2, n_side)
    ys = np.linspace(0.09, peri_length_sep2, n_side)

    xx, yy = np.meshgrid(xs, ys)
    pos_grid = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (n_side^2, 2)'''



    
    PC_center = PlaceCells(
    agent,
    params={
        "n": 50,
        "description": "gaussian",
        "widths": 0.05,
        #"wall_geometry": "line_of_sight",
        "place_cell_centres": "uniform",
        "wall_geometry": "euclidean",
        "max_fr": 1,
        # "min_fr": 0.1,
        "color": "C1",
    },
    )

    place_cell_centres = PC_center.place_cell_centres

    for i in range(int(simtime / dt)):
        print(i)
        agent.update(dt=dt)
        pos = agent.pos
        positions_history.append(pos.copy())

        pos2d = agent.pos
        PC_center.update()

        _, corner_inds, _ ,corner_amp= subiculum.get_common_features(pos, geo_normal_vectors)
        fr_CC_amp = subiculum.compute_CC_fr(corner_inds, corner_amp, pos)
        fr_CC = subiculum.compute_CC_fr_without_amp(corner_inds, pos)
        firing_history_CC.append(fr_CC)
        firing_history_CC_amp.append(fr_CC_amp)

        
        if i >= 1:
            velocity_curr = pos2d - pos_prev_2d
            velocity_history.append(velocity_curr.copy())

            if not np.any(np.isnan(velocity_prev)):
                velocity_diff = velocity_curr - velocity_prev
                acceleration_inds = subiculum.detect_discontinuity_velocity(pos2d, velocity_diff)

                # compute（注意：如果 compute 期望 (1, N)，再加一维）
                fr_AC = subiculum.compute_AC_fr(acceleration_inds, pos2d)
                firing_history_AC.append(fr_AC)
                positions_history_2d.append(pos2d)

            velocity_prev = velocity_curr

        pos_prev_2d = pos2d


     
   
    cc_firing_history = np.array(firing_history_CC)
    cc_firing_history_2d = np.squeeze(cc_firing_history)  # (T, N_cells)
    np.save(os.path.join(save_dir, "cc_firing_history.npy"), cc_firing_history_2d)
    np.savetxt(os.path.join(save_dir, "cc_firing_history.csv"), cc_firing_history_2d, delimiter=",")


    bvc_firing_history = np.array(firing_history_CC_amp)
    bvc_firing_history_2d = np.squeeze(bvc_firing_history)  # (T, N_cells)
    np.save(os.path.join(save_dir, "cc_amp_firing_history.npy"), bvc_firing_history_2d)
    np.savetxt(os.path.join(save_dir, "cc_amp_firing_history.csv"), bvc_firing_history_2d, delimiter=",")


    np.save(os.path.join(save_dir, "positions_history.npy"), positions_history)
    np.savetxt(os.path.join(save_dir, "positions_history.csv"), positions_history, delimiter=",")


    firing_history_AC = [fr.reshape(1, -1) for fr in firing_history_AC]  # 每个变成 (1,600)
    firing_history_AC = np.vstack(firing_history_AC)  # 叠成 (T,600)

    np.save(os.path.join(save_dir, "ac_firing_history.npy"), firing_history_AC)
    np.savetxt(os.path.join(save_dir, "ac_firing_history.csv"), firing_history_AC, delimiter=",")
    np.save(os.path.join(save_dir, "positions_history_ac.npy"), positions_history_2d)
    np.savetxt(os.path.join(save_dir, "positions_history_ac.csv"), positions_history_2d, delimiter=",")
    np.save(os.path.join(save_dir, "velocity_history.npy"), velocity_history)
    np.savetxt(os.path.join(save_dir, "velocity_history.csv"), velocity_history, delimiter=",")
        
    PCs_history = pd.DataFrame(PC_center.history)
    place_cell_centres_par = pd.DataFrame(place_cell_centres)
    np.save(os.path.join(save_dir, "pc_firing_history.npy"), PCs_history)
    #np.save(os.path.join(save_dir, "pc_firing_history.npy"), np.array(PC_center.history, dtype=object))
    np.save(os.path.join(save_dir, "par_pc.npy"), place_cell_centres_par)
    np.savetxt(os.path.join(save_dir, "par_pc.csv"), place_cell_centres_par, delimiter=",")


    fig, ax = agent.plot_trajectory(color="black")
    

class SubicularNeurons:

    def __init__(self, params={}):
        for key, value in params.items():
            setattr(self, key, value)


        test_dis = [0]
        self.dx = 0.01#0.01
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
        max_tuning_dis_CC = 25  # 15cm,0.15m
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



    def compute_barrier_surface_vector(self,x_pos,y_pos,geo_vectors):

        def angle_in_range(vec, min_deg=30, max_deg=90):
            """判断向量 vec 是否在 [min_deg, max_deg] 范围内"""
            vec = np.asarray(vec).reshape(-1)
            angle_rad = np.arctan2(vec[1], vec[0])
            angle_deg = np.degrees(angle_rad)
            if angle_deg < 0:
                angle_deg += 360
            return min_deg <= angle_deg <= max_deg
        
        inserted_barrier1 = self.barrier1
        inserted_barrier2 = self.barrier2
        pos = [x_pos,y_pos]
        pos = np.asarray(pos, dtype=float).reshape(-1)

        x_start_barrier1 = inserted_barrier1[0][0]
        if x_pos < x_start_barrier1:
            wall_vector_barrier1 = geo_vectors['barrier1_left']
        else:
            wall_vector_barrier1 = geo_vectors['barrier1_right']

        x_barrier2_start = inserted_barrier2[0][0]
        y_barrier2_start = inserted_barrier2[0][1]
        x_barrier2_end = inserted_barrier2[1][0]
        y_barrier2_end = inserted_barrier2[1][1]
        k_2 = (y_barrier2_end - y_barrier2_start) / (x_barrier2_end - x_barrier2_start)
        y_k2 = y_barrier2_start + k_2*(x_pos - x_barrier2_start)
        if y_pos>y_k2 :
            wall_vector_barrier2 = geo_vectors['barrier2_left']
            wall_vector_intercept = wall_vector_barrier2
        else:
            wall_vector_barrier2 = geo_vectors['barrier2_right']
            wall_vector_intercept = wall_vector_barrier2

        '''vector_dot2pos = inserted_barrier1[0] - pos

        if angle_in_range(vector_dot2pos, 30, 90):
            wall_vector_intercept = geo_vectors['barrier2_left']
        else:
            wall_vector_intercept = geo_vectors['barrier2_right']'''


        return wall_vector_barrier1,wall_vector_barrier2,wall_vector_intercept
    def compute_encounter_surface_convex1(self,x,y,z,x0,y0,openfield_normal_vectors):
        
        peri_len = self.peri_length  # 宽度 = 40cm
        indent = self.indent


        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            if y >= peri_len:
                wall_vector = openfield_normal_vectors['edge6']
            elif y<=0:
                wall_vector = openfield_normal_vectors['edge0']
            elif x>=peri_len:
                wall_vector = openfield_normal_vectors['edge3']
            elif x<=0:
                wall_vector = openfield_normal_vectors['edge9']
            else:
                line1 = LineString([(x0,y0), (x,y)])
                if x>=peri_len-indent:
                    if y >=peri_len-indent:
                        line2 = LineString([(peri_len-indent,peri_len-indent), (peri_len,peri_len-indent)])
                        if line1.intersects(line2):
                            wall_vector = openfield_normal_vectors['edge4']
                        else:
                            wall_vector = openfield_normal_vectors['edge5']
                    else:
                        line2 = LineString([(peri_len-indent,indent), (peri_len,indent)])
                        if line1.intersects(line2):
                            wall_vector = openfield_normal_vectors['edge2']
                        else:
                            wall_vector = openfield_normal_vectors['edge1']
                else:
                    if y >=peri_len-indent:
                        line2 = LineString([(0,peri_len-indent), (indent,peri_len-indent)])
                        if line1.intersects(line2):
                            wall_vector = openfield_normal_vectors['edge8']
                        else:
                            wall_vector = openfield_normal_vectors['edge7']
                    else:
                        line2 = LineString([(indent,indent), (0,indent)])
                        if line1.intersects(line2):
                            wall_vector = openfield_normal_vectors['edge10']
                        else:
                            wall_vector = openfield_normal_vectors['edge11']

        return wall_vector
    
    
    def point_in_square(self,point, eps=0):
        peri_length = self.peri_length
        x,y = point
        return eps < x < peri_length - eps and eps < y < peri_length - eps
    
    def point_in_circle(self, point, tol=1e-12):
        x, y = point
        circle_center = np.array([0.0, 0.0])  # 圆心
        center_radius = self.circle_radius  # 半径

        # 计算到圆心的欧氏距离
        distance = np.sqrt((x - circle_center[0]) ** 2 + (y - circle_center[1]) ** 2)

        return distance <= center_radius + tol
    
    def point_in_suquare_object(self, point, eps=1e-12):

        def point_in_circle_generic(point, center, radius, tol=1e-12):
            x, y = point
            cx, cy = center
            dist = np.hypot(x - cx, y - cy)
            return dist <= radius + tol

        r_object = self.r_object
        center_object = self.center_object
  

        inside_test = 4 # Enconter nothing
        x,y = point
        if point_in_circle_generic(point, center_object, r_object):
            inside_test = 3 # Enconter the object
        if x<0 or x>self.peri_length or y<0 or y>self.peri_length:
            inside_test = 2 # Outside the whole setup, encouter the wall

        return inside_test


    def point_in_oval(self, point, tol=1e-12):

        x, y = point
        x_c, y_c = 0.0, 0.0  # 椭圆中心
        a = self.peri_length  # 半长轴
        b = self.peri_height  # 半短轴

        val = ((x - x_c) ** 2) / (a ** 2) + ((y - y_c) ** 2) / (b ** 2)
        return val < 1.0 + tol
    

    def point_in_object2(self, point):

        def point_in_circle_generic(point, center, radius, tol=1e-12):
            x, y = point
            cx, cy = center
            dist = np.hypot(x - cx, y - cy)
            return dist <= radius + tol

        r_big = self.r_big 
        r_small = self.r_small
        center_big = np.array(self.center_big)
        center_small = np.array(self.center_small)

        inside_test = 4 # inside the open_field
        x,y = point
        if point_in_circle_generic(point, center_big, r_big):
            inside_test = 2

        if point_in_circle_generic(point, center_small, r_small):
            inside_test = 3

        if x<0 or x>self.peri_length or y<0 or y>self.peri_height:
            inside_test = 5

        return inside_test
    
    def point_in_convex1(self, point, tol=1e-12):
        """
        使用 Path.contains_points 判断（含边界）
        """
     
        convex1_vertices = self.convex1_vertices
        path = Path(convex1_vertices)
        p = np.atleast_2d(point)
        inside = path.contains_points(p, radius=tol) | path.contains_points(p, radius=-tol)
        return bool(inside[0])
    

    def point_in_event1_square(self, point, tol=1e-12):

        peri_insert_s = 0.08
        start_s_x = 0.65
        start_s_y = 0.15

        x_min = start_s_x + tol
        x_max = start_s_x + peri_insert_s - tol
        y_min = start_s_y + tol
        y_max = start_s_y + peri_insert_s - tol
        x, y = point

        return x_min < x < x_max and y_min < y < y_max


    def point_in_event1_object(self, point, tol=1e-12):
        x, y = point
        circle_center = self.event1_center_object
        center_radius = self.event1_r_object
        distance = np.sqrt((x - circle_center[0]) ** 2 + (y - circle_center[1]) ** 2)

        return distance <= center_radius + tol


    def point_in_event1(self, point, tol=1e-12):
        """
        使用 Path.contains_points 判断（含边界）
        """

        event1_vertics = self.event1_vertices

        path = Path(event1_vertics)
        p = np.atleast_2d(point)
        inside = path.contains_points(p, radius=tol) | path.contains_points(p, radius=-tol)

        if bool(inside[0]):
            if self.point_in_event1_square(point):
                return 2   # Attack the square vector
            elif self.point_in_event1_object(point):
                return 3   # Attack the circle vector
            else:
                return 4  # No Attack

        return 5 # Attack the perimeter
    
    def point_in_event2(self, point, tol=1e-12):
        """
        使用 Path.contains_points 判断（含边界）
        """

        event1_vertics = self.event2_vertices

        path = Path(event1_vertics)
        p = np.atleast_2d(point)
        inside = path.contains_points(p, radius=tol) | path.contains_points(p, radius=-tol)

        if bool(inside[0]):

            return 4  # No Attack

        return 5 # Attack the perimeter


    def point_in_hexagon(self, point, tol=1e-12):
        """
        使用 Path.contains_points 判断（含边界）
        """
        hex_edge = self.peri_length
        hex_height = 2 * np.sin(np.pi / 3) * hex_edge
        hexagon_vertices = [
        [0.5 * hex_edge, 0],
        [1.5*hex_edge, 0],
        [2*hex_edge, 0.5*hex_height],
        [1.5*hex_edge, hex_height],
        [0.5*hex_edge, hex_height],
        [0, 0.5*hex_height]
        ]
        path = Path(hexagon_vertices)
        p = np.atleast_2d(point)
        inside = path.contains_points(p, radius=tol) | path.contains_points(p, radius=-tol)

        return bool(inside[0])
    
    def compute_encounter_surface_hexagon(self,x,y,z,openfield_normal_vectors):
        
        hex_edge = self.peri_length
        hex_height = 2 * np.sin(np.pi / 3) * hex_edge

        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            if y >= hex_height*0.5:
                if x<0.5*hex_edge:
                    wall_vector = openfield_normal_vectors['edge4']
                elif x>1.5*hex_edge:
                    wall_vector = openfield_normal_vectors['edge2']
                else:
                    wall_vector = openfield_normal_vectors['edge3']
            else:
                if x<0.5*hex_edge:
                    wall_vector = openfield_normal_vectors['edge5']
                elif x>1.5*hex_edge:
                    wall_vector = openfield_normal_vectors['edge1']
                else:
                    wall_vector = openfield_normal_vectors['edge0']
       
        return wall_vector



    def compute_encounter_surface_square(self, x, y, z, openfield_normal_vectors):

        peri_length = self.peri_length

        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            if y >= peri_length:
                wall_vector = openfield_normal_vectors['north']
            elif y <= 0 :
                wall_vector = openfield_normal_vectors['south']
            elif x >= peri_length :
                wall_vector = openfield_normal_vectors['east']
            elif x <= 0 :
                wall_vector = openfield_normal_vectors['west']

        return wall_vector
    
    def compute_encounter_surface_rectangle(self, x, y, z, openfield_normal_vectors):

        peri_length = self.peri_length
        peri_height = self.peri_height

        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            if y >= peri_height:
                wall_vector = openfield_normal_vectors['north']
            elif y <= 0 :
                wall_vector = openfield_normal_vectors['south']
            elif x >= peri_length :
                wall_vector = openfield_normal_vectors['east']
            elif x <= 0 :
                wall_vector = openfield_normal_vectors['west']

        return wall_vector
    
    def point_in_oval(self, point, tol=1e-12):

        x, y = point
        x_c, y_c = 0.0, 0.0  # 椭圆中心
        a = self.peri_length  # 半长轴
        b = self.peri_height  # 半短轴

        val = ((x - x_c) ** 2) / (a ** 2) + ((y - y_c) ** 2) / (b ** 2)
        return val < 1.0 + tol
    
    def compute_encounter_surface_oval(self, x, y, z, openfield_normal_vectors):
        def ellipse_y(x, y, a, b):
            if abs(x) > a:
                x = a
            val = 1 - (x ** 2) / (a ** 2)
            if y > 0:
                y_1 = b * np.sqrt(val)
            else:
                y_1 = -b * np.sqrt(val)
            return y_1

        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            a = self.peri_length
            b = self.peri_height
            y_1 = ellipse_y(x, y, a, b)

            nx = x / (a ** 2)
            ny = y_1 / (b ** 2)
            norm = np.sqrt(nx ** 2 + ny ** 2)
            if norm < 1e-12:
                return np.array([0.0, 0.0])
            n2d_unit = np.array([nx, ny]) / norm
            wall_vector = np.array([n2d_unit[0], n2d_unit[1], 0.0], dtype=float)

        return wall_vector
    
    def compute_encounter_surface_insterted(self, p, sample_point, openfield_normal_vectors):

        peri_length = self.peri_length

        x, y =  sample_point
        x_pos, y_pos = p


        if y_pos > peri_length/2 and y < peri_length/2:
            hit_barrier = transform_intersect(self.inserted_barrier, p, sample_point)
            if hit_barrier:
                wall_vector = openfield_normal_vectors['barrier_north']
                wall_hit = True
            else:
                wall_hit = False
                wall_vector = openfield_normal_vectors['none']
                

        elif y_pos < peri_length/2 and y > peri_length/2:
            hit_barrier = transform_intersect(self.inserted_barrier, p, sample_point)
            if hit_barrier:
                wall_vector = openfield_normal_vectors['barrier_south']
                wall_hit = True
            else:
                wall_hit = False
                wall_vector = openfield_normal_vectors['none']

        else:
            wall_hit = False
            wall_vector = openfield_normal_vectors['none']


        return wall_vector, wall_hit

    def compute_encounter_surface_circle(self, x, y, z, openfield_normal_vectors):
        x_center,y_center = self.circle_center
        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            # 指向圆心的向量（从点指向圆心）
            vector1 = np.array([x_center - x, y_center - y, 0.0], dtype=float)
            norm = np.linalg.norm(vector1)
            if norm > 1e-12:
                wall_vector = vector1 / norm
            else:
                wall_vector = openfield_normal_vectors['none']

        return wall_vector
    
    def compute_encounter_surface_object(self, x, y, z, test_inside, openfield_normal_vectors):

        center_object = self.center_object

        eps = 0
        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            if test_inside == 2: # Enconter the periphry of the setup
                wall_vector = self.compute_encounter_surface_square(x, y, z, eps, openfield_normal_vectors)
                

            if test_inside == 3: # Encounter the object

                vector1 = -np.array([center_object[0] - x, center_object[1] - y, 0.0], dtype=float)
                norm = np.linalg.norm(vector1)       
                wall_vector = vector1 / norm          


        return wall_vector
    
    def compute_encounter_surface_seperated(self,p, sample_point, geo_vectors,vector_b1,vector_b2,vector_inter):

        def transform_intersect(inserted_line, x_1, x_2):
            p1, p2 = inserted_line
            q1, q2 = x_1, x_2

            def cross(p, q, r):
                """Cross product (pq × pr)"""
                return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

            return (cross(p1, p2, q1) * cross(p1, p2, q2) <= 0 and
                    cross(q1, q2, p1) * cross(q1, q2, p2) <= 0)

        inserted_barrier1 = self.barrier1
        inserted_barrier2 = self.barrier2
        wall_vector = geo_vectors['none']
        geo_done = False
        
        hit_barrier_c1 = transform_intersect(inserted_barrier1, p, sample_point)
        hit_barrier_c2 = transform_intersect(inserted_barrier2, p, sample_point)

        if hit_barrier_c2 and hit_barrier_c1:
            wall_vector = vector_inter
            geo_done = True
         
        else:
            if hit_barrier_c2:
                wall_vector = vector_b2
                geo_done = True
            if hit_barrier_c1:
                wall_vector = vector_b1
                geo_done = True
        
        return wall_vector, geo_done

    def compute_encounter_surface_sep2(self,p, sample_point, geo_vectors,vector_b1,vector_b2):
           
        def transform_intersect_sep(inserted_line, x_1, x_2):
            p1, p2 = inserted_line
            q1, q2 = x_1, x_2
            line1 = LineString([p1, p2])
            line2 = LineString([q1, q2])           
            return line1.intersects(line2)

        inserted_barrier1 = self.barrier1
        inserted_barrier2 = self.barrier2
        wall_vector = geo_vectors['none']
        geo_done = False
        
        hit_barrier_c1 = transform_intersect_sep(inserted_barrier1, p, sample_point)
        hit_barrier_c2 = transform_intersect_sep(inserted_barrier2, p, sample_point)

        if hit_barrier_c2 and hit_barrier_c1:
            return wall_vector, geo_done    
        else:
            if hit_barrier_c2:
                wall_vector = vector_b2
                geo_done = True
            if hit_barrier_c1:
                wall_vector = vector_b1
                geo_done = True
        
        return wall_vector, geo_done

    def compute_encounter_surface_oval(self, x, y, z, openfield_normal_vectors):
        def ellipse_y(x, y, a, b):
            if abs(x) > a:
                x = a
            val = 1 - (x ** 2) / (a ** 2)
            if y > 0:
                y_1 = b * np.sqrt(val)
            else:
                y_1 = -b * np.sqrt(val)
            return y_1

        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            a = self.peri_length
            b = self.peri_height
            y_1 = ellipse_y(x, y, a, b)

            nx = x / (a ** 2)
            ny = y_1 / (b ** 2)
            norm = np.sqrt(nx ** 2 + ny ** 2)
            if norm < 1e-12:
                return np.array([0.0, 0.0])
            n2d_unit = np.array([nx, ny]) / norm
            wall_vector = np.array([n2d_unit[0], n2d_unit[1], 0.0], dtype=float)

        return wall_vector
    
    def compute_encounter_surface_object2(self, x, y, z, test_inside, openfield_normal_vectors):


        center_big = self.center_big
        center_small = self.center_small


        eps = 0
        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            if test_inside == 5:
                wall_vector = self.compute_encounter_surface_rectangle(x, y, z, openfield_normal_vectors)
            elif test_inside == 3: # encounter small object

                vector1 = -np.array([center_small[0] - x, center_small[1] - y, 0.0], dtype=float)
                norm = np.linalg.norm(vector1)
                if norm > 1e-12:
                    wall_vector = vector1 / norm
                else:
                    wall_vector = np.array([0.0, 0.0, 0.0], dtype=float)
            else: # 2 encounter small object
                vector1 = -np.array([center_big[0] - x, center_big[1] - y, 0.0], dtype=float)
                norm = np.linalg.norm(vector1)
                if norm > 1e-12:
                    wall_vector = vector1 / norm
                else:
                    wall_vector = np.array([0.0, 0.0, 0.0], dtype=float)

        return wall_vector
    

    def compute_encounter_surface_event1_object(self, x, y, z, openfield_normal_vectors):
            x_center,y_center = self.event1_center_object
            if z == 0:
                wall_vector = openfield_normal_vectors['floor']
            else:
                # 指向圆心的向量（从点指向圆心）
                vector1 = np.array([x_center - x, y_center - y, 0.0], dtype=float)
                norm = np.linalg.norm(vector1)
                if norm > 1e-12:
                    wall_vector = vector1 / norm
                else:
                    wall_vector = openfield_normal_vectors['none']

            return wall_vector

    def compute_encounter_surface_event1_square(self, x, y, z, openfield_normal_vectors):
            peri_insert_s = self.peri_insert_s
            start_s_x = self.start_s_x
            start_s_y = self.start_s_y

            center_square_x = start_s_x + 0.5*peri_insert_s
            center_square_y = start_s_y + 0.5*peri_insert_s
            if z == 0:
                wall_vector = openfield_normal_vectors['floor']
            else:
                vector1 = np.array([x-center_square_x, y-center_square_y], dtype=float)
                dx, dy = vector1
                angle = np.degrees(np.arctan2(dy, dx))   # arctan2返回[-180,180]
                angle = (angle + 360) % 360              # 转换到[0,360)

                # 根据角度判断方向
                if (angle >= 315 or angle < 45):
                    wall_vector = openfield_normal_vectors['square_E']
                elif 45 <= angle < 135:
                    wall_vector = openfield_normal_vectors['square_N']
                elif 135 <= angle < 225:
                    wall_vector = openfield_normal_vectors['square_W']
                else:    
                    wall_vector = openfield_normal_vectors['square_S']

            return wall_vector


    def compute_encounter_surface_event1_walls(self,x_last, x, y, z, openfield_normal_vectors):
            
            peri_square = self.peri_square
            w_corridor = self.w_corridor 
            l_corridor = self.l_corridor 

            if z == 0:
                wall_vector = openfield_normal_vectors['floor']
            else:
                if x_last < peri_square:
                    
                    if y >= peri_square:
                        wall_vector = openfield_normal_vectors['north']
                    elif y <= 0 :
                        wall_vector = openfield_normal_vectors['south']
                    elif x >= peri_square :
                        wall_vector = openfield_normal_vectors['east']
                    elif x <= 0 :
                        wall_vector = openfield_normal_vectors['west']

                
                elif x_last > peri_square + l_corridor:
                    if y >= peri_square:
                        wall_vector = openfield_normal_vectors['north']
                    elif y <= 0 :
                        wall_vector = openfield_normal_vectors['south']
                    elif x >= peri_square + 2*l_corridor :
                        wall_vector = openfield_normal_vectors['east']
                    elif x <= peri_square + l_corridor:
                        wall_vector = openfield_normal_vectors['west']           
                else:

                    if y >= 0.5*peri_square+0.5*w_corridor:
                        wall_vector = openfield_normal_vectors['north']
                    else:
                        wall_vector = openfield_normal_vectors['south']


            return wall_vector
    
    def compute_encounter_event2_left_field(self, x, y, z, openfield_normal_vectors):
        x_center,y_center = self.field_left_center
        if z == 0:
            wall_vector = openfield_normal_vectors['floor']
        else:
            # 指向圆心的向量（从点指向圆心）
            vector1 = np.array([x_center - x, y_center - y, 0.0], dtype=float)
            norm = np.linalg.norm(vector1)
            if norm > 1e-12:
                wall_vector = vector1 / norm
            else:
                wall_vector = openfield_normal_vectors['none']

        return wall_vector
    

    def compute_encounter_surface_event2_walls(self,x_last, x, y, z, openfield_normal_vectors):
            
            peri_square = self.peri_square
            w_corridor = self.w_corridor 
            l_corridor = self.l_corridor
            x_field_left_end = self.x_field_left_end

            if z == 0:
                wall_vector = openfield_normal_vectors['floor']
            else:
                if x_last < x_field_left_end:
                    wall_vector = self.compute_encounter_event2_left_field( x, y, z, openfield_normal_vectors)
                
                elif x_last > x_field_left_end + l_corridor:
                    if y >= peri_square:
                        wall_vector = openfield_normal_vectors['north']
                    elif y <= 0 :
                        wall_vector = openfield_normal_vectors['south']
                    elif x >= peri_square + x_field_left_end + l_corridor :
                        wall_vector = openfield_normal_vectors['east']
                    elif x <= x_field_left_end  + l_corridor:
                        wall_vector = openfield_normal_vectors['west']           
                else:

                    if y >= 0.5*peri_square+0.5*w_corridor:
                        wall_vector = openfield_normal_vectors['north']
                    else:
                        wall_vector = openfield_normal_vectors['south']


            return wall_vector




    def compute_encounter_surface_event1(self, x_last,x, y, z, test_inside, openfield_normal_vectors):

            if z == 0:
                wall_vector = openfield_normal_vectors['floor']
            else:
                if test_inside == 5:
                    wall_vector = self.compute_encounter_surface_event1_walls(x_last,x, y, z, openfield_normal_vectors)
                elif test_inside == 3: # encounter small object 
                    wall_vector = self.compute_encounter_surface_event1_object( x, y, z, openfield_normal_vectors)
                    
                else: # 2 encounter small object
                    wall_vector = self.compute_encounter_surface_event1_square( x, y, z, openfield_normal_vectors)

            return wall_vector
    

    def compute_encounter_surface_event2(self, x_last,x, y, z, test_inside, openfield_normal_vectors):

            if z == 0:
                wall_vector = openfield_normal_vectors['floor']
            else:
                if test_inside == 5:
                    wall_vector = self.compute_encounter_surface_event2_walls(x_last,x, y, z, openfield_normal_vectors)
                elif test_inside == 3: # encounter small object 
                    wall_vector = self.compute_encounter_surface_event1_object( x, y, z, openfield_normal_vectors)
                    
                else: # 2 encounter small object
                    wall_vector = self.compute_encounter_surface_event1_square( x, y, z, openfield_normal_vectors)

            return wall_vector
    
    def compute_encounter_surface_triangle(self,x,y,z,env_normal_vectors):
        
        peri_length = self.peri_length
        tri_height = np.sqrt(3)/2 *  peri_length

        if z == 0:
            wall_vector = env_normal_vectors['floor']
        else:
            if y >= tri_height:
                wall_vector = env_normal_vectors['top']
            else:
                if x <= peri_length*0.5:
                    wall_vector = env_normal_vectors['left']
                else:
                    wall_vector = env_normal_vectors['right']

        return wall_vector
    
    def point_in_triangle(self,point, tol=1e-12):
        x, y = point
        peri_triangle = self.peri_length
        tri_height = np.sqrt(3)/2 * peri_triangle
        A,B,C = [
            (0.5 * peri_triangle, 0),
            (peri_triangle, tri_height),
            (0, tri_height)
        ]

        def cross(p1, p2, p3):
            # 计算 (p2 - p1) × (p3 - p1) 的 z 分量
            return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

        c1 = cross(A, B, (x, y))
        c2 = cross(B, C, (x, y))
        c3 = cross(C, A, (x, y))

        # 判断是否同号（允许0，在边上算inside）
        return (c1 >= -tol and c2 >= -tol and c3 >= -tol) or \
            (c1 <= tol and c2 <= tol and c3 <= tol)




    def detect_discontinuity_border(self, pos, length_border_idx, feature_matrix):

        N_pos = pos.shape[0]
        N_test_v = self.n_test_angles_v
        N_test_h = self.n_test_angles_h
        border_inds = -np.ones((N_pos, N_test_h), dtype=np.int32)

        for p_idx, p in enumerate(pos):
            for a_idx in range(N_test_h):
                all_d_idx = 100000000 * np.ones(N_test_v, dtype=np.int32)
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

                    # 把 0 替换成 nan
                    prev_vec = zero_vec_to_nan(prev_vec)

                    next_vec = zero_vec_to_nan(next_vec)
                    curr_vec = zero_vec_to_nan(curr_vec)
                    test_discontinuity = check_discontinuity(prev_vec, next_vec, curr_vec)
            
                    
                    if test_discontinuity ==2 : # Left limit does not equal right limit
                        
                        all_d_idx[a_idx_v] = curr_d_idx

                if np.any(all_d_idx < 100000000):
                    min_idx = np.argmin(all_d_idx)

                    border_inds[p_idx, a_idx] = all_d_idx[min_idx] # For bowl it is different

        return border_inds
    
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
    
    def detect_discontinuity_corner_sep2(self, pos, length_border_idx, feature_matrix,geo_vectors):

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

                    # 把 0 替换成 nan
                    prev_vec1 = zero_vec_to_nan(prev_vec)
                    next_vec1 = zero_vec_to_nan(next_vec)
                    curr_vec1 = zero_vec_to_nan(curr_vec)
                    test_discontinuity = check_discontinuity_sep2(prev_vec1, next_vec1, curr_vec1,geo_vectors)

                    if test_discontinuity ==2 : # Corner is compised
                        pos1 = np.asarray(pos).reshape(-1)
                        all_d_idx[a_idx] = curr_d_idx
                        fr_amp = compute_amp_cc(prev_vec.squeeze(), next_vec.squeeze())
                        #print(prev_vec.squeeze(), next_vec.squeeze())
                        fr_convexity = cross_with_direction(prev_vec.squeeze(), next_vec.squeeze())
                        all_amp[a_idx] = fr_amp*fr_convexity 
                      

                if np.any(all_d_idx < 100000000):
                    min_idx = np.argmin(all_d_idx)

                    d_idx = int(all_d_idx[min_idx])           # 你要存到 inds 的索引
                    amp   = float(all_amp[min_idx])           # 对应幅值，可以为正也可以为负
                    # 计算对向(+180°)的索引：半圈偏移并取模
                    half_turn = N_test_v_corner // 2          # 一般是 90
                    opp_idx = (a_idx_v + half_turn) % N_test_v_corner
                
                    if amp>0:
                        corner_inds_360[p_idx, a_idx_v] = d_idx
                        corner_amp_360[p_idx, a_idx_v]  = amp
                    else:
                        corner_inds_360[p_idx, opp_idx] = d_idx
                        corner_amp_360[p_idx, opp_idx]  = -amp  # 或者用 abs(amp)

        return corner_inds_360, corner_amp_360


    def get_common_features(self, pos, geo_vectors, color_vectors=None):

        pos = np.array([pos])
        N_pos = pos.shape[0]
        N_test_h = self.n_test_angles_h
        N_test_v = self.n_test_angles_v
        N_test_d = self.n_test_distances
        eps = 0.00001
        
        geo_features = np.zeros((N_pos, N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)  
        geo_length = np.zeros((N_pos, N_test_v, N_test_h, 1), dtype=np.int32)

        color_features = np.zeros((N_pos, N_test_v, N_test_h, N_test_d, 3), dtype=np.float32)
        color_length = np.zeros((N_pos, N_test_v, N_test_h, 1), dtype=np.int32)

        has_color = color_vectors is not None

        for p_idx, p in enumerate(pos):
            x_last, y_last = p

            if hasattr(self, "barrier1") and self.barrier1 is not None:
                wall_vector_b1, wall_vector_b2, _ = self.compute_barrier_surface_vector(x_last, y_last, geo_vectors)
            for a_idx_h, angle_h in enumerate(self.test_angles_h):
                for a_idx_v, angle_v in enumerate(self.test_angles_v):

                    geo_done = False
                    color_done = not has_color 

                    for d_idx, dis in enumerate(self.test_dis[1:], start=1):
                        z = dis * np.tan(angle_v)
                        dx = dis * np.cos(angle_h)* np.cos(angle_v)
                        dy = dis * np.sin(angle_h)* np.cos(angle_v)
                        sample_point = p + np.array([dx, dy])
                        x, y = sample_point

                        if z > self.wall_length or z < 0: # In the inserted barrier/object case, the barrier is as tall as the walls.
                            break

                        inside = self.point_in_square(sample_point)
                        
                        # ---------- geo_features ----------
                        if not geo_done:
                            if inside==True or inside==4: 
                            # The true one is for the open-field and inserted line, 
                            # the 4 case for the openfield with object/2objects/event1
                                if z == 0:
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = geo_vectors['floor']
                                else:
                                    if hasattr(self, "barrier1") and self.barrier1 is not None:  
                                        wall_vector, geo_done = self.compute_encounter_surface_sep2(p, sample_point, geo_vectors, wall_vector_b1, wall_vector_b2)
                                        geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = wall_vector 
      
                            else:
                                if hasattr(self, "center_object") and self.center_object is not None:                 
                                    wall_vector = self.compute_encounter_surface_object(x, y, z, inside, geo_vectors)
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = wall_vector
                                    geo_done = True
                                elif hasattr(self, "center_big") and self.center_big is not None: 
                                    wall_vector = self.compute_encounter_surface_object2(x, y, z, inside, geo_vectors)
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = wall_vector
                                    geo_done = True 
                                elif hasattr(self, "convex1_vertices") and self.convex1_vertices is not None: 
                                    wall_vector = self.compute_encounter_surface_convex1(x, y, z, x_last, y_last, geo_vectors)
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = wall_vector
                                    geo_done = True
                                elif hasattr(self, "event1_vertices") and self.event1_vertices is not None: 
                                    wall_vector = self.compute_encounter_surface_event1(x_last, x, y, z, inside,geo_vectors)
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = wall_vector
                                    geo_done = True
                                elif hasattr(self, "event2_vertices") and self.event2_vertices is not None: 
                                    wall_vector = self.compute_encounter_surface_event2(x_last, x, y, z, inside,geo_vectors)
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = wall_vector
                                    geo_done = True
                                else:
                                    wall_vector = self.compute_encounter_surface_square(x, y, z, geo_vectors)
                                    geo_features[p_idx, a_idx_v, a_idx_h, d_idx] = wall_vector
                                    geo_done = True

                        # ---------- color_features ----------
                        if not color_done:
                            if z == 0:
                                if inside:
                                    p_last = [x_last,y_last]
                                    hit_barrier_c = transform_intersect(self.inserted_barrier_color, p_last, sample_point)
                                    color_features[p_idx, a_idx_v, a_idx_h, d_idx] = (
                                        color_vectors['white'] if hit_barrier_c else color_vectors['gray']
                                    )
                                else:
                                    color_features[p_idx, a_idx_v, a_idx_h, d_idx] = color_vectors['gray']
                                    color_done = True
                            else:
                                if not inside:
                                    color_features[p_idx, a_idx_v, a_idx_h, d_idx] = color_vectors['gray']
                                    color_done = True

                        if geo_done and color_done:
                            break

                        x_last, y_last = sample_point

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

        #geo_border_inds = self.detect_discontinuity_border(pos, geo_length, geo_features)
        geo_border_inds = []
        #geo_corner_inds,_ = self.detect_discontinuity_corner(pos, geo_length, geo_features)
        geo_corner_inds,geo_corner_amp = self.detect_discontinuity_corner_sep2(pos, geo_length, geo_features, geo_vectors)

        if has_color: 
            color_border_inds = self.detect_discontinuity_border(pos, color_length, color_features)
        else:
            color_border_inds = None

        return geo_border_inds, geo_corner_inds, color_border_inds,geo_corner_amp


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
        firingrate = g.sum(axis=-1)  # (N_cell, N_pos)
        firingrate = firingrate / np.expand_dims(cell_fr_norm, axis=-1)
        firingrate = (
                firingrate * (self.max_fr_CC - self.min_fr_CC ) + self.min_fr_CC
        )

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





































