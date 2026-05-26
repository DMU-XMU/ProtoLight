# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2024 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import numpy as np
from config import Config
from feature.traffic_utils import *
from collections import namedtuple

SampleData = namedtuple('SampleData', ('obs', 'next_obs', 'act', 'rew', 'ret', 'done'))
ObsData = namedtuple('ObsData', ('feature'))
ActData = namedtuple('ActData', ('junction_id', 'phase_index', 'duration'))



def draw_discrete_map(raw_obs, traffic_handler, env_info=None):
    frame_state = raw_obs[1].framestate

    # Parse frame_state
    # 解析 frame_state
    frame_no, frame_time, vehicles = frame_state.frame_no, frame_state.frame_time, frame_state.vehicles

    # Divide the lane into several grids along the lane direction and the vehicle driving direction
    # 沿车道方向和车辆行驶方向将车道划分为数个栅格
    speed_dict = {}
    position_dict = {}
    for junction_id in traffic_handler.traffic_info.junction_dict.keys():
        speed_dict[junction_id] = np.zeros((Config.GRID_WIDTH, Config.GRID_NUM))
        position_dict[junction_id] = np.zeros((Config.GRID_WIDTH, Config.GRID_NUM))

    # The default value of junction_id in a single intersection scenario is 0
    # 单交叉口场景junction_id默认为0
    junction_id = 0

    # Initialize state-related variables to prevent errors when there are no vehicles in the traffic scenario
    # 初始化状态相关变量, 防止交通场景内车辆为空时报错
    position = list(position_dict[junction_id].astype(int).flatten())
    speed = list(speed_dict[junction_id].flatten())

    for vehicle in vehicles:
        # Only count vehicles on the enter lane
        # 仅统计位于进口车道上的车辆信息
        if vehicle.on_enter_lane():
            # Convert the vehicle x,y coordinates to grid coordinates. Here,
            # get_lane_code maps the lane number to integers 0-13, corresponding to 14 import lanes
            # 将车辆x,y坐标转化为栅格坐标, 此处get_lane_code将车道编号映射至整数0-13, 对应14条进口车道
            x_pos = get_lane_code(vehicle)
            if x_pos == 8:
                continue
            if x_pos > 8:
                x_pos -= 1
            y_pos = int((vehicle.position_in_lane / 1000) // Config.GRID_LENGTH)

            if y_pos >= Config.GRID_NUM:
                continue

            speed_dict[0][x_pos, y_pos] = float(
                vehicle.speed / vehicle.v_max
            )
            position_dict[0][x_pos, y_pos] = 1
        else:
            continue

    position = list(position_dict[junction_id].astype(int).flatten())
    speed = list(speed_dict[junction_id].flatten())

    return position, speed

def observation_process(raw_obs, traffic_handler, env_info=None, signal_change_flag=None, prev_obs=None):
    """
    This function is an important function for feature processing, mainly responsible for:
        - Parsing raw data from proto data
        - Calculating features through raw data to obtain multiple feature vectors
        - Concatenation of features
        - Labeling of legal actions

    Args:
        - raw_obs: Raw feature data sent by battlesrv

    Returns:
        - ObsData: A variable containing observation and sub_action_mask
    """
    """
        该函数是特征处理的重要函数, 主要负责：
            - 从 proto 数据中解析原始数据
            - 通过原始数据计算特征, 得到多个特征向量
            - 特征的拼接
            - 合法动作的标注

        参数：
            - raw_obs: battlesrv 发送的原始特征数据

        返回：
            - ObsData: 包含 observation 与 sub_action_mask 的变量
    """
    observation, sub_action_mask = (
        [],
        [[]],
    )

    frame_state = raw_obs[1].framestate

    # Parse frame_state
    # 解析 frame_state
    frame_no, frame_time, vehicles = frame_state.frame_no, frame_state.frame_time, frame_state.vehicles

    # Divide the lane into several grids along the lane direction and the vehicle driving direction
    # 沿车道方向和车辆行驶方向将车道划分为数个栅格
    speed_dict = {}
    position_dict = {}
    for junction_id in traffic_handler.traffic_info.junction_dict.keys():
        speed_dict[junction_id] = np.zeros((Config.GRID_WIDTH, Config.GRID_NUM))
        position_dict[junction_id] = np.zeros((Config.GRID_WIDTH, Config.GRID_NUM))

    # The default value of junction_id in a single intersection scenario is 0
    # 单交叉口场景junction_id默认为0
    junction_id = 0

    # Initialize state-related variables to prevent errors when there are no vehicles in the traffic scenario
    # 初始化状态相关变量, 防止交通场景内车辆为空时报错
    position = list(position_dict[junction_id].astype(int).flatten())
    speed = list(speed_dict[junction_id].flatten())

    for vehicle in vehicles:
        # Only count vehicles on the enter lane
        # 仅统计位于进口车道上的车辆信息
        if vehicle.on_enter_lane():
            # Convert the vehicle x,y coordinates to grid coordinates. Here,
            # get_lane_code maps the lane number to integers 0-13, corresponding to 14 import lanes
            # 将车辆x,y坐标转化为栅格坐标, 此处get_lane_code将车道编号映射至整数0-13, 对应14条进口车道
            x_pos = get_lane_code(vehicle)
            if x_pos == 8:
                continue
            if x_pos > 8:
                x_pos -= 1
            y_pos = int((vehicle.position_in_lane / 1000) // Config.GRID_LENGTH)

            if y_pos >= Config.GRID_NUM:
                continue

            speed_dict[0][x_pos, y_pos] = float(
                vehicle.speed / vehicle.v_max
            )
            position_dict[0][x_pos, y_pos] = 1
        else:
            continue
    temp = position_dict[junction_id].copy()
    position_dict[junction_id][3:6, :], position_dict[junction_id][6, :], position_dict[junction_id][7:9, :], position_dict[junction_id][9, :], position_dict[junction_id][10, :], position_dict[junction_id][11, :], position_dict[junction_id][12, :] = temp[7:10, :], temp[11, :], temp[4:6, :], temp[3, :], temp[10, :], temp[12, :], temp[6, :]
    temp = speed_dict[junction_id].copy()
    speed_dict[junction_id][3:6, :], speed_dict[junction_id][6, :], speed_dict[junction_id][7:9, :], speed_dict[junction_id][9, :], speed_dict[junction_id][10, :], speed_dict[junction_id][11, :], speed_dict[junction_id][12, :] = temp[7:10, :], temp[11, :], temp[4:6, :], temp[3, :], temp[10, :], temp[12, :], temp[6, :]
    position = list(position_dict[junction_id].astype(int).flatten())
    speed = list(speed_dict[junction_id].flatten())

    v_num_in_lane = traffic_handler.traffic_info.lane_v_num
    # Integrate all state quantities into the observation
    # 将所有状态量整合在observation中
    observation = (position + speed 
    #prev_position + prev_speed 
    #[signal_change_flag]
    )
    # + lane_waiting_v_num #+ [current_queue_length, old_queue_length] #+ [current_waiting_time, old_waiting_time]

    return ObsData(feature=observation)

def press_light_observation_process(raw_obs, traffic_handler, env_info=None, signal_change_flag=None, prev_obs=None, phase=None):
    v_num_in_lane = traffic_handler.traffic_info.lane_v_num
    input_lane = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25]
    output_lane = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 26, 27]
    v_num_input = [v_num_in_lane[lane] if lane in v_num_in_lane else 0 for lane in input_lane]
    v_num_output = [v_num_in_lane[lane] if lane in v_num_in_lane else 0 for lane in output_lane]
    one_hot_phase = [0, 0, 0, 0]
    one_hot_phase[phase] = 1
    observation = (v_num_input + v_num_output + one_hot_phase)
    return ObsData(feature=observation)

def amppo_observation_process(raw_obs, traffic_handler, env_info=None, signal_change_flag=None, prev_obs=None, phase=None):
    position, speed = draw_discrete_map(raw_obs, traffic_handler, env_info)
    one_hot_phase = [0, 0, 0, 0]
    one_hot_phase[phase] = 1
    observation = (position + speed + one_hot_phase)
    return ObsData(feature=observation)    


def press_light_reward_shaping(raw_obs, traffic_handler, env_info=None, signal_change_flag=None, prev_obs=None):
    v_num_in_lane = traffic_handler.traffic_info.lane_v_num
    input_lane = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25]
    output_lane = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 26, 27]
    v_num_input = sum([v_num_in_lane[lane] if lane in v_num_in_lane else 0 for lane in input_lane])
    v_num_output = sum([v_num_in_lane[lane] if lane in v_num_in_lane else 0 for lane in output_lane])
    pressure = abs(v_num_input - v_num_output)
    max_pressure = 100
    phase_reward =  - np.clip(pressure / max_pressure, -1, 1)
    duration_reward = phase_reward
    return phase_reward, duration_reward

def action_process(act_data):
    junction_id = act_data.junction_id
    phase_index = act_data.phase_index
    duration = (act_data.duration + Config.MIN_DURATION) * 1000
    return [junction_id, phase_index, duration]


_lambda = Config.LAMBDA

def sample_process(list_game_data):        
    # r_data = np.array(list_game_data).squeeze()
    r_data = list_game_data
    n_step = Config.N_STEP

    sample_datas = []
    if n_step == 1:
        for data in r_data:

            sample_data = SampleData(
                obs=data.obs,
                next_obs=data.next_obs,
                act=data.act,
                rew=data.rew,
                ret=data.ret,
                done=data.done,
            )
            # Convert time to align with the training data format
            # 转换时间与训练数据格式对齐
            sample_data.act[2] = int(sample_data.act[2] / 1000)

            sample_datas.append(sample_data)

        return sample_datas



def reward_shaping(raw_obs, traffic_handler, env_info=None, signal_change_flag=None, prev_obs=None):
    """
    This function is an important function for reward processing, mainly responsible for:
        - Unpacking data, obtaining the data required for reward calculation from raw_obs
        - Reward calculation, calculating rewards based on the unpacked data
        - Reward concatenation, concatenating all rewards into a list

    Parameters:
        - raw_obs: The original feature data sent by battlesrv
        - phase: The previous phase number predicted and executed
        - duration: The duration of the previous phase predicted and executed

    Returns:
        - phase reward: The reward corresponding to the action of the phase number
        - duration reward: The reward corresponding to the action of the phase duration
    """
    """
    该函数是奖励处理的重要函数, 主要负责：
        - 数据解包, 从 raw_obs 获取计算奖励所需要的数据
        - 奖励计算, 根据解包的数据计算奖励
        - 奖励拼接, 将所有的奖励拼接成一个list

    参数：
        - raw_obs: battlesrv 发送的原始特征数据
        - phase: 前一次预测并执行的相位编号
        - duration: 前一次预测并执行的相位持续时间

    返回：
        - phase reward: 对应相位编号动作的奖励
        - duration reward: 对应相位持续时间动作的奖励
    """
    junction_id = 0
    phase_reward, duration_reward = 0, 0

    frame_state = raw_obs[1].framestate
    vehicles = frame_state.vehicles


    # The difference in vehicle waiting time is used as a reward
    # 车辆等待时间差值作为奖励
    # current_waiting_time = traffic_handler.traffic_info.get_all_junction_waiting_time(vehicles)[junction_id]
    # res = traffic_handler.traffic_info.get_all_junction_waiting_time(vehicles)
    # current_waiting_time = res[junction_id]

    current_waiting_time = traffic_handler.traffic_info.get_all_junction_waiting_time()[junction_id]
    diff_time = (traffic_handler.traffic_info.old_waiting_time - current_waiting_time + 1.0000) / 1.0000
    # print(diff_time)
    max_diff_time = 30
    diff_time_normal = np.clip(diff_time / max_diff_time, -1, 1)
    reward_waiting_time = diff_time_normal#(traffic_handler.traffic_info.old_waiting_time - current_waiting_time + 1000.0) / 1000.0
    # reward_waiting_time = diff_time

    # # The difference in vehicle queue length is used as a reward
    # # 车辆排队长度差值作为奖励
    # current_queue_length = len(traffic_handler.traffic_info.waiting_time_store)
    # old_queue_length = len(traffic_handler.traffic_info.last_waiting_moment)


    # # The variance of vehicle queue length in each lane is used as a reward
    # # 每条车道上车辆排队长度的方差作为奖励
    # lane_waiting_v_num = [len(traffic_handler.traffic_info.lane_waiting_v_num[lane]) for lane in enter_lane]
    # queue_var = np.var(lane_waiting_v_num)
    # print(f"queue var{queue_var}")
    # max_var = 10 #设定队长方差最大10，以此进行clip
    # queue_var_normal = np.clip(queue_var / max_var, 0, 1) 
    # reward_queue_var = queue_var_normal


    # # The difference in vehicle queue length is used as a punishment
    # # 车辆排队长度差值作为惩罚
    # reward_queue_diff = old_queue_length - current_queue_length
    # max_queue_diff = 10
    # reward_queue_diff = np.clip(reward_queue_diff / max_queue_diff, -1, 1)

    # reward_signal_change = 0
    # if signal_change_flag:
    #     reward_signal_change = signal_change_flag
    #     # print(f"reward_signal_change:{reward_signal_change}")

    # # The throughput is used as a reward
    # # 吞吐量作为奖励
    # reward_throughput = 0
    
    # current_vehicles = [v_id for lane in traffic_handler.traffic_info.current_lane_volume.values() for v_id in lane]
    # old_vehicles = [v_id for lane in traffic_handler.traffic_info.lane_volume.values() for v_id in lane]
    # throughput = len(list(set(old_vehicles)-set(current_vehicles)))
    # print(f"throughput:{throughput},old_ num:{len(old_vehicles)},current_num:{len(current_vehicles)}")
    # max_throughput = 40
    # reward_throughput = np.clip(throughput / max_throughput, 0, 1)


    REWARD_CONFIG = {
        "reward_waiting_time": "1",
        "reward_queue_var": "-1",
        "reward_queue_diff": "1",
        "reward_throughput": "1",
        "reward_signal_change": "0",
        "reward_clear_vehicle": "-1"
    }

    phase_reward = sum([
        reward_waiting_time * float(REWARD_CONFIG["reward_waiting_time"]),
        # reward_queue_var * float(REWARD_CONFIG["reward_queue_var"]),
        # reward_queue_diff * float(REWARD_CONFIG["reward_queue_diff"]),
        # reward_throughput * float(REWARD_CONFIG["reward_throughput"]),
        # reward_signal_change * float(REWARD_CONFIG["reward_signal_change"]),
    ])
    duration_reward = phase_reward

    traffic_handler.traffic_info.old_waiting_time = current_waiting_time
    
    return phase_reward, duration_reward


