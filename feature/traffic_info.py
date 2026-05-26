# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2024 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import math
from feature.traffic_utils import *


class TrafficInfo:
    """
    Update traffic information and perform feature processing
    """

    """
    更新交通信息并进行特征处理
    """

    def __init__(self, logger):
        self.logger = logger
        # Store road structure and other relatively fixed dictionary-type variables
        # 存储道路结构等相对固定的字典型变量
        self.junction_dict = {}
        self.lane_dict = {}

        # Stores variables that can be used to calculate rewards
        # 存储可用于计算奖励的变量
        self.lane_volume = {}# 用于储存相邻可预测帧(前一帧与本帧)之间不同车道上存在过的车辆
        self.current_lane_volume = {}# 用于存储相邻可预测帧中本帧中车道上的车辆
        self.old_lane_volume = {}# 用于存储相邻可预测帧中前一帧帧中车道上的车辆

        self.lane_waiting_time = {} # 存储每条车道上的等待时间
        self.lane_v_num = {} # 存储每条车道上的车辆数量
        self.lane_waiting_v_num = {} # 存储每条车道上等待的车辆数量

        self.old_waiting_time = 0 # 存储前一帧的等待时间

        


    def init_road_info(self, start_info):
        """
        Obtain fixed variables such as road structure
        """
        """
        获取道路结构等信息固定的变量
        """
        junctions = start_info.junctions
        lane_configs = start_info.lanes
        # Store road structure information in various variables
        # 将道路结构信息存储到各个变量
        for index, junction in enumerate(junctions):
            self.junction_dict[index] = junction

            for lane in lane_configs:
                lane_index = map_lane_id_to_index(lane.lane_id)
                self.lane_volume[lane_index] = []
                self.current_lane_volume[lane_index] = []
                self.old_lane_volume[lane_index] = []


    def update_traffic_info(self, raw_obs):
        """
        Update vehicle history information and calculate various dynamic traffic variables
        """
        """
        更新车辆历史信息, 计算各项动态交通变量
        """
        '''
        需要注意这里是环境每次step都会调用一次,而非一次update调用一次
        '''
        frame_state = raw_obs[1].framestate
        game_info = raw_obs[1].gameinfo
        frame_no = frame_state.frame_no
        frame_time, vehicles = frame_state.frame_time, frame_state.vehicles

        if frame_no <= 1:
            # Initial frame loads road structure information
            # 初始帧载入道路结构信息
            self.init_road_info(game_info)

        lanes = game_info.lanes
        for lane in lanes:
            lane_index = map_lane_id_to_index(lane.lane_id)
            self.lane_v_num[lane_index] = lane.v_num
            self.lane_waiting_time[lane_index] = lane.waiting_time
            self.lane_waiting_v_num[lane_index] = lane.waiting_v_num

    def get_all_junction_waiting_time(self):
        """
        This function obtain a dict of waiting_time by junction

        Args:
            - vehicles (list): input list of Vehicle
            - vehicle_waiting_time (list): input key = v_id (uint32), value = vehicle_waiting_time (list)

        Returns:
            - dict: key = vehicle.junction (uint32), value = junction waiting time
        """
        """
        此函数获取交叉口车辆等待时间的字典

        参数:
            - vehicles (list): 车辆的输入列表
            - vehicle_waiting_time (list): input key = v_id (uint32), value = vehicle_waiting_time (list)

        返回:
            - dict: key = vehicle.junction (uint32), value = junction waiting time
        """
        res = {}
        v_num = {}
        for junction_id in self.junction_dict:
            res[junction_id] = sum(self.lane_waiting_time.values())
            v_num[junction_id] = sum(self.lane_waiting_v_num.values())
            if v_num[junction_id] != 0:
                res[junction_id] /= v_num[junction_id]
            else:
                res[junction_id] = 0
        return res

    def get_weighted_waiting_time(self):
        """
        This function obtain a dict of waiting_time by junction

        Args:
            - vehicles (list): input list of Vehicle
            - vehicle_waiting_time (list): input key = v_id (uint32), value = vehicle_waiting_time (list)

        Returns:
            - dict: key = vehicle.junction (uint32), value = junction waiting time
        """
        """
        此函数获取交叉口车辆等待时间的字典

        参数:
            - vehicles (list): 车辆的输入列表
            - vehicle_waiting_time (list): input key = v_id (uint32), value = vehicle_waiting_time (list)

        返回:
            - dict: key = vehicle.junction (uint32), value = junction waiting time
        """
        _lambda = 1.5
        res = 0
        v_num = 0
        enter_lane_id = [11, 10, 9, 8, 129, 128, 127, 126, 23, 22, 21, 20, 163, 162]
        for l_id in enter_lane_id:
            vehicles_wait_in_lane = self.lane_waiting_v_num[l_id]
            v_num += len(vehicles_wait_in_lane)
            waiting_time_in_lane = [self.waiting_time_store[v_id] for v_id in vehicles_wait_in_lane]
            res += sum([waiting_time * _lambda ** i for i, waiting_time in enumerate(waiting_time_in_lane)])
        if v_num != 0:
            res /= v_num
        return res

    def cal_v_num_in_lane_current_frame(self, vehicles):
        """
        计算相邻两个可预测帧一帧内的车道上车辆
        """
        for lane in self.current_lane_volume:
            self.current_lane_volume[lane] = []
        
        for vehicle in vehicles:
            # Update the number of vehicles on each lane
            # 更新每条车道上的车辆数量
            if vehicle.on_enter_lane():
                if vehicle.v_id not in self.current_lane_volume[vehicle.lane]:
                    self.current_lane_volume[vehicle.lane].append(vehicle.v_id)

    def cal_v_num_in_lane(self, vehicle):
        """
        Calculate the number of vehicles on the lane.
        When a vehicle is in the import lane, the number of vehicles on the enter lane increases
        """
        """
            计算车道上的车辆数, 当车辆处于进口车道上时, 则该进口车道上车辆数增加
            """
        
        # Update the number of vehicles on each lane
        # 更新每条车道上的车辆数量
        if vehicle.on_enter_lane():
            if vehicle.v_id not in self.lane_volume[vehicle.lane]:
                self.lane_volume[vehicle.lane].append(vehicle.v_id)



