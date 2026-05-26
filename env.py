import traci
import os
import time
import sys
from sumolib import checkBinary
import re
from collections import namedtuple
from config import Config

FrameState = namedtuple('FrameState', ('frame_no', 'frame_time', 'vehicles'))
GameInfo = namedtuple('GameInfo', ('junctions', 'lanes'))
EnvInfo = namedtuple('EnvInfo', ('gameinfo', 'framestate'))

# if "SUMO_HOME" in os.environ:
#     tools = os.path.join(os.environ['SUMO_HOME'],'tools')
#     sys.path.append(tools)
# else:
#     sys.exit("please declare environment variable 'SUMO_HOME'")

# show_gui = True
# sumoconfig_path = r'D:\\intelligent_traffic_lamp\\road_net\\1.sumocfg'

# if not show_gui:
#     sumoBinary = checkBinary('sumo')
# else:
#     sumoBinary = checkBinary('sumo-gui')

phase_map = {0: 'GGGGrGGrrrGGGGrGrrrrr', # 南北直行
             1: 'GrrrgGGrrrGrrrgGrrrrr', # 南北左转
             2: 'GrrrrGGGGrGrrrrGGGGGr', # 东西直行
             3: 'GrrrrGGrrgGrrrrGrrrrg'} # 东西左转

phase_map_eight = {0: 'GGGGrrrrGGGGrrrrGGGGrrrr', # 南北直行
                   1: 'GrrrGGGGGrrrGGGGGrrrGGGGG', # 南北左转
                   2: 'rrrrGGGGGrrrrGGGGGrrrrGG', # 东西直行
                   3: 'rrrrGrrrGrrrrGrrrGrrrrG', # 东西左转
                   4: '', # 南直行北左转 
                   5: '', # 北直行南左转
                   6: '', # 东直行西左转
                   7: ''} # 西直行东左转


class Env:
    def __init__(self, sumoconfig_path, sumoBinary, thread_no):
        self.sumoconfig_path = sumoconfig_path
        self.sumoBinary = sumoBinary
        self.port = 8000 + thread_no
        self.frame_no = 0
        self.ts_ids = ['t']
        self.terminated = False
        self.truncated = False
        # 为插入黄灯设置的属性
        self.current_phase = 0 # 目前的相位（不包括黄灯相位）
        self.decision_phase = None # 网络决策得到的相位（不包括黄灯相位）
        self.yellow_duration = Config.YELLOW_DURATION
        self.yellow_phase = None
        self.time = 0
        self.end_time = 0 #黄灯相位结束时间（绿灯相位结束时间由handler控制，这意味着如果不传新相位，黄灯相位会自动结束切换到之前传入的绿灯相位，但绿灯相位会保持直到传入新相位）
        self.end_frame = Config.END_FRAME
        self.lanes = None
        # 环境终止配置设定
        self.truncated_step = Config.TRUNCATED_STEP # 等待车辆超过限度持续多少步终止
        self.jam_duration = 0 # 等待车辆超过限度已经持续多少步
        self.max_v_num = Config.MAX_V_NUM
        # 交通信号灯指标设计
        self.total_wait_time = 0 # 车辆平均等待时间总和(\sum_{t=1}^{T} \frac{\sum_{v \in V_t} w_t(v)}{V_t}),V_t为t时刻的车辆数，w_t(v)为v在t时刻的等待时间
        self.total_queue_length = 0

    def reset(self):
        try:
            traci.start([self.sumoBinary, "-c", self.sumoconfig_path, "--random"], port=self.port)
        except:
            print("New episode start")
            traci.close()
            traci.start([self.sumoBinary,'-c',self.sumoconfig_path, "--random"])
        self.total_queue_length = 0
        self.total_wait_time = 0
        self.ts_ids = traci.trafficlight.getIDList()
        self.frame_no = 1
        self.terminated = False
        self.truncated = False
        self.current_phase = 0
        self.decision_phase = None
        self.yellow_phase = None
        self.time = 0
        self.end_time = 0
        self.end_frame = Config.END_FRAME
        lanes = []
        lane_ids = traci.lane.getIDList()
        for lane_id in lane_ids:
            if lane_id[2] == 't' or lane_id[2] in 'nswe':
                lane = Lane(lane_id, traci.lane)
                lanes.append(lane)
        self.lanes = lanes
        self.truncated_step = Config.TRUNCATED_STEP # 等待车辆超过限度持续多少步终止
        self.jam_duration = 0 # 等待车辆超过限度已经持续多少步
        game_info = GameInfo([self.ts_ids[0]], lanes)
        frame_state = FrameState(self.frame_no, self.time, [])
        env_info = EnvInfo(game_info, frame_state)
        obs = [self.frame_no, env_info, False]
        return obs
    
    def close(self):
        traci.close()

    def step(self, action):
        self.time = traci.simulation.getTime() # float ,(s)
        if self.yellow_phase is not None:
        # 黄灯相位结束，切换到绿灯相位
            if self.time >= self.end_time:
                action = self.decision_phase
                self.yellow_phase = None
        if action[0] is None:
            traci.simulationStep()
        else:
            # execute the action
            do_action = self._change_phase(action)
            traci.trafficlight.setRedYellowGreenState(self.ts_ids[action[0]], do_action)
            self.current_phase = action[1] # 记录当前相位（如果当前相位为黄灯，记录之后的绿灯相位）
            traci.simulationStep()
        self.frame_no += 1
        frame_no = self.frame_no
        frame_time = self.time
        vehicle_list = traci.vehicle.getIDList()
        vehicles = []
        for v_id in vehicle_list:
            v = traci.vehicle
            v_config_id = v.getRoute(v_id)[0]
            edge_id = v.getRoadID(v_id)
            lane_id = v.getLaneID(v_id)
            vmax_lane = traci.lane.getMaxSpeed(lane_id)
            vmax_vehicle = v.getMaxSpeed(v_id)
            position_in_lane = v.getLanePosition(v_id)
            speed = v.getSpeed(v_id)
            acceleration = v.getAcceleration(v_id)
            vehicles.append(Vehicle(v_id, lane_id, position_in_lane, v_config_id, speed, edge_id, acceleration, min(vmax_lane, vmax_vehicle)))
        frame_state = FrameState(frame_no, frame_time, vehicles)
        lanes = []
        lane_ids = traci.lane.getIDList()
        total_wait_time = 0
        total_v_num = 0
        for lane_id in lane_ids:
            if lane_id[2] == 't' or lane_id[2] in 'nswe':
                lane = Lane(lane_id, traci.lane)
                lanes.append(lane)
                total_wait_time += lane.waiting_time
                total_v_num += lane.v_num
        self.total_queue_length += total_v_num
        if total_v_num > 0:
            self.total_wait_time += total_wait_time / total_v_num
        game_info = GameInfo([self.ts_ids[0]], lanes)
        env_info = EnvInfo(game_info, frame_state)
        
        self._compute_terminated()
        self._compute_truncated()
        obs = [frame_no, env_info, self.terminated or self.truncated]
        return frame_no, obs, None, self.terminated, self.truncated, env_info
    
    def _compute_truncated(self):
        waiting_v_num = sum([lane.waiting_v_num for lane in self.lanes])
        if waiting_v_num > self.max_v_num:
            self.jam_duration += 1
        else:
            self.jam_duration = 0
        if self.jam_duration >= self.truncated_step:
            self.truncated = True

    def _compute_terminated(self):
        if self.frame_no >= self.end_frame:
            self.terminated = True

    
    def _change_phase(self, action):
        if action[1] != self.current_phase:
            # 插入黄灯
            self.decision_phase = action
            old_phase = phase_map[self.current_phase]
            new_phase = phase_map[action[1]]
            yellow_phase = ''
            for connection_index in range(len(old_phase)):
                if (old_phase[connection_index] == 'G' or old_phase[connection_index] == 'g') and new_phase[connection_index] == 'r':
                    yellow_phase += 'y'
                else:
                    yellow_phase += old_phase[connection_index]
            do_action = yellow_phase
            self.yellow_phase = yellow_phase
            self.end_time = self.time + self.yellow_duration
        else:
            # 不插入黄灯
            do_action = phase_map[action[1]]
        return do_action
            





class Vehicle:
    def __init__(self, v_id, lane_id, position_in_lane, v_config_id, speed, edge_id, acceleration, vmax):
        self.v_id = v_id
        self.v_config_id = v_config_id
        self.edge_id = edge_id
        self.lane_id = lane_id
        self.lane = self._lane_index()
        self.position_in_lane = position_in_lane
        self.speed = speed
        self.acceleration = acceleration
        self.v_max = vmax

    def on_enter_lane(self):
        return self.edge_id[2] == 't'
 
    def on_depart_lane(self):
        return self.edge_id[0] == 't' and self.edge_id[2] in 'nsew'
        
    def in_junction(self):
        return self.edge_id[0] == 't' and self.edge_id[2] not in 'nsew'
    
    def _lane_index(self):
        enter_lane_index_map = {'n_t': 0, 'e_t': 8, 's_t': 16, 'w_t': 24}
        depart_lane_index_map = {'t_n': 4, 't_e': 12, 't_s': 20, 't_w': 26}
        lane_index = int(self.lane_id[-1])
        if self.on_enter_lane():
            lane_index += enter_lane_index_map[self.edge_id]
        elif self.on_depart_lane():
            lane_index = depart_lane_index_map[self.edge_id] + 3 - lane_index
        else:
            lane_index = -1
        return lane_index
    
vehicle_length = 5
min_gap = 2.5

class Lane:
    def __init__(self, lane_id, lane):
        self.lane_id = lane_id
        self.v_num = lane.getLastStepVehicleNumber(lane_id)
        self.waiting_time = lane.getWaitingTime(lane_id)
        self.waiting_v_num = lane.getLastStepHaltingNumber(lane_id)
        self.length = lane.getLength(lane_id)
        self.capcity = self.length // (vehicle_length + min_gap)
