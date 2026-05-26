import traci
import os
import time
import sys
from sumolib import checkBinary
import traci.constants as tc
from env import Env
import os
import time
from feature.definition import *
from feature.traffic_handler import TrafficHandler
from config import Config
Config.DIM_OF_OBSERVATION = 2 * Config.GRID_NUM * Config.GRID_WIDTH + 4
import logging
from algorithm.proto import ProtoAgent
import torch
from collections import namedtuple
import random
Config.SEED = 0
torch.manual_seed(Config.SEED)
torch.cuda.manual_seed(Config.SEED)
torch.cuda.manual_seed_all(Config.SEED)
np.random.seed(Config.SEED)
random.seed(Config.SEED)

Frame = namedtuple('Frame', ('obs', 'next_obs', 'act', 'rew', 'ret', 'done'))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("cpu")

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'],'tools')
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

show_gui = False
sumoconfig_path = r'.\\road_net\\converted_flow.sumocfg'

if not show_gui:
    sumoBinary = checkBinary('sumo')
else:
    sumoBinary = checkBinary('sumo-gui')


def workflow(agent, logger=None, monitor=None, thread_name=None, eval_num=1, eval_model_path=None):
    env = Env(sumoconfig_path, sumoBinary, thread_name)

    epoch_num = eval_num

    avg_waiting_times = []
    avg_queue_lengths = []
    usr_conf = None

    agent.load_model(eval_actor_path=eval_model_path[0], eval_critic_path=eval_model_path[1], eval_encoder_path=eval_model_path[2], eval_proto_path=eval_model_path[3])
    for epoch in range(epoch_num):
        avg_waiting_time, avg_queue_length = run_episodes(1, env, agent, usr_conf, logger, eval_model_path=eval_model_path)
        avg_waiting_times.append(avg_waiting_time)
        avg_queue_lengths.append(avg_queue_length)
        logger.info(f"epoch {epoch} end")

    avg_waiting_time = np.mean(avg_waiting_times)
    avg_queue_length = np.mean(avg_queue_lengths)
    logger.info(f"avg_waiting_time: {avg_waiting_time}, waiting_time_std: {np.std(avg_waiting_times)}")
    logger.info(f"avg_queue_length: {avg_queue_length}, queue_length_std: {np.std(avg_queue_lengths)}")


def run_episodes(n_episode, env, agent: ProtoAgent, usr_conf, logger, eval_model_path):
    # signal_circle_duration = [15, 5, 10, 5]
    for episode in range(n_episode):
        traffic_handler = TrafficHandler(logger)
        

        # Reset the environment and get the initial state
        # 重置环境, 并获取初始状态
        # obs = env.reset(usr_conf=usr_conf)
        obs = env.reset()

        # Disaster recovery
        # 容灾
        if obs is None:
            logger.info(f"obs is None, so continue")
            continue

        # If the frame does not require prediction, advance the environment until a frame that requires prediction.
        # 如果是不需要预测的帧，则推进env直到需要预测的帧
        frame_no, obs, score, terminated, truncated, env_info = traffic_handler.update(env, obs)
        # Disaster recovery
        # 容灾
        if obs is None:
            logger.info(f"obs is None, so continue")
            continue

        # Feature processing
        # 特征处理
        obs_data = amppo_observation_process(obs, traffic_handler, env_info, signal_change_flag=0, prev_obs=None, phase=0)

        done = False
        count = 0
        last_act = None
        max_duration = 30
        circle_stage = 0
        invalid_act = [0, 0, 0, 0]

        while not done:
            # if sum(invalid_act) == 4: # 如果所有相位都不可选，则重新开始信号周期
            #     invalid_act = [0, 0, 0, 0]
            # if circle_stage == 1:
            #     invalid_act[0] = 1
            # if circle_stage == 3:
            #     invalid_act[2] = 1
            # Agent makes a prediction to get the next frame's action
            # Agent 进行推理, 获取下一帧的预测动作
            act_data = agent.take_action(obs_data, invalid_act, eval=not True)

            # Unpack ActData into actions
            # ActData 解包成动作
            act = action_process(act_data)
            # act[2] -= Config.MIN_DURATION * 1000 # 用于取消最小时间限制
            # phase = act[1]
            # if phase == circle_stage:
            #     act[2] += signal_circle_duration[phase] * 1000
            #     # 超过最大时间限制则设置为最大时间限制，并在本信号周期内禁止再次选择该相位
            #     if act[2] >= max_duration * 1000:
            #         act[2] = max_duration * 1000
            #         # invalid_act[phase] = 1
            # if phase != circle_stage:
            #     # 一个相位结束后在本信号周期不再选择该相位
            #     # invalid_act[circle_stage] = 0
            #     circle_stage = phase
            #     act[2] += signal_circle_duration[phase] * 1000

            # Interact with the environment, execute actions, get the next state
            # 与环境交互, 执行动作, 获取下一步的状态, 如果遇到不需要预测的帧，则env.step直到得到需要预测的帧
            frame_no, _obs, score, terminated, truncated, _env_info = traffic_handler.update(env, obs, act)
            # act[2] -= Config.MIN_DURATION * 1000 # 用于取消最小时间限制对学习时维度造成的影响
            # logger.info(f"act is {act}, frame_no is {frame_no}")
            # count += 1
            # if count % 500 == 0:
            #     logger.info(f"current step is {count}")


            # Disaster recovery
            # 容灾
            if _obs is None:
                logger.info(f"_obs is None, so break")
                break
            if last_act:
                signal_change_flag = int(last_act[1] == act[1]) 
            else:
                signal_change_flag = 0
            # Feature processing
            # 特征处理
            _obs_data = amppo_observation_process(_obs, traffic_handler, _env_info, signal_change_flag=signal_change_flag, prev_obs=obs, phase=act[1])

            if truncated:
                logger.info(f"truncated is True, frame_no is {frame_no}, so this episode timeout")
            elif terminated:
                logger.info(f"terminated is True, frame_no is {frame_no}, so this episode reach the end")

            # Determine if the environment is over
            # 判断环境结束
            done = terminated or truncated

            # # For debugging, the number of frames is limited
            # # 用于调试，限制帧数
            # if count >= 10:
            #     done = True


            # Perform sample processing and return samples for training
            # 进行样本处理并将样本返回进行训练
            if done:
                logger.info(f"episode {episode} is done, the avg waiting time is {env.total_wait_time / frame_no}, the avg queue length is {env.total_queue_length / frame_no}")
                return env.total_wait_time / frame_no, env.total_queue_length / frame_no

            # Status update
            # 状态更新
            obs_data = _obs_data
            obs = _obs
            env_info = _env_info
            last_act = act

def create_logger():
    # 添加日志模块
    logger = logging.getLogger(f'eval_proto{Config.SEED}')
    logger.setLevel(level=logging.DEBUG)

    formatter = logging.Formatter('%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s')

    file_handler = logging.FileHandler(f'eval_proto{Config.SEED}.log')
    file_handler.setLevel(level=logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger

if __name__ == "__main__":
    print(f"device : {device}")
    import reset_ckpt

    # reset_ckpt.delete_ckpt()

    # 是否中止后重新运行
    break_run = False
    # 清空原日志
    if not break_run:
        if os.path.exists(f'eval_proto{Config.SEED}.log'):
            try:
                os.remove(f'eval_proto{Config.SEED}.log')
            except PermissionError as e:
                print(f"无法删除文件：{e}")
    logger = create_logger()
    agent = ProtoAgent(device=device, logger=logger, agent_id=f'eval_proto{Config.SEED}', frap=True, phase_mask=not False, task_agnostic=False)

    workflow(agent, logger, None, 0, eval_num=1, eval_model_path=['.//last_model//new_target_proto_test_actor.pkl', './/last_model//new_target_proto_test_critic.pkl', 
                                                                  './/last_model//new_target_proto_test_encoder.pkl', './/last_model//new_target_proto_test_proto.pkl'])
