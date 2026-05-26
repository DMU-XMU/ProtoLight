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
import threading
import random
Config.SEED = 0
torch.manual_seed(Config.SEED)
torch.cuda.manual_seed(Config.SEED)
torch.cuda.manual_seed_all(Config.SEED)
np.random.seed(Config.SEED)
random.seed(Config.SEED)

Frame = namedtuple('Frame', ('obs', 'next_obs', 'act', 'rew', 'ret', 'done'))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'],'tools')
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

show_gui = False
sumoconfig_path = r'.\\road_net\\new_target.sumocfg'

if not show_gui:
    sumoBinary = checkBinary('sumo')
else:
    sumoBinary = checkBinary('sumo-gui')


def workflow(agent, logger=None, monitor=None, thread_name=None):
    env = Env(sumoconfig_path, sumoBinary, thread_name)

    epoch_num = 100000
    episode_num_every_epoch = 1
    g_data_truncat = 8
    last_save_model_time = 0

    # # Initializing monitoring data
    # # 监控数据初始化
    # monitor_data = {
    #     "reward": 0,
    #     "diy_1": 0,
    #     "diy_2": 0,
    #     "diy_3": 0,
    #     "diy_4": 0,
    #     "diy_5": 0,
    # }
    last_report_monitor_time = time.time()
    '''
    # Read and validate configuration file
    # 配置文件读取和校验
    usr_conf = read_usr_conf("conf/usr_conf.yaml", logger)
    if usr_conf is None:
        logger.error(f"usr_conf is None, please check conf/usr_conf.yaml")
        return
    # check_usr_conf is a tool to check whether the environment configuration is correct
    # It is recommended to perform a check before calling reset.env
    # check_usr_conf会检查环境配置是否正确,建议调用reset.env前先检查一下
    valid = check_usr_conf(usr_conf, logger)
    if not valid:
        logger.error(f"check_usr_conf return False, please check conf/usr_conf.yaml")
        return
    '''
    usr_conf = None
    for epoch in range(epoch_num):
        epoch_total_rew = 0

        data_length = 0
        for g_data in run_episodes(episode_num_every_epoch, env, agent, g_data_truncat, usr_conf, logger):
            data_length += len(g_data)
            total_rew = []
            for data in g_data:
                total_rew.append(data.rew)

            total_rew = sum(total_rew)
            epoch_total_rew += total_rew
            # print(epoch_total_rew)
                # print(f"thread{thread_name} push data")
            agent.learn(g_data)
            g_data.clear()

        avg_step_reward = 0
        if data_length:
            avg_step_reward = f"{(epoch_total_rew/data_length):.2f}"

        # save model file
        # 保存model文件
        now = time.time()
        if now - last_save_model_time >= 120:
            agent.save_model()
            last_save_model_time = now

        # # Reporting training progress
        # # 上报训练进度
        # if now - last_report_monitor_time > 60 * 10:
        #     monitor_data["reward"] = avg_step_reward
        #     if monitor:
        #         monitor.put_data({os.getpid(): monitor_data})
        #         last_report_monitor_time = now

        logger.info(f"Avg Step Reward: {avg_step_reward}, Epoch: {epoch}, Data Length: {data_length}")


def run_episodes(n_episode, env, agent, g_data_truncat, usr_conf, logger):
    # signal_circle_duration = [15, 5, 10, 5]
    for episode in range(n_episode):
        traffic_handler = TrafficHandler(logger)
        collector = list()

        # At the start of each environment, support loading the latest model file
        # 每次对局开始时, 支持加载最新model文件
        agent.load_model(id="latest")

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
            act_data = agent.take_action(obs_data, invalid_act)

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
            act[2] -= Config.MIN_DURATION * 1000 # 用于取消最小时间限制对学习时维度造成的影响
            
            count += 1
            if count % 500 == 0:
                logger.info(f"current step is {count}")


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

            # Calculate reward Rewards include phase_reward and duration_reward
            # 奖励有phase_reward和duration_reward
            reward = reward_shaping(_obs, traffic_handler, _env_info, signal_change_flag=signal_change_flag, prev_obs=obs)

            # Determine if the environment is over
            # 判断环境结束
            done = terminated or truncated

            # Construct environment frames to prepare for sample construction
            # 构造环境帧，为构造样本做准备
            frame = Frame(
                obs=obs_data.feature,
                next_obs=_obs_data.feature,
                act=act,
                rew=reward[0],
                done=done,
                ret=reward[0],
            )

            collector.append(frame)

            # # For debugging, the number of frames is limited
            # # 用于调试，限制帧数
            # if count >= 10:
            #     done = True

            # # If the conditions are met, the samples are processed and returned for training
            # # 达到条件则进行样本处理并将样本返回进行训练
            # if len(collector) % g_data_truncat == 0 and len(collector) > 1:
            #     collector = sample_process(collector)
            #     yield collector

            # # Can load the latest model on demand
            # # 用户可以按需加载最新的模型
            # if len(collector) % 1000 == 0:
            #     agent.load_model(id="latest")

            # Perform sample processing and return samples for training
            # 进行样本处理并将样本返回进行训练
            if done:
                logger.info(f"episode {episode} is done, the avg waiting time is {env.total_wait_time / frame_no}, the avg queue length is {env.total_queue_length / frame_no}")
                if len(collector) > 1:
                    collector = sample_process(collector)
                    yield collector
                break

            # Status update
            # 状态更新
            obs_data = _obs_data
            obs = _obs
            env_info = _env_info
            last_act = act

def create_logger(id):
    # 添加日志模块
    logger = logging.getLogger(f'new_target_proto_test{Config.SEED}_{id}')
    logger.setLevel(level=logging.DEBUG)

    formatter = logging.Formatter('%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s')

    file_handler = logging.FileHandler(f'new_target_proto_test{Config.SEED}_{id}.log')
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
    import sys
    if len(sys.argv) > 1:
        param_artificial = True
        eta = float(sys.argv[1])
    else:
        param_artificial = False
        eta = Config.ETA
    # 是否中止后重新运行
    break_run = False
    # 清空原日志
    if not break_run:
        if os.path.exists(f'new_target_proto_test{Config.SEED}_{eta}.log'):
            try:
                os.remove(f'new_target_proto_test{Config.SEED}_{eta}.log')
            except PermissionError as e:
                print(f"无法删除文件：{e}")
    logger = create_logger(eta)
    agent = ProtoAgent(device=device, logger=logger, agent_id=f'new_target_proto_test{Config.SEED}_{eta}', frap=True, phase_mask=not False, task_agnostic=False, param_artificial=param_artificial, eta=eta)

    agent.load_model(eval_actor_path='last_model//proto_meta_actor.pkl', eval_critic_path='last_model//proto_meta_critic.pkl',
                          eval_encoder_path='last_model//proto_meta_encoder.pkl', eval_proto_path='last_model//proto_meta_proto.pkl')

    
    workflow(agent, logger, None, 0)
