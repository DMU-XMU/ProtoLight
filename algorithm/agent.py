# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2024 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import os
import time

from model.model import Model
from model.FRAP_model import FRAPModel
from feature.definition import ActData
from feature.definition import *
import numpy as np
from copy import deepcopy

from config import Config
import torch.nn.functional as F

from replay_buffer.replay import PrioritizedReplayBuffer
from collections import deque, OrderedDict


class ModelPool:
    def __init__(self, capcity, agent_id=None):
        self.model_pool = deque(maxlen=capcity)
        self.model_pool_path = f'.//ckpt//model_pool//{str(agent_id)}//'    
        # if os.path.exists(self.model_pool_path):
            # os.remove(self.model_pool_path)
        if not os.path.exists(self.model_pool_path):
            os.makedirs(self.model_pool_path)    
        self.id = 0

    def push(self, model):
        model_file_path = self.model_pool_path + str(self.id) + '.pkl'
        self.model_pool.append(model_file_path)
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in model.items()}
        torch.save(model_state_dict_cpu, model_file_path)
        self.id = (self.id + 1) % Config.MODEL_POOL_CAPACITY

    def pop(self):
        if len(self.model_pool) == 0:
            return None
        return self.model_pool[-1]


class Agent:
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None, agent_id=None, frap=False, phase_mask=True):
        if frap:
            self.model = FRAPModel(device=device, phase_mask=phase_mask)
        else:
            self.model = Model(device=device)
        self.agent_id = agent_id # 用于区分多个agent
        
        self.lr = Config.LR
        self.optim = torch.optim.RMSprop(self.model.parameters(), lr=self.lr)
        self._eps = Config.START_EPSILON_GREEDY
        self.end_eps = Config.END_EPSILON_GREEDY
        self.eps_decay = Config.EPSILON_DECAY
        self._lambda = Config.LAMBDA
        self.num_head = Config.NUMB_HEAD
        self.head_dim = [
            Config.DIM_OF_ACTION_PHASE,
            Config.DIM_OF_ACTION_DURATION,
        ]
        self.device = device

        self.n_step = Config.N_STEP
        self._gamma = Config.GAMMA
        self.target_model = deepcopy(self.model)

        self.epsilon = Config.EPSILON
        self.logger = logger
        self.monitor = monitor
        self.last_report_monitor_time = 0

        self.beta = Config.BETA
        self.end_beta = Config.END_BETA
        self.beta_growth = Config.BETA_GROWTH
        self.prior_eps = Config.PRIOR_EPS
        if self.agent_id == 'meta_agent':
            self.replay_buffers = [PrioritizedReplayBuffer(obs_dim=Config.DIM_OF_OBSERVATION, size=Config.BUFFER_SIZE, act_dim=Config.DIM_OF_ACT, reward_dim=Config.DIM_OF_REWARD,batch_size=Config.META_BATCH_SIZE, alpha=Config.ALPHA) for _ in range(Config.BATCH_SIZE_TASK)]
            self.train_steps = [0 for _ in range(Config.TOTAL_TASK_NUM)]
            if frap:
                self.base_models = [FRAPModel(device=device, phase_mask=phase_mask) for _ in range(Config.BATCH_SIZE_TASK)]
            else:
                self.base_models = [Model(device=device) for _ in range(Config.BATCH_SIZE_TASK)]
            self.target_models = [deepcopy(self.base_models[i]) for i in range(Config.BATCH_SIZE_TASK)]
        else:
            self.replay_buffer = PrioritizedReplayBuffer(obs_dim=Config.DIM_OF_OBSERVATION, size=Config.BUFFER_SIZE, act_dim=Config.DIM_OF_ACT, reward_dim=Config.DIM_OF_REWARD,batch_size=Config.BATCH_SIZE, alpha=Config.ALPHA, buffer_id=self.agent_id)
        self.train_step = 0
        self.model_id = None

        self.model_pool = ModelPool(Config.MODEL_POOL_CAPACITY, self.agent_id)

        self.store_cnt = 0 # 记录保存了几次样本

    def __predict_detail(self, list_obs_data, exploit_flag=False):
        feature = [obs_data.feature for obs_data in list_obs_data]

        model = self.model
        model.eval()

        junction_id = 0

        self._eps = max(self.end_eps, self._eps * self.eps_decay)
        if np.random.rand() >= self._eps or exploit_flag:
            with torch.no_grad():
                list_junction = [
                    junction_id,
                ] * len(list_obs_data)
                res = model(feature)[0]
                list_phase = torch.argmax(res[0], dim=1).cpu().view(-1, 1).tolist()[0]
                list_duration = torch.argmax(res[1], dim=1).cpu().view(-1, 1).tolist()[0]
        else:
            list_junction = [
                junction_id,
            ] * len(list_obs_data)

            random_action = np.random.choice(self.head_dim[0], len(list_obs_data))
            list_phase = random_action

            random_action = np.random.choice(list(range(0, self.head_dim[1])), len(list_obs_data))
            list_duration = random_action

        return [
            ActData(
                junction_id=list_junction[i],
                phase_index=list_phase[i],
                duration=list_duration[i],
            )
            for i in range(len(list_obs_data))
        ]

    # 预测函数，接收一个观测数据列表作为参数
    def predict(self, list_obs_data):
        # 调用私有方法__predict_detail，传入观测数据列表和exploit_flag参数，默认为False
        return self.__predict_detail(list_obs_data, exploit_flag=False)

    # 定义exploit函数，用于进行无随机动作的预测
    def exploit(self, list_obs_data):
        # 调用__predict_detail函数，传入list_obs_data和exploit_flag参数，返回预测结果
        return self.__predict_detail(list_obs_data, exploit_flag=True)

    def learn(self, list_sample_data):

        obs = np.array([frame.obs for frame in list_sample_data])
        _obs = np.array([frame.next_obs for frame in list_sample_data])
        action = np.array([frame.act for frame in list_sample_data])
        rew = np.array([frame.rew for frame in list_sample_data])
        done = np.array([frame.done for frame in list_sample_data])
        self.replay_buffer.store(obs, action, rew, _obs, done)
    
        
        if self.replay_buffer.size < self.replay_buffer.max_size:
            self.logger.info(f"{self.agent_id} replay_buffer size: {self.replay_buffer.size}")  
            return
        else:
            if self.store_cnt == 0:
                self.beta = min(self.end_beta, self.beta * self.beta_growth)
                t_data = self.replay_buffer.sample_batch(self.beta)
                self.logger.info(f"{self.agent_id} learn one batch")
            else:
                self.store_cnt = (self.store_cnt + 1) % (Config.BATCH_SIZE // (8 * 2))# 每存够1/2个batch就学习一次
                return
            self.store_cnt = (self.store_cnt + 1) % (Config.BATCH_SIZE // (8 * 2))# 每存够1/2个batch就学习一次

            

        obs = torch.tensor(np.array(t_data.obs), dtype=torch.float32).to(self.device)
        action = (
            torch.LongTensor(np.array(t_data.act))
            .long()
            .to(self.model.device)
        )
        rew = torch.tensor(np.array(t_data.rew), device=self.model.device)
        _obs = torch.tensor(np.array(t_data.next_obs), dtype=torch.float32).to(self.device)
        not_done = torch.tensor(
            np.array(t_data.done),
            dtype=torch.float32,
            device=self.device,
        )

        # Main implementation of the multi-head output Target_DQN algorithm
        # 多头输出target_dqn算法的主要实现
        self.target_model.eval()
        
        with torch.no_grad():
            # Calculate the target Q-values for each head
            # 计算各个头的目标q值
            q_targets = []
            for head_idx in range(self.num_head):
                q_targets_head = (
                    rew[:, head_idx].unsqueeze(1)
                    + self._lambda ** (self.n_step) * (self.target_model(_obs)[0][head_idx]).max(1)[0].unsqueeze(1) * (1 - not_done[:, None])
                )
                q_targets.append(q_targets_head)
            q_targets = torch.cat(q_targets, dim=1)

        # Calculate the Q-values for each head
        # 计算各个头的q值
        self.model.train()
        q_values = []
        #max_actions = []
        for head_idx in range(self.num_head):
            q_value = self.model(obs)[0][head_idx]
            q_values_head = q_value.gather(1, action[:, head_idx + 1].unsqueeze(1))
            #max_action_head = q_value.max(1)[1].unsqueeze(1)
            q_values.append(q_values_head)
            #max_actions.append(max_action_head)
        q_values = torch.cat(q_values, dim=1)
        #max_actions = torch.cat(max_actions, dim=1)

        # self.target_model.eval()

        # with torch.no_grad():
        #     # Calculate the target Q-values for each head
        #     # 计算各个头的目标q值
        #     q_targets = []
        #     for head_idx in range(self.num_head):
        #         q_targets_head = (
        #             rew[:, head_idx].unsqueeze(1)
        #             + self._lambda * (self.target_model(_obs)[0][head_idx]).gather(1,max_actions[:, head_idx].unsqueeze(1)) * not_done[:, None]
        #         )
        #         q_targets.append(q_targets_head)
        #     q_targets = torch.cat(q_targets, dim=1)

        self.optim.zero_grad()
        loss = F.mse_loss(q_targets.float(), q_values.float(), reduction="none")
        weights = torch.FloatTensor(
            t_data.weights.reshape(-1, 1)
        ).to(self.device)
        indices = t_data.indices
        weighted_loss = torch.mean(loss * weights)
        weighted_loss.backward()
        model_grad_norm = 0#torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optim.step()
        self.train_step += 1
        self.logger.info(f"{self.agent_id} train step: {self.train_step}")

        # PER: update priorities
        loss_for_prior = loss.detach().cpu().numpy()
        new_priorities = (loss_for_prior + self.prior_eps)[:, 0]
        self.replay_buffer.update_priorities(indices, new_priorities)

        if self.train_step % Config.DUMP_FREQ == 0:
            self.model_pool.push(self.model.state_dict())
            self.logger.info(f"dump model {self.model_id} successfully")

        if self.train_step % Config.TARGET_UPDATE_FREQ == 0:
            self.update_target_q()

        value_loss = weighted_loss.detach().item()
        target_q_value = q_targets.mean().detach().item()
        q_value = q_values.mean().detach().item()

        # # Periodically report monitoring
        # # 按照间隔上报监控
        now = time.time()
        if now - self.last_report_monitor_time >= 60:
        #     monitor_data = {
        #         "value_loss": value_loss,
        #         "target_q_value": target_q_value,
        #         "q_value": q_value,
        #         "model_grad_norm": model_grad_norm,
        #     }
        #     self.monitor.put_data({os.getpid(): monitor_data})
            self.logger.info(
                f"value_loss: {value_loss}, target_q_value: {target_q_value},\
                                q_value: {q_value},\
                                model_grad_norm: {model_grad_norm}"
            )
            self.last_report_monitor_time = now

    def meta_learn(self):
        for i in range(Config.BATCH_SIZE_TASK):
            base_model = self.base_models[i]
            target_model = self.target_models[i]
            replay_buffer = self.replay_buffers[i]
            if replay_buffer.size >= Config.META_BATCH_SIZE:  
                self.beta = min(self.end_beta, self.beta * self.beta_growth)
                t_data = replay_buffer.sample_batch(self.beta)
                self.logger.info("meta_train one batch")
            else:
                return
            obs = torch.tensor(np.array(t_data.obs), dtype=torch.float32).to(self.device)
            action = (
                torch.LongTensor(np.array(t_data.act))
                .long()
                .to(self.model.device)
            )
            rew = torch.tensor(np.array(t_data.rew), device=self.model.device)
            _obs = torch.tensor(np.array(t_data.next_obs), dtype=torch.float32).to(self.device)
            not_done = torch.tensor(
                np.array(t_data.done),
                dtype=torch.float32,
                device=self.device,
            )

            # Main implementation of the multi-head output Target_DQN algorithm
            # 多头输出target_dqn算法的主要实现
            target_model.eval()
            
            with torch.no_grad():
                # Calculate the target Q-values for each head
                # 计算各个头的目标q值
                q_targets = []
                for head_idx in range(self.num_head):
                    q_targets_head = (
                        rew[:, head_idx].unsqueeze(1)
                        + self._lambda ** (self.n_step) * (target_model(_obs)[0][head_idx]).max(1)[0].unsqueeze(1) * not_done[:, None]
                    )
                    q_targets.append(q_targets_head)
                q_targets = torch.cat(q_targets, dim=1)

            # Calculate the Q-values for each head
            # 计算各个头的q值
            base_model.train()
            q_values = []
            #max_actions = []
            for head_idx in range(self.num_head):
                q_value = base_model(obs)[0][head_idx]
                q_values_head = q_value.gather(1, action[:, head_idx + 1].unsqueeze(1))
                #max_action_head = q_value.max(1)[1].unsqueeze(1)
                q_values.append(q_values_head)
                #max_actions.append(max_action_head)
            q_values = torch.cat(q_values, dim=1)
            #max_actions = torch.cat(max_actions, dim=1)

            # self.target_model.eval()

            # with torch.no_grad():
            #     # Calculate the target Q-values for each head
            #     # 计算各个头的目标q值
            #     q_targets = []
            #     for head_idx in range(self.num_head):
            #         q_targets_head = (
            #             rew[:, head_idx].unsqueeze(1)
            #             + self._lambda * (self.target_model(_obs)[0][head_idx]).gather(1,max_actions[:, head_idx].unsqueeze(1)) * not_done[:, None]
            #         )
            #         q_targets.append(q_targets_head)
            #     q_targets = torch.cat(q_targets, dim=1)

            self.optim.zero_grad()
            loss = F.mse_loss(q_targets.float(), q_values.float(), reduction="none")
            weights = torch.FloatTensor(
                t_data.weights.reshape(-1, 1)
            ).to(self.device)
            indices = t_data.indices
            weighted_loss = torch.mean(loss * weights)
            # weighted_loss.backward()
            grads = torch.autograd.grad(weighted_loss, base_model.parameters())
            for param, grad in zip(self.model.parameters(), grads):
                param = param - self.lr * grad # 使用基学习器的损失训练元学习器
            model_grad_norm = 0#torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            # self.optim.step()
            self.train_steps[replay_buffer.buffer_id] += 1
            self.logger.info(f"{self.agent_id} intersaction {replay_buffer.buffer_id} train step: {self.train_steps[replay_buffer.buffer_id]}")

            # PER: update priorities
            loss_for_prior = loss.detach().cpu().numpy()
            new_priorities = (loss_for_prior + self.prior_eps)[:, 0]
            replay_buffer.update_priorities(indices, new_priorities)

            # if self.train_steps[i] % Config.TARGET_UPDATE_FREQ == 0:
            #     self.update_target_q()

            value_loss = weighted_loss.detach().item()
            target_q_value = q_targets.mean().detach().item()
            q_value = q_values.mean().detach().item()

            # # Periodically report monitoring
            # # 按照间隔上报监控
            now = time.time()
            if now - self.last_report_monitor_time >= 60:
                self.logger.info(
                    f"intersaction {replay_buffer.buffer_id}:value_loss: {value_loss}, target_q_value: {target_q_value},\
                                    q_value: {q_value},\
                                    model_grad_norm: {model_grad_norm}"
                )
                self.last_report_monitor_time = now
        self.logger.info(f"meta_train steps: {self.train_steps}")
        self.train_step += 1
        # if self.train_step % Config.DUMP_FREQ == 0:
        self.model_pool.push(self.model.state_dict())
        self.logger.info(f"dump model {self.model_id} successfully")

    def update_target_q(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def save_model(self):
        if self.agent_id != 'meta_agent':
            if self.train_step == 0:
                return
        else:
            if sum(self.train_steps) == 0:
                return
        model_folder = './/ckpt//' + str(self.agent_id) + '//'
        if not os.path.exists(model_folder):
            os.makedirs(model_folder)
        # To save the model, it can consist of multiple files,
        # and it is important to ensure that each filename includes the "model.ckpt-id" field.
        # 保存模型, 可以是多个文件, 需要确保每个文件名里包括了model.ckpt-id字段
        
        now_time = '_'.join(time.asctime().split(' ')[1:-1])
        now_time = now_time.replace(':', '')
        if self.agent_id == 'meta_agent':
            model_file_path = f'ckpt//{str(self.agent_id)}//meta_weights.pkl'
        elif 'meta_agent' in self.agent_id:
            model_file_path = 'ckpt//{2}//weights_{0}_{1}.pkl'.format(now_time, self.train_step, self.agent_id)
        else:
            model_file_path = 'ckpt//{2}//weights_{0}_{1}.pkl'.format(now_time, self.train_step, self.agent_id)
        self.model_id = model_file_path
        # Copy the model's state dictionary to the CPU
        # 将模型的状态字典拷贝到CPU
        model_state_dict = self.model.state_dict()
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(model_state_dict_cpu, model_file_path)

        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, id="1", meta_model=None, eval_model_path=None):
        # When loading the model, you can load multiple files,
        # and it is important to ensure that each filename matches the one used during the save_model process.
        # 加载模型, 可以加载多个文件, 注意每个文件名需要和save_model时保持一致
        if self.train_step == 0:
            if eval_model_path is None:
                return
        if meta_model is not None:
            self.model.load_state_dict(meta_model.state_dict())
            return
        if id == 'latest':
            model_file_path = self.model_pool.pop()
        elif eval_model_path is not None:
            model_file_path = eval_model_path
        else:
            return
        if model_file_path is None:
            return
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.model.device))

        self.logger.info(f"load model {model_file_path} successfully")
