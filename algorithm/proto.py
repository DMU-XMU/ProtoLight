import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import distributions as pyd
import copy
import time
import os

import utils.utils as utils

from feature.definition import ActData
from feature.definition import *

from model.FRAP_model import FRAPModel


from copy import deepcopy

from config import Config
from collections import deque

Config.DIM_OF_OBSERVATION = 2 * Config.GRID_NUM * Config.GRID_WIDTH + 4



class Encoder(nn.Module):
    def __init__(self, obs_shape, proj_dim, device=None):
        super().__init__()
        self.direction_dim = Config.GRID_NUM * 2
        self.repr_dim = 32
        self.device = device
        self.encoder = nn.Linear(self.direction_dim, self.repr_dim).to(device)

        self.projector = nn.Linear(self.repr_dim * Config.GRID_WIDTH, proj_dim).to(device)

        self.apply(utils.weight_init)

    def encode(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(
                np.array(x, dtype=np.float32),
                dtype=torch.float32,
            ).to(device=self.device)
        else:
            x = x.to(torch.float32).to(device=self.device)
        x = x.reshape(-1, Config.DIM_OF_OBSERVATION)
        if Config.DIM_OF_OBSERVATION > 780:
            x = x[:, :Config.DIM_OF_OBSERVATION - 4]
  
        features = torch.split(x, [self.direction_dim for _ in range(Config.GRID_WIDTH)], dim=1)
        h = [self.encoder(lane) for lane in features]
        h = torch.cat(h, dim=1)
        return h
    
    def encode_no_cat(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(
                np.array(x, dtype=np.float32),
                dtype=torch.float32,
            ).to(device=self.device)
        else:
            x = x.to(torch.float32).to(device=self.device)
        x = x.reshape(-1, Config.DIM_OF_OBSERVATION)
        if Config.DIM_OF_OBSERVATION > 780:
            x = x[:, :Config.DIM_OF_OBSERVATION - 4]
  
        features = torch.split(x, [self.direction_dim for _ in range(Config.GRID_WIDTH)], dim=1)
        h = [self.encoder(lane) for lane in features]
        return h

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(
                np.array(x, dtype=np.float32),
                dtype=torch.float32,
            ).to(device=self.device)
        else:
            x = x.to(torch.float32).to(device=self.device)
        x = x.reshape(-1, Config.DIM_OF_OBSERVATION)
        if Config.DIM_OF_OBSERVATION > 780:
            x = x[:, :Config.DIM_OF_OBSERVATION - 4]
  
        features = torch.split(x, [self.direction_dim for _ in range(Config.GRID_WIDTH)], dim=1)
        h = [self.encoder(lane) for lane in features]
        z = self.projector(torch.cat(h, dim=1))
        return z


class Proto(nn.Module):
    def __init__(self, proj_dim, pred_dim, T, num_protos, num_iters, topk,
                 queue_size, device=None):
        super().__init__()
        self.device = device
        self.predictor = nn.Sequential(nn.Linear(proj_dim,
                                                 pred_dim), nn.ReLU(),
                                       nn.Linear(pred_dim, proj_dim)).to(device)

        self.num_iters = 3
        self.T = T
        self.topk = topk
        self.num_protos = num_protos

        self.protos = nn.Linear(proj_dim, num_protos, bias=False).to(device)
        # candidate queue
        self.register_buffer('queue', torch.zeros(queue_size, proj_dim, device=self.device))
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))
        self.lane_queues = [torch.zeros(queue_size, 32, device=self.device) for _ in range(Config.GRID_WIDTH)]
        self.lane_queue_ptrs = [torch.zeros(1, dtype=torch.long, device=self.device) for _ in range(Config.GRID_WIDTH)]
        # self.lane_queues = nn.ParameterList([nn.Parameter(torch.zeros(queue_size, 32, device=self.device), requires_grad=False) for _ in range(Config.GRID_WIDTH)])
        # self.lane_queue_ptrs = nn.ParameterList([nn.Parameter(torch.zeros(1, dtype=torch.long), requires_grad=False) for _ in range(Config.GRID_WIDTH)])

        self.outputs = dict()
        self.apply(utils.weight_init)

    def forward(self, s, t):
        s = torch.tensor(s, dtype=torch.float32).to(device=self.device)
        t = torch.tensor(t, dtype=torch.float32).to(device=self.device)
        # normalize prototypes
        C = self.protos.weight.data.clone()
        C = F.normalize(C, dim=1, p=2)
        self.protos.weight.data.copy_(C)

        s = self.predictor(s)

        s = F.normalize(s, dim=1, p=2)
        t = F.normalize(t, dim=1, p=2)

        scores_s = self.protos(s)
        log_p_s = F.log_softmax(scores_s / self.T, dim=1)

        with torch.no_grad():
            scores_t = self.protos(t)
            q_t = self.sinkhorn(scores_t)

        loss = -(q_t * log_p_s).sum(dim=1).mean()
        return loss

    def compute_reward(self, z):
        B = z.shape[0]
        Q = self.queue.shape[0]
        assert Q % self.num_protos == 0

        # normalize
        C = self.protos.weight.data.clone()
        C = F.normalize(C, dim=1, p=2)
        self.protos.weight.data.copy_(C)

        z = F.normalize(z, dim=1, p=2)

        scores = self.protos(z).T
        p = F.softmax(scores, dim=1)
        idx = pyd.Categorical(p).sample()

        # enqueue
        ptr = int(self.queue_ptr[0])
        self.queue[ptr:ptr + self.num_protos] = z[idx]
        self.queue_ptr[0] = (ptr + self.num_protos) % Q

        # compute distances
        z_to_q = torch.norm(z[:, None, :] - self.queue[None, :, :], dim=2, p=2)
        d, _ = torch.topk(z_to_q, self.topk, dim=1, largest=False)
        reward = d[:, -1:]
        return reward
    
    def compute_extra_reward(self, y, lane_index):
        B = y.shape[0]
        Q = self.lane_queues[lane_index].shape[0]
        # enqueue
        ptr = int(self.lane_queue_ptrs[lane_index][0])
        indices = (torch.arange(B, device=y.device) + ptr) % Q
        self.lane_queues[lane_index][indices] = y  # 直接赋值，自动处理环绕
        self.lane_queue_ptrs[lane_index][0] = (ptr + B) % Q  # 更新指针

        # compute distances
        y_to_q = torch.norm(y[:, None, :] - self.lane_queues[lane_index][None, :, :], dim=2, p=2)
        d, _ = torch.topk(y_to_q, self.topk, dim=1, largest=False)
        reward = d[:, -1:]
        return reward


    def sinkhorn(self, scores):
        def remove_infs(x):
            m = x[torch.isfinite(x)].max().item()
            x[torch.isinf(x)] = m
            return x

        Q = scores / self.T
        Q -= Q.max()

        Q = torch.exp(Q).T
        Q = remove_infs(Q)
        Q /= Q.sum()

        r = torch.ones(Q.shape[0], device=Q.device) / Q.shape[0]
        c = torch.ones(Q.shape[1], device=Q.device) / Q.shape[1]
        for it in range(self.num_iters):
            u = Q.sum(dim=1)
            u = remove_infs(r / u)
            Q *= u.unsqueeze(dim=1)
            Q *= (c / Q.sum(dim=0)).unsqueeze(dim=0)
        Q = Q / Q.sum(dim=0, keepdim=True)
        return Q.T

class ModelPool:
    def __init__(self, capcity, agent_id=None):
        self.model_pool = deque(maxlen=capcity)
        self.model_pool_path = f'.//ckpt//model_pool//ppo_meta_{str(agent_id)}//'    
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
 

class ValueNet(nn.Module):
    def __init__(self):
        super(ValueNet, self).__init__()
        self.fc1 = nn.Linear(Config.GRID_WIDTH * 32, 128)
        self.fc2 = nn.Linear(128, 1)
    def forward(self, x):
        x = self.fc1(x)  # [b,n_states]-->[b,n_hiddens]
        x = F.relu(x)
        x = self.fc2(x)  # [b,n_hiddens]-->[b,1]  评价当前的状态价值state_value
        return x
    

class ProtoAgent(object):
    def __init__(self, device=None, logger=None, agent_id=None, frap=False, phase_mask=True, task_agnostic=False, param_artificial=False, eta=None, reward_term=False):
        self.frap = frap
        self.task_agnostic = task_agnostic
        self.param_artificial = param_artificial
        self.reward_term = True#reward_term
        # 实例化策略网络
        self.actor = FRAPModel(device=device, softmax=True, phase_mask=phase_mask, proto_encode=True).to(device)

        # 实例化价值网络
        self.critic = ValueNet().to(device)

        self.lr = Config.LR
        self.intr_coef = 0.05

        self.encoder = Encoder(Config.DIM_OF_OBSERVATION, 128, device=device).to(device)
        self.encoder_target = deepcopy(self.encoder).to(device)
        self.proto = Proto(128, 256, 0.1, 256, 3, 3, 256, device=device).to(device)
        self.gamma = Config.GAMMA  # 折扣因子
        self.lmbda = Config.LAMBDA  # GAE优势函数的缩放系数
        self.epochs = 5  # 一条序列的数据用来训练轮数
        self.eps = 0.2  # PPO中截断范围的参数
        self.eta = Config.ETA if not param_artificial else eta
        self.device = device

        self.agent_id = agent_id
        self.actor_model_pool = ModelPool(Config.MODEL_POOL_CAPACITY, f'{agent_id}_actor')
        self.critic_model_pool = ModelPool(Config.MODEL_POOL_CAPACITY, f'{agent_id}_critic')
        self.encoder_model_pool = ModelPool(Config.MODEL_POOL_CAPACITY, f'{agent_id}_encoder')
        self.proto_model_pool = ModelPool(Config.MODEL_POOL_CAPACITY, f'{agent_id}_proto')
        self.last_report_monitor_time = 0
        self.logger = logger

        self.train_step = 0

        self.encoder_target_tau = 0.05
        self.critic_target_update_frequency = 2

        if 'meta_agent' in str(self.agent_id):
            self.train_steps = [0 for _ in range(Config.TOTAL_TASK_NUM)]
        # optimizers
        self.init_optimizers(self.lr)

        self.train()
        self.encoder_target.train()

    def init_optimizers(self, lr):
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=lr)
        self.proto_optimizer = torch.optim.Adam(utils.chain(
            self.encoder.parameters(), self.proto.parameters()),
                                                lr=lr)

    def assign_modules_from(self, other):
        self.encoder = other.encoder
        self.encoder_target = other.encoder_target
        self.proto = other.proto
        self.actor = other.actor
        # init opts
        self.init_optimizers(self.lr)

    def train(self, training=True):
        self.training = training
        self.actor.train(training)
        self.critic.train(training)
        self.encoder.train(training)
        self.proto.train(training)

    def take_action(self, state, invalid_action, eval=False): # invalid_action: 不可执行的动作
        state = state.feature
        state = self.encoder.encode(state).to(self.device)
        # 当前状态下，每个动作的概率分布 [1,n_states]
        probs = self.actor(state)
        # # 将不可执行的动作的概率置为0
        # invalid_action = np.array(invalid_action)
        # invalid_action = invalid_action == 1
        # probs[invalid_action] = 0
        # 创建以probs为标准的概率分布

        action_list = torch.distributions.Categorical(probs[0])
        # 依据其概率随机挑选一个动作
        action = action_list.sample().item() if not eval else torch.argmax(probs[0]).item()
        duration_list = torch.distributions.Categorical(probs[1])
        duration = duration_list.sample().item() if not eval else torch.argmax(probs[1]).item()

        return ActData(
                junction_id=0,
                phase_index=action,
                duration=duration,
            )

    def update_critic(self, states, td_target):
        critic_loss = torch.mean(F.mse_loss(self.critic(states), td_target.detach()))
        now = time.time()
        if now - self.last_report_monitor_time >= 60:
            self.logger.info(f'critic loss: {critic_loss.item()}')
        # optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

    def update_actor(self, states, old_log_probs, old_log_probs_, actions, advantage):
        # 每一轮更新一次策略网络预测的状态
        log_probs = torch.log(self.actor(states)[0].gather(1, actions[:, 1].unsqueeze(1)))
        log_probs_ = torch.log(self.actor(states)[1].gather(1, actions[:, 2].unsqueeze(1)))
        # 新旧策略之间的比例
        ratio = torch.exp(log_probs - old_log_probs)
        ratio_ = torch.exp(log_probs_ - old_log_probs_)
        # 近端策略优化裁剪目标函数公式的左侧项
        surr1 = ratio * advantage
        surr1_ = ratio_ * advantage
        # 公式的右侧项，ratio小于1-eps就输出1-eps，大于1+eps就输出1+eps
        surr2 = torch.clamp(ratio, 1-self.eps, 1+self.eps) * advantage
        surr2_ = torch.clamp(ratio_, 1-self.eps, 1+self.eps) * advantage

        # 策略网络的损失函数
        actor_loss = torch.mean(-torch.min(surr1, surr2)) + torch.mean(-torch.min(surr1_, surr2_))
        now = time.time()
        if now - self.last_report_monitor_time >= 60:
            self.last_report_monitor_time = now
            self.logger.info(f'actor loss: {actor_loss.item()}')
        # optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()


    def update_repr(self, obs, next_obs):
        z = self.encoder(obs)
        with torch.no_grad():
            next_z = self.encoder_target(next_obs)

        loss = self.proto(z, next_z)

        self.logger.info(f'proto loss: {loss.item()}')
        self.proto_optimizer.zero_grad()
        loss.backward()
        self.proto_optimizer.step()

    def compute_reward(self, next_obs):
        with torch.no_grad():
            if self.reward_term:
                reward = 0
            else:
                y = self.encoder(next_obs)
                reward = self.proto.compute_reward(y)
            y_lanes = self.encoder.encode_no_cat(next_obs)
            extra_reward = 0
            for lane_index, y_lane in enumerate(y_lanes):
                extra_reward += self.proto.compute_extra_reward(y_lane, lane_index)
            extra_reward /= len(y_lanes)
            reward += self.eta * extra_reward
        return reward

    def learn(self, list_sample_data):  
        # 将list_sample_data中的frame.obs转换为torch.tensor类型，并存储在states中
        states = torch.tensor(np.array([frame.obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        # 将list_sample_data中的frame.act转换为torch.LongTensor类型，并存储在actions中
        actions = (
            torch.LongTensor([frame.act for frame in list_sample_data])
            .long()
            .to(self.device)
        )
        # 将list_sample_data中的frame.rew转换为torch.tensor类型，并存储在extr_reward中
        extr_reward = torch.tensor(np.array([frame.rew for frame in list_sample_data]), device=self.device, dtype=torch.float32).view(-1, 1)
        # 将list_sample_data中的frame.next_obs转换为torch.tensor类型，并存储在next_states中
        next_states = torch.tensor(np.array([frame.next_obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        # 将list_sample_data中的frame.done转换为torch.tensor类型，并存储在dones中
        dones = torch.tensor(
            np.array([frame.done for frame in list_sample_data]),
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1)

        # 计算内部奖励
        with torch.no_grad():
            intr_reward = self.compute_reward(next_states)

        # 如果是任务不可知阶段，则奖励为内部奖励
        if self.task_agnostic:
            rewards = intr_reward
        # 否则，奖励为外部奖励和内部奖励的加权和
        else:
            rewards = extr_reward + self.intr_coef * intr_reward

        # train representation only during the task-agnostic phase
        if self.task_agnostic:
            self.update_repr(states, next_states)

            utils.soft_update_params(self.encoder, self.encoder_target,
                                         self.encoder_target_tau)

        # decouple representation
        with torch.no_grad():
            states = self.encoder.encode(states)
            next_states = self.encoder.encode(next_states)

        # 目标，下一个状态的state_value  [b,1]
        next_q_target = self.critic(next_states)
        # 目标，当前状态的state_value  [b,1]
        td_target = rewards + self.gamma * next_q_target * (1 - dones)
        # 预测，当前状态的state_value  [b,1]
        td_value = self.critic(states)
        # 目标值和预测值state_value之差  [b,1]
        td_delta = td_target - td_value
 
        # 时序差分值 tensor-->numpy  [b,1]
        td_delta = td_delta.cpu().detach().numpy()
        advantage = 0  # 优势函数初始化
        advantage_list = []
 
        # 计算优势函数
        for delta in td_delta[::-1]:  # 逆序时序差分值 axis=1轴上倒着取 [], [], []
            # 优势函数GAE的公式
            advantage = self.gamma * self.lmbda * advantage + delta
            advantage_list.append(advantage)
        # 正序
        advantage_list.reverse()
        # numpy --> tensor [b,1]
        advantage = torch.tensor(advantage_list, dtype=torch.float).to(self.device)
        
        # 策略网络给出每个动作的概率，根据action得到当前时刻下该动作的概率
        old_log_probs = torch.log(self.actor(states)[0].gather(1, actions[:, 1].unsqueeze(1))).detach()
        old_log_probs_ = torch.log(self.actor(states)[1].gather(1, actions[:, 2].unsqueeze(1))).detach()
        for _ in range(self.epochs):
            self.update_critic(states, td_target)
            self.update_actor(states, old_log_probs, old_log_probs_, actions, advantage)
        self.train_step += 1
        self.actor_model_pool.push(self.actor.state_dict())
        self.critic_model_pool.push(self.critic.state_dict())
        self.encoder_model_pool.push(self.encoder.state_dict())
        self.proto_model_pool.push(self.proto.state_dict())
        self.logger.info(f"dump model successfully")

    def meta_learn(self, list_sample_data, agent, losses):
        self.train_steps[agent.agent_id] += 1
        base_actor = deepcopy(agent.actor)
        base_critic = deepcopy(agent.critic)
        states = torch.tensor(np.array([frame.obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        actions = (
            torch.LongTensor([frame.act for frame in list_sample_data])
            .long()
            .to(self.device)
        )
        extr_reward = torch.tensor(np.array([frame.rew for frame in list_sample_data]), device=self.device, dtype=torch.float32).view(-1, 1)
        next_states = torch.tensor(np.array([frame.next_obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        dones = torch.tensor(
            np.array([frame.done for frame in list_sample_data]),
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1)

        with torch.no_grad():
            intr_reward = self.compute_reward(next_states)
        rewards = extr_reward + self.intr_coef * intr_reward

        # decouple representation
        with torch.no_grad():
            states = self.encoder.encode(states)
            next_states = self.encoder.encode(next_states)

        # 目标，下一个状态的state_value  [b,1]
        next_q_target = base_critic(next_states)
        # 目标，当前状态的state_value  [b,1]
        td_target = rewards + self.gamma * next_q_target * (1- dones)
        # 预测，当前状态的state_value  [b,1]
        td_value = base_critic(states)
        # 目标值和预测值state_value之差  [b,1]
        td_delta = td_target - td_value

        # 时序差分值 tensor-->numpy  [b,1]
        td_delta = td_delta.cpu().detach().numpy()
        advantage = 0  # 优势函数初始化
        advantage_list = []

        # 计算优势函数
        for delta in td_delta[::-1]:  # 逆序时序差分值 axis=1轴上倒着取 [], [], []
            # 优势函数GAE的公式
            advantage = self.gamma * self.lmbda * advantage + delta
            advantage_list.append(advantage)
        # 正序
        advantage_list.reverse()
        # numpy --> tensor [b,1]
        advantage = torch.tensor(advantage_list, dtype=torch.float).to(self.device)

        # 策略网络给出每个动作的概率，根据action得到当前时刻下该动作的概率
        old_log_probs = torch.log(base_actor(states)[0].gather(1, actions[:, 1].unsqueeze(1))).detach()
        old_log_probs_ = torch.log(base_actor(states)[1].gather(1, actions[:, 2].unsqueeze(1))).detach()

        # 一组数据训练 epochs 轮
        for _ in range(self.epochs):
            # 每一轮更新一次策略网络预测的状态
            log_probs = torch.log(base_actor(states)[0].gather(1, actions[:, 1].unsqueeze(1)))
            log_probs_ = torch.log(base_actor(states)[1].gather(1, actions[:, 2].unsqueeze(1)))
            # 新旧策略之间的比例
            ratio = torch.exp(log_probs - old_log_probs)
            ratio_ = torch.exp(log_probs_ - old_log_probs_)
            # 近端策略优化裁剪目标函数公式的左侧项
            surr1 = ratio * advantage
            surr1_ = ratio_ * advantage
            # 公式的右侧项，ratio小于1-eps就输出1-eps，大于1+eps就输出1+eps
            surr2 = torch.clamp(ratio, 1-self.eps, 1+self.eps) * advantage
            surr2_ = torch.clamp(ratio_, 1-self.eps, 1+self.eps) * advantage

            # 策略网络的损失函数
            actor_loss = torch.mean(-torch.min(surr1, surr2)) + torch.mean(-torch.min(surr1_, surr2_))
            # 价值网络的损失函数，当前时刻的state_value - 下一时刻的state_value
            critic_loss = torch.mean(F.mse_loss(base_critic(states), td_target.detach()))

            # 梯度清0
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()

            grads = torch.autograd.grad(actor_loss, base_actor.parameters())
            for param, grad in zip(self.actor.parameters(), grads):
                param =  param - self.lr * grad
            for param, grad in zip(base_actor.parameters(), grads):
                param =  param - self.lr * grad
            grads = torch.autograd.grad(critic_loss, base_critic.parameters())
            for param, grad in zip(self.critic.parameters(), grads):
                param =  param - self.lr * grad
            for param, grad in zip(base_critic.parameters(), grads):
                param =  param - self.lr * grad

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
                    f"intersection {agent.agent_id} actor_loss: {actor_loss}, critic_loss: {critic_loss}"
                )
                self.last_report_monitor_time = now
        self.logger.info(f"meta_train steps: {self.train_steps}")
        # self.train_step += 1
        self.actor_model_pool.push(self.actor.state_dict())
        self.critic_model_pool.push(self.critic.state_dict())
        self.encoder_model_pool.push(self.encoder.state_dict())
        self.proto_model_pool.push(self.proto.state_dict())
        self.logger.info(f"dump model successfully")

    def save_model(self):
        model_folder = './/ckpt//' + str(self.agent_id) + '//' + 'actor//'
        if not os.path.exists(model_folder):
            os.makedirs(model_folder)
        model_floder = './/ckpt//' + str(self.agent_id) + '//' + 'critic//'
        if not os.path.exists(model_floder):
            os.makedirs(model_floder)
        model_floder = './/ckpt//' + str(self.agent_id) + '//' + 'encoder//'
        if not os.path.exists(model_floder):
            os.makedirs(model_floder)
        model_floder = './/ckpt//' + str(self.agent_id) + '//' + 'proto//'
        if not os.path.exists(model_floder):
            os.makedirs(model_floder)
        # To save the model, it can consist of multiple files,
        # and it is important to ensure that each filename includes the "model.ckpt-id" field.
        # 保存模型, 可以是多个文件, 需要确保每个文件名里包括了model.ckpt-id字段
        
        now_time = '_'.join(time.asctime().split(' ')[1:-1])
        now_time = now_time.replace(':', '')
        model_file_path = 'ckpt//{2}//actor//weights_{0}_{1}.pkl'.format(now_time, self.train_step, self.agent_id)
        # Copy the model's state dictionary to the CPU
        # 将模型的状态字典拷贝到CPU
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in self.actor.state_dict().items()}
        torch.save(model_state_dict_cpu, model_file_path)

        self.logger.info(f"save model {model_file_path} successfully")
        model_file_path = 'ckpt//{2}//critic//weights_{0}_{1}.pkl'.format(now_time, self.train_step, self.agent_id)
  
        # Copy the model's state dictionary to the CPU
        # 将模型的状态字典拷贝到CPU
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in self.critic.state_dict().items()}
        torch.save(model_state_dict_cpu, model_file_path)

        self.logger.info(f"save model {model_file_path} successfully")

        model_file_path = 'ckpt//{2}//encoder//weights_{0}_{1}.pkl'.format(now_time, self.train_step, self.agent_id)
        # Copy the model's state dictionary to the CPU
        # 将模型的状态字典拷贝到CPU
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in self.encoder.state_dict().items()}
        torch.save(model_state_dict_cpu, model_file_path)

        model_file_path = 'ckpt//{2}//proto//weights_{0}_{1}.pkl'.format(now_time, self.train_step, self.agent_id)
        # Copy the model's state dictionary to the CPU
        # 将模型的状态字典拷贝到CPU
        model_state_dict_cpu = {k: v.clone().cpu() for k, v in self.proto.state_dict().items()}
        torch.save(model_state_dict_cpu, model_file_path)

    def load_model(self, id="1", eval_actor_path=None, eval_critic_path=None, meta_model=None, eval_encoder_path=None, eval_proto_path=None):
        # When loading the model, you can load multiple files,
        # and it is important to ensure that each filename matches the one used during the save_model process.
        # 加载模型, 可以加载多个文件, 注意每个文件名需要和save_model时保持一致
        if self.train_step == 0 and id == 'latest':
            return
        if id == 'latest':
            actor_file_path = self.actor_model_pool.pop()
            critic_file_path = self.critic_model_pool.pop()
            encoder_file_path = self.encoder_model_pool.pop()
            proto_file_path = self.proto_model_pool.pop()
        elif eval_actor_path is not None and eval_critic_path is not None:
            actor_file_path = eval_actor_path
            critic_file_path = eval_critic_path
            encoder_file_path = eval_encoder_path
            proto_file_path = eval_proto_path
        else:
            return
        if meta_model is not None:
            self.actor.load_state_dict(meta_model[0].state_dict())
            self.critic.load_state_dict(meta_model[1].state_dict())
            self.encoder.load_state_dict(meta_model[2].state_dict())
            self.proto.load_state_dict(meta_model[3].state_dict())
            self.logger.info(f"load meta model successfully")
            return
        if actor_file_path is None or critic_file_path is None:
            return
        self.actor.load_state_dict(torch.load(actor_file_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_file_path, map_location=self.device))
        self.encoder.load_state_dict(torch.load(encoder_file_path, map_location=self.device))
        self.encoder_target = deepcopy(self.encoder)
        self.proto.load_state_dict(torch.load(proto_file_path, map_location=self.device))

        self.logger.info(f"load model {actor_file_path} successfully")
        self.logger.info(f"load model {critic_file_path} successfully")
        self.logger.info(f"load model {encoder_file_path} successfully")
        self.logger.info(f"load model {proto_file_path} successfully")
