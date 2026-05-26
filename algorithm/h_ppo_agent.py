import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch


import os
import time

from feature.definition import ActData
from feature.definition import *

from model.FRAP_model import FRAPModel


from copy import deepcopy

from config import Config

Config.DIM_OF_OBSERVATION = 2 * Config.GRID_NUM * Config.GRID_WIDTH + 4


from collections import deque, OrderedDict
import torch.nn.init as init

# torch.manual_seed(0)
# np.random.seed(0)
# torch.cuda.manual_seed(0)
# torch.cuda.manual_seed_all(0)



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
 
# ----------------------------------- #
# 构建策略网络--actor
# ----------------------------------- #
 
class PolicyNet(nn.Module):
    """
    Basic neural network implemented by PyTorch
    Can choose whether to output softmax in the last layer based on the configuration Config.SOFTMAX

    由pytorch实现的基础神经网络
    可以根据配置Config.SOFTMAX 选择是否在最后一层输出softmax
    """

    def __init__(self, device=None):
        super().__init__()
        action_shape = [Config.DIM_OF_ACTION_PHASE, Config.DIM_OF_ACTION_DURATION]
        self.device = device

        modules = []
        all_dims = [Config.DIM_OF_OBSERVATION] + [16, 32] + [16]
        #all_dims = [16, 32] + [16]
        for i in range(len(all_dims) - 1):
            modules.append(nn.Linear(all_dims[i], all_dims[i + 1]))
            if i < len(all_dims) - 2:
                modules.append(nn.LayerNorm(all_dims[i + 1]))
                modules.append(nn.ReLU())

        self.model = nn.Sequential(*modules).to(self.device)

        num_heads = len(action_shape)
        #self.advantages = nn.ModuleList([nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, np.prod(action_shape[i]))) for i in range(num_heads)]).to(self.device)
        self.heads = nn.ModuleList([nn.Linear(16, np.prod(action_shape[i])) for i in range(num_heads)]).to(self.device)
        #self.values = nn.ModuleList([nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))]*2).to(self.device)

        # 初始化网络参数
        self.init_weights()

    def init_weights(self):
        # 初始化主网络模型
        for layer in self.model:
            if isinstance(layer, nn.Linear):
                init.kaiming_normal_(layer.weight, nonlinearity='relu')
                if layer.bias is not None:
                    init.constant_(layer.bias, 0)
            elif isinstance(layer, nn.LayerNorm):
                init.constant_(layer.weight, 1)
                init.constant_(layer.bias, 0)

        # 初始化输出层的头部
        for head in self.heads:
            if isinstance(head, nn.Linear):
                init.kaiming_normal_(head.weight, nonlinearity='relu')
                if head.bias is not None:
                    init.constant_(head.bias, 0)


    def forward(self, s):
        if not isinstance(s, torch.Tensor):
            s = torch.tensor(
                np.array(s, dtype=np.float32),
                device=self.device,
                dtype=torch.float32,
            ).to(self.device)
        else:
            s = s.to(torch.float32).to(self.device)

        batch = s.shape[0]

        s = self.model(s)
        #values = [value(s) for value in self.values]
        #advantages = [advantage(s) for advantage in self.advantages]
        #q_values = [value + advantage - advantage.mean() for value, advantage in zip(values, advantages)]

        return [F.softmax(head(s), dim=-1) for head in self.heads]
        #return [F.softmax(q_value, dim=-1) for q_value in q_values]


 
# ----------------------------------- #
# 构建价值网络--critic
# ----------------------------------- #
 
class ValueNet(nn.Module):
    def __init__(self, device=None):
        super(ValueNet, self).__init__()
        self.fc1 = nn.Linear(Config.DIM_OF_OBSERVATION, 128).to(device)
        self.fc2 = nn.Linear(128, 1).to(device)
    def forward(self, x):
        x = x.to(torch.float32).to(device=self.device)
        x = self.fc1(x)  # [b,n_states]-->[b,n_hiddens]
        x = F.relu(x)
        x = self.fc2(x)  # [b,n_hiddens]-->[b,1]  评价当前的状态价值state_value
        return x
 
# ----------------------------------- #
# 构建模型
# ----------------------------------- #
 
class PPO:
    def __init__(self, device=None, logger=None, agent_id=None, frap=False, phase_mask=True):
        self.frap = frap
        # 实例化策略网络
        if frap:
            self.actor = FRAPModel(device=device, softmax=True, phase_mask=phase_mask).to(device)
        else:
            self.actor = PolicyNet(device=device).to(device)
        # 实例化价值网络
        self.critic = ValueNet(device=device).to(device)

        self.lr = Config.LR
        # 策略网络的优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=Config.LR)
        # 价值网络的优化器
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr = Config.LR)
 
        self.gamma = Config.GAMMA  # 折扣因子
        self.lmbda = Config.LAMBDA  # GAE优势函数的缩放系数
        self.epochs = 5  # 一条序列的数据用来训练轮数
        self.eps = 0.2  # PPO中截断范围的参数
        self.device = device

        self.agent_id = agent_id
        self.actor_model_pool = ModelPool(Config.MODEL_POOL_CAPACITY, 'actor')
        self.critic_model_pool = ModelPool(Config.MODEL_POOL_CAPACITY, 'critic')
        self.last_report_monitor_time = 0
        self.logger = logger
        self.model_id = None

        self.train_step = 0

        if 'meta_agent' in str(self.agent_id):
            self.train_steps = [0 for _ in range(Config.TOTAL_TASK_NUM)]
            

            
    # 动作选择
    def take_action(self, state, invalid_action, eval=False): # invalid_action: 不可执行的动作
        state = state.feature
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
 
    # 训练
    def learn(self, list_sample_data):    
        states = torch.tensor(np.array([frame.obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        actions = (
            torch.LongTensor([frame.act for frame in list_sample_data])
            .long()
            .to(self.device)
        )
        rewards = torch.tensor(np.array([frame.rew for frame in list_sample_data]), device=self.device, dtype=torch.float32).view(-1, 1)
        next_states = torch.tensor(np.array([frame.next_obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        dones = torch.tensor(
            np.array([frame.done for frame in list_sample_data]),
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1)
 
        # 目标，下一个状态的state_value  [b,1]
        next_q_target = self.critic(next_states)
        # 目标，当前状态的state_value  [b,1]
        td_target = rewards + self.gamma * next_q_target * (1- dones)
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
 
        # 一组数据训练 epochs 轮
        for _ in range(self.epochs):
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
            # 价值网络的损失函数，当前时刻的state_value - 下一时刻的state_value
            critic_loss = torch.mean(F.mse_loss(self.critic(states), td_target.detach()))

            # 梯度清0
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            # 反向传播
            actor_loss.backward()
            critic_loss.backward()
            # 梯度更新
            self.actor_optimizer.step()
            self.critic_optimizer.step()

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
                    f"actor_loss: {actor_loss}, critic_loss: {critic_loss}"
                )
                self.last_report_monitor_time = now
        self.train_step += 1
        self.actor_model_pool.push(self.actor.state_dict())
        self.critic_model_pool.push(self.critic.state_dict())
        self.logger.info(f"dump model {self.model_id} successfully")
    
    def meta_learn(self, list_sample_data, agent):
        self.train_steps[agent.agent_id] += 1
        base_actor = deepcopy(agent.actor)
        base_critic = deepcopy(agent.critic)
        states = torch.tensor(np.array([frame.obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        actions = (
            torch.LongTensor([frame.act for frame in list_sample_data])
            .long()
            .to(self.device)
        )
        rewards = torch.tensor(np.array([frame.rew for frame in list_sample_data]), device=self.device, dtype=torch.float32).view(-1, 1)
        next_states = torch.tensor(np.array([frame.next_obs for frame in list_sample_data]), dtype=torch.float32).to(self.device)
        dones = torch.tensor(
            np.array([frame.done for frame in list_sample_data]),
            dtype=torch.float32,
            device=self.device,
        ).view(-1, 1)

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
        self.logger.info(f"dump model {self.model_id} successfully")


    def save_model(self):
        model_folder = './/ckpt//' + str(self.agent_id) + '//' + 'actor//'
        if not os.path.exists(model_folder):
            os.makedirs(model_folder)
        model_floder = './/ckpt//' + str(self.agent_id) + '//' + 'critic//'
        if not os.path.exists(model_floder):
            os.makedirs(model_floder)
        # To save the model, it can consist of multiple files,
        # and it is important to ensure that each filename includes the "model.ckpt-id" field.
        # 保存模型, 可以是多个文件, 需要确保每个文件名里包括了model.ckpt-id字段
        
        now_time = '_'.join(time.asctime().split(' ')[1:-1])
        now_time = now_time.replace(':', '')
        model_file_path = 'ckpt//{2}//actor//weights_{0}_{1}.pkl'.format(now_time, self.train_step, self.agent_id)
        self.model_id = model_file_path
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

    def load_model(self, id="1", eval_actor_path=None, eval_critic_path=None, meta_model=None):
        # When loading the model, you can load multiple files,
        # and it is important to ensure that each filename matches the one used during the save_model process.
        # 加载模型, 可以加载多个文件, 注意每个文件名需要和save_model时保持一致
        if self.train_step == 0 and id == 'latest':
            return
        if id == 'latest':
            actor_file_path = self.actor_model_pool.pop()
            critic_file_path = self.critic_model_pool.pop()
        elif eval_actor_path is not None and eval_critic_path is not None:
            actor_file_path = eval_actor_path
            critic_file_path = eval_critic_path
        else:
            return
        if meta_model is not None:
            self.actor.load_state_dict(meta_model[0].state_dict())
            self.critic.load_state_dict(meta_model[1].state_dict())
        if actor_file_path is None or critic_file_path is None:
            return
        self.actor.load_state_dict(torch.load(actor_file_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_file_path, map_location=self.device))

        self.logger.info(f"load model {actor_file_path} successfully")
        self.logger.info(f"load model {critic_file_path} successfully")
