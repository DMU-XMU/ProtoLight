# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2024 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from config import Config
import collections
import copy
import torch.nn.init as init

class Model(nn.Module):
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


    def forward(self, s, state=None):
        if not isinstance(s, torch.Tensor):
            s = torch.tensor(
                np.array(s, dtype=np.float32),
                device=self.device,
                dtype=torch.float32,
            ).to(device=self.device)
        else:
            s = s.to(torch.float32).to(device=self.device) 

        batch = s.shape[0]

        s = self.model(s)
        #values = [value(s) for value in self.values]
        #advantages = [advantage(s) for advantage in self.advantages]
        #q_values = [value + advantage - advantage.mean() for value, advantage in zip(values, advantages)]
        if Config.SOFTMAX:
            return [F.softmax(head(s), dim=-1) for head in self.heads], state
            #return [F.softmax(q_value, dim=-1) for q_value in q_values], state
        else:
            return [head(s) for head in self.heads], state
            #return [q_value for q_value in q_values], state


class Cluster_predictor(nn.Module):
    def __init__(self, input_dim, output_dim, device=None):
        self.device = device
        super(Cluster_predictor, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256).to(self.device)
        self.fc2 = nn.Linear(256, 256).to(self.device)
        self.fc3 = nn.Linear(256, output_dim).to(self.device)

    def forward(self, x):
        x = torch.tensor(x).to(self.device)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        x = F.softmax(x, dim=-1)
        return x